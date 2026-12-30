/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_compiler.h"
#include "mtl_format.h"

#include <Metal/MTL4Archive.h>
#include <Metal/MTL4Compiler.h>
#include <Metal/MTL4ComputePipeline.h>
#include <Metal/MTL4LibraryDescriptor.h>
#include <Metal/MTL4LibraryFunctionDescriptor.h>
#include <Metal/MTL4MeshRenderPipeline.h>
#include <Metal/MTL4RenderPipeline.h>
#include <Metal/MTL4PipelineDataSetSerializer.h>
#include <Metal/MTLDevice.h>
#include <Metal/Metal.h>

#include "kk_stats.h"

#include "util/crc32.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/u_debug.h"

#include <objc/message.h>
#include <objc/runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <mach/mach.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/sysctl.h>

static id<MTLComputePipelineState> mtl_pso_cache_new_compute(id<MTL4Compiler> comp,
                                                             MTL4ComputePipelineDescriptor *desc,
                                                             NSError **error);
static id<MTLRenderPipelineState> mtl_pso_cache_new_render(id<MTL4Compiler> comp, MTL4PipelineDescriptor *desc,
                                                           NSError **error);

/* Compile admission: at most compile_slots.slots Metal library and pipeline
 * state compiles run at once in the process, so that a burst of first-use
 * shaders does not oversubscribe the cores (MTLCompilerService runs one
 * compile per request) and the machine's memory. Every compile takes a
 * slot right before the Metal call and returns it right after; nothing
 * holds a slot while waiting for another one. Cache lookups, archive hits
 * and loads of library binaries take none.
 *
 * Slots: hw.physicalcpu - 2 (all core kinds: on M5 perflevel0 are only the
 * "Super" cores, and MTLCompilerService throughput grows up to about the
 * core count), at most 2 with <= 8 GB of memory, 4 with <= 16 GB, 8 with
 * <= 32 GB, at least 1. MESA_KK_COMPILE_SLOTS=<n> sets them, 0 means no
 * limit. */
static struct {
   pthread_mutex_t lock;
   pthread_cond_t freed;
   unsigned slots, used;
   /* kkslots line (MESA_KK_PIPELINE_LOG) */
   unsigned max_used;
   uint32_t compiles, waits;
   uint64_t wait_ns, wait_max_ns;
} compile_slots = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};

static void
compile_slots_log(const char *event)
{
   if (likely(!kk_pipe_log_enabled))
      return;
   pthread_mutex_lock(&compile_slots.lock);
   fprintf(stderr,
           "kkslots event=%s mono_ns=%llu slots=%u max_used=%u compiles=%u waits=%u wait_ns=%llu "
           "wait_max_ns=%llu\n",
           event, (unsigned long long)kk_stats_mono_ns(), compile_slots.slots, compile_slots.max_used,
           compile_slots.compiles, compile_slots.waits, (unsigned long long)compile_slots.wait_ns,
           (unsigned long long)compile_slots.wait_max_ns);
   pthread_mutex_unlock(&compile_slots.lock);
}

static void
compile_slots_atexit(void)
{
   compile_slots_log("exit");
}

static void
compile_slots_init(void)
{
   uint64_t mem = 0;
   size_t size = sizeof(mem);
   if (sysctlbyname("hw.memsize", &mem, &size, NULL, 0) != 0)
      mem = 0;
   int cores = 0;
   size = sizeof(cores);
   if (sysctlbyname("hw.physicalcpu", &cores, &size, NULL, 0) != 0)
      cores = 0;

   /* Unknown memory counts as 16 GB, unknown cores do not limit */
   const unsigned mem_cap = mem == 0                ? 4
                            : mem <= (8ull << 30)  ? 2
                            : mem <= (16ull << 30) ? 4
                            : mem <= (32ull << 30) ? 8
                                                   : UINT_MAX;
   const unsigned cpu_cap = cores > 0 ? (unsigned)MAX2(cores - 2, 1) : UINT_MAX;
   unsigned slots = MIN2(mem_cap, cpu_cap);
   if (slots == UINT_MAX)
      slots = 4;
   const unsigned auto_slots = slots;
   /* A number, 0 for no limit; anything else keeps the default */
   const char *env = os_get_option("MESA_KK_COMPILE_SLOTS");
   if (env && *env) {
      /* Digits only: strtoul skips blanks and takes signs */
      bool digits = true;
      for (const char *c = env; *c; c++)
         digits = digits && *c >= '0' && *c <= '9';
      char *end;
      errno = 0;
      const unsigned long n = digits ? strtoul(env, &end, 10) : 0;
      if (digits && errno == 0)
         slots = n == 0 || n > UINT_MAX ? UINT_MAX : (unsigned)n;
      else
         fprintf(stderr, "KK: ignoring MESA_KK_COMPILE_SLOTS=%s, not a number\n", env);
   }
   compile_slots.slots = slots;

   if (unlikely(kk_pipe_log_enabled)) {
      fprintf(stderr,
              "kkslots event=init mono_ns=%llu slots=%u memsize=%llu physicalcpu=%d mem_cap=%d cpu_cap=%d auto=%u "
              "env=%s\n",
              (unsigned long long)kk_stats_mono_ns(), slots, (unsigned long long)mem, cores,
              mem_cap == UINT_MAX ? -1 : (int)mem_cap, cpu_cap == UINT_MAX ? -1 : (int)cpu_cap, auto_slots,
              env ? env : "-");
      atexit(compile_slots_atexit);
   }
}

/* mtl_compile_set_stop_mark of this thread */
static __thread const uint64_t *compile_stop_mark;
#define MTL_STOP_GRACE_S 2.0

const uint64_t *
mtl_compile_stop_mark(void)
{
   return compile_stop_mark;
}

void
mtl_compile_set_stop_mark(const uint64_t *mark)
{
   compile_stop_mark = mark;
}

/* When this thread's pipeline was stopped (kk_stats_mono_ns), 0: it is not */
static uint64_t
compile_stopped_ns(void)
{
   return compile_stop_mark ? p_atomic_read(compile_stop_mark) : 0;
}

/* Compiles started (pso_last_compile_ns: last ended) outside compactions:
 * a quiet-period compaction yields to them */
static uint32_t pso_compiles_started;
static uint64_t pso_last_compile_ns;
static __thread bool pso_compact_thread;
/* A quiet-period compaction's own compiles only take a free slot (it runs
 * at background QoS: waiting would hold the slot from a game compile
 * afterwards); missed tells it to yield */
static __thread bool pso_compact_slot_try, pso_compact_slot_missed;

/* Waits for a compile slot; the wait goes into the calling thread's kkpipe
 * line as slot_us */
static bool
compile_slot_acquire(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;
   pthread_once(&once, compile_slots_init);

   pthread_mutex_lock(&compile_slots.lock);
   if (pso_compact_slot_try && compile_slots.used >= compile_slots.slots) {
      pso_compact_slot_missed = true;
      pthread_mutex_unlock(&compile_slots.lock);
      return false;
   }
   if (compile_slots.used >= compile_slots.slots) {
      const uint64_t t0 = os_time_get_nano();
      /* Stopped: does not wait, mtl_compile_with_deadline starts none. In
       * slices, as nobody signals the stop. */
      while (compile_slots.used >= compile_slots.slots && !compile_stopped_ns()) {
         if (compile_stop_mark) {
            const struct timespec slice = {.tv_nsec = 50 * NSEC_PER_MSEC};
            pthread_cond_timedwait_relative_np(&compile_slots.freed, &compile_slots.lock, &slice);
         } else {
            pthread_cond_wait(&compile_slots.freed, &compile_slots.lock);
         }
      }
      const uint64_t ns = os_time_get_nano() - t0;
      compile_slots.waits++;
      compile_slots.wait_ns += ns;
      compile_slots.wait_max_ns = MAX2(compile_slots.wait_max_ns, ns);
      kk_pipe_log_slot(ns);
   }
   compile_slots.used++;
   compile_slots.compiles++;
   if (!pso_compact_thread)
      p_atomic_inc(&pso_compiles_started);
   compile_slots.max_used = MAX2(compile_slots.max_used, compile_slots.used);
   pthread_mutex_unlock(&compile_slots.lock);
   return true;
}

/* A second slot for a thread that holds one (it must not wait for one
 * while holding one), only while at most a quarter of the slots are in use,
 * this thread's included: with more compiles running a second thread only
 * slows them all (16 at once take twice as long each). A slot stays free
 * after it for a compile a draw waits for, so with 2 slots (8 GB) there is
 * never a second one. */
static bool
compile_slot_try_acquire(void)
{
   pthread_mutex_lock(&compile_slots.lock);
   const bool ok = compile_slots.used < MAX2(compile_slots.slots / 4, 2) &&
                   compile_slots.used + 1 < compile_slots.slots;
   if (ok) {
      compile_slots.used++;
      compile_slots.compiles++;
      compile_slots.max_used = MAX2(compile_slots.max_used, compile_slots.used);
   }
   pthread_mutex_unlock(&compile_slots.lock);
   return ok;
}

static void
compile_slot_release(void)
{
   if (!pso_compact_thread)
      p_atomic_set(&pso_last_compile_ns, os_time_get_nano());
   pthread_mutex_lock(&compile_slots.lock);
   compile_slots.used--;
   pthread_cond_signal(&compile_slots.freed);
   pthread_mutex_unlock(&compile_slots.lock);
}

/* Compiler */
static id<MTL4PipelineDataSetSerializer> mtl_pso_cache_serializer(mtl_pso_cache *cache);

mtl_compiler *
mtl_new_compiler(mtl_device *device, mtl_pso_cache *cache)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      MTL4CompilerDescriptor *desc = [[MTL4CompilerDescriptor new] autorelease];
      desc.pipelineDataSetSerializer = mtl_pso_cache_serializer(cache);

      NSError *error;
      id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:desc error:&error];

      if (compiler == nil) {
         fprintf(stderr, "Failed to create MTL4Compiler: %s\n", [error.localizedDescription UTF8String]);
      }

      return compiler;
   }
}

/* Library identity for pipeline state recipes: libraries carry their
 * mtl_library_key as an associated object, and until mtl_library_set_key
 * says the library binary cache has them, their MSL and compile options. */
static char mtl_library_key_assoc, mtl_library_src_assoc;

void
mtl_library_key(const char *src, enum mtl_language_version msl_version, enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns, uint8_t key[32])
{
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, src, strlen(src));
   _mesa_blake3_update(&ctx, &msl_version, sizeof(msl_version));
   _mesa_blake3_update(&ctx, &math_mode, sizeof(math_mode));
   _mesa_blake3_update(&ctx, &math_fp_fns, sizeof(math_fp_fns));
   /* mtl_new_library compiles with preserveInvariance unless math_mode has
    * MTL_MATH_MODE_NO_INVARIANCE (hashed with it); this constant keeps the
    * keys of libraries that have it */
   const bool preserve_invariance = true;
   _mesa_blake3_update(&ctx, &preserve_invariance, sizeof(preserve_invariance));
   _mesa_blake3_final(&ctx, key);
}

void
mtl_library_set_key(mtl_library *library, const uint8_t key[32], bool binary_cached)
{
   @autoreleasepool {
      id lib = (id)library;
      objc_setAssociatedObject(lib, &mtl_library_key_assoc, [NSData dataWithBytes:key length:32],
                               OBJC_ASSOCIATION_RETAIN);
      if (binary_cached)
         objc_setAssociatedObject(lib, &mtl_library_src_assoc, nil, OBJC_ASSOCIATION_RETAIN);
   }
}

/* Library */
/* The compile failed because MTLCompilerService went away under it (another
 * compile crashed or exhausted it; Metal's own retries gave up), not because
 * of what it compiled */
static bool
mtl_error_interrupted(NSError *e)
{
   if (e == nil)
      return false;
   NSString *d = e.localizedDescription;
   return [d rangeOfString:@"interrupted connection"].location != NSNotFound ||
          [d rangeOfString:@"XPC_ERROR_CONNECTION_INTERRUPTED"].location != NSNotFound;
}

/* Waits before the attempts after a lost service: Metal's own retries came
 * right after the loss, and the compile that killed the service may still
 * be killing its successors */
static const unsigned MTL_LOST_RETRY_MS[] = {250, 2000};

/* Waits ms before another attempt after a lost service, without holding
 * the caller's compile slot (a quiet-period compaction, which only takes
 * free slots, keeps it) */
static void
mtl_lost_wait(unsigned ms)
{
   if (pso_compact_slot_try) {
      usleep(ms * 1000);
      return;
   }
   compile_slot_release();
   usleep(ms * 1000);
   compile_slot_acquire();
}

/* MESA_KK_COMPILE_DEADLINE_S (default 60, 0: none): a library or pipeline
 * state compile still running after this many seconds is given up. Metal
 * cannot cancel it, so it goes on in MTLCompilerService (its result is
 * dropped when it comes), but the caller gets a failure instead of waiting:
 * a game draws without that pipeline rather than freezing for minutes (the
 * biggest OoT mesh programs took 2.7 min per attempt and then exhausted
 * the service). Recorded games' compiles take at most a few seconds, ~11 s
 * with 16 at once. */
static double mtl_deadline_s;

static void
mtl_compile_deadline_init(void)
{
   const char *env = getenv("MESA_KK_COMPILE_DEADLINE_S");
   const double v = env ? strtod(env, NULL) : 60.0;
   /* 0, negative or absurd: no deadline */
   mtl_deadline_s = v > 0 && v < 1e6 ? v : 0;
}

static double
mtl_compile_deadline_s(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;
   pthread_once(&once, mtl_compile_deadline_init);
   return mtl_deadline_s;
}

/* The error mtl_compile_with_deadline gives for a compile it gave up */
static bool
mtl_error_given_up(NSError *e)
{
   return e && e.code == 1 && [e.domain isEqualToString:@"KosmicKrisp"];
}

/* Lends the caller's wait a normal priority: background compiles, archive
 * writes and compactions run at utility QoS or below, and queue inside Metal
 * at it. On a full machine such work took 30 s, and 0.3 s with this (measured
 * with small compiles, 2026-12-22). The target must be running the work, which
 * it says under a lock held here. End it with pso_lend_priority_end. */
static pthread_override_t
pso_lend_priority(pthread_t to)
{
   return pthread_equal(to, pthread_self()) ? NULL
                                            : pthread_override_qos_class_start_np(to, QOS_CLASS_USER_INITIATED, 0);
}

static void
pso_lend_priority_end(pthread_override_t o)
{
   if (o)
      pthread_override_qos_class_end_np(o);
}

/* Whether a background thread runs at a normal priority: the application
 * overrides a build a draw waits for (a pthread_join by a higher thread raises
 * it too). qos_class_self() does not show that, the thread's base priority
 * does (utility 20, normal 31 and up). thread is this one or one of the same
 * QoS class that lives until the call returns. */
static bool
mtl_thread_raised(pthread_t thread)
{
   if (qos_class_self() > QOS_CLASS_UTILITY)
      return false;
   struct thread_extended_info info;
   mach_msg_type_number_t count = THREAD_EXTENDED_INFO_COUNT;
   return thread_info(pthread_mach_thread_np(thread), THREAD_EXTENDED_INFO, (thread_info_t)&info, &count) ==
             KERN_SUCCESS &&
          info.pth_priority >= 31;
}

@interface KKCompileJob : NSObject {
@public
   pthread_mutex_t lock;
   id result;
   NSError *error;
   bool done, abandoned;
   /* The worker, while on_thread */
   pthread_t thread;
   bool on_thread;
}
@end

@implementation KKCompileJob
- (instancetype)init
{
   if ((self = [super init]))
      pthread_mutex_init(&lock, NULL);
   return self;
}
- (void)dealloc
{
   [result release];
   [error release];
   pthread_mutex_destroy(&lock);
   [super dealloc];
}
@end

/* mtl_compile_timed_out of this thread: its last compile through the bridge
 * was given up at the deadline (until mtl_compile_interrupted_reset) */
static __thread bool mtl_timed_out;

bool
mtl_compile_timed_out(void)
{
   return mtl_timed_out;
}

/* work() (a compile returning a +1 object) on a worker, waited for until
 * the deadline; nil and *error set when it is given up. Before that the
 * worker is lent a normal priority: at once when the application raised
 * builder, the thread that makes the pipeline (a draw waits for it; this
 * thread, except for a half), or it is stopped, else at
 * three quarters of the deadline, so that a full machine alone fails no
 * compile and one built ahead does not compete with the application earlier. */
static id
mtl_compile_deadline(id (^work)(NSError **e), NSError **error, pthread_t builder)
{
   const double deadline = mtl_compile_deadline_s();
   if (compile_stopped_ns()) {
      mtl_timed_out = true;
      if (error)
         *error = [NSError errorWithDomain:@"KosmicKrisp" code:1
                                  userInfo:@{NSLocalizedDescriptionKey : @"compile dropped at shutdown"}];
      return nil;
   }
   if (deadline <= 0)
      return work(error);
   KKCompileJob *job = [KKCompileJob new];
   dispatch_semaphore_t sem = dispatch_semaphore_create(0);
   /* The worker's references: it may finish long after the caller left */
   [job retain];
   dispatch_retain(sem);
   dispatch_async(dispatch_get_global_queue(qos_class_self(), 0), ^{
      @autoreleasepool {
         pthread_mutex_lock(&job->lock);
         job->thread = pthread_self();
         job->on_thread = true;
         pthread_mutex_unlock(&job->lock);
         NSError *e = nil;
         id r = work(&e);
         pthread_mutex_lock(&job->lock);
         job->on_thread = false;
         if (job->abandoned) {
            [r release];
         } else {
            job->result = r;
            job->error = [e retain];
            job->done = true;
         }
         pthread_mutex_unlock(&job->lock);
         dispatch_semaphore_signal(sem);
         dispatch_release(sem);
         [job release];
      }
   });
   /* In slices, to see the stop */
   const uint64_t begin = os_time_get_nano();
   uint64_t stopped = 0;
   const int64_t slice = (int64_t)(MIN2(deadline, 0.1) * NSEC_PER_SEC);
   pthread_override_t lent = NULL;
   /* The first look after 1 ms: the worker runs then, and most cached
    * compiles are done */
   int64_t wait = MIN2(slice, (int64_t)NSEC_PER_MSEC);
   while (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, wait)) != 0) {
      const uint64_t now = os_time_get_nano();
      wait = slice;
      stopped = compile_stopped_ns();
      if (!lent && (stopped || now - begin >= (uint64_t)(deadline * 0.75 * NSEC_PER_SEC) ||
                    mtl_thread_raised(builder))) {
         pthread_mutex_lock(&job->lock);
         if (job->on_thread) {
            lent = pso_lend_priority(job->thread);
            kk_stat_inc(KK_STAT_PIPE_LENT);
         }
         pthread_mutex_unlock(&job->lock);
      }
      if (now - begin >= (uint64_t)(deadline * NSEC_PER_SEC) ||
          (stopped && kk_stats_mono_ns() - stopped >= (uint64_t)(MTL_STOP_GRACE_S * NSEC_PER_SEC)))
         break;
   }
   pso_lend_priority_end(lent);
   id r = nil;
   pthread_mutex_lock(&job->lock);
   if (job->done) {
      r = job->result;
      job->result = nil;
      if (error)
         *error = [[job->error retain] autorelease];
   } else {
      job->abandoned = true;
      mtl_timed_out = true;
      if (error)
         *error = [NSError errorWithDomain:@"KosmicKrisp" code:1
                                  userInfo:@{NSLocalizedDescriptionKey : [NSString stringWithFormat:
                                                @"compile given up after %.0f s (MESA_KK_COMPILE_DEADLINE_S)", deadline]}];
      if (!stopped)
         fprintf(stderr, "kk: a compile was given up after %.0f s (MESA_KK_COMPILE_DEADLINE_S); it goes on in "
                         "MTLCompilerService\n", deadline);
   }
   pthread_mutex_unlock(&job->lock);
   dispatch_release(sem);
   [job release];
   return r;
}

static id
mtl_compile_with_deadline(id (^work)(NSError **e), NSError **error)
{
   return mtl_compile_deadline(work, error, pthread_self());
}

/* mtl_compile_interrupted of this thread: set by a compile through the
 * bridge that the lost service failed, until mtl_compile_interrupted_reset */
static __thread bool mtl_interrupted;

bool
mtl_compile_interrupted(void)
{
   return mtl_interrupted;
}

void
mtl_compile_interrupted_reset(void)
{
   mtl_interrupted = false;
   mtl_timed_out = false;
}

void
mtl_compile_note(bool interrupted, bool timed_out)
{
   mtl_interrupted |= interrupted;
   mtl_timed_out |= timed_out;
}

mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      NSString *ns_src = [NSString stringWithCString:src encoding:NSASCIIStringEncoding];

      MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
      opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = (MTLMathMode)(math_mode & ~MTL_MATH_MODE_NO_INVARIANCE);
      opts.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)math_fp_fns;
      /* Keeps [[invariant]] outputs invariant under fast math. It also keeps
       * every scope from contracting and reassociating; fragment and compute
       * libraries with fast math go without it. */
      opts.preserveInvariance = !(math_mode & MTL_MATH_MODE_NO_INVARIANCE);

      MTL4LibraryDescriptor *desc = [[MTL4LibraryDescriptor new] autorelease];
      desc.source = ns_src;
      desc.options = opts;

      NSError *error = nil;
      if (!compile_slot_acquire())
         return NULL;
      id (^lib_work)(NSError **) = ^id(NSError **e) {
         return [comp newLibraryWithDescriptor:desc error:e];
      };
      id<MTLLibrary> lib = mtl_compile_with_deadline(lib_work, &error);
      /* Again when MTLCompilerService was lost under it (pso_compile_retry) */
      const bool lost = lib == nil && mtl_error_interrupted(error);
      for (unsigned i = 0; lib == nil && mtl_error_interrupted(error) && i < ARRAY_SIZE(MTL_LOST_RETRY_MS); i++) {
         mtl_lost_wait(MTL_LOST_RETRY_MS[i]);
         error = nil;
         lib = mtl_compile_with_deadline(lib_work, &error);
      }
      if (lost && lib == nil)
         mtl_interrupted = true;
      compile_slot_release();

      if (lib == nil) {
         fprintf(stderr, "Failed to create MTLLibrary: %s\n", [error.localizedDescription UTF8String]);
      } else {
         uint8_t key[32];
         mtl_library_key(src, msl_version, math_mode, math_fp_fns, key);
         objc_setAssociatedObject(lib, &mtl_library_key_assoc, [NSData dataWithBytes:key length:32],
                                  OBJC_ASSOCIATION_RETAIN);
         objc_setAssociatedObject(lib, &mtl_library_src_assoc,
                                  @[ ns_src, @(msl_version), @(math_mode), @(math_fp_fns) ],
                                  OBJC_ASSOCIATION_RETAIN);
      }

      return lib;
   }
}

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library, const char *entry_point)
{
   @autoreleasepool {
      id<MTLLibrary> lib = (id<MTLLibrary>)library;
      NSString *ns_entry_point = [NSString stringWithCString:entry_point encoding:NSASCIIStringEncoding];

      MTL4LibraryFunctionDescriptor *desc = [MTL4LibraryFunctionDescriptor new];
      desc.name = ns_entry_point;
      desc.library = lib;
      return desc;
   }
}

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;

      MTL4ComputePipelineDescriptor *desc = [[MTL4ComputePipelineDescriptor new] autorelease];
      desc.computeFunctionDescriptor = (MTL4FunctionDescriptor *)function;
      desc.maxTotalThreadsPerThreadgroup = max_total_threads_per_threadgroup;

      NSError *error;
      id<MTLComputePipelineState> pipeline = mtl_pso_cache_new_compute(comp, desc, &error);

      if (pipeline == nil) {
         fprintf(stderr, "Failed to create MTLComputePipelineState: %s\n", [error.localizedDescription UTF8String]);
      }

      return pipeline;
   }
}

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor()
{
   @autoreleasepool {
      return [MTL4RenderPipelineDescriptor new];
   }
}

void
mtl_render_pipeline_descriptor_set_vertex_shader(mtl_render_pipeline_descriptor *descriptor,
                                                 mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.vertexFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(mtl_render_pipeline_descriptor *descriptor,
                                                   mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.fragmentFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

static char mtl_stage_stubs_assoc;

void
mtl_render_pipeline_descriptor_set_stage_stubs(mtl_render_pipeline_descriptor *descriptor,
                                               mtl_function_descriptor *vertex_stub,
                                               mtl_function_descriptor *fragment_stub)
{
   @autoreleasepool {
      objc_setAssociatedObject((id)descriptor, &mtl_stage_stubs_assoc,
                               vertex_stub && fragment_stub ? @[ (id)vertex_stub, (id)fragment_stub ] : nil,
                               OBJC_ASSOCIATION_RETAIN);
   }
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(mtl_render_pipeline_descriptor *descriptor,
                                                            enum mtl_primitive_topology_class class)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)class;
   }
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(mtl_render_pipeline_descriptor *descriptor,
                                                           uint8_t index,
                                                           enum mtl_pixel_format format)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.colorAttachments[index].pixelFormat = (MTLPixelFormat)format;
   }
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(mtl_render_pipeline_descriptor *descriptor,
                                                       uint32_t sample_count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterSampleCount = sample_count;
   }
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(mtl_render_pipeline_descriptor *descriptor,
                                                         bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterizationEnabled = enabled;
   }
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(mtl_render_pipeline_descriptor *descriptor,
                                                                  uint32_t count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.maxVertexAmplificationCount = count;
   }
}

/* Mesh render pipeline descriptor. The color attachment and sample count
 * setters above work on it too: they only send messages both classes
 * implement. */
mtl_render_pipeline_descriptor *
mtl_new_mesh_render_pipeline_descriptor()
{
   @autoreleasepool {
      return [MTL4MeshRenderPipelineDescriptor new];
   }
}

void
mtl_mesh_render_pipeline_descriptor_set_shaders(mtl_render_pipeline_descriptor *descriptor,
                                                mtl_function_descriptor *object,
                                                mtl_function_descriptor *mesh,
                                                mtl_function_descriptor *fragment)
{
   @autoreleasepool {
      MTL4MeshRenderPipelineDescriptor *desc = (MTL4MeshRenderPipelineDescriptor *)descriptor;
      desc.objectFunctionDescriptor = (MTL4FunctionDescriptor *)object;
      desc.meshFunctionDescriptor = (MTL4FunctionDescriptor *)mesh;
      desc.fragmentFunctionDescriptor = (MTL4FunctionDescriptor *)fragment;
   }
}

void
mtl_mesh_render_pipeline_descriptor_set_threads(mtl_render_pipeline_descriptor *descriptor,
                                                uint32_t object_threads,
                                                uint32_t mesh_threads,
                                                uint32_t payload_length)
{
   @autoreleasepool {
      MTL4MeshRenderPipelineDescriptor *desc = (MTL4MeshRenderPipelineDescriptor *)descriptor;
      if (object_threads)
         desc.maxTotalThreadsPerObjectThreadgroup = object_threads;
      desc.maxTotalThreadsPerMeshThreadgroup = mesh_threads;
      desc.payloadMemoryLength = payload_length;
   }
}

void
mtl_render_pipeline_descriptor_set_color_attachment_unspecialized(mtl_render_pipeline_descriptor *descriptor,
                                                                  uint8_t index)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.colorAttachments[index].pixelFormat = MTLPixelFormatUnspecialized;
      desc.colorAttachments[index].writeMask = MTLColorWriteMaskUnspecialized;
      desc.colorAttachments[index].blendingState = MTL4BlendStateDisabled;
   }
}

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler, mtl_render_pass_descriptor *descriptor)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      MTL4PipelineDescriptor *desc = (MTL4PipelineDescriptor *)descriptor;

      NSError *error = nil;
      id<MTLRenderPipelineState> pipeline = mtl_pso_cache_new_render(comp, desc, &error);

      if (pipeline == nil) {
         fprintf(stderr, "Failed to create MTLRenderPipelineState: %s\n", [error.localizedDescription UTF8String]);
      }

      return pipeline;
   }
}

/* Library binaries */

/* mtl_library_serialize relies on a private method; without it (a future
 * macOS) every boot compiles all MSL again, so say so */
static void
mtl_log_library_serialize_support(void)
{
   @autoreleasepool {
      Class cls = NSClassFromString(@"_MTLLibrary");
      const bool ok = cls && [cls instancesRespondToSelector:@selector(serializeToURL:error:)];
      if (!ok)
         fprintf(stderr, "KK: -[_MTLLibrary serializeToURL:error:] is missing, compiled shader libraries are not "
                         "cached on disk\n");
      if (unlikely(kk_pipe_log_enabled))
         fprintf(stderr, "kkair mono_ns=%llu serialize_to_url=%d\n", (unsigned long long)kk_stats_mono_ns(), ok);
   }
}

void
mtl_get_library_binary_id(mtl_device *device, char *buffer, size_t size)
{
   static pthread_once_t serialize_once = PTHREAD_ONCE_INIT;
   pthread_once(&serialize_once, mtl_log_library_serialize_support);

   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      char os_build[64] = "";
      size_t os_build_size = sizeof(os_build);
      if (sysctlbyname("kern.osversion", os_build, &os_build_size, NULL, 0) != 0)
         os_build[0] = '\0';

      NSBundle *metal = [NSBundle bundleForClass:[MTLCompileOptions class]];
      NSString *metal_version = [metal objectForInfoDictionaryKey:@"CFBundleVersion"];
      NSString *arch = dev.architecture.name;

      if (!os_build[0] || metal_version == nil || arch == nil) {
         buffer[0] = '\0';
         return;
      }
      snprintf(buffer, size, "%s_%s_%s", os_build, metal_version.UTF8String, arch.UTF8String);
   }
}

void *
mtl_library_serialize(mtl_library *library, size_t *size)
{
   @autoreleasepool {
      id<MTLLibrary> lib = (id<MTLLibrary>)library;

      /* Private -[_MTLLibrary serializeToURL:error:] writes a metallib */
      SEL serialize = @selector(serializeToURL:error:);
      if (![(id)lib respondsToSelector:serialize])
         return NULL;

      NSString *name = [NSString stringWithFormat:@"kk-lib-%d-%@.metallib", getpid(), [NSUUID UUID].UUIDString];
      NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];

      NSError *error = nil;
      BOOL ok = ((BOOL(*)(id, SEL, NSURL *, NSError **))objc_msgSend)((id)lib, serialize, url, &error);
      NSData *bytes = ok ? [NSData dataWithContentsOfURL:url] : nil;
      unlink(url.fileSystemRepresentation);

      if (bytes == nil || bytes.length == 0)
         return NULL;
      void *data = malloc(bytes.length);
      if (data == NULL)
         return NULL;
      memcpy(data, bytes.bytes, bytes.length);
      *size = bytes.length;
      return data;
   }
}

mtl_library *
mtl_new_library_with_data(mtl_device *device, void *data, size_t size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      dispatch_data_t dd = dispatch_data_create(data, size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      NSError *error = nil;
      id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&error];
      dispatch_release(dd);

      if (lib == nil)
         fprintf(stderr, "Failed to load cached MTLLibrary: %s\n", [error.localizedDescription UTF8String]);
      return lib;
   }
}

static id<MTLComputePipelineState>
air_test_pso(id<MTL4Compiler> comp, id<MTLLibrary> lib, uint32_t threads, NSError **error)
{
   MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   fd.library = lib;
   fd.name = @"main_entrypoint";
   MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor new] autorelease];
   pd.computeFunctionDescriptor = fd;
   pd.maxTotalThreadsPerThreadgroup = threads;
   return [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:error];
}

static bool
air_test_run(id<MTLDevice> dev, id<MTLComputePipelineState> pso, id<MTLBuffer> root,
             id<MTLBuffer> data, id<MTLBuffer> stab, id<MTLTexture> tex, uint32_t threads)
{
   NSError *e = nil;
   id<MTL4CommandQueue> q = [[dev newMTL4CommandQueue] autorelease];
   MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor new] autorelease];
   atd.maxBufferBindCount = 2;
   id<MTL4ArgumentTable> at = [[dev newArgumentTableWithDescriptor:atd error:&e] autorelease];
   id<MTLResidencySet> rs =
      [[dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:&e] autorelease];
   id<MTL4CommandAllocator> alloc = [[dev newCommandAllocator] autorelease];
   id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
   id<MTLSharedEvent> ev = [[dev newSharedEvent] autorelease];
   if (!q || !at || !rs || !alloc || !cb || !ev)
      return false;
   [at setAddress:root.gpuAddress atIndex:0];
   [at setAddress:stab.gpuAddress atIndex:1];
   [rs addAllocation:root];
   [rs addAllocation:data];
   [rs addAllocation:stab];
   [rs addAllocation:tex];
   [rs commit];
   [q addResidencySet:rs];
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
   if (!enc) {
      [cb endCommandBuffer];
      return false;
   }
   [enc setComputePipelineState:pso];
   [enc setArgumentTable:at];
   [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
   [enc endEncoding];
   [cb endCommandBuffer];
   /* The commit feedback says whether the GPU ran it without an error; it
    * arrives on another thread after the work */
   __block bool gpu_error = true;
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   MTL4CommitOptions *co = [[MTL4CommitOptions new] autorelease];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      gpu_error = fb.error != nil;
      dispatch_semaphore_signal(fb_done);
   }];
   [q commit:&cb count:1 options:co];
   [q signalEvent:ev value:1];
   bool ok = [ev waitUntilSignaledValue:1 timeoutMS:5000] &&
             dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0 &&
             !gpu_error;
   dispatch_release(fb_done);
   return ok;
}

int
mtl_air_self_test(mtl_device *device, void *air, size_t air_size, const char *msl,
                  enum mtl_language_version msl_version, uint32_t threads, uint32_t check_word,
                  bool check_add, uint32_t add, char *why, size_t why_size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      NSError *e = nil;
      id<MTL4Compiler> comp =
         [[dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:&e] autorelease];
      if (!comp) {
         free(air);
         snprintf(why, why_size, "no compiler");
         return -1;
      }

      dispatch_data_t dd = dispatch_data_create(air, air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      id<MTLLibrary> air_lib = [[dev newLibraryWithData:dd error:&e] autorelease];
      dispatch_release(dd);
      if (!air_lib) {
         snprintf(why, why_size, "AIR library: %s", e.localizedDescription.UTF8String);
         return -1;
      }

      MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
      opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = MTLMathModeFast;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
      opts.preserveInvariance = YES;
      MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor new] autorelease];
      ld.source = [NSString stringWithUTF8String:msl];
      ld.options = opts;
      id<MTLLibrary> msl_lib = [[comp newLibraryWithDescriptor:ld error:&e] autorelease];
      if (!msl_lib) {
         snprintf(why, why_size, "MSL library: %s", e.localizedDescription.UTF8String);
         return -1;
      }

      id<MTLComputePipelineState> pa = [air_test_pso(comp, air_lib, threads, &e) autorelease];
      if (!pa) {
         snprintf(why, why_size, "AIR pipeline: %s", e.localizedDescription.UTF8String);
         return -1;
      }
      id<MTLComputePipelineState> pm = [air_test_pso(comp, msl_lib, threads, &e) autorelease];
      if (!pm) {
         snprintf(why, why_size, "MSL pipeline: %s", e.localizedDescription.UTF8String);
         return -1;
      }

      /* Texture at root + 8 (16x16 RGBA32F, deterministic), sampler 0 of
       * the sampler table: linear, clamp */
      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                    width:16
                                                                                   height:16
                                                                                mipmapped:NO];
      td.storageMode = MTLStorageModeShared;
      td.usage = MTLTextureUsageShaderRead;
      id<MTLTexture> tex = [[dev newTextureWithDescriptor:td] autorelease];
      MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor new] autorelease];
      sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
      sd.supportArgumentBuffers = YES;
      id<MTLSamplerState> smp = [[dev newSamplerStateWithDescriptor:sd] autorelease];
      id<MTLBuffer> stab = [[dev newBufferWithLength:32768 options:MTLResourceStorageModeShared] autorelease];
      if (!tex || !smp || !stab) {
         snprintf(why, why_size, "texture/sampler");
         return -1;
      }
      float px[16 * 16 * 4];
      for (unsigned i = 0; i < 16 * 16 * 4; i++)
         px[i] = (float)((i * 2654435761u) >> 20) / 4096.0f - 0.5f;
      [tex replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:px bytesPerRow:16 * 16];
      memset(stab.contents, 0, 32768);
      MTLResourceID sid = smp.gpuResourceID, tid = tex.gpuResourceID;
      memcpy(stab.contents, &sid, 8);

      const size_t size = 64 * 1024;
      if (check_word >= size / 4) {
         snprintf(why, why_size, "check word out of range");
         return -1;
      }
      id<MTLBuffer> out[2];
      uint32_t seed_word = 0;
      for (unsigned k = 0; k < 2; k++) {
         id<MTLBuffer> root = [[dev newBufferWithLength:4096 options:MTLResourceStorageModeShared] autorelease];
         out[k] = [[dev newBufferWithLength:size options:MTLResourceStorageModeShared] autorelease];
         if (!root || !out[k]) {
            snprintf(why, why_size, "buffers");
            return -1;
         }
         memset(root.contents, 0, 4096);
         uint64_t a = out[k].gpuAddress;
         memcpy(root.contents, &a, 8);
         memcpy((uint8_t *)root.contents + 8, &tid, 8);
         uint32_t *w = out[k].contents;
         uint64_t x = 0x9E3779B97F4A7C15ull;
         for (size_t i = 0; i < size / 4; i++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            float f = ((float)(x & 0xFFFFFF) / (float)0x1000000 - 0.5f) * 16.0f;
            memcpy(&w[i], &f, 4);
         }
         seed_word = w[check_word];
         if (!air_test_run(dev, k == 0 ? pa : pm, root, out[k], stab, tex, threads)) {
            snprintf(why, why_size, "%s dispatch did not complete without error", k == 0 ? "AIR" : "MSL");
            return -1;
         }
         /* The kernel ran: the check word holds its write */
         const uint32_t got = ((const uint32_t *)out[k].contents)[check_word];
         if (check_add ? got != seed_word + add : got == seed_word) {
            snprintf(why, why_size, "%s run: word %u is %08x (seed %08x)", k == 0 ? "AIR" : "MSL",
                     check_word, got, seed_word);
            return -1;
         }
      }
      if (memcmp(out[0].contents, out[1].contents, size) != 0) {
         const uint32_t *a = out[0].contents, *m = out[1].contents;
         size_t i = 0;
         while (i < size / 4 && a[i] == m[i])
            i++;
         snprintf(why, why_size, "outputs differ at word %zu: AIR %08x MSL %08x", i, a[i], m[i]);
         return -1;
      }
      return 0;
   }
}

int
mtl_hmma_probe_run(mtl_device *device, const char *msl, void *air, size_t air_size,
                   enum mtl_language_version msl_version, uint32_t groups, uint32_t *words,
                   size_t nwords, char *why, size_t why_size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      NSError *e = nil;
      id<MTL4Compiler> comp =
         [[dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:&e] autorelease];
      if (!comp) {
         free(air);
         snprintf(why, why_size, "no compiler");
         return -1;
      }
      id<MTLLibrary> lib;
      if (air) {
         dispatch_data_t dd = dispatch_data_create(air, air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
         lib = [[dev newLibraryWithData:dd error:&e] autorelease];
         dispatch_release(dd);
      } else {
         MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
         opts.languageVersion = (MTLLanguageVersion)msl_version;
         opts.mathMode = MTLMathModeFast;
         opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
         opts.preserveInvariance = YES;
         MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor new] autorelease];
         ld.source = [NSString stringWithUTF8String:msl];
         ld.options = opts;
         lib = [[comp newLibraryWithDescriptor:ld error:&e] autorelease];
      }
      if (!lib) {
         snprintf(why, why_size, "%s library: %s", air ? "AIR" : "MSL",
                  e ? e.localizedDescription.UTF8String : "?");
         return -1;
      }
      e = nil;
      id<MTLComputePipelineState> pso = [air_test_pso(comp, lib, 32, &e) autorelease];
      id<MTLBuffer> buf = [[dev newBufferWithLength:nwords * 4 options:MTLResourceStorageModeShared] autorelease];
      id<MTLBuffer> root = [[dev newBufferWithLength:4096 options:MTLResourceStorageModeShared] autorelease];
      /* AIR kernels declare buffer(1), the sampler table: an empty one */
      id<MTLBuffer> stab = [[dev newBufferWithLength:32768 options:MTLResourceStorageModeShared] autorelease];
      if (!pso || !buf || !root || !stab) {
         snprintf(why, why_size, "%s pipeline: %s", air ? "AIR" : "MSL",
                  e ? e.localizedDescription.UTF8String : "buffers");
         return -1;
      }
      memcpy(buf.contents, words, nwords * 4);
      memset(root.contents, 0, 4096);
      memset(stab.contents, 0, 32768);
      const uint64_t data_va = buf.gpuAddress;
      memcpy(root.contents, &data_va, 8);

      id<MTL4CommandQueue> q = [[dev newMTL4CommandQueue] autorelease];
      MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor new] autorelease];
      atd.maxBufferBindCount = 2;
      id<MTL4ArgumentTable> at = [[dev newArgumentTableWithDescriptor:atd error:&e] autorelease];
      id<MTLResidencySet> rs =
         [[dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:&e] autorelease];
      id<MTL4CommandAllocator> alloc = [[dev newCommandAllocator] autorelease];
      id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
      id<MTLSharedEvent> ev = [[dev newSharedEvent] autorelease];
      if (!q || !at || !rs || !alloc || !cb || !ev) {
         snprintf(why, why_size, "queue objects");
         return -1;
      }
      [at setAddress:air ? root.gpuAddress : buf.gpuAddress atIndex:0];
      [at setAddress:stab.gpuAddress atIndex:1];
      [rs addAllocation:buf];
      [rs addAllocation:root];
      [rs addAllocation:stab];
      [rs commit];
      [q addResidencySet:rs];
      [cb beginCommandBufferWithAllocator:alloc];
      id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!enc) {
         [cb endCommandBuffer];
         snprintf(why, why_size, "encoder");
         return -1;
      }
      [enc setComputePipelineState:pso];
      [enc setArgumentTable:at];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc endEncoding];
      [cb endCommandBuffer];
      __block bool gpu_error = true;
      dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
      if (!fb_done) {
         snprintf(why, why_size, "semaphore");
         return -1;
      }
      MTL4CommitOptions *co = [[MTL4CommitOptions new] autorelease];
      [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
         gpu_error = fb.error != nil;
         dispatch_semaphore_signal(fb_done);
      }];
      [q commit:&cb count:1 options:co];
      [q signalEvent:ev value:1];
      const bool done = [ev waitUntilSignaledValue:1 timeoutMS:5000] &&
                        dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0;
      dispatch_release(fb_done);
      if (!done) {
         /* Not known to be finished: the GPU may still touch the probe's
          * objects, so they stay alive and resident for the process (a
          * one-time ~150 KiB leak); the probe counts as failed */
         [q retain];
         [rs retain];
         [buf retain];
         [root retain];
         [stab retain];
         [pso retain];
         [cb retain];
         [alloc retain];
         [at retain];
         [ev retain];
         [co retain];
         snprintf(why, why_size, "%s dispatch timed out", air ? "AIR" : "MSL");
         return -1;
      }
      [q removeResidencySet:rs];
      if (gpu_error) {
         snprintf(why, why_size, "%s dispatch did not complete without error", air ? "AIR" : "MSL");
         return -1;
      }
      memcpy(words, buf.contents, nwords * 4);
      return 0;
   }
}

static id<MTLRenderPipelineState>
air_render_pso(id<MTL4Compiler> comp, id<MTLLibrary> vl, id<MTLLibrary> fl, NSError **error)
{
   MTL4LibraryFunctionDescriptor *vd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   vd.library = vl;
   vd.name = @"main_entrypoint";
   MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   fd.library = fl;
   fd.name = @"main_entrypoint";
   MTL4RenderPipelineDescriptor *pd = [[MTL4RenderPipelineDescriptor new] autorelease];
   pd.vertexFunctionDescriptor = vd;
   pd.fragmentFunctionDescriptor = fd;
   pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
   return [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:error];
}

/* Draws 4 triangles (two back-facing) over a 16x16 RGBA32F target cleared
 * to -7; false on a GPU error or timeout */
static bool
air_render_run(id<MTLDevice> dev, id<MTLRenderPipelineState> pso, id<MTLBuffer> root,
               id<MTLBuffer> vb, id<MTLBuffer> stab, id<MTLTexture> rt)
{
   NSError *e = nil;
   id<MTL4CommandQueue> q = [[dev newMTL4CommandQueue] autorelease];
   MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor new] autorelease];
   atd.maxBufferBindCount = 2;
   id<MTL4ArgumentTable> at = [[dev newArgumentTableWithDescriptor:atd error:&e] autorelease];
   id<MTLResidencySet> rs =
      [[dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:&e] autorelease];
   id<MTL4CommandAllocator> alloc = [[dev newCommandAllocator] autorelease];
   id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
   id<MTLSharedEvent> ev = [[dev newSharedEvent] autorelease];
   if (!q || !at || !rs || !alloc || !cb || !ev)
      return false;
   [at setAddress:root.gpuAddress atIndex:0];
   [at setAddress:stab.gpuAddress atIndex:1];
   [rs addAllocation:root];
   [rs addAllocation:vb];
   [rs addAllocation:stab];
   [rs addAllocation:rt];
   [rs commit];
   [q addResidencySet:rs];
   MTL4RenderPassDescriptor *rp = [[MTL4RenderPassDescriptor new] autorelease];
   rp.colorAttachments[0].texture = rt;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(-7, -7, -7, -7);
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
   if (!enc) {
      [cb endCommandBuffer];
      return false;
   }
   [enc setRenderPipelineState:pso];
   [enc setArgumentTable:at atStages:MTLRenderStageVertex | MTLRenderStageFragment];
   [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
   [enc endEncoding];
   [cb endCommandBuffer];
   __block bool gpu_error = true;
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   MTL4CommitOptions *co = [[MTL4CommitOptions new] autorelease];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      gpu_error = fb.error != nil;
      dispatch_semaphore_signal(fb_done);
   }];
   [q commit:&cb count:1 options:co];
   [q signalEvent:ev value:1];
   bool ok = [ev waitUntilSignaledValue:1 timeoutMS:5000] &&
             dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0 &&
             !gpu_error;
   dispatch_release(fb_done);
   return ok;
}

int
mtl_air_render_self_test(mtl_device *device, void *vs_air, size_t vs_air_size, const char *vs_msl,
                         void *fs_air, size_t fs_air_size, const char *fs_msl,
                         enum mtl_language_version msl_version, char *why, size_t why_size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      NSError *e = nil;
      dispatch_data_t vd = dispatch_data_create(vs_air, vs_air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      dispatch_data_t fd = dispatch_data_create(fs_air, fs_air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      id<MTL4Compiler> comp =
         [[dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:&e] autorelease];
      id<MTLLibrary> lib[4] = {nil};
      lib[0] = [[dev newLibraryWithData:vd error:&e] autorelease];
      if (lib[0])
         lib[1] = [[dev newLibraryWithData:fd error:&e] autorelease];
      dispatch_release(vd);
      dispatch_release(fd);
      if (!comp || !lib[0] || !lib[1]) {
         snprintf(why, why_size, "AIR library: %s", e ? e.localizedDescription.UTF8String : "no compiler");
         return -1;
      }
      MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
      opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = MTLMathModeFast;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
      opts.preserveInvariance = YES;
      for (unsigned i = 2; i < 4; i++) {
         MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor new] autorelease];
         ld.source = [NSString stringWithUTF8String:i == 2 ? vs_msl : fs_msl];
         ld.options = opts;
         lib[i] = [[comp newLibraryWithDescriptor:ld error:&e] autorelease];
         if (!lib[i]) {
            snprintf(why, why_size, "MSL library: %s", e.localizedDescription.UTF8String);
            return -1;
         }
      }
      id<MTLRenderPipelineState> pso[2];
      for (unsigned k = 0; k < 2; k++) {
         pso[k] = [air_render_pso(comp, lib[2 * k], lib[2 * k + 1], &e) autorelease];
         if (!pso[k]) {
            snprintf(why, why_size, "%s render pipeline: %s", k ? "MSL" : "AIR", e.localizedDescription.UTF8String);
            return -1;
         }
      }

      /* Center and corners as a fan of 4 triangles, two of them clockwise;
       * the vertex shader reads vertex i at root word 0 + 16 i */
      static const float corner[6][4] = {{0, 0, 0.5f, 1},  {-1, -1, 0.5f, 1}, {1, -1, 0.5f, 1},
                                         {1, 1, 0.5f, 1},  {-1, 1, 0.5f, 1},  {-1, -1, 0.25f, 1}};
      static const int fan[12] = {0, 1, 2, 0, 3, 2, 0, 3, 4, 0, 5, 4};
      id<MTLBuffer> vb = [[dev newBufferWithLength:12 * 16 options:MTLResourceStorageModeShared] autorelease];
      id<MTLBuffer> root = [[dev newBufferWithLength:256 options:MTLResourceStorageModeShared] autorelease];
      id<MTLBuffer> stab = [[dev newBufferWithLength:32768 options:MTLResourceStorageModeShared] autorelease];
      if (!vb || !root || !stab) {
         snprintf(why, why_size, "buffers");
         return -1;
      }
      for (unsigned i = 0; i < 12; i++)
         memcpy((float *)vb.contents + 4 * i, corner[fan[i]], 16);
      memset(root.contents, 0, 256);
      memset(stab.contents, 0, 32768);
      const uint64_t va = vb.gpuAddress;
      memcpy(root.contents, &va, 8);

      enum { N = 16 * 16 * 4 };
      float *px[2];
      NSMutableData *pd[2];
      for (unsigned k = 0; k < 2; k++) {
         MTLTextureDescriptor *td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:16
                                                              height:16
                                                           mipmapped:NO];
         td.usage = MTLTextureUsageRenderTarget;
         td.storageMode = MTLStorageModeShared;
         id<MTLTexture> rt = [[dev newTextureWithDescriptor:td] autorelease];
         if (!rt || !air_render_run(dev, pso[k], root, vb, stab, rt)) {
            snprintf(why, why_size, "%s render failed (GPU error or timeout)", k ? "MSL" : "AIR");
            return -1;
         }
         pd[k] = [NSMutableData dataWithLength:N * 4];
         px[k] = pd[k].mutableBytes;
         [rt getBytes:px[k] bytesPerRow:16 * 16 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
      }
      unsigned untouched = 0;
      for (unsigned i = 0; i < N; i++)
         untouched += px[1][i] == -7.0f;
      if (memcmp(px[0], px[1], N * 4)) {
         snprintf(why, why_size, "AIR and MSL targets differ");
         return -1;
      }
      if (untouched == 0 || untouched == N) {
         snprintf(why, why_size, "render covered %u of %u values", N - untouched, N);
         return -1;
      }
      return 0;
   }
}

static id<MTLLibrary>
air_msl_library(id<MTL4Compiler> comp, const char *msl, unsigned msl_version, NSError **e)
{
   MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
   opts.languageVersion = (MTLLanguageVersion)msl_version;
   opts.mathMode = MTLMathModeFast;
   opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
   opts.preserveInvariance = YES;
   MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor new] autorelease];
   ld.source = [NSString stringWithUTF8String:msl];
   ld.options = opts;
   return [[comp newLibraryWithDescriptor:ld error:e] autorelease];
}

/* Draws one object threadgroup launching one mesh threadgroup (32 threads
 * each, 16 bytes of payload) over a 16x16 RGBA32F target cleared to -7 */
static bool
air_mesh_run(id<MTLDevice> dev, id<MTLRenderPipelineState> pso, id<MTLBuffer> root,
             id<MTLBuffer> stab, id<MTLTexture> rt)
{
   NSError *e = nil;
   id<MTL4CommandQueue> q = [[dev newMTL4CommandQueue] autorelease];
   MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor new] autorelease];
   atd.maxBufferBindCount = 2;
   id<MTL4ArgumentTable> at = [[dev newArgumentTableWithDescriptor:atd error:&e] autorelease];
   id<MTLResidencySet> rs =
      [[dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:&e] autorelease];
   id<MTL4CommandAllocator> alloc = [[dev newCommandAllocator] autorelease];
   id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
   id<MTLSharedEvent> ev = [[dev newSharedEvent] autorelease];
   if (!q || !at || !rs || !alloc || !cb || !ev)
      return false;
   [at setAddress:root.gpuAddress atIndex:0];
   [at setAddress:stab.gpuAddress atIndex:1];
   [rs addAllocation:root];
   [rs addAllocation:stab];
   [rs addAllocation:rt];
   [rs commit];
   [q addResidencySet:rs];
   MTL4RenderPassDescriptor *rp = [[MTL4RenderPassDescriptor new] autorelease];
   rp.colorAttachments[0].texture = rt;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(-7, -7, -7, -7);
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
   if (!enc) {
      [cb endCommandBuffer];
      return false;
   }
   [enc setRenderPipelineState:pso];
   [enc setArgumentTable:at atStages:MTLRenderStageObject | MTLRenderStageMesh | MTLRenderStageFragment];
   [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
       threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
   [enc endEncoding];
   [cb endCommandBuffer];
   __block bool gpu_error = true;
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   MTL4CommitOptions *co = [[MTL4CommitOptions new] autorelease];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      gpu_error = fb.error != nil;
      dispatch_semaphore_signal(fb_done);
   }];
   [q commit:&cb count:1 options:co];
   [q signalEvent:ev value:1];
   bool ok = [ev waitUntilSignaledValue:1 timeoutMS:5000] &&
             dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0 &&
             !gpu_error;
   dispatch_release(fb_done);
   return ok;
}

int
mtl_air_mesh_self_test(mtl_device *device, void *ts_air, size_t ts_air_size, const char *ts_msl,
                       void *ms_air, size_t ms_air_size, const char *ms_msl, const char *fs_msl,
                       enum mtl_language_version msl_version, char *why, size_t why_size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      NSError *e = nil;
      dispatch_data_t td = dispatch_data_create(ts_air, ts_air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      dispatch_data_t md = dispatch_data_create(ms_air, ms_air_size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      id<MTL4Compiler> comp =
         [[dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:&e] autorelease];
      /* object, mesh: AIR then MSL; fragment: MSL */
      id<MTLLibrary> lib[5] = {nil};
      lib[0] = [[dev newLibraryWithData:td error:&e] autorelease];
      if (lib[0])
         lib[1] = [[dev newLibraryWithData:md error:&e] autorelease];
      dispatch_release(td);
      dispatch_release(md);
      if (!comp || !lib[0] || !lib[1]) {
         snprintf(why, why_size, "AIR library: %s", e ? e.localizedDescription.UTF8String : "no compiler");
         return -1;
      }
      const char *src[3] = {ts_msl, ms_msl, fs_msl};
      for (unsigned i = 0; i < 3; i++) {
         lib[2 + i] = air_msl_library(comp, src[i], msl_version, &e);
         if (!lib[2 + i]) {
            snprintf(why, why_size, "MSL library: %s", e.localizedDescription.UTF8String);
            return -1;
         }
      }
      id<MTLRenderPipelineState> pso[2];
      for (unsigned k = 0; k < 2; k++) {
         MTL4MeshRenderPipelineDescriptor *pd = [[MTL4MeshRenderPipelineDescriptor new] autorelease];
         MTL4LibraryFunctionDescriptor *f[3];
         id<MTLLibrary> use[3] = {lib[k ? 2 : 0], lib[k ? 3 : 1], lib[4]};
         for (unsigned i = 0; i < 3; i++) {
            f[i] = [[MTL4LibraryFunctionDescriptor new] autorelease];
            f[i].library = use[i];
            f[i].name = @"main_entrypoint";
         }
         pd.objectFunctionDescriptor = f[0];
         pd.meshFunctionDescriptor = f[1];
         pd.fragmentFunctionDescriptor = f[2];
         pd.maxTotalThreadsPerObjectThreadgroup = 32;
         pd.maxTotalThreadsPerMeshThreadgroup = 32;
         pd.payloadMemoryLength = 16;
         pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
         pso[k] = [[comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e] autorelease];
         if (!pso[k]) {
            snprintf(why, why_size, "%s mesh pipeline: %s", k ? "MSL" : "AIR", e.localizedDescription.UTF8String);
            return -1;
         }
      }
      id<MTLBuffer> root = [[dev newBufferWithLength:256 options:MTLResourceStorageModeShared] autorelease];
      id<MTLBuffer> stab = [[dev newBufferWithLength:32768 options:MTLResourceStorageModeShared] autorelease];
      if (!root || !stab) {
         snprintf(why, why_size, "buffers");
         return -1;
      }
      memset(root.contents, 0, 256);
      memset(stab.contents, 0, 32768);
      enum { N = 16 * 16 * 4 };
      float *px[2];
      NSMutableData *pd[2];
      for (unsigned k = 0; k < 2; k++) {
         MTLTextureDescriptor *tdesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:16
                                                              height:16
                                                           mipmapped:NO];
         tdesc.usage = MTLTextureUsageRenderTarget;
         tdesc.storageMode = MTLStorageModeShared;
         id<MTLTexture> rt = [[dev newTextureWithDescriptor:tdesc] autorelease];
         if (!rt || !air_mesh_run(dev, pso[k], root, stab, rt)) {
            snprintf(why, why_size, "%s mesh render failed (GPU error or timeout)", k ? "MSL" : "AIR");
            return -1;
         }
         pd[k] = [NSMutableData dataWithLength:N * 4];
         px[k] = pd[k].mutableBytes;
         [rt getBytes:px[k] bytesPerRow:16 * 16 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
      }
      unsigned untouched = 0;
      for (unsigned i = 0; i < N; i++)
         untouched += px[1][i] == -7.0f;
      if (memcmp(px[0], px[1], N * 4)) {
         snprintf(why, why_size, "AIR and MSL mesh targets differ");
         return -1;
      }
      if (untouched == N) {
         snprintf(why, why_size, "mesh render covered nothing");
         return -1;
      }
      return 0;
   }
}

/* Removes leftovers of killed processes: temporary archive and library
 * binary files in dir and serialized libraries in the temporary directory
 * older than an hour */
void
mtl_remove_stale_cache_files(const char *dir)
{
   @autoreleasepool {
      NSFileManager *fm = [NSFileManager defaultManager];
      NSDate *cutoff = [NSDate dateWithTimeIntervalSinceNow:-3600];
      NSString *dirs[2] = {[NSString stringWithUTF8String:dir], NSTemporaryDirectory()};
      for (unsigned d = 0; d < 2; d++) {
         for (NSString *name in [fm contentsOfDirectoryAtPath:dirs[d] error:nil]) {
            bool stale = d == 0 ? [name hasSuffix:@".tmp"] || [name hasPrefix:@"tmp-"]
                                : [name hasPrefix:@"kk-lib-"] && [name hasSuffix:@".metallib"];
            if (!stale)
               continue;
            NSString *path = [dirs[d] stringByAppendingPathComponent:name];
            NSDate *mtime = [[fm attributesOfItemAtPath:path error:nil] fileModificationDate];
            if (mtime && [mtime compare:cutoff] == NSOrderedAscending)
               unlink(path.fileSystemRepresentation);
         }
      }
   }
}

/* Pipeline state binaries. One cache per process: KK shares one
 * MTL4Compiler between the devices of a process (KK_WORKAROUND_11) and the
 * serializer has to be set when a compiler is created. */
@interface KKPsoCache : NSObject {
@public
   NSString *dir;
   /* The loaded archives and their paths, replaced by a compaction (under
    * lock) */
   NSArray *archives;
   NSArray *paths;
   id<MTL4PipelineDataSetSerializer> serializer;
   dispatch_source_t timer;

   /* Writing an archive while the compiler adds a pipeline state to the
    * serializer crashes Metal, so archives are only written while no
    * pipeline state compiles: right away when none is running, else by the
    * last running compile when it finishes. A wanted or running write holds
    * off new compiles. */
   pthread_mutex_t lock;
   /* Broadcast when a write finished or the last compile ended */
   pthread_cond_t changed;
   uint32_t compiling;
   /* Pipeline states the serializer recorded since the last write, their
    * recipes and whether one had none */
   uint32_t pending;
   NSMutableArray *pending_recipes;
   bool pending_incomplete;
   bool writing;
   /* The thread in pso_cache_write, while writer_on */
   pthread_t writer;
   bool writer_on;
   bool write_wanted;
   /* Archives serialized but not yet committed (synced and named) */
   uint32_t committing;
   /* mtl_pso_cache_release waits for the timer: its writer stops waiting */
   bool releasing;
   /* mtl_pso_cache_release is about to write for the last time: replays
    * not admitted yet (MESA_KK_PSO_RECORDER) are dropped */
   bool released;
   /* A compaction replays through this serializer (shared compiler):
    * writes wait for it, wanted ones do not hold off compiles; then it
    * wants to write the generation, which does */
   bool compacting;
   bool compact_write;

   /* mtl_pso_cache_acquire references (under pso_cache_lock) */
   uint32_t refs;
   /* use.lock, shared-locked until the release (or exit) */
   int use_fd;
   /* The hard limit's accounting, apart from lock so archive hits never
    * wait on a directory scan: the scan, committing_bytes and every rename
    * that turns reserved bytes into a file together under it. Exact within
    * the process, best-effort across processes. */
   pthread_mutex_t acct_lock;
   /* Reserved: the archives serialized but not yet committed, a kept
    * compaction capture until committed, a generation's net growth until
    * its sources are gone */
   uint64_t committing_bytes;
   /* Too many archives were loaded (pso_archive_paths) */
   bool compaction_wanted;
   /* os_time_get_nano() of its creation */
   uint64_t created_ns;
   /* A pipeline state the serializer watched failed (a replay, or a compile
    * on the recording compiler cut off by a dead MTLCompilerService): the
    * serializer may hold a broken entry, and serializing it crashed in
    * airntSerializeToURL. This session writes no archive any more. Under
    * lock. */
   bool tainted;

   /* MESA_KK_PSO_RECORDER (nil without): pipeline states compile on plain,
    * a compiler without serializer, so no archive write holds a compile off
    * and none drops the stage binaries later compiles reuse (after a write
    * a recording compiler compiles a known stage again). record_queue
    * (serial) then creates each one again on the recording compiler, which
    * takes the stages plain compiled (~0.2 ms): the write gate only covers
    * these replays. record_group: the replays queued or running. */
   id<MTL4Compiler> plain;
   /* Without plain (MESA_KK_PSO_RECORDER=0): a compiler without serializer
    * made once the cache is tainted, so later compiles stop feeding a
    * serializer that is never written again (pso_cache_untainted). Under
    * lock. */
   id<MTL4Compiler> untainted;
   dispatch_queue_t record_queue;
   dispatch_group_t record_group;
   /* Under pso_compact.lock: a compaction of dir committed in this
    * process; the quiet-period compaction (pso_compact_quiet_check): the
    * device to use and whether it ran */
   bool compact_done;
   bool quiet_valid, quiet_tried;
   unsigned quiet_yields;
   struct mtl_pso_compact_info quiet_info;
}
@end

@implementation KKPsoCache
- (void)dealloc
{
   if (record_queue)
      dispatch_release(record_queue);
   if (record_group)
      dispatch_release(record_group);
   [plain release];
   [untainted release];
   [serializer release];
   [pending_recipes release];
   [paths release];
   [archives release];
   [dir release];
   pthread_cond_destroy(&changed);
   pthread_mutex_destroy(&lock);
   pthread_mutex_destroy(&acct_lock);
   [super dealloc];
}
@end

/* One cache per archive directory (MESA_KK_PSO_NAMESPACE: per game); a
 * compiler records into the cache of the device that created it */
static pthread_mutex_t pso_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray *pso_caches;
/* Serializes mtl_pso_cache_acquire, which loads without pso_cache_lock:
 * compiles of other devices look their cache up meanwhile */
static pthread_mutex_t pso_acquire_lock = PTHREAD_MUTEX_INITIALIZER;
/* Archives written by this process, for unique file names */
static uint32_t pso_archive_seq;

/* Archive retention for the kkarchive lines (MESA_KK_PIPELINE_LOG). Entries
 * are the pipeline states recorded into an archive, which its name carries;
 * archives written before that are counted in unknown. */
static struct {
   uint32_t files, entries, unknown;
   uint64_t bytes;
   uint32_t evicted, evicted_entries;
   uint64_t evicted_bytes;
   uint32_t unreadable;
   uint32_t written, written_entries;
   uint32_t hits, misses;
   /* Compiles held off by a wanted or running write, and archive writes */
   uint32_t compile_waits;
   uint64_t compile_wait_ns, compile_wait_max_ns, write_ns;
   /* MESA_KK_PSO_RECORDER: replays on the recording compiler, those over
    * 20 ms (a stage it had to compile itself) and those that failed */
   uint32_t replays, replays_slow, replays_failed;
   uint64_t replay_ns, replay_max_ns;
   /* MESA_KK_PSO_HALVES: render pipeline states compiled as two halves,
    * those whose own creation still took over 20 ms afterwards (a stage
    * the halves did not cover), the halves' time and those creations' */
   uint32_t halves, halves_slow;
   /* Pipeline states compiled for a warm-up (mtl_pso_cache_set_warm_up),
    * not recorded */
   uint32_t warm_ups;
   uint64_t half_ns, half_link_ns;
} pso_log;

/* compaction_wanted of the last cache loaded, for the kkarchive lines */
static bool pso_compaction_wanted;

static void
pso_archive_log(const char *event)
{
   if (likely(!kk_pipe_log_enabled))
      return;
   fprintf(stderr,
           "kkarchive event=%s mono_ns=%llu files=%u entries=%u unknown_entry_files=%u bytes=%llu evicted=%u "
           "evicted_bytes=%llu evicted_entries=%u unreadable=%u written=%u written_entries=%u hits=%u misses=%u "
           "compaction_wanted=%d compile_waits=%u compile_wait_ns=%llu compile_wait_max_ns=%llu write_ns=%llu "
           "replays=%u replays_slow=%u replays_failed=%u replay_ns=%llu replay_max_ns=%llu "
           "halves=%u halves_slow=%u half_ns=%llu half_link_ns=%llu warm_ups=%u\n",
           event, (unsigned long long)kk_stats_mono_ns(), pso_log.files, pso_log.entries, pso_log.unknown,
           (unsigned long long)pso_log.bytes, pso_log.evicted, (unsigned long long)pso_log.evicted_bytes,
           pso_log.evicted_entries, pso_log.unreadable, p_atomic_read(&pso_log.written),
           p_atomic_read(&pso_log.written_entries), p_atomic_read(&pso_log.hits), p_atomic_read(&pso_log.misses),
           pso_compaction_wanted, p_atomic_read(&pso_log.compile_waits),
           (unsigned long long)p_atomic_read(&pso_log.compile_wait_ns),
           (unsigned long long)p_atomic_read(&pso_log.compile_wait_max_ns),
           (unsigned long long)p_atomic_read(&pso_log.write_ns), p_atomic_read(&pso_log.replays),
           p_atomic_read(&pso_log.replays_slow), p_atomic_read(&pso_log.replays_failed),
           (unsigned long long)p_atomic_read(&pso_log.replay_ns),
           (unsigned long long)p_atomic_read(&pso_log.replay_max_ns), p_atomic_read(&pso_log.halves),
           p_atomic_read(&pso_log.halves_slow), (unsigned long long)p_atomic_read(&pso_log.half_ns),
           (unsigned long long)p_atomic_read(&pso_log.half_link_ns), p_atomic_read(&pso_log.warm_ups));
}

/* Beyond this many bytes of archives the oldest are deleted, but never
 * ones younger than PSO_ARCHIVE_MIN_AGE_S (those hold what the last boots
 * compiled) nor the newest. More than PSO_ARCHIVE_COMPACT_FILES small ones only
 * set pso_compaction_wanted. */
#define PSO_ARCHIVE_MAX_BYTES (1536ull << 20)
/* Usable archives (not those Metal rejects) at or beyond this: no more
 * deltas are written. Generations are never evicted to make room, and a
 * compaction only commits when it does not grow the archives. */
#define PSO_ARCHIVE_HARD_BYTES (3 * PSO_ARCHIVE_MAX_BYTES)

#define PSO_ARCHIVE_MIN_AGE_S (2 * 24 * 3600)
#define PSO_ARCHIVE_COMPACT_FILES 8
/* Files next to the archives that are not loaded (an unknown header, ones
 * Metal rejected) go after this */
#define PSO_ARCHIVE_STALE_S (7 * 24 * 3600)
/* Seconds mtl_pso_cache_flush waits for running compiles */
#define PSO_FLUSH_TIMEOUT_S 5

/* The archive write cannot be stopped, and a quit meanwhile waits for it, so
 * a quiet-period compaction takes a piece: the oldest archives of at most
 * this size together (M5, load 30, MKW: 36 MB written in 1.0 s, 93 MB in
 * 3.0 s, 457 MB in 18.5 s). */
#define PSO_COMPACT_PIECE_BYTES (25ull << 20)
/* An archive over half a piece is large: no two of them fit into one. More
 * than PSO_COMPACT_LARGE_FILES of them are merged in larger pieces, rarely,
 * PSO_COMPACT_LARGE_AFTER_S after the start at the earliest. The number is a
 * judgement, not a measured edge: every archive costs a lookup about 0.03 ms
 * and, with the same content split up, about 10 MB of memory. */
#define PSO_COMPACT_LARGE_FILES       12
#define PSO_COMPACT_LARGE_PIECE_BYTES (50ull << 20)
#define PSO_COMPACT_LARGE_AFTER_S     300

static bool
pso_archive_large(uint64_t size)
{
   return size > PSO_COMPACT_PIECE_BYTES / 2;
}

/* Recipes: a typed, versioned description of a pipeline state descriptor,
 * enough to create the pipeline state again in another process. Each
 * archive has its recipes next to it (see "Files"), so a compaction can
 * replay everything an archive holds through lookupArchives and check the
 * result before deleting it.
 *
 *    "KR" u8 PSO_RECIPE_VERSION, u8 kind, then fields:
 *    u8 type, u8 name length, name, then by type
 *       'n'  u64: an integer, enum or BOOL property
 *       's'  3 x u64: an MTLSize property
 *       'f'  32 byte library key, u16 length, entry point: a function
 *       'b'  u16 length, bytes
 *
 * Properties are those of the pso_recipe_layouts tables, color attachment
 * ones named c<index>.<property>. A library is named by its
 * mtl_library_key and found again in the library binary cache (the
 * resolver of mtl_pso_cache_compact) or, for libraries not in it, in a
 * lib-<key>.msl next to the archives. A descriptor with options or other
 * function descriptor classes has no recipe, and its archive counts as
 * incomplete. What a recipe does not record and KK does not set (vertex
 * descriptors, static linking) stays default; should that change, the
 * replayed descriptor misses in the archives, and a compaction keeps the
 * archives it came from. The bytes are canonical: the first 16 bytes of
 * their BLAKE3 are the recipe ID.
 *
 * PSO_RECIPE_CHILD is for pipeline states specialized from an unspecialized
 * parent (newRenderPipelineStateBySpecialization): 'b' "parent" holds the
 * parent's recipe ID, 'b' "spec" the specialization state. Archives do not
 * hold specialized pipeline states (they are re-specialized from the
 * parent, which is archived), so a compaction replays the parent's recipe
 * and only counts children. */
#define PSO_RECIPE_VERSION 1
enum {
   PSO_RECIPE_RENDER = 1,
   PSO_RECIPE_MESH,
   PSO_RECIPE_COMPUTE,
   PSO_RECIPE_CHILD,
};
#define PSO_RECIPE_ATTACHMENTS 8

static const struct {
   const char *const *props, *const *sizes, *const *fns;
   bool attachments;
} pso_recipe_layouts[] = {
   [PSO_RECIPE_RENDER] = {
      (const char *const[]){"inputPrimitiveTopology", "rasterSampleCount", "alphaToCoverageState", "alphaToOneState",
                            "rasterizationEnabled", "maxVertexAmplificationCount", "supportVertexBinaryLinking",
                            "supportFragmentBinaryLinking", "colorAttachmentMappingState",
                            "supportIndirectCommandBuffers", NULL},
      (const char *const[]){NULL},
      (const char *const[]){"vertexFunctionDescriptor", "fragmentFunctionDescriptor", NULL},
      true,
   },
   [PSO_RECIPE_MESH] = {
      (const char *const[]){"maxTotalThreadsPerObjectThreadgroup", "maxTotalThreadsPerMeshThreadgroup",
                            "objectThreadgroupSizeIsMultipleOfThreadExecutionWidth",
                            "meshThreadgroupSizeIsMultipleOfThreadExecutionWidth", "payloadMemoryLength",
                            "maxTotalThreadgroupsPerMeshGrid", "rasterSampleCount", "alphaToCoverageState",
                            "alphaToOneState", "rasterizationEnabled", "maxVertexAmplificationCount",
                            "supportObjectBinaryLinking", "supportMeshBinaryLinking", "supportFragmentBinaryLinking",
                            "colorAttachmentMappingState", "supportIndirectCommandBuffers", NULL},
      (const char *const[]){"requiredThreadsPerObjectThreadgroup", "requiredThreadsPerMeshThreadgroup", NULL},
      (const char *const[]){"objectFunctionDescriptor", "meshFunctionDescriptor", "fragmentFunctionDescriptor", NULL},
      true,
   },
   [PSO_RECIPE_COMPUTE] = {
      (const char *const[]){"threadGroupSizeIsMultipleOfThreadExecutionWidth", "maxTotalThreadsPerThreadgroup",
                            "supportBinaryLinking", "supportIndirectCommandBuffers", NULL},
      (const char *const[]){"requiredThreadsPerThreadgroup", NULL},
      (const char *const[]){"computeFunctionDescriptor", NULL},
      false,
   },
};

static const char *const pso_recipe_attachment_props[] = {
   "pixelFormat",          "blendingState",       "writeMask",
   "rgbBlendOperation",    "alphaBlendOperation", "sourceRGBBlendFactor",
   "destinationRGBBlendFactor", "sourceAlphaBlendFactor", "destinationAlphaBlendFactor",
   NULL,
};

static bool
pso_recipe_name_in(const char *const *names, NSString *name)
{
   for (; *names; names++) {
      if ([name isEqualToString:@(*names)])
         return true;
   }
   return false;
}

static void
pso_recipe_field(NSMutableData *d, char type, NSString *name)
{
   const char *n = name.UTF8String;
   const uint8_t head[2] = {(uint8_t)type, (uint8_t)strlen(n)};
   [d appendBytes:head length:2];
   [d appendBytes:n length:head[1]];
}

static void
pso_recipe_u64(NSMutableData *d, uint64_t v)
{
   [d appendBytes:&v length:sizeof(v)];
}

static NSString *
pso_hex(NSData *data)
{
   NSMutableString *hex = [NSMutableString stringWithCapacity:data.length * 2];
   const uint8_t *b = data.bytes;
   for (NSUInteger i = 0; i < data.length; i++)
      [hex appendFormat:@"%02x", b[i]];
   return hex;
}

/* lib-<key>.msl: "kkmsl 1 <version> <math mode> <fp functions>\n" + MSL */
static NSString *
pso_msl_path(NSString *dir, NSData *key)
{
   return [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"lib-%@.msl", pso_hex(key)]];
}

static pthread_mutex_t pso_msl_lock = PTHREAD_MUTEX_INITIALIZER;
/* lib-<key>.msl paths this process wrote or found */
static NSMutableSet *pso_msl_known;

static bool pso_write_file(NSString *path, NSData *data, bool durable);

/* Serialises lib-*.msl writes (rare: libkk shaders, failed binaries) */
static pthread_mutex_t pso_msl_write_lock = PTHREAD_MUTEX_INITIALIZER;

/* Whether lib-<key>.msl is there (written now or before); a key counts as
 * known only then, so a failed write (ENOSPC, permissions) is tried again */
static bool
pso_msl_store(NSString *dir, NSData *key, NSArray *src)
{
   /* By path: each archive directory (namespace) has its own */
   NSString *path = pso_msl_path(dir, key);
   pthread_mutex_lock(&pso_msl_lock);
   if (pso_msl_known == nil)
      pso_msl_known = [NSMutableSet new];
   const bool known = [pso_msl_known containsObject:path];
   pthread_mutex_unlock(&pso_msl_lock);
   if (known)
      return true;

   pthread_mutex_lock(&pso_msl_write_lock);
   struct stat st;
   bool ok = stat(path.fileSystemRepresentation, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
   if (!ok) {
      NSString *body = [NSString stringWithFormat:@"kkmsl 1 %u %u %u\n%@", [src[1] unsignedIntValue],
                                                  [src[2] unsignedIntValue], [src[3] unsignedIntValue], src[0]];
      ok = pso_write_file(path, [body dataUsingEncoding:NSUTF8StringEncoding], false);
   }
   pthread_mutex_unlock(&pso_msl_write_lock);
   if (ok) {
      pthread_mutex_lock(&pso_msl_lock);
      [pso_msl_known addObject:path];
      pthread_mutex_unlock(&pso_msl_lock);
   }
   return ok;
}

/* Libraries whose binary the library binary cache queued for writing
 * (asynchronously): they keep their MSL until the binary is confirmed on
 * disk, else they get a lib-<key>.msl (pso_msl_confirm) */
static NSMutableSet *pso_msl_queued;
/* Confirmations a binary is waited for; associated with the library */
#define PSO_MSL_CHECKS 3
static char mtl_library_checks_assoc;
static mtl_library_binary_check pso_binary_check;
static void *pso_binary_check_ctx;
/* Held around pso_binary_check calls */
static pthread_mutex_t pso_binary_check_lock = PTHREAD_MUTEX_INITIALIZER;

/* The archive directory a queued library's MSL would go to */
static char mtl_library_dir_assoc;

void
mtl_library_binary_queued(mtl_library *library, mtl_pso_cache *handle)
{
   @autoreleasepool {
      KKPsoCache *cache = (KKPsoCache *)handle;
      if (cache)
         objc_setAssociatedObject((id)library, &mtl_library_dir_assoc, cache->dir, OBJC_ASSOCIATION_RETAIN);
      pthread_mutex_lock(&pso_msl_lock);
      if (pso_msl_queued == nil)
         pso_msl_queued = [NSMutableSet new];
      [pso_msl_queued addObject:(id)library];
      pthread_mutex_unlock(&pso_msl_lock);
   }
}

static void pso_msl_confirm(NSString *dir, bool final);
static void pso_msl_confirm_locked(NSString *dir, bool final);
/* Held for a whole confirmation pass (and an unregister) */
static pthread_mutex_t pso_msl_confirm_lock = PTHREAD_MUTEX_INITIALIZER;

void
mtl_pso_cache_set_binary_check(mtl_library_binary_check check, void *ctx)
{
   /* Unregistering: a last confirmation with the check, and the unregister,
    * inside one confirmation pass, so no other pass holds libraries it
    * would requeue after the check is gone */
   pthread_mutex_lock(&pso_msl_confirm_lock);
   if (check == NULL && pso_binary_check_ctx == ctx)
      pso_msl_confirm_locked(nil, true);
   pthread_mutex_lock(&pso_binary_check_lock);
   if (check) {
      pso_binary_check = check;
      pso_binary_check_ctx = ctx;
   } else if (pso_binary_check_ctx == ctx) {
      pso_binary_check = NULL;
      pso_binary_check_ctx = NULL;
   }
   pthread_mutex_unlock(&pso_binary_check_lock);
   pthread_mutex_unlock(&pso_msl_confirm_lock);
}

/* Confirms the queued library binaries: a library whose binary is on disk
 * drops its MSL, one whose binary is not (or cannot be checked) has it
 * written to lib-<key>.msl. Off the application's threads (utility queue,
 * flushes). */
static void
pso_msl_confirm(NSString *dir, bool final)
{
   /* A pass running already covers these (and does not count a check
    * twice); a final one waits for it */
   if (final)
      pthread_mutex_lock(&pso_msl_confirm_lock);
   else if (pthread_mutex_trylock(&pso_msl_confirm_lock) != 0)
      return;
   pso_msl_confirm_locked(dir, final);
   pthread_mutex_unlock(&pso_msl_confirm_lock);
}

/* With pso_msl_confirm_lock held. The libraries stay queued until their
 * MSL is gone, so recipes never store it meanwhile. */
static void
pso_msl_confirm_locked(NSString *dir, bool final)
{
   @autoreleasepool {
      pthread_mutex_lock(&pso_msl_lock);
      NSSet *queued = pso_msl_queued.count ? [[pso_msl_queued copy] autorelease] : nil;
      pthread_mutex_unlock(&pso_msl_lock);
      if (queued == nil)
         return;

      /* A binary the disk cache did not write yet is checked again with the
       * next confirmation, PSO_MSL_CHECKS times, before its MSL is stored;
       * an MSL that cannot be stored is tried again too. Only a confirmed
       * binary or a stored MSL drops the MSL from the library. */
      unsigned confirmed = 0, stored = 0, again = 0, failed = 0;
      for (id lib in queued) {
         NSData *key = objc_getAssociatedObject(lib, &mtl_library_key_assoc);
         NSArray *src = objc_getAssociatedObject(lib, &mtl_library_src_assoc);
         /* The directory of the cache its device used */
         NSString *lib_dir = objc_getAssociatedObject(lib, &mtl_library_dir_assoc);
         if (lib_dir == nil)
            lib_dir = dir;
         if (key.length != 32 || src == nil || lib_dir == nil) {
            pthread_mutex_lock(&pso_msl_lock);
            [pso_msl_queued removeObject:lib];
            pthread_mutex_unlock(&pso_msl_lock);
            continue;
         }
         pthread_mutex_lock(&pso_binary_check_lock);
         const bool can_check = pso_binary_check != NULL;
         const bool on_disk = can_check && pso_binary_check(pso_binary_check_ctx, key.bytes);
         pthread_mutex_unlock(&pso_binary_check_lock);
         const unsigned checks = [objc_getAssociatedObject(lib, &mtl_library_checks_assoc) unsignedIntValue] + 1;
         if (on_disk) {
            confirmed++;
         } else if (can_check && !final && checks < PSO_MSL_CHECKS) {
            objc_setAssociatedObject(lib, &mtl_library_checks_assoc, @(checks), OBJC_ASSOCIATION_RETAIN);
            again++;
            continue;
         } else if (pso_msl_store(lib_dir, key, src)) {
            stored++;
         } else {
            failed++;
            continue;
         }
         /* MSL first, then out of the queue */
         objc_setAssociatedObject(lib, &mtl_library_src_assoc, nil, OBJC_ASSOCIATION_RETAIN);
         pthread_mutex_lock(&pso_msl_lock);
         [pso_msl_queued removeObject:lib];
         pthread_mutex_unlock(&pso_msl_lock);
      }
      if (unlikely(kk_pipe_log_enabled))
         fprintf(stderr, "kkair event=confirm mono_ns=%llu confirmed=%u msl=%u again=%u msl_failed=%u\n",
                 (unsigned long long)kk_stats_mono_ns(), confirmed, stored, again, failed);
   }
}

static bool
pso_recipe_function(NSMutableData *d, NSString *name, MTL4FunctionDescriptor *fd, NSString *dir)
{
   if (![fd isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return false;
   MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)fd;
   id lib = lfd.library;
   NSData *key = lib ? objc_getAssociatedObject(lib, &mtl_library_key_assoc) : nil;
   const char *entry = lfd.name.UTF8String;
   if (key.length != 32 || entry == NULL)
      return false;
   NSArray *src = objc_getAssociatedObject(lib, &mtl_library_src_assoc);
   pthread_mutex_lock(&pso_msl_lock);
   const bool queued = [pso_msl_queued containsObject:lib];
   pthread_mutex_unlock(&pso_msl_lock);
   /* A queued binary is confirmed (or the MSL stored) with the next write */
   if (src && !queued)
      pso_msl_store(dir, key, src);

   pso_recipe_field(d, 'f', name);
   [d appendData:key];
   const uint16_t len = strlen(entry);
   [d appendBytes:&len length:sizeof(len)];
   [d appendBytes:entry length:len];
   return true;
}

/* The recipe of desc, nil when it has none */
static NSData *
pso_recipe_new(NSString *dir, MTL4PipelineDescriptor *desc)
{
   uint8_t kind;
   if ([desc isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
      kind = PSO_RECIPE_MESH;
   } else if ([desc isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
      kind = PSO_RECIPE_RENDER;
   } else if ([desc isKindOfClass:[MTL4ComputePipelineDescriptor class]]) {
      kind = PSO_RECIPE_COMPUTE;
   } else {
      return nil;
   }
   if (desc.options)
      return nil;

   NSMutableData *d = [NSMutableData dataWithCapacity:512];
   const uint8_t head[4] = {'K', 'R', PSO_RECIPE_VERSION, kind};
   [d appendBytes:head length:sizeof(head)];
   @try {
      for (const char *const *p = pso_recipe_layouts[kind].props; *p; p++) {
         NSString *name = @(*p);
         pso_recipe_field(d, 'n', name);
         pso_recipe_u64(d, [[desc valueForKey:name] unsignedLongLongValue]);
      }
      for (const char *const *p = pso_recipe_layouts[kind].sizes; *p; p++) {
         NSString *name = @(*p);
         MTLSize size;
         [[desc valueForKey:name] getValue:&size size:sizeof(size)];
         pso_recipe_field(d, 's', name);
         pso_recipe_u64(d, size.width);
         pso_recipe_u64(d, size.height);
         pso_recipe_u64(d, size.depth);
      }
      for (const char *const *p = pso_recipe_layouts[kind].fns; *p; p++) {
         NSString *name = @(*p);
         MTL4FunctionDescriptor *fd = [desc valueForKey:name];
         if (fd && !pso_recipe_function(d, name, fd, dir))
            return nil;
      }
      if (pso_recipe_layouts[kind].attachments) {
         /* The mesh descriptor has the same property */
         MTL4RenderPipelineColorAttachmentDescriptorArray *atts =
            [(MTL4RenderPipelineDescriptor *)desc colorAttachments];
         for (unsigned i = 0; i < PSO_RECIPE_ATTACHMENTS; i++) {
            MTL4RenderPipelineColorAttachmentDescriptor *att = atts[i];
            if (att.pixelFormat == MTLPixelFormatInvalid)
               continue;
            for (const char *const *p = pso_recipe_attachment_props; *p; p++) {
               pso_recipe_field(d, 'n', [NSString stringWithFormat:@"c%u.%s", i, *p]);
               pso_recipe_u64(d, [[att valueForKey:@(*p)] unsignedLongLongValue]);
            }
         }
      }
   } @catch (NSException *e) {
      return nil;
   }
   return d;
}

static NSData *
pso_recipe_id(NSData *recipe)
{
   blake3_hash hash;
   _mesa_blake3_compute(recipe.bytes, recipe.length, hash);
   return [NSData dataWithBytes:hash length:16];
}

static int
pso_recipe_kind(NSData *recipe)
{
   const uint8_t *b = recipe.bytes;
   if (recipe.length < 4 || b[0] != 'K' || b[1] != 'R' || b[2] != PSO_RECIPE_VERSION ||
       b[3] < PSO_RECIPE_RENDER || b[3] > PSO_RECIPE_CHILD)
      return 0;
   return b[3];
}

/* The descriptor of a render, mesh or compute recipe, nil when it is
 * malformed or (*unresolved) a library is not found. library returns the
 * library of a key or nil. */
static MTL4PipelineDescriptor *
pso_recipe_descriptor(NSData *recipe, id (^library)(NSData *key), bool *unresolved)
{
   const int kind = pso_recipe_kind(recipe);
   if (kind == 0 || kind == PSO_RECIPE_CHILD)
      return nil;
   MTL4PipelineDescriptor *desc = kind == PSO_RECIPE_MESH     ? [[MTL4MeshRenderPipelineDescriptor new] autorelease]
                                  : kind == PSO_RECIPE_RENDER ? [[MTL4RenderPipelineDescriptor new] autorelease]
                                                              : [[MTL4ComputePipelineDescriptor new] autorelease];
   const uint8_t *p = (const uint8_t *)recipe.bytes + 4, *end = (const uint8_t *)recipe.bytes + recipe.length;
#define NEED(n)                                                                                                       \
   if ((size_t)(end - p) < (size_t)(n))                                                                               \
      return nil;
   @try {
      while (p < end) {
         NEED(2);
         const char type = p[0];
         const uint8_t name_len = p[1];
         p += 2;
         NEED(name_len);
         NSString *name = [[[NSString alloc] initWithBytes:p length:name_len encoding:NSASCIIStringEncoding]
            autorelease];
         p += name_len;
         if (name == nil)
            return nil;
         switch (type) {
         case 'n': {
            NEED(8);
            uint64_t v;
            memcpy(&v, p, 8);
            p += 8;
            unsigned index;
            char prop[64];
            if (pso_recipe_layouts[kind].attachments && sscanf(name.UTF8String, "c%u.%63s", &index, prop) == 2) {
               if (index >= PSO_RECIPE_ATTACHMENTS || !pso_recipe_name_in(pso_recipe_attachment_props, @(prop)))
                  return nil;
               [[(MTL4RenderPipelineDescriptor *)desc colorAttachments][index] setValue:@(v) forKey:@(prop)];
            } else if (pso_recipe_name_in(pso_recipe_layouts[kind].props, name)) {
               [desc setValue:@(v) forKey:name];
            } else {
               return nil;
            }
            break;
         }
         case 's': {
            NEED(24);
            uint64_t v[3];
            memcpy(v, p, 24);
            p += 24;
            if (!pso_recipe_name_in(pso_recipe_layouts[kind].sizes, name))
               return nil;
            const MTLSize size = MTLSizeMake(v[0], v[1], v[2]);
            [desc setValue:[NSValue valueWithBytes:&size objCType:@encode(MTLSize)] forKey:name];
            break;
         }
         case 'f': {
            NEED(34);
            NSData *key = [NSData dataWithBytes:p length:32];
            uint16_t len;
            memcpy(&len, p + 32, 2);
            p += 34;
            NEED(len);
            NSString *entry = [[[NSString alloc] initWithBytes:p length:len encoding:NSASCIIStringEncoding]
               autorelease];
            p += len;
            if (entry == nil || !pso_recipe_name_in(pso_recipe_layouts[kind].fns, name))
               return nil;
            id lib = library(key);
            if (lib == nil) {
               *unresolved = true;
               return nil;
            }
            MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor new] autorelease];
            fd.name = entry;
            fd.library = lib;
            [desc setValue:fd forKey:name];
            break;
         }
         case 'b': {
            NEED(2);
            uint16_t len;
            memcpy(&len, p, 2);
            p += 2;
            NEED(len);
            p += len;
            break;
         }
         default:
            return nil;
         }
      }
   } @catch (NSException *e) {
      return nil;
   }
#undef NEED
   return desc;
}

/* Recipe files (.kkr): "KKR1", u32 flags, u32 count, u32 CRC32 of the
 * previous 12 bytes, then count records of u32 length, u32 CRC32, recipe.
 * Any mismatch makes the whole file invalid. */
#define PSO_RECIPES_COMPLETE   (1u << 0) /* every pipeline state of the archive has its recipe here */
#define PSO_RECIPES_GENERATION (1u << 1) /* written by a compaction */

static NSString *
pso_recipes_path(NSString *archive_path)
{
   return [[archive_path stringByDeletingPathExtension] stringByAppendingPathExtension:@"kkr"];
}

/* The file system cannot do this sync at all, as opposed to failing it */
static bool
pso_sync_unsupported(int err)
{
   return err == ENOTSUP || err == EINVAL || err == ENOTTY;
}

/* Data on the storage, not only in its cache: F_FULLFSYNC, fsync only where
 * the file system does not support that; any other error (EIO) fails, as
 * it may authorise deleting what this replaces. A directory on a file
 * system that cannot sync directories at all (exFAT, SMB) counts as synced,
 * or every compaction there would end in fail:sync. */
static bool
pso_full_fsync(int fd, bool dir)
{
   if (fcntl(fd, F_FULLFSYNC) == 0)
      return true;
   if (!pso_sync_unsupported(errno))
      return false;
   if (fsync(fd) == 0)
      return true;
   return dir && pso_sync_unsupported(errno);
}

/* pso_full_fsync of a file or directory */
static bool
pso_fsync_path(NSString *path)
{
   int fd = open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return false;
   struct stat st;
   const bool ok = fstat(fd, &st) == 0 && pso_full_fsync(fd, S_ISDIR(st.st_mode));
   close(fd);
   return ok;
}

static bool
pso_write_file(NSString *path, NSData *data, bool durable)
{
   NSString *tmp = [path stringByAppendingFormat:@".%d.tmp", getpid()];
   int fd = open(tmp.fileSystemRepresentation, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
   if (fd < 0)
      return false;
   bool ok = write(fd, data.bytes, data.length) == (ssize_t)data.length;
   ok = ok && (!durable || pso_full_fsync(fd, false));
   ok = close(fd) == 0 && ok;
   ok = ok && rename(tmp.fileSystemRepresentation, path.fileSystemRepresentation) == 0;
   if (!ok)
      unlink(tmp.fileSystemRepresentation);
   return ok;
}

static bool
pso_recipes_write(NSString *path, NSArray *recipes, uint32_t flags, bool durable)
{
   NSMutableData *d = [NSMutableData data];
   uint32_t head[4] = {0, flags, (uint32_t)recipes.count, 0};
   memcpy(head, "KKR1", 4);
   head[3] = util_hash_crc32(head, 12);
   [d appendBytes:head length:sizeof(head)];
   for (NSData *r in recipes) {
      const uint32_t rec[2] = {(uint32_t)r.length, util_hash_crc32(r.bytes, r.length)};
      [d appendBytes:rec length:sizeof(rec)];
      [d appendData:r];
   }
   return pso_write_file(path, d, durable);
}

/* The recipes of a .kkr, nil when it is missing or invalid */
static NSArray *
pso_recipes_read(NSString *path, uint32_t *flags)
{
   NSData *data = [NSData dataWithContentsOfFile:path];
   const uint8_t *p = data.bytes, *end = p + data.length;
   uint32_t head[4];
   if (data.length < sizeof(head))
      return nil;
   memcpy(head, p, sizeof(head));
   if (memcmp(head, "KKR1", 4) || util_hash_crc32(head, 12) != head[3])
      return nil;
   p += sizeof(head);
   NSMutableArray *recipes = [NSMutableArray arrayWithCapacity:head[2]];
   for (uint32_t i = 0; i < head[2]; i++) {
      uint32_t rec[2];
      if ((size_t)(end - p) < sizeof(rec))
         return nil;
      memcpy(rec, p, sizeof(rec));
      p += sizeof(rec);
      if ((size_t)(end - p) < rec[0] || util_hash_crc32(p, rec[0]) != rec[1])
         return nil;
      [recipes addObject:[NSData dataWithBytes:p length:rec[0]]];
      p += rec[0];
   }
   if (p != end)
      return nil;
   *flags = head[1];
   return recipes;
}

/* The cache a compiler records into, with a reference, or nil. References
 * keep it alive, so it is never torn down under a running write. */
static KKPsoCache *
pso_cache_for_compiler(id<MTL4Compiler> comp)
{
   id serializer = comp.pipelineDataSetSerializer;
   KKPsoCache *found = nil;
   pthread_mutex_lock(&pso_cache_lock);
   for (KKPsoCache *cache in serializer ? pso_caches : nil) {
      if (cache->serializer == serializer) {
         found = [cache retain];
         break;
      }
   }
   pthread_mutex_unlock(&pso_cache_lock);
   return found;
}

/* Every cache, with references (autoreleased array) */
static NSArray *
pso_caches_all(void)
{
   pthread_mutex_lock(&pso_cache_lock);
   NSArray *all = [[pso_caches copy] autorelease];
   pthread_mutex_unlock(&pso_cache_lock);
   return all ? all : @[];
}

static id<MTL4PipelineDataSetSerializer>
mtl_pso_cache_serializer(mtl_pso_cache *handle)
{
   KKPsoCache *cache = (KKPsoCache *)handle;
   return cache ? [[cache->serializer retain] autorelease] : nil;
}

/* <dir>/pso-<ns>-<pid>-<seq>-e<entries>.mtl4archive, a new name */
static NSString *
pso_archive_new_path(NSString *dir, uint32_t entries)
{
   struct timespec ts;
   clock_gettime(CLOCK_REALTIME, &ts);
   const uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
   NSString *name = [NSString stringWithFormat:@"pso-%llu-%d-%u-e%u.mtl4archive", (unsigned long long)ns, getpid(),
                                               p_atomic_inc_return(&pso_archive_seq), entries];
   return [dir stringByAppendingPathComponent:name];
}

static NSString *pso_rejected_path(NSString *archive_path);
static bool pso_dir_has_unres(NSString *dir);
static int pso_compact_lock(NSString *dir, bool wait);
static void pso_compact_unlock(int fd);

/* Bytes of the usable archives in dir (not those Metal rejects, no
 * temporary files), from the directory itself: other processes write and
 * compact it too */
static uint64_t
pso_dir_usable_bytes(NSString *dir)
{
   uint64_t total = 0;
   for (NSString *name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
      if (![name hasPrefix:@"pso-"] || ![name hasSuffix:@".mtl4archive"])
         continue;
      NSString *path = [dir stringByAppendingPathComponent:name];
      struct stat st;
      if (access(pso_rejected_path(path).fileSystemRepresentation, F_OK) != 0 &&
          stat(path.fileSystemRepresentation, &st) == 0)
         total += st.st_size;
   }
   return total;
}

/* Writes what the serializer recorded to a new archive's .tmp (while
 * nothing compiles) and returns its final path, nil on failure; *size: its
 * bytes, counted in cache->committing_bytes until it is committed */
static NSString *
pso_cache_serialize(KKPsoCache *cache, uint32_t entries, uint64_t *size)
{
   pthread_mutex_lock(&cache->lock);
   const bool tainted = cache->tainted;
   pthread_mutex_unlock(&cache->lock);
   if (tainted)
      return nil;
   NSString *path = pso_archive_new_path(cache->dir, entries);
   NSString *tmp = [path stringByAppendingString:@".tmp"];
   const uint64_t t0 = kk_pipe_time_begin();
   const BOOL ok = [cache->serializer serializeAsArchiveAndFlushToURL:[NSURL fileURLWithPath:tmp] error:nil];
   if (unlikely(kk_pipe_log_enabled))
      p_atomic_add(&pso_log.write_ns, os_time_get_nano() - t0);
   /* Kept only when the usable archives, those other writers of this
    * process have not committed yet and this one stay within the hard
    * limit; at the limit the serializer is still emptied (it would hold
    * every new binary in memory). Decided from a fresh directory scan,
    * under compact.lock when it is free (never waited for). */
   bool admit = false;
   struct stat tmp_st;
   if (ok && stat(tmp.fileSystemRepresentation, &tmp_st) == 0) {
      /* Under acct_lock, so within this process the limit holds; other
       * processes can overshoot it by at most what they have in flight
       * while this scans */
      const int lock = pso_compact_lock(cache->dir, false);
      pthread_mutex_lock(&cache->acct_lock);
      const uint64_t usable = pso_dir_usable_bytes(cache->dir);
      admit = usable + cache->committing_bytes + (uint64_t)tmp_st.st_size <= PSO_ARCHIVE_HARD_BYTES;
      if (admit)
         cache->committing_bytes += tmp_st.st_size;
      pthread_mutex_unlock(&cache->acct_lock);
      if (lock >= 0)
         pso_compact_unlock(lock);
      *size = tmp_st.st_size;
   }
   if (ok && !admit) {
      static bool warned;
      if (!p_atomic_xchg(&warned, true))
         fprintf(stderr, "KK: pipeline archives reached %llu MB, no new ones are written until a compaction "
                         "makes room\n",
                 (unsigned long long)(PSO_ARCHIVE_HARD_BYTES >> 20));
      unlink(tmp.fileSystemRepresentation);
      return nil;
   }
   if (!ok) {
      unlink(tmp.fileSystemRepresentation);
      kk_stat_inc(KK_STAT_PSO_ARCHIVE_WRITE_FAIL);
      return nil;
   }
   return path;
}

/* Ends a reservation in committing_bytes */
static void
pso_acct_release(KKPsoCache *cache, uint64_t reserved)
{
   pthread_mutex_lock(&cache->acct_lock);
   cache->committing_bytes -= MIN2(cache->committing_bytes, reserved);
   pthread_mutex_unlock(&cache->acct_lock);
}

/* Puts a serialized archive in place, compiles may run meanwhile: the
 * recipes (complete: of every entry) first, an archive without them only
 * stays longer; then the archive, on the storage before it gets its name,
 * so a power loss leaves no named garbage. */
static void
pso_cache_commit(KKPsoCache *cache, NSString *path, uint32_t entries, NSArray *recipes, bool complete,
                 uint64_t reserved)
{
   @autoreleasepool {
      NSString *tmp = [path stringByAppendingString:@".tmp"];
      NSString *recipes_path = pso_recipes_path(path);
      const bool have_recipes =
         pso_recipes_write(recipes_path, recipes, complete ? PSO_RECIPES_COMPLETE : 0, false);
      /* The sync outside, the rename and the end of its reservation in
       * committing_bytes together: an admission scan sees the archive
       * either as a file or as reserved, never both or neither. Never
       * replaces an archive. */
      bool ok = pso_fsync_path(tmp);
      pthread_mutex_lock(&cache->acct_lock);
      ok = ok && renamex_np(tmp.fileSystemRepresentation, path.fileSystemRepresentation, RENAME_EXCL) == 0;
      cache->committing_bytes -= MIN2(cache->committing_bytes, reserved);
      pthread_mutex_unlock(&cache->acct_lock);
      if (!ok && have_recipes)
         unlink(recipes_path.fileSystemRepresentation);
      if (ok) {
         kk_stat_inc(KK_STAT_PSO_ARCHIVE_WRITES);
         if (unlikely(kk_pipe_log_enabled)) {
            p_atomic_inc(&pso_log.written);
            p_atomic_add(&pso_log.written_entries, entries);
            pso_archive_log("write");
         }
      } else {
         unlink(tmp.fileSystemRepresentation);
         kk_stat_inc(KK_STAT_PSO_ARCHIVE_WRITE_FAIL);
      }
   }
}

/* Commits what a writer serialized (counted in cache->committing), then
 * confirms queued library binaries */
static void
pso_cache_commit_all(KKPsoCache *cache, NSArray *written)
{
   for (NSArray *w in written) {
      pso_cache_commit(cache, w[0], [w[1] unsignedIntValue], w[2], [w[3] boolValue], [w[4] unsignedLongLongValue]);
      pthread_mutex_lock(&cache->lock);
      cache->committing--;
      pthread_cond_broadcast(&cache->changed);
      pthread_mutex_unlock(&cache->lock);
   }
   /* Outside the write gate and after the deltas are named */
   pso_msl_confirm(cache->dir, false);
}

/* Called by the thread that set cache->writing; nothing compiles meanwhile.
 * commit_here: also commit (sync, name) the archives on this thread, else
 * on the utility queue (an application thread that took the write over
 * returns to compiling right after the serialize). */
static void
pso_cache_write(KKPsoCache *cache, bool commit_here)
{
   NSMutableArray *written = [NSMutableArray new];
   pthread_mutex_lock(&cache->lock);
   cache->writer = pthread_self();
   cache->writer_on = true;
   do {
      const uint32_t pending = cache->pending;
      NSMutableArray *recipes = cache->pending_recipes;
      const bool complete = !cache->pending_incomplete && recipes.count == pending;
      cache->pending = 0;
      cache->pending_recipes = [NSMutableArray new];
      cache->pending_incomplete = false;
      cache->write_wanted = false;
      pthread_mutex_unlock(&cache->lock);

      /* Writing an archive empties the serializer, so each file holds the
       * pipeline states recorded since the previous one */
      bool serialized = false;
      @autoreleasepool {
         uint64_t size = 0;
         NSString *path = pending > 0 ? pso_cache_serialize(cache, pending, &size) : nil;
         if (path) {
            [written addObject:@[ path, @(pending), recipes, @(complete), @(size) ]];
            serialized = true;
         }
      }
      [recipes release];

      pthread_mutex_lock(&cache->lock);
      /* Once per archive this writer serialized; other writers count theirs */
      cache->committing += serialized;
      /* Wanted again while writing: the waiter left on a timeout */
   } while (cache->write_wanted);
   cache->writer_on = false;
   cache->writing = false;
   pthread_cond_broadcast(&cache->changed);
   pthread_mutex_unlock(&cache->lock);

   if (commit_here) {
      pso_cache_commit_all(cache, written);
      [written release];
   } else {
      [cache retain];
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
         @autoreleasepool {
            pso_cache_commit_all(cache, written);
         }
         [written release];
         [cache release];
      });
   }
}

/* Timer (utility queue): writes what is pending. Compiles are admitted
 * until this thread closes admission, then the running ones drain and it
 * writes, so admission is never closed while a write only waits for a
 * thread. During a compaction through the shared compiler only the wish is
 * recorded; the compaction takes it. */
static void
pso_cache_request_write(KKPsoCache *cache)
{
   pthread_mutex_lock(&cache->lock);
   bool write = false;
   if (cache->pending > 0 && !cache->writing) {
      cache->write_wanted = true;
      /* At most 2 s (or until the cache is released): a compile that
       * still runs then writes it itself (the takeover in
       * pso_cache_gate_wait_locked), or the next timer tick does */
      const uint64_t give_up = os_time_get_nano() + 2000000000ull;
      while (cache->compiling > 0 && !cache->writing && !cache->compacting && !cache->releasing &&
             os_time_get_nano() < give_up) {
         struct timespec deadline;
         clock_gettime(CLOCK_REALTIME, &deadline);
         deadline.tv_nsec += 100000000l;
         if (deadline.tv_nsec >= 1000000000l) {
            deadline.tv_sec++;
            deadline.tv_nsec -= 1000000000l;
         }
         pthread_cond_timedwait(&cache->changed, &cache->lock, &deadline);
      }
      /* Another thread may have taken the write meanwhile */
      if (!cache->writing && !cache->compacting && cache->write_wanted && cache->compiling == 0)
         cache->writing = write = true;
   } else if (cache->pending == 0 && !cache->writing && !cache->compacting && cache->write_wanted) {
      /* Nothing left to write (a compaction took it): a wanted write would
       * hold off every compile for good */
      cache->write_wanted = false;
      pthread_cond_broadcast(&cache->changed);
   }
   pthread_mutex_unlock(&cache->lock);
   if (write)
      pso_cache_write(cache, true);
}

/* The running compaction outlived its owner's vkDestroyDevice: later
 * flushes do not wait for it */
static bool pso_compact_abandoned;

/* Like pso_cache_request_write, but waits up to timeout_s for running
 * compiles and writes to finish. On a timeout the last compile or the
 * running write writes. */
/* A quit (kk_stop_compaction, or the device closes): no compaction starts
 * any more, and all waits for archive writes together end by then
 * (os_time_get_nano()), also when a write hangs. 0: no quit */
#define PSO_QUIT_WAIT_MS 5000
#define PSO_EXIT_WAIT_MS 2000
static uint64_t pso_quit_until;

static void
pso_quit_begin(void)
{
   if (p_atomic_read(&pso_quit_until) == 0)
      p_atomic_set(&pso_quit_until, os_time_get_nano() + PSO_QUIT_WAIT_MS * 1000000ull);
}

static struct timespec pso_deadline_ms(unsigned ms);

static struct timespec
pso_quit_deadline_ms(unsigned ms)
{
   const uint64_t until = p_atomic_read(&pso_quit_until), now = os_time_get_nano();
   const uint64_t left = until > now ? (until - now) / 1000000 : 0;
   return pso_deadline_ms(until && left < ms ? (unsigned)left : ms);
}

static void
pso_cache_write_sync(KKPsoCache *cache, unsigned timeout_s)
{
   const struct timespec deadline = pso_quit_deadline_ms(timeout_s * 1000);

   /* What compiled but is not replayed yet belongs into this write. Within
    * the same deadline: a replay held off by a write still waits here. */
   if (cache->record_group)
      dispatch_group_wait(cache->record_group, dispatch_walltime(&deadline, 0));

   pthread_mutex_lock(&cache->lock);
   /* An abandoned compaction through this serializer writes what is
    * pending into its capture itself; waiting for it here would add up
    * over the flushes of a teardown */
   if ((cache->pending == 0 && !cache->writing && cache->committing == 0) ||
       (cache->compacting && p_atomic_read(&pso_compact_abandoned))) {
      pthread_mutex_unlock(&cache->lock);
      return;
   }
   if (cache->pending > 0 || cache->writing)
      cache->write_wanted = true;
   /* Also for archives other threads serialized and still commit: a flush
    * returning before them could lose them at exit */
   int ret = 0;
   pthread_override_t lent = cache->writer_on ? pso_lend_priority(cache->writer) : NULL;
   while ((cache->writing || cache->compiling > 0 || cache->compacting || cache->committing > 0) &&
          ret != ETIMEDOUT)
      ret = pthread_cond_timedwait(&cache->changed, &cache->lock, &deadline);
   pso_lend_priority_end(lent);
   /* Another thread may have written meanwhile */
   const bool write = !cache->writing && cache->compiling == 0 && !cache->compacting && cache->write_wanted;
   if (write)
      cache->writing = true;
   pthread_mutex_unlock(&cache->lock);
   if (write)
      pso_cache_write(cache, true);
}

/* A write wanted during a compaction waits for its end, compiles do not */
#define PSO_HOLD_OFF(cache)                                                                                           \
   ((cache)->writing || (cache)->compact_write || ((cache)->write_wanted && !(cache)->compacting))

static void pso_cache_write(KKPsoCache *cache, bool commit_here);

/* Waits while writes hold off compiles; with cache->lock held. When the
 * thread that wants the write does not get to it within 50 ms of nothing
 * compiling any more, the waiting compile writes. */
static void
pso_cache_gate_wait_locked(KKPsoCache *cache)
{
   if (!PSO_HOLD_OFF(cache))
      return;
   const uint64_t t0 = kk_pipe_time_begin();
   while (PSO_HOLD_OFF(cache)) {
      struct timespec deadline;
      clock_gettime(CLOCK_REALTIME, &deadline);
      deadline.tv_nsec += 50000000l;
      if (deadline.tv_nsec >= 1000000000l) {
         deadline.tv_sec++;
         deadline.tv_nsec -= 1000000000l;
      }
      if (pthread_cond_timedwait(&cache->changed, &cache->lock, &deadline) == ETIMEDOUT &&
          cache->write_wanted && !cache->writing && cache->compiling == 0 && !cache->compacting &&
          cache->pending > 0) {
         cache->writing = true;
         pthread_mutex_unlock(&cache->lock);
         pso_cache_write(cache, false);
         pthread_mutex_lock(&cache->lock);
      }
   }
   if (unlikely(kk_pipe_log_enabled)) {
      /* Under cache->lock, the only writer of these */
      const uint64_t ns = os_time_get_nano() - t0;
      p_atomic_inc(&pso_log.compile_waits);
      p_atomic_add(&pso_log.compile_wait_ns, ns);
      if (ns > pso_log.compile_wait_max_ns)
         p_atomic_set(&pso_log.compile_wait_max_ns, ns);
   }
}

static void
pso_cache_compile_begin(KKPsoCache *cache)
{
   pthread_mutex_lock(&cache->lock);
   pso_cache_gate_wait_locked(cache);
   cache->compiling++;
   pthread_mutex_unlock(&cache->lock);
}

/* Waits until compiles may start, without starting one */
static void
pso_cache_gate_wait(KKPsoCache *cache)
{
   pthread_mutex_lock(&cache->lock);
   pso_cache_gate_wait_locked(cache);
   pthread_mutex_unlock(&cache->lock);
}

/* pso_cache_compile_begin if no write holds off compiles right now */
static bool
pso_cache_compile_try_begin(KKPsoCache *cache)
{
   pthread_mutex_lock(&cache->lock);
   const bool ok = !PSO_HOLD_OFF(cache);
   cache->compiling += ok;
   pthread_mutex_unlock(&cache->lock);
   return ok;
}

/* compiled: a pipeline state the serializer recorded for the next archive,
 * with its recipe (nil: it has none) */
static void
pso_cache_compile_end(KKPsoCache *cache, bool compiled, NSData *recipe)
{
   pthread_mutex_lock(&cache->lock);
   if (compiled) {
      cache->pending++;
      if (recipe)
         [cache->pending_recipes addObject:recipe];
      else
         cache->pending_incomplete = true;
   }
   /* The thread that wants the write (not this one, an application's)
    * waits for the last compile */
   if (--cache->compiling == 0)
      pthread_cond_broadcast(&cache->changed);
   pthread_mutex_unlock(&cache->lock);
}

/* Applications exiting without destroying their device */
static KKPsoCache *pso_compact_abandon(void);
static void pso_compact_quiet_check(KKPsoCache *cache);

static void
pso_cache_atexit(void)
{
   @autoreleasepool {
      /* The devices are closed (or never will be): little more time */
      if (p_atomic_read(&pso_quit_until))
         p_atomic_set(&pso_quit_until, os_time_get_nano() + PSO_EXIT_WAIT_MS * 1000000ull);
      pso_quit_begin();
      /* A compaction still running may hold the write gate: no flush then */
      NSArray *caches = pso_caches_all();
      /* All but the cache of a compaction still running, which may hold
       * its write gate */
      KKPsoCache *busy = pso_compact_abandon();
      for (KKPsoCache *cache in caches) {
         if (cache != busy)
            pso_cache_write_sync(cache, PSO_FLUSH_TIMEOUT_S);
      }
      /* Always, archives pending or not: nothing may be left for a retry,
       * and the disk cache's queue drops what it did not write yet at
       * exit, so whatever is not confirmed now gets its MSL stored */
      pso_msl_confirm(nil, true);
      pso_archive_log("exit");
   }
}

static void
pso_cache_register_atexit(void)
{
   atexit(pso_cache_atexit);
}

static bool
pso_archive_name_ok(NSString *name)
{
   return [name hasPrefix:@"pso-"] && [name hasSuffix:@".mtl4archive"];
}

/* Whether the archive was written by a compaction (its recipe file says so) */
static bool
pso_archive_is_generation(NSString *path)
{
   uint32_t head[4];
   int fd = open(pso_recipes_path(path).fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return false;
   const bool ok = read(fd, head, sizeof(head)) == sizeof(head) && memcmp(head, "KKR1", 4) == 0 &&
                   util_hash_crc32(head, 12) == head[3];
   close(fd);
   return ok && (head[1] & PSO_RECIPES_GENERATION);
}

/* What the start of an archive file says. Metal crashes on some garbage, a
 * zero-filled file for one (what a write not on disk yet at a power loss
 * can leave), but rejects a truncated archive. */
enum pso_header {
   PSO_HEADER_OK,
   /* Shorter than the magic, zero-filled at the start or cut off: deleted */
   PSO_HEADER_GARBAGE,
   /* Something else (unreadable, another format): never opened, deleted by
    * age and the byte budget like an archive */
   PSO_HEADER_UNKNOWN,
   /* Not there (any more) */
   PSO_HEADER_GONE,
   /* Could not be read now (EMFILE, EACCES, EIO): left alone entirely,
    * neither loaded nor counted, aged or deleted */
   PSO_HEADER_ERROR,
};

static enum pso_header
pso_archive_header(NSString *path)
{
   static const uint8_t magic[4] = {0xcb, 0xfe, 0xba, 0xbe};
   uint8_t head[4096];
   struct stat st;
   int fd = open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return errno == ENOENT ? PSO_HEADER_GONE : PSO_HEADER_ERROR;
   const ssize_t n = fstat(fd, &st) == 0 ? read(fd, head, sizeof(head)) : -1;
   close(fd);
   if (n < 0)
      return PSO_HEADER_ERROR;
   if (n < (ssize_t)sizeof(magic))
      return PSO_HEADER_GARBAGE;
   if (memcmp(head, magic, sizeof(magic)) == 0) {
      /* Big endian: the number of parts, then type, subtype, offset, size
       * and alignment of each. One that ends after the file was cut off (a
       * panic after the rename): Metal opens it and crashes at a lookup.
       * Anything else counts as good. */
      uint32_t word[1024];
      memcpy(word, head, n);
      const uint32_t parts = n >= 8 ? ntohl(word[1]) : 0;
      for (uint32_t i = 0; parts <= 64 && i < parts && 8 + 20 * (i + 1) <= n; i++) {
         if ((uint64_t)ntohl(word[4 + 5 * i]) + ntohl(word[5 + 5 * i]) > (uint64_t)st.st_size)
            return PSO_HEADER_GARBAGE;
      }
      return PSO_HEADER_OK;
   }
   for (ssize_t i = 0; i < n; i++) {
      if (head[i])
         return PSO_HEADER_UNKNOWN;
   }
   return PSO_HEADER_GARBAGE;
}

static bool
pso_archive_magic_ok(NSString *path)
{
   return pso_archive_header(path) == PSO_HEADER_OK;
}

/* The archive files of dir to load, the biggest first as they most likely
 * hold a pipeline state. Beyond PSO_ARCHIVE_MAX_BYTES the oldest are
 * deleted; the number of files is not limited (small deltas hold what the
 * last boots compiled), many only set pso_compaction_wanted. */
/* <archive>.rejected: Metal rejected the archive (twice) in some load; its
 * mtime is the first rejection */
static NSString *
pso_rejected_path(NSString *archive_path)
{
   return [archive_path stringByAppendingString:@".rejected"];
}

/* *retry: archives Metal rejected before, to try again; they stay out of
 * the byte budget and the pins, and go 7 days after the first rejection
 * (not by their own age: the big generation is old) */
static NSArray *
pso_archive_paths(NSString *dir, bool *vanished, NSArray **retry, bool *wanted)
{
   NSMutableArray *rejected = [NSMutableArray array];
   *retry = rejected;
   NSFileManager *fm = [NSFileManager defaultManager];
   NSMutableArray *files = [NSMutableArray array];
   NSDate *stale = [NSDate dateWithTimeIntervalSinceNow:-PSO_ARCHIVE_STALE_S];
   for (NSString *name in [fm contentsOfDirectoryAtPath:dir error:nil]) {
      NSString *path = [dir stringByAppendingPathComponent:name];
      if ([name hasPrefix:@"pso-"] && [name hasSuffix:@".mtl4archive.rejected"]) {
         /* A marker whose archive is gone */
         NSString *archive = [path stringByDeletingPathExtension];
         if (access(archive.fileSystemRepresentation, F_OK) != 0 && errno == ENOENT)
            unlink(path.fileSystemRepresentation);
         continue;
      }
      /* .bad files of older drivers (archives Metal rejected) */
      if ([name hasPrefix:@"pso-"] && [name hasSuffix:@".mtl4archive.bad"]) {
         NSDate *mtime = [[fm attributesOfItemAtPath:path error:nil] fileModificationDate];
         if (mtime && [mtime compare:stale] == NSOrderedAscending)
            unlink(path.fileSystemRepresentation);
         continue;
      }
      if (!pso_archive_name_ok(name))
         continue;
      /* Loaded last, expired by the load (pso_archive_open_marked) */
      if (access(pso_rejected_path(path).fileSystemRepresentation, F_OK) == 0) {
         [rejected addObject:path];
         continue;
      }
      NSDictionary *attrs = [fm attributesOfItemAtPath:path error:nil];
      /* Before retention picks what to keep: garbage must not be the newest
       * archive that stays while valid ones go */
      const enum pso_header header = attrs ? pso_archive_header(path) : PSO_HEADER_GONE;
      if (header == PSO_HEADER_GONE) {
         *vanished = true;
         continue;
      }
      if (header == PSO_HEADER_ERROR) {
         fprintf(stderr, "Skipping pipeline archive %s for now: %s\n", path.fileSystemRepresentation,
                 strerror(errno));
         continue;
      }
      if (header != PSO_HEADER_OK) {
         fprintf(stderr, "%s pipeline archive %s: bad header or cut off\n",
                 header == PSO_HEADER_GARBAGE ? "Dropping" : "Skipping", path.fileSystemRepresentation);
         if (unlikely(kk_pipe_log_enabled))
            pso_log.unreadable++;
         if (header == PSO_HEADER_GARBAGE || [attrs.fileModificationDate compare:stale] == NSOrderedAscending) {
            unlink(path.fileSystemRepresentation);
            unlink(pso_recipes_path(path).fileSystemRepresentation);
            continue;
         }
      }
      /* pso-<ns>-<pid>-<seq>-e<entries>.mtl4archive, -1 for older names;
       * only the kkarchive lines need it */
      int entries = -1;
      if (unlikely(kk_pipe_log_enabled)) {
         NSRange e = [name rangeOfString:@"-e" options:NSBackwardsSearch];
         if (e.location != NSNotFound)
            entries = [[name substringFromIndex:NSMaxRange(e)] intValue];
      }
      [files addObject:@{
         @"path" : path,
         @"size" : @(attrs.fileSize),
         @"mtime" : attrs.fileModificationDate,
         @"entries" : @(entries),
         @"generation" : @(header == PSO_HEADER_OK && pso_archive_is_generation(path)),
         @"unknown" : @(header != PSO_HEADER_OK),
      }];
   }

   [files sortUsingDescriptors:@[ [NSSortDescriptor sortDescriptorWithKey:@"mtime" ascending:YES] ]];
   uint64_t bytes = 0;
   for (NSDictionary *file in files)
      bytes += [file[@"size"] unsignedLongLongValue];
   NSDate *young = [NSDate dateWithTimeIntervalSinceNow:-PSO_ARCHIVE_MIN_AGE_S];
   /* The newest archive and every compacted generation always stay, even
    * beyond the byte budget: an old archive that alone exceeds it would
    * else leave none at all, and new deltas would push out a generation
    * holding everything else. A partial exit-time compaction leaves the
    * big generation out and writes a small one, so being the newest is no
    * sign of covering the others; a generation goes only as a covered
    * source of a verified compaction. */
   NSUInteger newest = NSNotFound;
   for (NSUInteger i = 0; i < files.count; i++) {
      if (![files[i][@"unknown"] boolValue])
         newest = i;
   }
   NSMutableArray *dropped = [NSMutableArray array];
   for (NSUInteger i = 0; i < files.count && bytes > PSO_ARCHIVE_MAX_BYTES &&
                          [files[i][@"mtime"] compare:young] == NSOrderedAscending;
        i++) {
      if (i == newest || [files[i][@"generation"] boolValue])
         continue;
      bytes -= [files[i][@"size"] unsignedLongLongValue];
      [dropped addObject:files[i]];
   }
   [files removeObjectsInArray:dropped];
   /* Unknown files count against the budget, but are never loaded */
   NSMutableArray *unknown = [NSMutableArray array];
   for (NSDictionary *file in files) {
      if ([file[@"unknown"] boolValue])
         [unknown addObject:file];
   }
   [files removeObjectsInArray:unknown];
   [files sortUsingDescriptors:@[ [NSSortDescriptor sortDescriptorWithKey:@"size" ascending:NO] ]];
   unsigned large = 0;
   for (NSDictionary *file in files)
      large += pso_archive_large([file[@"size"] unsignedLongLongValue]);
   *wanted = files.count - large > PSO_ARCHIVE_COMPACT_FILES || large > PSO_COMPACT_LARGE_FILES ||
             pso_dir_has_unres(dir);
   pso_compaction_wanted = *wanted;

   for (NSDictionary *file in dropped) {
      unlink([file[@"path"] fileSystemRepresentation]);
      unlink(pso_recipes_path(file[@"path"]).fileSystemRepresentation);
      unlink([[file[@"path"] stringByAppendingString:@".unres"] fileSystemRepresentation]);
   }
   if (unlikely(kk_pipe_log_enabled)) {
      const uint64_t now = kk_stats_mono_ns();
      for (NSDictionary *file in dropped) {
         const int entries = [file[@"entries"] intValue];
         pso_log.evicted++;
         pso_log.evicted_bytes += [file[@"size"] unsignedLongLongValue];
         pso_log.evicted_entries += MAX2(entries, 0);
         fprintf(stderr, "kkarchive_evicted mono_ns=%llu bytes=%llu entries=%d age_s=%.0f reason=bytes\n",
                 (unsigned long long)now, [file[@"size"] unsignedLongLongValue], entries,
                 -[file[@"mtime"] timeIntervalSinceNow]);
      }
      for (NSDictionary *file in files) {
         const int entries = [file[@"entries"] intValue];
         pso_log.bytes += [file[@"size"] unsignedLongLongValue];
         pso_log.entries += MAX2(entries, 0);
         pso_log.unknown += entries < 0;
      }
   }
   kk_stat_add(KK_STAT_PSO_ARCHIVE_DROPPED, dropped.count);
   return [files valueForKey:@"path"];
}

/* Files next to the archives besides pso-*.mtl4archive and their .kkr:
 *    lib-<key>.msl  MSL of libraries recipes name that are not in the
 *                   library binary cache (the precompiled libkk shaders)
 *    index          "kkindex 1", "gen <name>" and "drop <name>" lines: the
 *                   generation the last compaction committed and the
 *                   archives it replaced that may still exist
 *    compact.lock   flock(2)ed by a compaction and by index cleanups
 *    compact.failed mtime: the last failed compaction (backoff)
 *    use.lock       flock(2)ed shared for the lifetime of every cache of
 *                   the dir, its mtime set when one is created: a
 *                   namespace dir is only removed for age under an
 *                   exclusive lock (kk_remove_unused_namespaces)
 */
static int
pso_compact_lock(NSString *dir, bool wait)
{
   int fd = open([dir stringByAppendingPathComponent:@"compact.lock"].fileSystemRepresentation,
                 O_RDWR | O_CREAT | O_CLOEXEC, 0644);
   if (fd >= 0 && flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)) != 0) {
      close(fd);
      fd = -1;
   }
   return fd;
}

static void
pso_compact_unlock(int fd)
{
   flock(fd, LOCK_UN);
   close(fd);
}

static bool
pso_index_write(NSString *dir, NSString *gen, NSArray *drops)
{
   NSMutableString *text = [NSMutableString stringWithFormat:@"kkindex 1\ngen %@\n", gen];
   for (NSString *name in drops)
      [text appendFormat:@"drop %@\n", name];
   return pso_write_file([dir stringByAppendingPathComponent:@"index"], [text dataUsingEncoding:NSUTF8StringEncoding],
                         true);
}

/* Deletes the archives (and recipes) the index lists as replaced, and
 * recipe files without an archive older than an hour (a crash between
 * writing both). locked: compact.lock is held, else it is tried. */
static void
pso_index_cleanup(NSString *dir, bool locked)
{
   const int lock = locked ? -1 : pso_compact_lock(dir, false);
   if (!locked && lock < 0)
      return;

   NSString *index = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"index"]
                                               encoding:NSUTF8StringEncoding
                                                  error:nil];
   NSString *gen = nil;
   for (NSString *line in [index componentsSeparatedByString:@"\n"]) {
      if ([line hasPrefix:@"gen "])
         gen = [line substringFromIndex:4];
   }
   /* Drops only next to a generation that is there and looks like an
    * archive: anything else keeps everything */
   NSString *gen_path = gen && pso_archive_name_ok(gen) && ![gen containsString:@"/"]
                           ? [dir stringByAppendingPathComponent:gen]
                           : nil;
   struct stat gen_st;
   const bool gen_ok = gen_path && stat(gen_path.fileSystemRepresentation, &gen_st) == 0 && gen_st.st_size > 0 &&
                       pso_archive_magic_ok(gen_path);
   bool drops = false;
   for (NSString *line in gen_ok ? [index componentsSeparatedByString:@"\n"] : @[]) {
      if ([line hasPrefix:@"drop "]) {
         NSString *name = [line substringFromIndex:5];
         if (!pso_archive_name_ok(name) || [name containsString:@"/"])
            continue;
         NSString *path = [dir stringByAppendingPathComponent:name];
         /* The archive first: recipes without one are harmless */
         unlink(path.fileSystemRepresentation);
         unlink(pso_recipes_path(path).fileSystemRepresentation);
         drops = true;
      }
   }
   if (drops && gen)
      pso_index_write(dir, gen, @[]);

   NSFileManager *fm = [NSFileManager defaultManager];
   NSDate *cutoff = [NSDate dateWithTimeIntervalSinceNow:-3600];
   for (NSString *name in [fm contentsOfDirectoryAtPath:dir error:nil]) {
      if (![name hasPrefix:@"pso-"] || ![name hasSuffix:@".kkr"])
         continue;
      NSString *path = [dir stringByAppendingPathComponent:name];
      NSString *archive = [[path stringByDeletingPathExtension] stringByAppendingPathExtension:@"mtl4archive"];
      NSDate *mtime = [[fm attributesOfItemAtPath:path error:nil] fileModificationDate];
      if (access(archive.fileSystemRepresentation, F_OK) != 0 && mtime &&
          [mtime compare:cutoff] == NSOrderedAscending)
         unlink(path.fileSystemRepresentation);
   }

   if (!locked)
      pso_compact_unlock(lock);
}

/* compact.lock for marker changes: *lock is -1 (not tried yet), -2 (held
 * by the caller), -3 (busy: skip this time) or the descriptor taken here */
static bool
pso_marker_lock(NSString *dir, int *lock)
{
   if (*lock == -1) {
      *lock = pso_compact_lock(dir, false);
      if (*lock < 0)
         *lock = -3;
   }
   return *lock >= 0 || *lock == -2;
}

static void
pso_marker_unlock(int lock)
{
   if (lock >= 0)
      pso_compact_unlock(lock);
}

/* The marker is there and older than the stale age */
static bool
pso_marker_old(NSString *marker)
{
   NSDate *mtime = [[[NSFileManager defaultManager] attributesOfItemAtPath:marker error:nil] fileModificationDate];
   return mtime && [mtime compare:[NSDate dateWithTimeIntervalSinceNow:-PSO_ARCHIVE_STALE_S]] == NSOrderedAscending;
}

/* Opens an archive for the load and the compaction alike. Metal reports
 * every failure the same way (MTLArchiveDomain 1), so a failure is tried
 * once more after 50 ms, unless Metal rejected it before (marked) and the
 * marker is younger than the stale age. On
 * success its marker goes; on a rejection of a readable archive it gets
 * one (the first rejection's time) or, with the marker 7 days old, the
 * archive, its recipes and the marker go. Marker changes need compact.lock
 * (lock, see pso_marker_lock; busy: left for a later process); *header:
 * PSO_HEADER_OK unless it could not be read (then nothing changes). */
static id<MTL4Archive>
pso_archive_open(id<MTLDevice> dev, NSString *path, NSString *dir, int *lock, enum pso_header *header)
{
   *header = pso_archive_header(path);
   if (*header != PSO_HEADER_OK)
      return nil;
   NSString *marker = pso_rejected_path(path);
   const bool marked = access(marker.fileSystemRepresentation, F_OK) == 0;
   NSError *error = nil;
   id<MTL4Archive> archive = [dev newArchiveWithURL:[NSURL fileURLWithPath:path] error:&error];
   /* A second attempt for a first rejection, and before an expiry deletes
    * the archive; other marked archives get one */
   if (archive == nil && (!marked || pso_marker_old(marker))) {
      usleep(50000);
      error = nil;
      archive = [dev newArchiveWithURL:[NSURL fileURLWithPath:path] error:&error];
   }
   if (archive == nil) {
      *header = pso_archive_header(path);
      if (*header != PSO_HEADER_OK)
         return nil;
   }

   if (archive) {
      if (marked && pso_marker_lock(dir, lock))
         unlink(marker.fileSystemRepresentation);
      return [archive autorelease];
   }

   /* Rejected, but readable: kept and skipped, the reason may be transient
    * (file descriptors, memory pressure mid-load) */
   if (!marked) {
      fprintf(stderr, "Skipping pipeline archive Metal rejected %s: %s\n", path.fileSystemRepresentation,
              [error.localizedDescription UTF8String]);
      const int fd = open(marker.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
      if (fd >= 0)
         close(fd);
      return nil;
   }
   /* Re-checked under the lock: another process may have loaded it */
   if (pso_marker_old(marker) && pso_marker_lock(dir, lock) && pso_marker_old(marker)) {
      fprintf(stderr, "Dropping pipeline archive %s: rejected by Metal for 7 days\n", path.fileSystemRepresentation);
      unlink(path.fileSystemRepresentation);
      unlink(pso_recipes_path(path).fileSystemRepresentation);
      unlink(marker.fileSystemRepresentation);
   }
   return nil;
}

/* dir/use.lock, shared-locked and touched, or -1. An expiry holding it
 * exclusively may remove dir meanwhile (even between the mkdir and the
 * open): then the lock is on a removed file and dir is created again. */
static int
pso_use_lock(const char *dir)
{
   char path[PATH_MAX];
   snprintf(path, sizeof(path), "%s/use.lock", dir);
   for (unsigned i = 0; i < 3; i++) {
      mkdir(dir, 0755);
      const int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
      if (fd < 0 && errno == ENOENT)
         continue;
      if (fd < 0)
         return -1;
      struct stat held, now;
      if (flock(fd, LOCK_SH) == 0 && fstat(fd, &held) == 0 && stat(path, &now) == 0 &&
          held.st_dev == now.st_dev && held.st_ino == now.st_ino) {
         futimens(fd, NULL);
         return fd;
      }
      close(fd);
   }
   return -1;
}

mtl_pso_cache *
mtl_pso_cache_acquire(mtl_device *device, const char *dir, unsigned interval_s)
{
   static pthread_once_t atexit_once = PTHREAD_ONCE_INIT;
   pthread_once(&atexit_once, pso_cache_register_atexit);

   pthread_mutex_lock(&pso_acquire_lock);
   pthread_mutex_lock(&pso_cache_lock);
   if (pso_caches == nil)
      pso_caches = [NSMutableArray new];
   for (KKPsoCache *cache in pso_caches) {
      if (mtl_pso_cache_in_dir((mtl_pso_cache *)cache, dir)) {
         cache->refs++;
         pthread_mutex_unlock(&pso_cache_lock);
         pthread_mutex_unlock(&pso_acquire_lock);
         return (mtl_pso_cache *)cache;
      }
   }
   pthread_mutex_unlock(&pso_cache_lock);

   KKPsoCache *created = nil;
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      MTL4PipelineDataSetSerializerDescriptor *sdesc =
         [[MTL4PipelineDataSetSerializerDescriptor new] autorelease];
      /* With CaptureDescriptors as well no archive can be written */
      sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
      id<MTL4PipelineDataSetSerializer> serializer = [dev newPipelineDataSetSerializerWithDescriptor:sdesc];
      if (serializer == nil) {
         pthread_mutex_unlock(&pso_acquire_lock);
         return NULL;
      }
      /* Before loading: the dir is not expired under it. Without that
       * protection no cache (the device runs uncached) */
      const int use_fd = pso_use_lock(dir);
      if (use_fd < 0) {
         static bool warned;
         if (!p_atomic_xchg(&warned, true))
            fprintf(stderr, "KK: cannot lock %s/use.lock, no pipeline archives\n", dir);
         [serializer release];
         pthread_mutex_unlock(&pso_acquire_lock);
         return NULL;
      }

      const uint64_t load_t0 = kk_stat_time_begin();
      NSString *ns_dir = [NSString stringWithUTF8String:dir];
      /* Archives a crashed or killed compaction replaced */
      pso_index_cleanup(ns_dir, false);
      NSMutableArray *archives = [NSMutableArray array];
      NSMutableArray *paths = [NSMutableArray array];
      NSMutableSet *seen = [NSMutableSet set];
      bool vanished = false;
      NSArray *retry = nil;
      int marker_lock = -1;
      bool wanted = false;
      NSArray *list = pso_archive_paths(ns_dir, &vanished, &retry, &wanted);
      list = [list arrayByAddingObjectsFromArray:retry];
      /* Without compact.lock (a compaction holds it for seconds): another
       * process may commit a generation and delete its sources while this
       * one loads them. Its generation is in place before it deletes them,
       * so when a listed archive is gone, the archives not seen yet are
       * loaded too. */
      for (unsigned round = 0;; round++) {
         for (NSString *path in list) {
            [seen addObject:path];
            enum pso_header header;
            id<MTL4Archive> archive = pso_archive_open(dev, path, ns_dir, &marker_lock, &header);
            if (header == PSO_HEADER_GONE) {
               vanished = true;
               continue;
            }
            if (header != PSO_HEADER_OK) {
               fprintf(stderr, "Skipping pipeline archive %s for now: not readable\n", path.fileSystemRepresentation);
               continue;
            }
            if (archive == nil) {
               if (unlikely(kk_pipe_log_enabled))
                  pso_log.unreadable++;
               continue;
            }
            [archives addObject:archive];
            [paths addObject:path];
         }
         /* Four relists at most */
         if (!vanished || round == 4)
            break;
         vanished = false;
         NSMutableArray *more = [NSMutableArray array];
         for (NSString *name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:ns_dir error:nil]) {
            NSString *path = [ns_dir stringByAppendingPathComponent:name];
            if (pso_archive_name_ok(name) && ![seen containsObject:path])
               [more addObject:path];
         }
         if (unlikely(kk_pipe_log_enabled))
            fprintf(stderr, "kkarchive event=relist mono_ns=%llu new=%u\n", (unsigned long long)kk_stats_mono_ns(),
                    (unsigned)more.count);
         list = more;
      }
      pso_marker_unlock(marker_lock);
      kk_stat_add(KK_STAT_PSO_ARCHIVE_FILES, archives.count);
      if (unlikely(kk_stats_enabled))
         kk_stat_add(KK_STAT_PSO_ARCHIVE_LOAD_NS, os_time_get_nano() - load_t0);
      if (unlikely(kk_pipe_log_enabled)) {
         pso_log.files = archives.count;
         pso_archive_log("load");
      }

      /* Quiet periods count from here */
      p_atomic_set(&pso_last_compile_ns, os_time_get_nano());

      KKPsoCache *cache = [KKPsoCache new];
      cache->dir = [ns_dir retain];
      cache->refs = 1;
      cache->use_fd = use_fd;
      cache->compaction_wanted = wanted;
      cache->created_ns = os_time_get_nano();
      cache->archives = [archives copy];
      cache->paths = [paths copy];
      cache->pending_recipes = [NSMutableArray new];
      cache->serializer = serializer;
      if (debug_get_bool_option("MESA_KK_PSO_RECORDER", true)) {
         cache->plain = [dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:nil];
         if (cache->plain) {
            cache->record_queue = dispatch_queue_create_with_target(
               "kk.pso.record", DISPATCH_QUEUE_SERIAL, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
            cache->record_group = dispatch_group_create();
         }
      }
      pthread_mutex_init(&cache->lock, NULL);
      pthread_mutex_init(&cache->acct_lock, NULL);
      pthread_cond_init(&cache->changed, NULL);

      /* Harnesses kill processes, so do not wait for the device to go away.
       * The handler block holds a reference until the timer is released. */
      cache->timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
      const uint64_t interval_ns = (uint64_t)interval_s * NSEC_PER_SEC;
      dispatch_source_set_timer(cache->timer, dispatch_time(DISPATCH_TIME_NOW, interval_ns), interval_ns,
                                NSEC_PER_SEC);
      dispatch_source_set_event_handler(cache->timer, ^{
         pso_cache_request_write(cache);
         pso_msl_confirm(cache->dir, false);
         pso_compact_quiet_check(cache);
      });
      dispatch_resume(cache->timer);

      pthread_mutex_lock(&pso_cache_lock);
      [pso_caches addObject:cache];
      pthread_mutex_unlock(&pso_cache_lock);
      [cache release];
      created = cache;
   }
   pthread_mutex_unlock(&pso_acquire_lock);
   return (mtl_pso_cache *)created;
}

mtl_pso_cache *
mtl_pso_cache_ref(mtl_pso_cache *handle)
{
   pthread_mutex_lock(&pso_cache_lock);
   ((KKPsoCache *)handle)->refs++;
   pthread_mutex_unlock(&pso_cache_lock);
   return handle;
}

bool
mtl_pso_cache_in_dir(mtl_pso_cache *handle, const char *dir)
{
   KKPsoCache *cache = (KKPsoCache *)handle;
   /* Like for like: cache->dir was made from such a string too
    * (fileSystemRepresentation may differ from it, e.g. normalized) */
   if (cache == nil)
      return false;
   @autoreleasepool {
      return [cache->dir isEqualToString:[NSString stringWithUTF8String:dir]];
   }
}

void
mtl_pso_cache_flush(mtl_pso_cache *handle)
{
   KKPsoCache *cache = (KKPsoCache *)handle;
   if (cache)
      pso_cache_write_sync(cache, PSO_FLUSH_TIMEOUT_S);
}

void
mtl_pso_cache_release(mtl_pso_cache *handle)
{
   KKPsoCache *cache = nil;
   pthread_mutex_lock(&pso_cache_lock);
   KKPsoCache *mine = (KKPsoCache *)handle;
   if (mine && --mine->refs == 0) {
      /* The list's reference becomes this one */
      cache = [mine retain];
      [pso_caches removeObject:mine];
   }
   pthread_mutex_unlock(&pso_cache_lock);
   if (cache == nil)
      return;

   pthread_mutex_lock(&cache->lock);
   cache->releasing = true;
   pthread_cond_broadcast(&cache->changed);
   pthread_mutex_unlock(&cache->lock);

   /* The cancel handler runs once a running event handler returned */
   dispatch_semaphore_t cancelled = dispatch_semaphore_create(0);
   dispatch_source_set_cancel_handler(cache->timer, ^{
      dispatch_semaphore_signal(cancelled);
   });
   dispatch_source_cancel(cache->timer);
   /* The handler may be in an archive write, or start one. exit() must not
    * tear Metal down under it, so it is waited for, with our priority, until
    * the quit's deadline; but PSO_EXIT_WAIT_MS at least, as that may be past
    * already. A longer one is left alone, and the cache then stays for it,
    * with our reference. */
   const uint64_t until = MAX2(p_atomic_read(&pso_quit_until), os_time_get_nano() + PSO_EXIT_WAIT_MS * 1000000ull);
   pthread_override_t lent = NULL;
   bool ended = false;
   while (!ended && os_time_get_nano() < until) {
      if (!lent) {
         pthread_mutex_lock(&cache->lock);
         if (cache->writer_on)
            lent = pso_lend_priority(cache->writer);
         pthread_mutex_unlock(&cache->lock);
      }
      ended = dispatch_semaphore_wait(cancelled, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC)) == 0;
   }
   pso_lend_priority_end(lent);
   if (!ended) {
      fprintf(stderr, "kk: a pipeline archive write did not end in time, not waited for\n");
      return;
   }
   dispatch_release(cancelled);
   dispatch_release(cache->timer);

   /* The replays queued so far first, then no more are admitted (a backlog
    * that outlives the timeout is dropped: its pipeline states compile
    * again in the next process), then the last write, which waits for the
    * replay that runs */
   if (cache->record_group)
      dispatch_group_wait(cache->record_group,
                          dispatch_time(DISPATCH_TIME_NOW, PSO_FLUSH_TIMEOUT_S * (int64_t)NSEC_PER_SEC));
   pthread_mutex_lock(&cache->lock);
   cache->released = true;
   pthread_mutex_unlock(&cache->lock);
   pso_cache_write_sync(cache, PSO_FLUSH_TIMEOUT_S);
   if (cache->use_fd >= 0)
      close(cache->use_fd);
   cache->use_fd = -1;
   [cache release];
}

/* Options for compiling a pipeline state the loaded archives do not hold:
 * with them as lookupArchives the compiler takes the binaries of the stages
 * it finds there and compiles only the others (a new fragment shader with a
 * known vertex shader costs the fragment stage alone). nil without
 * archives.
 *
 * Hits are still found by asking each archive directly, not by compiling
 * through lookupArchives: that is as fast, but the recording compiler would
 * record every hit into the serializer, so every boot would write all the
 * pipeline states it used into a new archive again (hundreds of MB for a
 * game). A direct lookup records nothing and tells a hit from a miss
 * exactly, which a lookupArchives create does not. */
static MTL4CompilerTaskOptions *
pso_cache_task_options(KKPsoCache *cache, NSArray *archives)
{
   if (cache == nil || archives.count == 0)
      return nil;
   MTL4CompilerTaskOptions *opts = [[MTL4CompilerTaskOptions new] autorelease];
   opts.lookupArchives = archives;
   return opts;
}

/* The loaded archives (autoreleased) and optionally their paths */
static NSArray *
pso_cache_archives(KKPsoCache *cache, NSArray **paths)
{
   pthread_mutex_lock(&cache->lock);
   NSArray *archives = [[cache->archives retain] autorelease];
   if (paths)
      *paths = [[cache->paths retain] autorelease];
   pthread_mutex_unlock(&cache->lock);
   return archives;
}

/* Creates a pipeline state on comp */
typedef id (^pso_compile_block)(id<MTL4Compiler> comp, MTL4PipelineDescriptor *desc, MTL4CompilerTaskOptions *opts,
                                NSError **error);

/* MESA_KK_PSO_RECORDER: the pipeline state of desc compiled on cache->plain;
 * queues its replay on comp, the recording compiler, so the serializer has
 * it for the next archive. compile captures nothing (it runs later). */
static void pso_cache_taint(KKPsoCache *cache, const char *why);

static void
pso_cache_record(KKPsoCache *cache, id<MTL4Compiler> comp, MTL4PipelineDescriptor *desc, pso_compile_block compile,
                 NSArray *archives)
{
   /* A tainted serializer is never written again: nothing to replay for */
   pthread_mutex_lock(&cache->lock);
   const bool tainted = cache->tainted;
   pthread_mutex_unlock(&cache->lock);
   if (tainted)
      return;
   /* The caller may change or free its descriptor */
   MTL4PipelineDescriptor *copy = [desc copy];
   dispatch_group_async(cache->record_group, cache->record_queue, ^{
      @autoreleasepool {
         /* pso_cache_compile_begin, unless the cache closed for its last
          * write (mtl_pso_cache_release): nothing would write this one any
          * more. Decided with the admission, under the gate's lock. */
         pthread_mutex_lock(&cache->lock);
         pso_cache_gate_wait_locked(cache);
         const bool released = cache->released || cache->tainted;
         if (!released)
            cache->compiling++;
         pthread_mutex_unlock(&cache->lock);
         if (released) {
            [copy release];
            return;
         }
         const uint64_t t0 = os_time_get_nano();
         id replay = compile(comp, copy, pso_cache_task_options(cache, archives), nil);
         const uint64_t ns = os_time_get_nano() - t0;
         /* The same descriptor compiled on plain: a failed replay is taken
          * for the service (conservatively, whatever the error), and the
          * serializer watched it */
         if (replay == nil)
            pso_cache_taint(cache, "a replay for the archive failed");
         pso_cache_compile_end(cache, replay != nil, replay ? pso_recipe_new(cache->dir, copy) : nil);
         /* The serializer has its binaries; the application holds the
          * pipeline state plain compiled */
         [replay release];
         if (unlikely(kk_pipe_log_enabled)) {
            /* The queue is serial: the only writer */
            p_atomic_inc(&pso_log.replays);
            p_atomic_add(&pso_log.replay_ns, ns);
            if (ns > pso_log.replay_max_ns)
               p_atomic_set(&pso_log.replay_max_ns, ns);
            if (ns > 20000000ull)
               p_atomic_inc(&pso_log.replays_slow);
            if (replay == nil)
               p_atomic_inc(&pso_log.replays_failed);
         }
      }
      [copy release];
   });
}

/* MESA_KK_PSO_HALVES: with stage stubs on a render pipeline descriptor
 * (mtl_render_pipeline_descriptor_set_stage_stubs) and compile slots to
 * spare right now (compile_slot_try_acquire), compiles (vertex, fragment
 * stub) on a GCD worker and (vertex stub, fragment) here, on the plain
 * compiler. The stage binaries stay in Metal's cache, the two pipeline
 * states are dropped. The caller holds a slot; in a burst nothing happens
 * and the stages compile one after the other as without (cold OoT scene
 * entry: halves for every pipeline with a free slot made the waits 1.4 s
 * longer). Both have the deadline and the lent priority of every compile;
 * one given up leaves its stage to the whole compile. True when the halves
 * ran. */
static bool
pso_cache_compile_halves(KKPsoCache *cache, MTL4PipelineDescriptor *desc, pso_compile_block compile,
                         MTL4CompilerTaskOptions *opts)
{
   NSArray *stubs = objc_getAssociatedObject(desc, &mtl_stage_stubs_assoc);
   if (stubs == nil || ![desc isKindOfClass:[MTL4RenderPipelineDescriptor class]])
      return false;
   if (!compile_slot_try_acquire())
      return false;

   MTL4RenderPipelineDescriptor *vertex_half = [desc copy];
   vertex_half.fragmentFunctionDescriptor = stubs[1];
   MTL4RenderPipelineDescriptor *fragment_half = [[desc copy] autorelease];
   fragment_half.vertexFunctionDescriptor = stubs[0];

   id<MTL4Compiler> plain = cache->plain;
   const pthread_t builder = pthread_self();
   const uint64_t *const stop_mark = compile_stop_mark;
   dispatch_group_t group = dispatch_group_create();
   dispatch_group_async(group, dispatch_get_global_queue(qos_class_self(), 0), ^{
      @autoreleasepool {
         compile_stop_mark = stop_mark;
         [mtl_compile_deadline(^id(NSError **e) { return compile(plain, vertex_half, opts, e); }, NULL,
                               builder) release];
         compile_stop_mark = NULL;
      }
      [vertex_half release];
      compile_slot_release();
   });
   /* The whole compile decides whether the pipeline timed out */
   const bool timed_out = mtl_timed_out;
   [mtl_compile_deadline(^id(NSError **e) { return compile(plain, fragment_half, opts, e); }, NULL,
                         builder) release];
   mtl_timed_out = timed_out;
   dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
   dispatch_release(group);
   return true;
}

/* mtl_pso_cache_set_warm_up of this thread */
static __thread bool pso_warm_up;

static void
pso_cache_taint(KKPsoCache *cache, const char *why)
{
   if (cache == nil)
      return;
   pthread_mutex_lock(&cache->lock);
   const bool first = !cache->tainted;
   cache->tainted = true;
   pthread_mutex_unlock(&cache->lock);
   if (first)
      fprintf(stderr, "kkarchive: %s; no pipeline archive is written in this session\n", why);
}

/* The compiler for compiles of a tainted cache that has no plain one: made
 * once, without serializer; nil while the cache is not tainted. Retained
 * for the caller. */
static id<MTL4Compiler>
pso_cache_untainted(KKPsoCache *cache, id<MTL4Compiler> comp)
{
   pthread_mutex_lock(&cache->lock);
   id<MTL4Compiler> c = nil;
   if (cache->tainted) {
      if (cache->untainted == nil) {
         MTL4CompilerDescriptor *d = [[MTL4CompilerDescriptor new] autorelease];
         cache->untainted = [comp.device newCompilerWithDescriptor:d error:nil];
      }
      c = [cache->untainted retain];
   }
   pthread_mutex_unlock(&cache->lock);
   return c;
}

/* compile(), again when MTLCompilerService was lost under it, after
 * MTL_LOST_RETRY_MS[]; sets mtl_interrupted when every attempt was lost */

static id
pso_compile_retry(pso_compile_block compile, id<MTL4Compiler> c, MTL4PipelineDescriptor *desc,
                  MTL4CompilerTaskOptions *opts, NSError **error, KKPsoCache *watched, bool *interrupted)
{
   /* Its own descriptor: the caller may change its one while a compile
    * given up at the deadline still reads it */
   MTL4PipelineDescriptor *own = [[desc copy] autorelease];
   id (^work)(NSError **) = ^id(NSError **err) {
      return compile(c, own, opts, err);
   };
   NSError *e = nil;
   id pipeline = mtl_compile_with_deadline(work, &e);
   bool lost = pipeline == nil && mtl_error_interrupted(e);
   *interrupted = lost;
   /* A serializer watched the compile cut off: tainted before waiting */
   if (lost && watched)
      pso_cache_taint(watched, "a compile on the recording compiler was interrupted");
   for (unsigned i = 0; lost && i < ARRAY_SIZE(MTL_LOST_RETRY_MS); i++) {
      mtl_lost_wait(MTL_LOST_RETRY_MS[i]);
      e = nil;
      pipeline = mtl_compile_with_deadline(work, &e);
      lost = pipeline == nil && mtl_error_interrupted(e);
   }
   if (*interrupted && pipeline == nil)
      mtl_interrupted = true;
   if (error)
      *error = e;
   return pipeline;
}

void
mtl_pso_cache_set_warm_up(bool warm_up)
{
   pso_warm_up = warm_up;
}

/* Pipeline state from one of the loaded archives (lookup), or compiled (and
 * then recorded by the serializer, unless it is a warm-up) */
static id
pso_cache_new(id<MTL4Compiler> comp, MTL4PipelineDescriptor *desc, id (^lookup)(id<MTL4Archive> archive),
              pso_compile_block compile, NSError **error)
{
   const uint64_t pipe_t0 = kk_pipe_time_begin();
   KKPsoCache *cache = pso_cache_for_compiler(comp);
   NSArray *archives = cache ? pso_cache_archives(cache, NULL) : nil;
   for (id<MTL4Archive> archive in archives) {
      id pipeline = lookup(archive);
      if (pipeline) {
         kk_stat_inc(KK_STAT_PSO_ARCHIVE_HITS);
         if (unlikely(kk_pipe_log_enabled))
            p_atomic_inc(&pso_log.hits);
         kk_pipe_log_pso(KK_PIPE_PSO_ARCHIVE_HIT, pipe_t0);
         [cache release];
         return pipeline;
      }
   }

   if (cache && cache->plain) {
      /* No write gate: the serializer does not see this compile */
      MTL4CompilerTaskOptions *opts = pso_cache_task_options(cache, archives);
      compile_slot_acquire();
      const uint64_t half_t0 = os_time_get_nano();
      const bool halves = pso_cache_compile_halves(cache, desc, compile, opts);
      const uint64_t link_t0 = os_time_get_nano();
      bool interrupted;
      id pipeline = pso_compile_retry(compile, cache->plain, desc, opts, error, nil, &interrupted);
      compile_slot_release();
      if (halves && unlikely(kk_pipe_log_enabled)) {
         const uint64_t link_ns = os_time_get_nano() - link_t0;
         kk_pipe_log_halves(link_t0 - half_t0, link_ns);
         p_atomic_inc(&pso_log.halves);
         p_atomic_add(&pso_log.half_ns, link_t0 - half_t0);
         p_atomic_add(&pso_log.half_link_ns, link_ns);
         if (link_ns > 20000000ull)
            p_atomic_inc(&pso_log.halves_slow);
      }
      if (pipeline && !pso_warm_up)
         pso_cache_record(cache, comp, desc, compile, archives);
      else if (pipeline && unlikely(kk_pipe_log_enabled))
         p_atomic_inc(&pso_log.warm_ups);
      kk_stat_inc(KK_STAT_PSO_ARCHIVE_MISSES);
      if (unlikely(kk_pipe_log_enabled))
         p_atomic_inc(&pso_log.misses);
      [cache release];
      kk_pipe_log_pso(KK_PIPE_PSO_ARCHIVE_MISS, pipe_t0);
      return pipeline;
   }

   /* A tainted cache's compiles go to a compiler no serializer watches */
   if (cache) {
      id<MTL4Compiler> c = pso_cache_untainted(cache, comp);
      if (c) {
         bool lost;
         compile_slot_acquire();
         id pipeline = pso_compile_retry(compile, c, desc, pso_cache_task_options(cache, archives), error, nil, &lost);
         compile_slot_release();
         [c release];
         kk_stat_inc(KK_STAT_PSO_ARCHIVE_MISSES);
         if (unlikely(kk_pipe_log_enabled))
            p_atomic_inc(&pso_log.misses);
         [cache release];
         kk_pipe_log_pso(KK_PIPE_PSO_ARCHIVE_MISS, pipe_t0);
         return pipeline;
      }
   }

   /* Neither wait may block the other's owner: a compile waiting for a slot
    * must not hold off archive writes (so it is not counted as compiling
    * yet), and one waiting for a write must not hold a slot library
    * compiles need. So wait for the write gate, take a slot, and start only
    * if the gate is still open, else give the slot back and wait again. */
   for (;;) {
      if (cache)
         pso_cache_gate_wait(cache);
      compile_slot_acquire();
      if (!cache || pso_cache_compile_try_begin(cache))
         break;
      compile_slot_release();
   }
   bool interrupted;
   MTL4CompilerTaskOptions *opts = pso_cache_task_options(cache, archives);
   id pipeline;
   if (cache) {
      /* One attempt on the recording compiler; when the service is lost
       * under it the cache is tainted, the write gate is let go, and the
       * attempts after the waits go to a compiler without serializer */
      NSError *e = nil;
      MTL4PipelineDescriptor *own = [[desc copy] autorelease];
      pipeline = mtl_compile_with_deadline(^id(NSError **err) { return compile(comp, own, opts, err); }, &e);
      /* Given up at the deadline: it goes on under the serializer, which
       * the write gate no longer holds off: tainted, no retry */
      if (pipeline == nil && mtl_error_given_up(e)) {
         pso_cache_taint(cache, "a compile on the recording compiler was given up at the deadline");
         pso_cache_compile_end(cache, false, nil);
         interrupted = true;
      } else {
         interrupted = pipeline == nil && mtl_error_interrupted(e);
      }
      if (interrupted && !mtl_error_given_up(e)) {
         pso_cache_taint(cache, "a compile on the recording compiler was interrupted");
         pso_cache_compile_end(cache, false, nil);
         id<MTL4Compiler> c = pso_cache_untainted(cache, comp);
         bool lost = c == nil;
         for (unsigned i = 0; c && i < ARRAY_SIZE(MTL_LOST_RETRY_MS); i++) {
            mtl_lost_wait(MTL_LOST_RETRY_MS[i]);
            e = nil;
            pipeline = mtl_compile_with_deadline(^id(NSError **err) { return compile(c, own, opts, err); }, &e);
            lost = pipeline == nil && mtl_error_interrupted(e);
            if (!lost)
               break;
         }
         [c release];
         if (lost)
            mtl_interrupted = true;
      }
      if (error)
         *error = e;
   } else {
      pipeline = pso_compile_retry(compile, comp, desc, opts, error, nil, &interrupted);
   }
   compile_slot_release();
   if (cache) {
      /* An interrupted compile ended its write-gate registration already */
      if (!interrupted)
         pso_cache_compile_end(cache, pipeline != nil, pipeline ? pso_recipe_new(cache->dir, desc) : nil);
      kk_stat_inc(KK_STAT_PSO_ARCHIVE_MISSES);
      if (unlikely(kk_pipe_log_enabled))
         p_atomic_inc(&pso_log.misses);
      [cache release];
   }
   kk_pipe_log_pso(cache ? KK_PIPE_PSO_ARCHIVE_MISS : KK_PIPE_PSO_CREATED, pipe_t0);
   return pipeline;
}

static id<MTLComputePipelineState>
mtl_pso_cache_new_compute(id<MTL4Compiler> comp, MTL4ComputePipelineDescriptor *desc, NSError **error)
{
   return pso_cache_new(
      comp, desc,
      ^id(id<MTL4Archive> archive) {
         return [archive newComputePipelineStateWithDescriptor:desc error:nil];
      },
      ^id(id<MTL4Compiler> c, MTL4PipelineDescriptor *d, MTL4CompilerTaskOptions *opts, NSError **err) {
         return [c newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                     compilerTaskOptions:opts
                                                   error:err];
      },
      error);
}

mtl_render_pipeline_state *
mtl_new_mesh_render_pipeline_specialized(mtl_compiler *compiler, mtl_render_pipeline_state *parent,
                                         const enum mtl_pixel_format *formats, const uint8_t *write_masks,
                                         uint32_t count, uint32_t sample_count)
{
   @autoreleasepool {
      /* Specialization needs only the specialized substate (the parent holds
       * the functions): no library is kept alive for children */
      MTL4MeshRenderPipelineDescriptor *desc = [[MTL4MeshRenderPipelineDescriptor new] autorelease];
      for (uint32_t i = 0; i < count; i++) {
         const uint8_t vk = write_masks[i];
         MTLColorWriteMask wm = MTLColorWriteMaskNone;
         if (vk & 1)
            wm |= MTLColorWriteMaskRed;
         if (vk & 2)
            wm |= MTLColorWriteMaskGreen;
         if (vk & 4)
            wm |= MTLColorWriteMaskBlue;
         if (vk & 8)
            wm |= MTLColorWriteMaskAlpha;
         desc.colorAttachments[i].pixelFormat = (MTLPixelFormat)formats[i];
         desc.colorAttachments[i].writeMask = wm;
         desc.colorAttachments[i].blendingState = MTL4BlendStateDisabled;
      }
      if (sample_count)
         desc.rasterSampleCount = sample_count;

      /* On the plain compiler (MESA_KK_PSO_RECORDER), which no serializer
       * watches; without one on the recording compiler, then under the
       * archive write gate like a compile there (a serializer being written
       * must not see a pipeline state being made) */
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      KKPsoCache *cache = pso_cache_for_compiler(comp);
      const bool gated = cache && !cache->plain;
      if (gated) {
         do
            pso_cache_gate_wait(cache);
         while (!pso_cache_compile_try_begin(cache));
      }
      id<MTL4Compiler> target = cache && cache->plain ? cache->plain : comp;
      NSError *error = nil;
      id<MTLRenderPipelineState> child =
         [target newRenderPipelineStateBySpecializationWithDescriptor:desc
                                                             pipeline:(id<MTLRenderPipelineState>)parent
                                                                error:&error];
      /* As pso_compile_retry, without the slot (not taken here); on the
       * recording compiler the cache is tainted, its gate let go and the
       * attempts after the waits go to a compiler without serializer */
      const bool lost = child == nil && mtl_error_interrupted(error);
      id<MTL4Compiler> retry_target = [target retain];
      if (gated) {
         if (lost) {
            pso_cache_taint(cache, "a specialization on the recording compiler was interrupted");
            id<MTL4Compiler> c = pso_cache_untainted(cache, comp);
            if (c) {
               [retry_target release];
               retry_target = c;
            }
         }
         pso_cache_compile_end(cache, false, nil);
      }
      for (unsigned i = 0; child == nil && mtl_error_interrupted(error) && i < ARRAY_SIZE(MTL_LOST_RETRY_MS); i++) {
         usleep(MTL_LOST_RETRY_MS[i] * 1000);
         error = nil;
         child = [retry_target newRenderPipelineStateBySpecializationWithDescriptor:desc
                                                                           pipeline:(id<MTLRenderPipelineState>)parent
                                                                              error:&error];
      }
      [retry_target release];
      if (lost && child == nil)
         mtl_interrupted = true;
      [cache release];
      if (child == nil)
         fprintf(stderr, "Failed to specialize MTLRenderPipelineState: %s\n", [error.localizedDescription UTF8String]);
      return child;
   }
}

static id<MTLRenderPipelineState>
mtl_pso_cache_new_render(id<MTL4Compiler> comp, MTL4PipelineDescriptor *desc, NSError **error)
{
   return pso_cache_new(
      comp, desc,
      ^id(id<MTL4Archive> archive) {
         return [archive newRenderPipelineStateWithDescriptor:desc error:nil];
      },
      ^id(id<MTL4Compiler> c, MTL4PipelineDescriptor *d, MTL4CompilerTaskOptions *opts, NSError **err) {
         return [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:opts error:err];
      },
      error);
}

/* Compaction: merges the archives into one new, immutable generation.
 *
 *  1. Under compact.lock (other processes skip), snapshot the archives. Those
 *     with a valid recipe file are sources; the others (no or broken recipes:
 *     older drivers, crashes) are never touched.
 *  2. Replay every source recipe the sources hold (checked by a direct
 *     lookup first: a compaction never compiles) through a recording compiler
 *     with the sources as lookupArchives, which costs ~0.1 ms per pipeline
 *     state and is captured completely by the serializer. On macOS 27 that is
 *     a compiler with a serializer of its own; with KK_WORKAROUND_11 (macOS
 *     26: one compiler per process) the shared compiler, whose serializer
 *     then records nothing for the next delta: writes wait, and what the
 *     normal path compiles meanwhile goes into the generation with its
 *     recipes.
 *  3. Write the candidate to a .tmp, fsync, and look every candidate up in it
 *     alone. Only verified recipes go into its recipe file (fsynced, renamed
 *     first), then the archive is renamed into place: the commit.
 *  4. Write the index (the generation and the sources it covers), delete the
 *     covered sources, write the index again without them. A source is
 *     covered when its recipes are complete, all of them are verified and it
 *     did not change since the snapshot; anything newer than the snapshot is
 *     not a source.
 *
 * A crash before the commit leaves .tmp files (removed after an hour), one
 * after it duplicates (the next compaction or the index cleanup at the next
 * load deletes them). A failure (disk full, Metal errors) deletes what was
 * written and backs off for PSO_COMPACT_BACKOFF_S, as do a compaction that
 * would replace no archive (its recipes name libraries no longer found) and
 * one that crashed the process (compact.failed is written before it starts). */
#define PSO_COMPACT_BACKOFF_S 3600
/* Compactions that find an archive unresolvable before it is salvaged */
#define PSO_SALVAGE_ATTEMPTS 3
#define PSO_COMPACT_EXIT_MS   2000
/* The serializer writes about 30 MB/s (M5, macOS 27: 5 MB in 170 ms); an
 * exit-time compaction whose write would not fit its budget does not start */
#define PSO_COMPACT_WRITE_BYTES_PER_MS (25ull << 10)

struct pso_compact_stats {
   unsigned files, sources, pinned, recipes, replayed, verified, missing, unresolved, children, failed, normal,
      dropped, budget_streak, partial;
   /* Archives left out before the replay: a recipe names a library no
    * cache holds (pso_recipes_resolvable); and those that take part with
    * their resolvable recipes only (salvage) */
   unsigned unresolved_sources, salvaged;
   uint64_t dropped_bytes, gen_bytes;
};

struct pso_compact_job {
   KKPsoCache *cache;
   id<MTLDevice> dev;
   /* The compiler recording into cache->serializer (KK_WORKAROUND_11), nil
    * for one of its own */
   id<MTL4Compiler> shared;
   mtl_library_resolver resolve;
   void *ctx;
   bool force;
   const char *mode;
   /* os_time_get_nano() to stop at, 0: none */
   uint64_t deadline_ns;
   /* Largest allowed estimated peak memory (twice the sources), 0: none */
   uint64_t max_peak_bytes;
   /* Quiet period: stops (yield) as soon as a compile starts, or when one
    * of its own finds no free slot */
   bool yield, slot_yield;
   /* May merge large archives */
   bool large_ok;
   uint32_t compiles_started;
};

static struct {
   pthread_mutex_t lock;
   /* Broadcast when running or in_write is cleared */
   pthread_cond_t idle;
   bool running, cancel;
   /* The running compaction writes an archive, which cannot be stopped */
   bool in_write;
   /* The running compaction goes through the shared compiler */
   bool shared;
   /* A compaction of this process committed */
   bool done;
   /* ctx of the running compaction's resolver, and its cache (no
    * reference: the job holds one) */
   void *owner;
   KKPsoCache *cache;
   /* The thread that runs it, while on_thread */
   pthread_t thread;
   bool on_thread;
   /* Held around resolver calls; ctx_valid is cleared when the owner goes
    * away while the compaction still runs */
   pthread_mutex_t resolve_lock;
   bool ctx_valid;
} pso_compact = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, .resolve_lock = PTHREAD_MUTEX_INITIALIZER};


#define PSO_COMPACT_QUIET_RETRIES 5


static void
pso_compact_set_in_write(bool in_write)
{
   pthread_mutex_lock(&pso_compact.lock);
   pso_compact.in_write = in_write;
   pthread_cond_broadcast(&pso_compact.idle);
   pthread_mutex_unlock(&pso_compact.lock);
}

static bool
pso_compact_cancelled(void)
{
   return p_atomic_read(&pso_compact.cancel);
}

static bool pso_compact_yielded(const struct pso_compact_job *job);

/* Starts the archive write unless cancelled, both under pso_compact.lock:
 * a cancel (atexit, vkDestroyDevice) either stops the write or sees
 * in_write and waits for it */
static bool
pso_compact_enter_write(const struct pso_compact_job *job)
{
   pthread_mutex_lock(&pso_compact.lock);
   /* A compile starting now counts before or after this check, never
    * between it and the write (lock order: pso_compact.lock, then
    * compile_slots.lock; compile_slot_acquire takes only the latter) */
   if (job->yield)
      pthread_mutex_lock(&compile_slots.lock);
   const bool ok = !pso_compact_cancelled() && !pso_compact_yielded(job);
   if (ok)
      pso_compact.in_write = true;
   if (job->yield)
      pthread_mutex_unlock(&compile_slots.lock);
   pthread_mutex_unlock(&pso_compact.lock);
   return ok;
}

static bool
pso_compact_yielded(const struct pso_compact_job *job)
{
   return job->yield && (job->slot_yield || p_atomic_read(&pso_compiles_started) != job->compiles_started);
}

static bool
pso_compact_stopped(const struct pso_compact_job *job)
{
   return p_atomic_read(&pso_compact.cancel) || pso_compact_yielded(job) ||
          (job->deadline_ns && os_time_get_nano() > job->deadline_ns);
}

static const char *
pso_compact_stop_reason(const struct pso_compact_job *job)
{
   return p_atomic_read(&pso_compact.cancel) ? "cancel" : pso_compact_yielded(job) ? "yield" : "budget";
}

/* The pipeline state of desc from archive alone (autoreleased), or nil */
static id
pso_lookup(id<MTL4Archive> archive, MTL4PipelineDescriptor *desc)
{
   id pso = [desc isKindOfClass:[MTL4ComputePipelineDescriptor class]]
               ? (id)[archive newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc error:nil]
               : (id)[archive newRenderPipelineStateWithDescriptor:desc error:nil];
   return [pso autorelease];
}

/* An archive a compaction found unresolvable (<archive>.unres): compactions
 * run for it whatever the archive count, so it is salvaged
 * (PSO_SALVAGE_ATTEMPTS) even in a directory of few archives */
static bool
pso_dir_has_unres(NSString *dir)
{
   bool any = false;
   for (NSString *name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
      if (![name hasSuffix:@".unres"])
         continue;
      /* One whose archive is gone (evicted, dropped by an index cleanup)
       * asks for nothing any more */
      NSString *marker = [dir stringByAppendingPathComponent:name];
      if (access([marker stringByDeletingPathExtension].fileSystemRepresentation, F_OK) == 0)
         any = true;
      else
         unlink(marker.fileSystemRepresentation);
   }
   return any;
}

/* The archives of dir, *large: how many of them are large */
static unsigned
pso_archive_count(NSString *dir, unsigned *large)
{
   /* Not those Metal rejected: compacting cannot reduce them */
   unsigned count = 0;
   *large = 0;
   for (NSString *name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
      NSString *path = [dir stringByAppendingPathComponent:name];
      struct stat st;
      if (!pso_archive_name_ok(name) || access(pso_rejected_path(path).fileSystemRepresentation, F_OK) == 0 ||
          stat(path.fileSystemRepresentation, &st) != 0)
         continue;
      count++;
      *large += pso_archive_large(st.st_size);
   }
   return count;
}

/* Whether a compaction has something to merge: too many small archives or,
 * with large_ok, too many large ones */
static bool
pso_compaction_due(NSString *dir, bool large_ok)
{
   unsigned large;
   const unsigned count = pso_archive_count(dir, &large);
   return count - large > PSO_ARCHIVE_COMPACT_FILES || (large_ok && large > PSO_COMPACT_LARGE_FILES) ||
          pso_dir_has_unres(dir);
}

/* The library of a key: from the library binary cache through the resolver,
 * else compiled from lib-<key>.msl */
static id
pso_compact_library(struct pso_compact_job *job, id<MTL4Compiler> comp, NSMutableDictionary *libs, NSData *key)
{
   id lib = libs[key];
   if (lib)
      return lib == [NSNull null] ? nil : lib;

   pthread_mutex_lock(&pso_compact.resolve_lock);
   lib = job->resolve && pso_compact.ctx_valid ? [(id)job->resolve(job->ctx, key.bytes) autorelease] : nil;
   pthread_mutex_unlock(&pso_compact.resolve_lock);
   if (lib == nil) {
      NSString *text = [NSString stringWithContentsOfFile:pso_msl_path(job->cache->dir, key)
                                                 encoding:NSUTF8StringEncoding
                                                    error:nil];
      const NSRange nl = text ? [text rangeOfString:@"\n"] : NSMakeRange(NSNotFound, 0);
      unsigned version, math, fp;
      if (nl.location != NSNotFound &&
          sscanf([text substringToIndex:nl.location].UTF8String, "kkmsl 1 %u %u %u", &version, &math, &fp) == 3) {
         const char *src = [text substringFromIndex:NSMaxRange(nl)].UTF8String;
         uint8_t check[32];
         mtl_library_key(src, version, math, fp, check);
         if (memcmp(check, key.bytes, sizeof(check)) == 0) {
            pso_compact_slot_try = job->yield;
            pso_compact_slot_missed = false;
            lib = [(id)mtl_new_library((mtl_compiler *)comp, src, version, math, fp) autorelease];
            pso_compact_slot_try = false;
            /* Not remembered as missing: the compaction yields */
            if (pso_compact_slot_missed) {
               job->slot_yield = true;
               return nil;
            }
         }
      }
   }
   libs[key] = lib ? lib : [NSNull null];
   return lib;
}

/* A capture that does not become a generation. Through the shared
 * compiler it also holds what the normal path compiled during the
 * compaction, so a valid one is kept as a plain delta with the recipes of
 * everything in it; one of its own compiler only duplicates the sources. */
static const char *
pso_compact_drop_capture(struct pso_compact_job *job, const struct pso_compact_stats *st, NSString *tmp,
                         bool valid, NSArray *recipes, bool complete, const char *result)
{
   /* compact.lock is held. Only for what the normal path compiled: the
    * replayed rest duplicates the sources. Its full size reserved at the
    * check, until committed. */
   KKPsoCache *cache = job->cache;
   struct stat tmp_st;
   uint64_t reserved = 0;
   if (job->shared && valid && st->normal > 0 && stat(tmp.fileSystemRepresentation, &tmp_st) == 0) {
      pthread_mutex_lock(&cache->acct_lock);
      const uint64_t usable = pso_dir_usable_bytes(cache->dir);
      if (usable + cache->committing_bytes + (uint64_t)tmp_st.st_size <= PSO_ARCHIVE_HARD_BYTES) {
         reserved = tmp_st.st_size;
         cache->committing_bytes += reserved;
      }
      pthread_mutex_unlock(&cache->acct_lock);
   }
   if (reserved) {
      NSString *path = pso_archive_new_path(cache->dir, (uint32_t)recipes.count);
      NSString *path_tmp = [path stringByAppendingString:@".tmp"];
      if (rename(tmp.fileSystemRepresentation, path_tmp.fileSystemRepresentation) == 0) {
         pso_cache_commit(cache, path, (uint32_t)recipes.count, recipes, complete, reserved);
         if (unlikely(kk_pipe_log_enabled))
            fprintf(stderr, "kkarchive event=compact_capture_kept mono_ns=%llu result=%s entries=%u\n",
                    (unsigned long long)kk_stats_mono_ns(), result, (unsigned)recipes.count);
         return result;
      }
      pso_acct_release(cache, reserved);
   }
   unlink(tmp.fileSystemRepresentation);
   return result;
}

/* cand_recipes: the recipes replayed; *captured: the serializer was written */
static const char *
pso_compact_replay_run(struct pso_compact_job *job, struct pso_compact_stats *st, id<MTL4Compiler> comp,
                       id<MTL4PipelineDataSetSerializer> serializer, NSArray *sources, NSArray *source_archives,
                       NSDictionary *recipes, NSDictionary *origin, NSMutableArray *cand_recipes, bool *captured)
{
   KKPsoCache *cache = job->cache;
   NSString *dir = cache->dir;
   id<MTLDevice> dev = job->dev;
   NSFileManager *fm = [NSFileManager defaultManager];
   const bool shared = job->shared != nil;
   NSMutableDictionary *libs = [NSMutableDictionary dictionary];
   id (^library)(NSData *) = ^id(NSData *key) {
      return pso_compact_library(job, comp, libs, key);
   };

   MTL4CompilerTaskOptions *opts = [[MTL4CompilerTaskOptions new] autorelease];
   opts.lookupArchives = source_archives;

   /* What the generation is to hold, and children, which no archive holds
    * but its recipe file keeps */
   NSMutableArray *children = [NSMutableArray array];
   /* A tainted shared serializer is never written: no replays into it */
   if (shared) {
      pthread_mutex_lock(&cache->lock);
      const bool tainted = cache->tainted;
      pthread_mutex_unlock(&cache->lock);
      if (tainted)
         return "fail:tainted";
   }
   for (NSData *rid in recipes) {
      if (pso_compact_stopped(job))
         return pso_compact_stop_reason(job);
      @autoreleasepool {
         NSData *recipe = recipes[rid];
         if (pso_recipe_kind(recipe) == PSO_RECIPE_CHILD) {
            st->children++;
            [children addObject:recipe];
            continue;
         }
         bool unresolved = false;
         MTL4PipelineDescriptor *desc = pso_recipe_descriptor(recipe, library, &unresolved);
         if (desc == nil) {
            if (unresolved)
               st->unresolved++;
            else
               st->failed++;
            continue;
         }
         const NSUInteger first = [origin[rid] unsignedIntegerValue];
         bool held = pso_lookup(source_archives[first], desc) != nil;
         for (NSUInteger i = 0; !held && i < source_archives.count; i++)
            held = i != first && pso_lookup(source_archives[i], desc) != nil;
         if (!held) {
            st->missing++;
            continue;
         }

         if (shared)
            pso_cache_compile_begin(cache);
         NSError *e = nil;
         id pso = [desc isKindOfClass:[MTL4ComputePipelineDescriptor class]]
                     ? (id)[comp newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                                   compilerTaskOptions:opts
                                                                 error:&e]
                     : (id)[comp newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:opts error:&e];
         if (shared)
            pso_cache_compile_end(cache, false, nil);
         if (pso == nil) {
            st->failed++;
            /* The serializer watched a replay cut off by a lost service:
             * its capture is not written (the shared one: nothing more) */
            if (mtl_error_interrupted(e)) {
               if (shared)
                  pso_cache_taint(cache, "a compaction replay was interrupted");
               return "fail:interrupted";
            }
            continue;
         }
         [pso release];
         [cand_recipes addObject:recipe];
      }
   }
   st->replayed = cand_recipes.count;
   /* Recipes none of which replays (libraries gone, descriptors changed)
    * back off like a failure */
   if (cand_recipes.count == 0)
      return recipes.count > st->children ? "uncovered" : "none";
   /* A generation that would replace nothing only adds a file (through the
    * shared compiler it may also hold what the normal path compiled
    * meanwhile, so that one is written anyway) */
   if (!shared) {
      NSMutableSet *ids = [NSMutableSet set];
      for (NSData *recipe in cand_recipes)
         [ids addObject:pso_recipe_id(recipe)];
      bool any = false;
      for (NSDictionary *src in sources) {
         bool covered = [src[@"complete"] boolValue];
         for (NSData *rid in src[@"ids"]) {
            if (!covered)
               break;
            covered = [ids containsObject:rid] || pso_recipe_kind(recipes[rid]) == PSO_RECIPE_CHILD;
         }
         any = any || covered;
      }
      /* Backs off like a failure: it stays so until the libraries or
       * pipeline states come back */
      if (!any)
         return "uncovered";
   }
   if (pso_compact_stopped(job))
      return pso_compact_stop_reason(job);
   uint64_t bytes = 0;
   for (NSDictionary *src in sources)
      bytes += [src[@"size"] unsignedLongLongValue];
   if (job->deadline_ns && os_time_get_nano() + bytes / PSO_COMPACT_WRITE_BYTES_PER_MS * 1000000ull > job->deadline_ns)
      return "budget";

   /* The serializer holds the binaries until it wrote them; the libraries
    * of the replay need not stay around meanwhile. The verification creates
    * the descriptors again. */
   [libs removeAllObjects];

   /* Capture */
   NSString *tmp =
      [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"pso-compact-%d.mtl4archive.tmp", getpid()]];
   NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
   unlink(tmp.fileSystemRepresentation);
   bool complete = true;
   BOOL ok;
   if (shared) {
      pthread_mutex_lock(&cache->lock);
      const bool tainted = cache->tainted;
      pthread_mutex_unlock(&cache->lock);
      if (tainted)
         return "fail:tainted";
   }
   if (!pso_compact_enter_write(job))
      return pso_compact_stop_reason(job);
   if (shared) {
      /* Like a normal write: nothing may compile while the serializer writes */
      pthread_mutex_lock(&cache->lock);
      cache->compact_write = true;
      while (cache->writing || cache->compiling > 0)
         pthread_cond_wait(&cache->changed, &cache->lock);
      cache->compact_write = false;
      /* A compile drained just now may have tainted it */
      if (cache->tainted) {
         cache->compacting = false;
         pthread_cond_broadcast(&cache->changed);
         pthread_mutex_unlock(&cache->lock);
         pso_compact_set_in_write(false);
         return "fail:tainted";
      }
      cache->writing = true;
      NSMutableArray *normal = cache->pending_recipes;
      complete = !cache->pending_incomplete && normal.count == cache->pending;
      st->normal = cache->pending;
      cache->pending = 0;
      cache->pending_recipes = [NSMutableArray new];
      cache->pending_incomplete = false;
      /* The generation takes what a wanted write would have written */
      cache->write_wanted = false;
      pthread_mutex_unlock(&cache->lock);

      ok = [cache->serializer serializeAsArchiveAndFlushToURL:tmp_url error:nil];
      pso_compact_set_in_write(false);
      *captured = true;

      pthread_mutex_lock(&cache->lock);
      cache->writing = false;
      cache->compacting = false;
      pthread_cond_broadcast(&cache->changed);
      pthread_mutex_unlock(&cache->lock);
      /* Writes wanted during the capture */
      pso_cache_request_write(cache);

      /* What the normal path compiled meanwhile is in this archive now */
      [cand_recipes addObjectsFromArray:normal];
      [normal release];
   } else {
      ok = [serializer serializeAsArchiveAndFlushToURL:tmp_url error:nil];
      pso_compact_set_in_write(false);
   }
   if (!ok || !pso_fsync_path(tmp)) {
      unlink(tmp.fileSystemRepresentation);
      return "fail:write";
   }

   /* Validation, against the new archive alone */
   id<MTL4Archive> gen = pso_archive_magic_ok(tmp) ? [[dev newArchiveWithURL:tmp_url error:nil] autorelease] : nil;
   NSMutableArray *verified = [NSMutableArray array];
   NSMutableSet *verified_ids = [NSMutableSet set];
   for (NSUInteger i = 0; gen && i < cand_recipes.count; i++) {
      if (pso_compact_cancelled())
         return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, complete, "cancel");
      @autoreleasepool {
         NSData *rid = pso_recipe_id(cand_recipes[i]);
         bool unresolved = false;
         MTL4PipelineDescriptor *desc =
            [verified_ids containsObject:rid] ? nil : pso_recipe_descriptor(cand_recipes[i], library, &unresolved);
         if (desc && pso_lookup(gen, desc)) {
            [verified addObject:cand_recipes[i]];
            [verified_ids addObject:rid];
         }
      }
   }
   st->verified = verified.count;
   /* Of what a kept capture would hold */
   const bool capture_complete = complete;
   complete = complete && verified.count == [NSSet setWithArray:cand_recipes].count;
   if (verified.count == 0)
      return pso_compact_drop_capture(job, st, tmp, gen != nil, cand_recipes, capture_complete, "fail:validate");

   if (pso_compact_cancelled())
      return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, capture_complete, "cancel");

   /* Covered sources: those the generation replaces. It is committed only
    * when it replaces some and does not take more space than they do */
   NSMutableArray *drops = [NSMutableArray array];
   uint64_t drop_bytes = 0;
   for (NSDictionary *src in sources) {
      if (![src[@"complete"] boolValue])
         continue;
      bool covered = true;
      for (NSData *rid in src[@"ids"]) {
         if (![verified_ids containsObject:rid] && pso_recipe_kind(recipes[rid]) != PSO_RECIPE_CHILD) {
            covered = false;
            break;
         }
      }
      if (covered) {
         [drops addObject:src];
         drop_bytes += [src[@"size"] unsignedLongLongValue];
      }
   }
   struct stat gen_st;
   const uint64_t gen_size = stat(tmp.fileSystemRepresentation, &gen_st) == 0 ? gen_st.st_size : UINT64_MAX;
   /* Through the shared compiler it also holds what the normal path
    * compiled meanwhile, which would take as much space as a delta; only
    * the replayed share counts against the sources */
   const uint64_t replayed_size =
      gen_size == UINT64_MAX || cand_recipes.count == 0
         ? gen_size
         : (uint64_t)((double)gen_size * st->replayed / cand_recipes.count);
   /* A little slack when it merges several (archive overhead varies); the
    * hard limit on the full size below bounds the growth */
   const uint64_t slack = drops.count >= 2 ? MAX2(4ull << 20, drop_bytes / 50) : 0;
   if (drops.count == 0 || replayed_size > drop_bytes + slack)
      return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, capture_complete, "nogain");
   /* The hard limit on the full size: the generation either takes no more
    * than the sources it replaces, or the usable archives after it stay
    * within the limit (compact.lock is held). Its net growth stays
    * reserved until the sources are gone (until then the scan sees both:
    * counted twice, briefly). */
   const uint64_t growth = gen_size > drop_bytes ? gen_size - drop_bytes : 0;
   pthread_mutex_lock(&cache->acct_lock);
   const bool fits =
      growth == 0 || pso_dir_usable_bytes(dir) + cache->committing_bytes + growth <= PSO_ARCHIVE_HARD_BYTES;
   if (fits)
      cache->committing_bytes += growth;
   pthread_mutex_unlock(&cache->acct_lock);
   if (!fits)
      return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, capture_complete, "full");

   /* Commit */
   NSString *path = pso_archive_new_path(dir, (uint32_t)verified.count);
   NSString *recipes_path = pso_recipes_path(path);
   [verified addObjectsFromArray:children];
   if (!pso_recipes_write(recipes_path, verified,
                          PSO_RECIPES_GENERATION | (complete ? PSO_RECIPES_COMPLETE : 0), true)) {
      pso_acct_release(cache, growth);
      return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, capture_complete, "fail:write");
   }
   /* Under acct_lock, like every rename that changes what a scan counts;
    * the growth stays reserved until the sources are gone */
   pthread_mutex_lock(&cache->acct_lock);
   const bool renamed = renamex_np(tmp.fileSystemRepresentation, path.fileSystemRepresentation, RENAME_EXCL) == 0;
   pthread_mutex_unlock(&cache->acct_lock);
   if (!renamed) {
      unlink(recipes_path.fileSystemRepresentation);
      pso_acct_release(cache, growth);
      return pso_compact_drop_capture(job, st, tmp, true, cand_recipes, capture_complete, "fail:commit");
   }
   st->gen_bytes = [[fm attributesOfItemAtPath:path error:nil] fileSize];
   /* Nothing is deleted before the generation's name is on the storage; it
    * stays, its sources too, and the next compaction merges both */
   if (!pso_fsync_path(dir)) {
      pso_acct_release(cache, growth);
      return "fail:sync";
   }

   /* Unchanged since the snapshot */
   for (NSDictionary *src in [[drops copy] autorelease]) {
      NSDictionary *attrs = [fm attributesOfItemAtPath:src[@"path"] error:nil];
      if (!attrs || ![attrs.fileModificationDate isEqualToDate:src[@"mtime"]])
         [drops removeObject:src];
   }
   NSString *gen_name = path.lastPathComponent;
   const bool indexed =
      drops.count && pso_index_write(dir, gen_name, [drops valueForKeyPath:@"path.lastPathComponent"]);
   /* The unlinks and the end of the reservation together: a scan sees the
    * sources or what replaced them, never neither */
   pthread_mutex_lock(&cache->acct_lock);
   for (NSDictionary *src in indexed ? drops : @[]) {
      unlink([src[@"path"] fileSystemRepresentation]);
      unlink(pso_recipes_path(src[@"path"]).fileSystemRepresentation);
      unlink([[src[@"path"] stringByAppendingString:@".unres"] fileSystemRepresentation]);
      st->dropped++;
      st->dropped_bytes += [src[@"size"] unsignedLongLongValue];
   }
   cache->committing_bytes -= MIN2(cache->committing_bytes, growth);
   pthread_mutex_unlock(&cache->acct_lock);
   if (indexed)
      pso_index_write(dir, gen_name, @[]);

   /* This process keeps looking up in the archives it loaded: Metal reads an
    * archive whole into memory (MKW: a 286 MB generation next to the sources
    * the session's pipelines keep alive). The next process loads the
    * generation instead. Cost: a pipeline only a delta written after this
    * process started holds is not found through the generation here (one
    * compile more). This process compacts this cache once (compact_done);
    * one after a non-ok result takes the generation from the directory. */
   return "ok";
}

static const char *
pso_compact_replay(struct pso_compact_job *job, struct pso_compact_stats *st, id<MTL4Compiler> comp,
                   id<MTL4PipelineDataSetSerializer> serializer, NSArray *sources, NSArray *source_archives,
                   NSDictionary *recipes, NSDictionary *origin)
{
   NSMutableArray *replayed = [NSMutableArray array];
   bool captured = false;
   const char *result = pso_compact_replay_run(job, st, comp, serializer, sources, source_archives, recipes, origin,
                                               replayed, &captured);
   /* Stopped before writing the shared serializer: what the replay recorded
    * goes into the next delta, with its recipes so that delta stays
    * complete */
   if (job->shared && !captured && replayed.count) {
      KKPsoCache *cache = job->cache;
      pthread_mutex_lock(&cache->lock);
      [cache->pending_recipes addObjectsFromArray:replayed];
      cache->pending += replayed.count;
      pthread_mutex_unlock(&cache->lock);
   }
   return result;
}

/* With compact.lock held */
/* False when a recipe of list names a library key known() does not find
 * (*missing: such key fields). Reads only the 'f' fields' keys (no
 * descriptor, no library load); a malformed recipe counts as resolvable,
 * the replay rejects it. resolvable (optional) gets the recipes without an
 * unknown key, children included. */
static bool
pso_recipes_resolvable(NSArray *list, bool (^known)(NSData *key), unsigned *missing,
                       NSMutableArray *resolvable)
{
   *missing = 0;
   for (NSData *recipe in list) {
      const int kind = pso_recipe_kind(recipe);
      if (kind == 0 || kind == PSO_RECIPE_CHILD) {
         [resolvable addObject:recipe];
         continue;
      }
      const unsigned missing_before = *missing;
      const uint8_t *p = (const uint8_t *)recipe.bytes + 4, *end = (const uint8_t *)recipe.bytes + recipe.length;
      while (end - p >= 2) {
         const char type = p[0];
         const size_t name_len = p[1];
         if ((size_t)(end - p) < 2 + name_len)
            break;
         p += 2 + name_len;
         size_t skip;
         if (type == 'n') {
            skip = 8;
         } else if (type == 's') {
            skip = 24;
         } else if (type == 'f' || type == 'b') {
            const size_t at = type == 'f' ? 32 : 0;
            if ((size_t)(end - p) < at + 2)
               break;
            uint16_t len;
            memcpy(&len, p + at, 2);
            skip = at + 2 + len;
            if ((size_t)(end - p) < skip)
               break;
            if (type == 'f' && !known([NSData dataWithBytesNoCopy:(void *)p length:32 freeWhenDone:NO]))
               (*missing)++;
         } else {
            break;
         }
         if ((size_t)(end - p) < skip)
            break;
         p += skip;
      }
      if (*missing == missing_before)
         [resolvable addObject:recipe];
   }
   return *missing == 0;
}

static const char *
pso_compact_locked(struct pso_compact_job *job, struct pso_compact_stats *st)
{
   KKPsoCache *cache = job->cache;
   NSString *dir = cache->dir;
   id<MTLDevice> dev = job->dev;
   NSFileManager *fm = [NSFileManager defaultManager];

   pso_index_cleanup(dir, true);

   NSMutableArray *names = [NSMutableArray array];
   for (NSString *name in [fm contentsOfDirectoryAtPath:dir error:nil]) {
      if (pso_archive_name_ok(name))
         [names addObject:name];
   }
   st->files = names.count;
   unsigned large;
   const unsigned small = pso_archive_count(dir, &large) - large;
   /* Rare: a larger piece of large archives */
   bool rare = !job->force && job->large_ok && large > PSO_COMPACT_LARGE_FILES;
   /* Too few archives to merge: here only for a pending .unres */
   const bool unres_only = !job->force && !rare && small <= PSO_ARCHIVE_COMPACT_FILES;
   if (unres_only && !pso_dir_has_unres(dir))
      return "none";

   /* Whether the replay can find a library key, without reading or loading
    * anything: its lib-<key>.msl (a stat) or its binary in the library
    * binary cache (the check the MSL confirmation uses: an index lookup or a
    * stat). Unknown counts as unresolvable. An archive with a recipe whose
    * library is in neither is never covered, so never dropped: left out
    * here instead of after a replay, serialize and verification of
    * everything (MKW: 348 such recipes, 19 s and a 192 MB Metal write per
    * boot, for "nogain"). A library only this process holds (its binary
    * still queued) leaves its archive for the next compaction. */
   NSMutableDictionary *key_known = [NSMutableDictionary dictionary];
   bool (^known)(NSData *) = ^bool(NSData *key) {
      NSNumber *k = key_known[key];
      if (k)
         return k.boolValue;
      NSData *copy = [NSData dataWithBytes:key.bytes length:key.length];
      bool ok = access(pso_msl_path(dir, copy).fileSystemRepresentation, F_OK) == 0;
      if (!ok) {
         /* No check (no library binary cache, MESA_KK_BINCACHE=0): nothing
          * is known missing, nothing is left out or salvaged */
         pthread_mutex_lock(&pso_binary_check_lock);
         ok = !pso_binary_check || pso_binary_check(pso_binary_check_ctx, copy.bytes);
         pthread_mutex_unlock(&pso_binary_check_lock);
      }
      key_known[copy] = @(ok);
      return ok;
   };

   if (pso_compact_stopped(job))
      return pso_compact_stop_reason(job);

   /* Snapshot */
   NSArray *loaded_paths = nil;
   NSArray *loaded = pso_cache_archives(cache, &loaded_paths);
   NSMutableArray *candidates = [NSMutableArray array];
   uint64_t candidate_bytes = 0;
   for (NSString *name in names) {
      NSString *path = [dir stringByAppendingPathComponent:name];
      NSDictionary *attrs = [fm attributesOfItemAtPath:path error:nil];
      if (pso_compact_stopped(job))
         return pso_compact_stop_reason(job);
      uint32_t flags = 0;
      NSArray *list = attrs ? pso_recipes_read(pso_recipes_path(path), &flags) : nil;
      unsigned missing_keys = 0;
      bool salvaged = false;
      NSMutableArray *resolvable = [NSMutableArray array];
      /* How many compactions found this archive unresolvable (<archive>.unres) */
      NSString *unres_path = [path stringByAppendingString:@".unres"];
      if (list && !pso_recipes_resolvable(list, known, &missing_keys, resolvable)) {
         /* Salvage: a key still unknown after PSO_SALVAGE_ATTEMPTS
          * compactions names a library no session created since (every
          * library a session creates stores its binary), so the pipeline
          * states that need it were not served either. The archive then
          * takes part with its other recipes only and is dropped like any
          * source once those are in the generation: its live entries move
          * there, the dead ones go with it (one compile should they ever
          * come back). */
         NSString *seen_text = [NSString stringWithContentsOfFile:unres_path
                                                         encoding:NSUTF8StringEncoding
                                                            error:nil];
         /* One count per process (a session may compact at load, in a quiet
          * period and at the exit); compact.lock is held */
         static NSMutableSet *counted;
         if (counted == nil)
            counted = [NSMutableSet new];
         const bool count = ![counted containsObject:path];
         [counted addObject:path];
         const unsigned seen = (unsigned)seen_text.intValue + (count ? 1 : 0);
         if (count)
            [[NSString stringWithFormat:@"%u\n", seen] writeToFile:unres_path
                                                        atomically:YES
                                                          encoding:NSUTF8StringEncoding
                                                             error:nil];
         const bool salvage = seen >= PSO_SALVAGE_ATTEMPTS;
         if (unlikely(kk_pipe_log_enabled))
            fprintf(stderr,
                    "kkarchive event=%s mono_ns=%llu archive=%s recipes=%u resolvable=%u keys=%u seen=%u\n",
                    salvage ? "compact_salvage" : "compact_unresolved", (unsigned long long)kk_stats_mono_ns(),
                    name.UTF8String, (unsigned)list.count, (unsigned)resolvable.count, missing_keys, seen);
         if (!salvage) {
            st->unresolved_sources++;
            continue;
         }
         salvaged = true;
         list = resolvable;
      } else if (list && access(unres_path.fileSystemRepresentation, F_OK) == 0) {
         unlink(unres_path.fileSystemRepresentation);
      }
      id<MTL4Archive> archive = nil;
      if (list) {
         const NSUInteger i = [loaded_paths indexOfObject:path];
         if (i != NSNotFound) {
            archive = loaded[i];
         } else {
            /* compact.lock is held */
            int lock = -2;
            enum pso_header header;
            archive = pso_archive_open(dev, path, dir, &lock, &header);
         }
      }
      if (archive == nil) {
         st->pinned++;
         continue;
      }
      [candidates addObject:@{
         @"path" : path,
         @"attrs" : attrs,
         @"list" : list,
         @"flags" : @(flags),
         @"archive" : archive,
         @"salvage" : @(salvaged),
      }];
      candidate_bytes += attrs.fileSize;
      st->salvaged += salvaged;
   }
   /* Here only to count the unresolvable archives (the preflight did): no
    * replay or serialize until one is salvaged (a counting boot rewrote a
    * 256 MB generation for nothing) */
   if (unres_only && st->salvaged == 0)
      return st->unresolved_sources ? "unresolved" : "none";

   /* A compaction with a deadline (the exit) may spend half the time left
    * on the archive write: the replay and verification take the rest, else
    * the check before the write refuses it after the replay (and through
    * the shared compiler the replayed pipeline states end up in one more
    * delta, every exit). A quiet-period one takes a piece
    * (PSO_COMPACT_PIECE_BYTES, rare: PSO_COMPACT_LARGE_PIECE_BYTES): its
    * write cannot be stopped, and an exit meanwhile waits for it (all of a
    * game's archives, 850 MB with one delta of 816 MB, held an exit up for
    * 44 s). A forced one (MESA_KK_COMPACT=force, not at the exit) writes
    * everything. Both merge the small archives and leave the large ones to
    * the rare piece, which merges only those. When the archives are more
    * than fits, the oldest ones that fit are merged, skipping any that do
    * not. An archive that fits only alone is left out and the rest picked
    * again, so the result is stuck only when no two archives fit together;
    * a rare piece that is stuck makes way for a normal one. */
   const int64_t left_ms =
      job->deadline_ns ? ((int64_t)job->deadline_ns - (int64_t)os_time_get_nano()) / 1000000 : 0;
   NSArray *all = candidates;
   for (;;) {
      if (!job->force) {
         candidates = [NSMutableArray array];
         candidate_bytes = 0;
         for (NSDictionary *c in all) {
            const uint64_t size = [c[@"attrs"] fileSize];
            const bool is_large = pso_archive_large(size);
            if (rare ? !is_large : is_large && ![c[@"salvage"] boolValue])
               continue;
            [candidates addObject:c];
            candidate_bytes += size;
         }
      }
      const uint64_t fit = job->deadline_ns ? (left_ms > 0 ? (uint64_t)left_ms / 2 * PSO_COMPACT_WRITE_BYTES_PER_MS : 0)
                           : job->force     ? UINT64_MAX
                           : rare           ? PSO_COMPACT_LARGE_PIECE_BYTES
                                            : PSO_COMPACT_PIECE_BYTES;
      if (candidate_bytes <= fit)
         break;
      NSArray *by_age = [candidates sortedArrayUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
         return [[a[@"attrs"] fileModificationDate] compare:[b[@"attrs"] fileModificationDate]];
      }];
      NSMutableArray *picked = [NSMutableArray array];
      NSMutableSet *alone = [NSMutableSet set];
      /* A salvage candidate is worth a generation alone: kept as a
       * singleton */
      bool (^lone_salvage)(NSArray *) = ^bool(NSArray *list) {
         return list.count == 1 && [list[0][@"salvage"] boolValue];
      };
      do {
         /* One that fits only alone (no other one fits with it): without it */
         if (picked.count == 1)
            [alone addObject:picked[0][@"path"]];
         [picked removeAllObjects];
         uint64_t bytes = 0;
         for (NSDictionary *c in by_age) {
            const uint64_t size = [c[@"attrs"] fileSize];
            /* Incomplete recipes: it could never be dropped */
            if (!([c[@"flags"] unsignedIntValue] & PSO_RECIPES_COMPLETE) || [alone containsObject:c[@"path"]])
               continue;
            if (bytes + size > fit)
               continue;
            bytes += size;
            [picked addObject:c];
         }
      } while (picked.count == 1 && !lone_salvage(picked));
      if (rare && picked.count < 2) {
         rare = false;
         if (small > PSO_ARCHIVE_COMPACT_FILES || st->salvaged)
            continue;
      }
      st->partial = (unsigned)(candidates.count - picked.count);
      /* No time left (deadline only): budget; archives to merge, but
       * fewer than two fit: stuck, counted like a budget result (none:
       * fewer than two archives at all) */
      if (fit == 0)
         return "budget";
      if (picked.count < 2 && !lone_salvage(picked))
         return candidates.count >= 2 ? "stuck" : st->unresolved_sources ? "unresolved" : "none";
      candidates = picked;
      break;
   }

   NSMutableArray *sources = [NSMutableArray array], *source_archives = [NSMutableArray array];
   NSMutableDictionary *recipes = [NSMutableDictionary dictionary], *origin = [NSMutableDictionary dictionary];
   uint64_t source_bytes = 0;
   for (NSDictionary *c in candidates) {
      NSString *path = c[@"path"];
      NSDictionary *attrs = c[@"attrs"];
      NSArray *list = c[@"list"];
      const uint32_t flags = [c[@"flags"] unsignedIntValue];
      id<MTL4Archive> archive = c[@"archive"];
      NSMutableArray *ids = [NSMutableArray arrayWithCapacity:list.count];
      for (NSData *recipe in list) {
         NSData *rid = pso_recipe_id(recipe);
         [ids addObject:rid];
         if (recipes[rid] == nil) {
            recipes[rid] = recipe;
            origin[rid] = @(source_archives.count);
         }
      }
      [sources addObject:@{
         @"path" : path,
         @"size" : @(attrs.fileSize),
         @"mtime" : attrs.fileModificationDate,
         @"ids" : ids,
         @"complete" : @((flags & PSO_RECIPES_COMPLETE) != 0),
      }];
      [source_archives addObject:archive];
      source_bytes += attrs.fileSize;
   }
   st->sources = sources.count;
   st->recipes = recipes.count;
   /* (A salvaged archive is worth a generation on its own: its live entries
    * without the dead ones) */
   bool salvage_source = false;
   for (NSDictionary *c in candidates)
      salvage_source |= [c[@"salvage"] boolValue];
   if (sources.count == 0 || (!job->force && sources.count < 2 && !salvage_source))
      return st->unresolved_sources ? "unresolved" : "none";
   /* The serializer holds the whole generation until it writes it: peak
    * about twice the sources (176 MB of sources -> +370 MB) */
   if (job->max_peak_bytes && 2 * source_bytes > job->max_peak_bytes)
      return "memory";

   struct statfs fs;
   if (statfs(dir.fileSystemRepresentation, &fs) == 0 &&
       (uint64_t)fs.f_bavail * fs.f_bsize < source_bytes + (64ull << 20))
      return "disk";

   id<MTL4Compiler> comp = job->shared;
   id<MTL4PipelineDataSetSerializer> serializer = nil;
   if (comp == nil) {
      MTL4PipelineDataSetSerializerDescriptor *sdesc = [[MTL4PipelineDataSetSerializerDescriptor new] autorelease];
      sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
      serializer = [[dev newPipelineDataSetSerializerWithDescriptor:sdesc] autorelease];
      MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor new] autorelease];
      cdesc.pipelineDataSetSerializer = serializer;
      comp = serializer ? [[dev newCompilerWithDescriptor:cdesc error:nil] autorelease] : nil;
      if (comp == nil)
         return "fail:compiler";
   } else {
      pthread_mutex_lock(&cache->lock);
      cache->compacting = true;
      pthread_mutex_unlock(&cache->lock);
   }

   const char *result =
      pso_compact_replay(job, st, comp, serializer, sources, source_archives, recipes, origin);

   if (job->shared) {
      pthread_mutex_lock(&cache->lock);
      cache->compacting = false;
      pthread_cond_broadcast(&cache->changed);
      pthread_mutex_unlock(&cache->lock);
      /* Writes wanted meanwhile */
      pso_cache_request_write(cache);
   }
   return result;
}

static const char *
pso_compact_run(struct pso_compact_job *job, struct pso_compact_stats *st)
{
   NSString *dir = job->cache->dir;
   NSString *failed = [dir stringByAppendingPathComponent:@"compact.failed"];
   NSDate *last = [[[NSFileManager defaultManager] attributesOfItemAtPath:failed error:nil] fileModificationDate];
   if (!job->force && last && -[last timeIntervalSinceNow] < PSO_COMPACT_BACKOFF_S)
      return "backoff";

   const int lock = pso_compact_lock(dir, false);
   if (lock < 0)
      return "busy";
   /* Marked failed up front: a compaction that crashes the process (on a
    * bad archive, say) costs one boot per backoff period, not every boot.
    * Only outcomes that are no failure clear it; fail:*, uncovered keep it. */
   close(open(failed.fileSystemRepresentation, O_WRONLY | O_CREAT | O_CLOEXEC, 0644));
   utimes(failed.fileSystemRepresentation, NULL);
   const char *result = pso_compact_locked(job, st);
   static const char *const clean[] = {"ok",    "none", "disk",  "cancel",
                                       "budget", "memory", "yield", "stuck", "unresolved"};
   for (unsigned i = 0; i < ARRAY_SIZE(clean); i++) {
      if (strcmp(result, clean[i]) == 0)
         unlink(failed.fileSystemRepresentation);
   }
   /* Compactions that never fit their budget (the exit's, or the write
    * limit of one without a deadline): counted across processes, as the
    * archives then only grow */
   NSString *streak_path = [dir stringByAppendingPathComponent:@"compact.budget"];
   NSString *streak_text = [NSString stringWithContentsOfFile:streak_path encoding:NSUTF8StringEncoding error:nil];
   unsigned streak = (unsigned)streak_text.intValue;
   /* Results that repeat without getting anywhere */
   if (strcmp(result, "budget") == 0 || strcmp(result, "stuck") == 0 || strcmp(result, "nogain") == 0 ||
       strcmp(result, "full") == 0) {
      streak++;
      [[NSString stringWithFormat:@"%u\n", streak] writeToFile:streak_path
                                                    atomically:YES
                                                      encoding:NSUTF8StringEncoding
                                                         error:nil];
      if (unlikely(kk_pipe_log_enabled) && (streak == 3 || streak % 10 == 0))
         fprintf(stderr, "KK: pipeline archive compaction made no progress %u times in a row (last: %s)\n", streak,
                 result);
   } else if (strcmp(result, "ok") == 0 && streak) {
      unlink(streak_path.fileSystemRepresentation);
      streak = 0;
   }
   st->budget_streak = streak;
   pso_compact_unlock(lock);
   return result;
}

static void
pso_compact_log(const struct pso_compact_job *job, const struct pso_compact_stats *st, const char *result,
                uint64_t t0)
{
   if (likely(!kk_pipe_log_enabled))
      return;
   fprintf(stderr,
           "kkarchive event=compact mono_ns=%llu result=%s mode=%s compiler=%s files=%u sources=%u pinned=%u "
           "recipes=%u replayed=%u verified=%u missing=%u unresolved=%u children=%u failed=%u normal=%u "
           "dropped=%u dropped_bytes=%llu gen_bytes=%llu budget_streak=%u partial=%u unresolved_sources=%u salvaged=%u "
           "ms=%.1f\n",
           (unsigned long long)kk_stats_mono_ns(), result, job->mode, job->shared ? "shared" : "own", st->files,
           st->sources, st->pinned, st->recipes, st->replayed, st->verified, st->missing, st->unresolved,
           st->children, st->failed, st->normal, st->dropped, (unsigned long long)st->dropped_bytes,
           (unsigned long long)st->gen_bytes, st->budget_streak, st->partial, st->unresolved_sources,
           st->salvaged, (os_time_get_nano() - t0) / 1e6);
}

static void
pso_compact_job_run(struct pso_compact_job *job)
{
   const uint64_t t0 = os_time_get_nano();
   struct pso_compact_stats st = {0};
   const char *result;
   /* Its own library compiles (lib-*.msl) do not count as compiles to
    * yield to */
   pso_compact_thread = true;
   pthread_mutex_lock(&pso_compact.lock);
   pso_compact.thread = pthread_self();
   pso_compact.on_thread = true;
   pthread_mutex_unlock(&pso_compact.lock);
   @autoreleasepool {
      result = pso_compact_run(job, &st);
   }
   pso_compact_thread = false;
   pso_compact_log(job, &st, result, t0);

   pthread_mutex_lock(&pso_compact.lock);
   if (strcmp(result, "ok") == 0)
      job->cache->compact_done = true;
   /* A quiet-period compaction that yielded is tried again, a few times */
   if (job->yield && strcmp(result, "yield") == 0 && job->cache->quiet_yields++ < PSO_COMPACT_QUIET_RETRIES)
      job->cache->quiet_tried = false;
   pso_compact.running = false;
   pso_compact.on_thread = false;
   pso_compact.in_write = false;
   pso_compact.shared = false;
   pso_compact.owner = NULL;
   pso_compact.cache = nil;
   p_atomic_set(&pso_compact.cancel, false);
   p_atomic_set(&pso_compact_abandoned, false);
   pthread_cond_broadcast(&pso_compact.idle);
   pthread_mutex_unlock(&pso_compact.lock);

   [job->shared release];
   [job->dev release];
   [job->cache release];
   free(job);
}

static struct timespec
pso_deadline_ms(unsigned ms)
{
   struct timespec deadline;
   clock_gettime(CLOCK_REALTIME, &deadline);
   deadline.tv_sec += ms / 1000;
   deadline.tv_nsec += (ms % 1000) * 1000000l;
   if (deadline.tv_nsec >= 1000000000l) {
      deadline.tv_sec++;
      deadline.tv_nsec -= 1000000000l;
   }
   return deadline;
}

/* Waits until the running compaction ended or deadline passed. With
 * pso_compact.lock held. */
static void
pso_compact_wait_until_locked(const struct timespec *deadline)
{
   int ret = 0;
   pthread_override_t lent = pso_compact.on_thread ? pso_lend_priority(pso_compact.thread) : NULL;
   while (pso_compact.running && ret != ETIMEDOUT)
      ret = pthread_cond_timedwait(&pso_compact.idle, &pso_compact.lock, deadline);
   pso_lend_priority_end(lent);
}

/* The owner of the running compaction goes away: cancels it and waits up to
 * PSO_QUIT_WAIT_MS in all. One in the archive write of its own
 * compiler gets that time to finish and commit instead: the write is waited
 * for in any case (see below), so its piece is kept. One through the shared
 * compiler gets wait_ms before the cancel. A
 * compaction that is still running then no longer calls the owner's
 * resolver (it can, as it holds references to everything else it uses).
 * One still in the archive write of its own compiler then is cancelled and
 * abandoned right away: the write cannot
 * be stopped, and after a cancel its capture is deleted. The exit still
 * waits for the write a little longer (pso_compact_abandon). With pso_compact.lock held. */
static void
pso_compact_stop_locked(unsigned wait_ms)
{
   const struct timespec total = pso_quit_deadline_ms(PSO_QUIT_WAIT_MS);
   const struct timespec first = pso_compact.shared ? pso_deadline_ms(wait_ms) : total;
   if (pso_compact.in_write || pso_compact.shared)
      pso_compact_wait_until_locked(&first);
   if (!pso_compact.running)
      return;
   p_atomic_set(&pso_compact.cancel, true);
   /* in_write is set under pso_compact.lock and only unless cancelled, so
    * one not in it now never starts the write */
   if (!pso_compact.in_write || pso_compact.shared)
      pso_compact_wait_until_locked(&total);
   if (pso_compact.running) {
      /* No resolver call may start or still run once this returns. Calls
       * are a library binary load each; a call stuck for longer than 5 s
       * is reported, and still waited for: returning would let the device
       * be freed under it. */
      p_atomic_set(&pso_compact_abandoned, true);
      const uint64_t give_up = os_time_get_nano() + 5000000000ull;
      while (pthread_mutex_trylock(&pso_compact.resolve_lock) != 0) {
         if (os_time_get_nano() > give_up) {
            fprintf(stderr, "KK: a pipeline archive compaction is stuck loading a library binary, waiting\n");
            pthread_mutex_lock(&pso_compact.resolve_lock);
            break;
         }
         usleep(1000);
      }
      pso_compact.ctx_valid = false;
      pthread_mutex_unlock(&pso_compact.resolve_lock);
      if (unlikely(kk_pipe_log_enabled))
         fprintf(stderr, "kkarchive event=compact_abandoned mono_ns=%llu in_write=%d\n",
                 (unsigned long long)kk_stats_mono_ns(), pso_compact.in_write);
      /* cancel stays set until it ends */
      return;
   }
   p_atomic_set(&pso_compact.cancel, false);
}

/* exit(): stops a running compaction and waits for its archive write until
 * the quit's deadline; returns the cache of one that still runs (its flush
 * is then skipped), else nil. */
static KKPsoCache *
pso_compact_abandon(void)
{
   pthread_mutex_lock(&pso_compact.lock);
   if (pso_compact.running) {
      p_atomic_set(&pso_compact.cancel, true);
      const uint64_t t0 = os_time_get_nano();
      const struct timespec deadline = pso_quit_deadline_ms(PSO_QUIT_WAIT_MS);
      pso_compact_wait_until_locked(&deadline);
      if (unlikely(kk_pipe_log_enabled))
         fprintf(stderr, "kkarchive event=compact_exit_wait mono_ns=%llu write_wait_ms=%.1f running=%d\n",
                 (unsigned long long)kk_stats_mono_ns(), (os_time_get_nano() - t0) / 1e6, pso_compact.running);
   }
   KKPsoCache *busy = pso_compact.running ? pso_compact.cache : nil;
   pthread_mutex_unlock(&pso_compact.lock);
   return busy;
}

/* A quiet-period compaction (PSO_COMPACT_QUIET_S without compiles) merges
 * one piece per process, so the archives do not only grow. None runs at the
 * start: the application boots and compiles then. With <= 16 GB the
 * estimated peak (twice the sources) must stay below 1/32 (<= 8 GB) or 1/16
 * (<= 16 GB) of the memory. Checked by the archive timer. */
#define PSO_COMPACT_QUIET_S 20


static uint64_t
pso_memsize(void)
{
   uint64_t mem = 0;
   size_t size = sizeof(mem);
   if (sysctlbyname("hw.memsize", &mem, &size, NULL, 0) != 0)
      mem = 0;
   return mem;
}

/* MESA_KK_COMPACT: 0 never, force / force-shared (through the shared
 * compiler, as on macOS 26) right away, quiet (the default) in a quiet
 * period, quiet-shared never by itself, exit only at the exit
 * (no replay, serializer or verification while the application runs:
 * Eden's Low memory profile); false when disabled */
static bool
pso_compact_env(bool *force, bool *force_shared, bool *exit_only)
{
   const char *env = os_get_option("MESA_KK_COMPACT");
   *exit_only = env && strcmp(env, "exit") == 0;
   if (env && strcmp(env, "0") == 0)
      return false;
   const bool shared = env && (strcmp(env, "force-shared") == 0 || strcmp(env, "quiet-shared") == 0);
   *force = env && strncmp(env, "force", 5) == 0;
   *force_shared = shared;
   return true;
}

/* Starts a compaction with info unless one runs or committed; takes the
 * cache reference. With pso_compact.lock held. */
/* yield: stop as soon as a compile starts after the one numbered
 * compiles_started (pso_compiles_started when nothing compiled); large_ok:
 * a rare piece of large archives may be due */
static bool
pso_compact_start_locked(const struct mtl_pso_compact_info *info, KKPsoCache *cache, const char *mode, bool force,
                         bool shared, uint64_t deadline_ns, uint64_t max_peak_bytes, bool async, bool yield,
                         bool large_ok, uint32_t compiles_started)
{
   struct pso_compact_job *job =
      !pso_compact.running && !cache->compact_done && !(async && p_atomic_read(&pso_quit_until)) ? calloc(1, sizeof(*job))
                                                                                       : NULL;
   if (job == NULL) {
      [cache release];
      return false;
   }
   pso_compact.running = true;
   pso_compact.shared = shared;
   pso_compact.owner = info->ctx;
   pso_compact.cache = cache;
   pthread_mutex_lock(&pso_compact.resolve_lock);
   pso_compact.ctx_valid = true;
   pthread_mutex_unlock(&pso_compact.resolve_lock);

   job->cache = cache;
   job->dev = [(id<MTLDevice>)info->device retain];
   job->shared = shared ? [(id<MTL4Compiler>)info->compiler retain] : nil;
   job->resolve = info->resolve;
   job->ctx = info->ctx;
   job->force = force;
   job->mode = mode;
   job->deadline_ns = deadline_ns;
   job->max_peak_bytes = max_peak_bytes;
   job->yield = yield;
   job->large_ok = large_ok;
   job->compiles_started = compiles_started;
   if (async) {
      /* One that yields to compiles also does not compete with them */
      dispatch_async(dispatch_get_global_queue(yield ? QOS_CLASS_BACKGROUND : QOS_CLASS_UTILITY, 0), ^{
         pso_compact_job_run(job);
      });
   } else {
      pthread_mutex_unlock(&pso_compact.lock);
      pso_compact_job_run(job);
      pthread_mutex_lock(&pso_compact.lock);
   }
   return true;
}

/* Archive timer: the quiet-period compaction */
static void
pso_compact_quiet_check(KKPsoCache *cache)
{
   /* Nothing compiling, and nothing finished for a while (counted from the
    * cache's creation) */
   /* The idle observation and the compile count it is relative to, taken
    * together: a compile starting after this makes the compaction yield */
   pthread_mutex_lock(&compile_slots.lock);
   const bool compiling = compile_slots.used > 0;
   const uint32_t compiles_started = p_atomic_read(&pso_compiles_started);
   pthread_mutex_unlock(&compile_slots.lock);
   const uint64_t last = p_atomic_read(&pso_last_compile_ns);
   if (compiling || os_time_get_nano() - last < PSO_COMPACT_QUIET_S * 1000000000ull)
      return;
   pthread_mutex_lock(&pso_compact.lock);
   const bool candidate =
      cache->quiet_valid && !cache->quiet_tried && !pso_compact.running && !cache->compact_done;
   /* Never through the shared compiler while the application runs: its
    * write closes compile admission for seconds (KK_WORKAROUND_11 compacts
    * only at the exit) */
   const bool shared = cache->quiet_info.shared_compiler;
   pthread_mutex_unlock(&pso_compact.lock);
   const bool large_ok = os_time_get_nano() - cache->created_ns >= PSO_COMPACT_LARGE_AFTER_S * 1000000000ull;
   bool force, force_shared, exit_only;
   if (!candidate || shared || !pso_compact_env(&force, &force_shared, &exit_only) || force_shared || exit_only ||
       !pso_compaction_due(cache->dir, large_ok))
      return;
   const uint64_t mem = pso_memsize();
   const uint64_t max_peak = mem == 0 ? (512ull << 20) : mem <= (8ull << 30) ? mem / 32 : mem / 16;
   pthread_mutex_lock(&pso_compact.lock);
   /* The device may have gone meanwhile */
   /* Tried only once it really started (another compaction may run) */
   if (cache->quiet_valid && !cache->quiet_tried &&
       pso_compact_start_locked(&cache->quiet_info, [cache retain], "quiet", false, false, 0, max_peak, true, true,
                                large_ok, compiles_started))
      cache->quiet_tried = true;
   pthread_mutex_unlock(&pso_compact.lock);
}

void
mtl_pso_cache_compact(const struct mtl_pso_compact_info *info, bool exiting)
{
   bool force, force_shared, exit_only;
   if (!pso_compact_env(&force, &force_shared, &exit_only))
      return;
   const bool shared = info->shared_compiler || force_shared;
   const unsigned budget_ms = MAX2(debug_get_num_option("MESA_KK_COMPACT_EXIT_MS", PSO_COMPACT_EXIT_MS), 0);
   /* The budget covers waiting for a running compaction too */
   const uint64_t deadline_ns = os_time_get_nano() + budget_ms * 1000000ull;

   KKPsoCache *cache = [(KKPsoCache *)info->cache retain];
   if (cache == nil)
      return;
   /* Through the shared compiler only into the cache it records into
    * (another device's, when devices of two namespaces live at once) */
   if (shared && ((id<MTL4Compiler>)info->compiler).pipelineDataSetSerializer != cache->serializer) {
      [cache release];
      return;
   }

   pthread_mutex_lock(&pso_compact.lock);
   if (exiting) {
      /* No quiet-period compaction with this device from now on */
      if (cache->quiet_valid && cache->quiet_info.ctx == info->ctx)
         cache->quiet_valid = false;
   } else {
      cache->quiet_info = *info;
      cache->quiet_valid = true;
      p_atomic_set(&pso_quit_until, 0);
   }
   pthread_mutex_unlock(&pso_compact.lock);

   if (exiting) {
      pso_quit_begin();
      pthread_mutex_lock(&pso_compact.lock);
      if (pso_compact.running && pso_compact.owner == info->ctx)
         pso_compact_stop_locked(budget_ms);
      pthread_mutex_unlock(&pso_compact.lock);
      /* What this process compiled goes into the compaction too */
      pso_cache_write_sync(cache, PSO_FLUSH_TIMEOUT_S);
   }

   /* Not at the start, and at the exit, where the player waits, only when
    * nothing merges in a quiet period (the Low memory profile) */
   const bool wanted = force || (exiting && exit_only && pso_compaction_due(cache->dir, false));
   if (!wanted && cache->compaction_wanted && !exiting && unlikely(kk_pipe_log_enabled))
      fprintf(stderr, "kkarchive event=compact mono_ns=%llu result=deferred mode=bg compiler=%s\n",
              (unsigned long long)kk_stats_mono_ns(), shared ? "shared" : "own");
   if (!wanted) {
      [cache release];
      return;
   }

   pthread_mutex_lock(&pso_compact.lock);
   pso_compact_start_locked(info, cache, exiting ? "exit" : "force", force, shared,
                            exiting ? deadline_ns : 0, 0, !exiting, false, false, 0);
   pthread_mutex_unlock(&pso_compact.lock);
}

/* The application begins to quit: no compaction starts any more, a running
 * one stops unless it writes its archive (vkDestroyDevice waits for that) */
PUBLIC void
kk_stop_compaction(void)
{
   pthread_mutex_lock(&pso_compact.lock);
   pso_quit_begin();
   if (pso_compact.running && !pso_compact.in_write)
      p_atomic_set(&pso_compact.cancel, true);
   pthread_mutex_unlock(&pso_compact.lock);
}
