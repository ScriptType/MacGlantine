/*
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_STATS_H
#define KK_STATS_H 1

#include <stdbool.h>
#include <stdint.h>

#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vulkan/vulkan_core.h"

/* Opt-in perf counters (MESA_KK_STATS=1). All counters are process wide,
 * cumulative since the first device was created and never reset. With the
 * variable unset every counter site is a single predictable branch.
 *
 * MESA_KK_STATS=2 adds per-encoder GPU time (see struct kk_gputime): 1 of
 * MESA_KK_STATS_SAMPLE (default 1) recordings gets a command buffer
 * timestamp at its start and after every encoder, resolved on completion
 * into gpu_ns_<category>. Every 5 s it prints the most expensive encoders
 * (kkgputop), the lead pipelines of compute and mesh encoders with the
 * most GPU time (kkgpupipe), the render encoder shapes with the most GPU
 * time (kkgpupass) and, for render encoders with at least 4 attachments and
 * at most one draw, their exact detail (kkgpuwide).
 *
 * MESA_KK_STATS=3 is level 2 with every vkCmdDispatch* of a timed recording
 * in a compute encoder of its own, so stage=cs rows are exact (solo = enc).
 * It lists 32 pipelines and the median time of solo libkk encoders of at
 * most 8 threads, the cost of an encoder beyond its work (kkgpuref).
 */

/* Who asked for compute work. KK_ORIGIN_OTHER is 0 so zeroed state means
 * "not tagged". */
enum kk_stat_origin {
   KK_ORIGIN_OTHER = 0,
   KK_ORIGIN_DRAW_UNROLL,
   KK_ORIGIN_POST_RENDER_WRITE,
   KK_ORIGIN_COPY,
   KK_ORIGIN_BLIT,
   KK_ORIGIN_QUERY,
   KK_ORIGIN_DISPATCH,
   KK_ORIGIN_CLEAR,
   /* An otherwise empty compute encoder end_recording opens for the barrier
    * of dependency chains without work in the command buffer */
   KK_ORIGIN_END_BARRIER,
   KK_ORIGIN_COUNT,
};

enum kk_stat {
   KK_STAT_COMMITS,
   KK_STAT_PRESENTS,
   KK_STAT_RENDER_ENC,
   KK_STAT_COMPUTE_ENC,
   KK_STAT_VISIBILITY_ENCODERS,
   /* Render encoders after the first of a render pass instance started while
    * an occlusion query is active */
   KK_STAT_VIS_ENCODERS_SPLIT,
   KK_STAT_DRAWS,
   /* Metal mesh draws: one per command of a vkCmdDrawMeshTasks* call, which
    * counts once in KK_STAT_DRAWS */
   KK_STAT_MESH_DRAWS,
   /* end_encoder ALL->ALL barriers: total and split by encoder class */
   KK_STAT_END_BARRIERS,
   KK_STAT_END_BARRIER_RENDER_VIS,
   KK_STAT_END_BARRIER_RENDER,
   KK_STAT_END_BARRIER_COMPUTE,
   /* Draws needing a compute pre-pass, per reason (reasons can overlap) */
   KK_STAT_UNROLL_U8,
   KK_STAT_UNROLL_STRIP16,
   KK_STAT_UNROLL_FAN,
   KK_STAT_UNROLL_ROBUST,
   KK_STAT_UNROLL_RESTART,
   KK_STAT_UNROLL_FLAT,
   KK_STAT_UNROLL_ADJ,
   KK_STAT_UNROLL_PREDICATED,
   /* Subsets of KK_STAT_UNROLL_FLAT */
   KK_STAT_UNROLL_FLAT_INDEXED,
   KK_STAT_UNROLL_FLAT_INDIRECT,
   KK_STAT_UNROLL_FLAT_STRIP,
   /* Flat-shaded draws reordered on the CPU instead of unrolled */
   KK_STAT_FLAT_ROTATED,
   /* Flat-shaded draws with the last vertex provoking that a per-vertex
    * fragment shader draws as is */
   KK_STAT_FLAT_PERVERTEX,
   KK_STAT_SPARSE_BINDS,
   /* Application dispatches, and pairs with the previous one in the same
    * compute encoder: other compute work between, nothing, or barriers */
   KK_STAT_DEP_CS_DISPATCHES,
   KK_STAT_DEP_CS_PAIRS,
   KK_STAT_DEP_CS_PAIR_OTHER,
   KK_STAT_DEP_CS_PAIR_NOBARRIER,
   KK_STAT_DEP_CS_PAIR_BARRIER,
   /* Dispatches landing queued post-render writes, and the writes they land */
   KK_STAT_POST_RENDER_WRITE_BATCHES,
   KK_STAT_POST_RENDER_WRITES,
   /* Queued writes at or below the highest queued address, which search the
    * queue for a write to replace */
   KK_STAT_POST_RENDER_WRITE_SCANS,
   /* Push descriptor set uploads and their bytes; with MESA_KK_PUSH_VERIFY,
    * push updates checked and those that changed bytes past the upload */
   KK_STAT_PUSH_DESC_UPLOADS,
   KK_STAT_PUSH_DESC_BYTES,
   KK_STAT_PUSH_VERIFY_CHECKS,
   KK_STAT_PUSH_VERIFY_MISMATCHES,
   /* Render pass instances that do not cover the whole framebuffer: render
    * area smaller than it, or a view mask short of all layers (an
    * ALL->FRAGMENT barrier before them, attachments loaded and stored) */
   KK_STAT_PARTIAL_AREA_PASSES,
   /* MTLStageResourceState->ALL queue barriers emitted at encoder start
    * because a sparse image exists */
   KK_STAT_SPARSE_BARRIERS,
   /* MESA_KK_DEP_FENCES (struct kk_dep_state): command buffers in dependency
    * mode; their render and compute encoders; fence waits on producers named
    * by the recorder (and on the previous encoder of an operation), on the
    * last encoder with unknown work, on the last users of attachment
    * subresources and query slots; drains at command buffer starts (all of
    * them with the setting); full barriers of single encoders (unknown work:
    * a command without its kk_dep_op, with KK_DEP_FLAG_FULL or doing work KK
    * cannot attribute; KK_DEP_FLAG_WAIT_ALL; a producer without an encoder;
    * past KK_DEP_FENCES encoders); stage barriers at encoder starts (safe);
    * cross-type barriers: every queue barrier inside a command buffer in
    * dependency mode that makes a render encoder wait for compute stages or a
    * compute encoder for render stages (the full barriers, and in safe the
    * start barrier of every render encoder; not the drains); takes
    * without a matching kk_dep_op */
   KK_STAT_DEP_CMD_BUFFERS,
   KK_STAT_DEP_RENDER_ENCODERS,
   KK_STAT_DEP_COMPUTE_ENCODERS,
   KK_STAT_DEP_FENCE_WAITS,
   KK_STAT_DEP_SYNC_WAITS,
   KK_STAT_DEP_ALIAS_COMPUTE,
   KK_STAT_DEP_ALIAS_RENDER,
   KK_STAT_DEP_ALIAS_WRITERS,
   KK_STAT_DEP_OWN_WAITS,
   KK_STAT_DEP_CB_DRAINS,
   KK_STAT_DEP_FULL_UNKNOWN,
   KK_STAT_DEP_FULL_WAIT_ALL,
   KK_STAT_DEP_FULL_MISSING,
   KK_STAT_DEP_FULL_POISONED,
   KK_STAT_DEP_STAGE_BARRIERS,
   KK_STAT_DEP_CROSS_BARRIERS,
   KK_STAT_DEP_UNTAGGED,
   /* Residency set commits at submit (main set with requestResidency, host
    * import set) and the wall time of both, in ns */
   KK_STAT_RESIDENCY_COMMITS,
   KK_STAT_RESIDENCY_IMPORT_COMMITS,
   KK_STAT_RESIDENCY_COMMIT_NS,
   /* Pipelines without a Metal pipeline state, by reason (kk_compile_failure) */
   KK_STAT_PIPE_FAIL_REJECTED,
   KK_STAT_PIPE_FAIL_GIVEN_UP,
   /* Compiles whose worker was lent the waiting thread's priority */
   KK_STAT_PIPE_LENT,
   KK_STAT_PIPE_FAIL_SERVICE_LOST,
   /* Tessellated draws, and those of them with an indirect draw command (a
    * guest indirect draw or any GPU predicate) */
   KK_STAT_TESS_DRAWS,
   KK_STAT_TESS_DRAWS_INDIRECT,
   /* Metal libraries compiled from MSL source, their summed wall time and
    * source size; libraries found in the cache, and the subset of those that
    * waited for another thread compiling the same source */
   KK_STAT_LIB_COMPILES,
   KK_STAT_LIB_COMPILE_US,
   KK_STAT_LIB_SRC_BYTES,
   KK_STAT_LIB_HITS,
   KK_STAT_LIB_DEDUP_WAITS,
   /* Persistent library binaries: libraries loaded from one instead of
    * compiled and the summed wall time of those loads; lookups that found
    * none (or one Metal rejected); compiled libraries that could not be
    * stored */
   KK_STAT_LIB_BINCACHE_HITS,
   KK_STAT_LIB_BINCACHE_LOAD_US,
   KK_STAT_LIB_BINCACHE_MISSES,
   KK_STAT_LIB_BINCACHE_STORE_FAIL,
   /* Pipeline state archives: archives loaded and dropped over the limits,
    * pipeline states found in one and compiled instead, archives written and
    * failed writes */
   KK_STAT_PSO_ARCHIVE_FILES,
   KK_STAT_PSO_ARCHIVE_DROPPED,
   KK_STAT_PSO_ARCHIVE_HITS,
   KK_STAT_PSO_ARCHIVE_MISSES,
   KK_STAT_PSO_ARCHIVE_WRITES,
   KK_STAT_PSO_ARCHIVE_WRITE_FAIL,
   /* Render and compute pipeline states created for pipelines and their
    * summed wall time */
   KK_STAT_PSO_CREATES,
   KK_STAT_PSO_US,
   /* vkCmdCopyBuffer2 calls copied by one libkk_copy_scatter dispatch and
    * their regions; regions copied one Metal buffer copy each */
   KK_STAT_COPY_SCATTER_DISPATCHES,
   KK_STAT_COPY_SCATTER_REGIONS,
   KK_STAT_COPY_BLIT_REGIONS,
   /* vkCmdCopyImage2 regions: same format (one texture copy) and through a
    * buffer (texture to buffer, barrier, buffer to texture); bytes of all
    * of them and of the buffer ones */
   KK_STAT_COPY_IMAGE_REGIONS,
   KK_STAT_COPY_IMAGE_BUFFER_REGIONS,
   KK_STAT_COPY_IMAGE_BYTES,
   KK_STAT_COPY_IMAGE_BUFFER_BYTES,
   /* One counter per enum kk_stat_origin */
   /* Command buffer BOs (KK_CMD_BO_SIZE) created and destroyed, and the most
    * a pool's free list held (a high-water mark, not cumulative;
    * MESA_KK_CMD_POOL_BO_MAX caps it) */
   KK_STAT_CMD_BO_CREATES,
   KK_STAT_CMD_BO_DESTROYS,
   KK_STAT_CMD_BO_FREE_MAX,
   /* Live command pools (created minus destroyed, not cumulative): each
    * keeps up to MESA_KK_CMD_POOL_BO_MAX free KK_CMD_BO_SIZE BOs */
   KK_STAT_CMD_POOLS_LIVE,
   /* Image descriptors written without an image view (VK_NULL_HANDLE, as
    * nullDescriptor allows): sampled images, combined image samplers, storage
    * images and input attachments. Every path that writes them (updates,
    * templates, push descriptors) counts. */
   KK_STAT_NULL_DESC_SAMPLED,
   KK_STAT_NULL_DESC_COMBINED,
   KK_STAT_NULL_DESC_STORAGE,
   KK_STAT_NULL_DESC_INPUT_ATT,
   /* Library binary loads split (kk_load_library_binary): nanoseconds of
    * every lookup, hit or miss (disk_cache_get: file I/O, CRC and header
    * checks, allocation and inflate), the inflate part of that; for lookups
    * that returned data, nanoseconds in Metal's newLibraryWithData and the
    * uncompressed bytes handed to it; reads of
    * the database cache that only check that a binary exists
    * (kk_library_binary_on_disk) and their nanoseconds; nanoseconds opening
    * pipeline state archives at device creation */
   KK_STAT_LIB_BINCACHE_GET_NS,
   KK_STAT_LIB_BINCACHE_INFLATE_NS,
   KK_STAT_LIB_BINCACHE_MTL_NS,
   KK_STAT_LIB_BINCACHE_BYTES,
   KK_STAT_LIB_BINCHECK_READS,
   KK_STAT_LIB_BINCHECK_NS,
   KK_STAT_PSO_ARCHIVE_LOAD_NS,
   /* The slowest single lookup of lib_bincache_get_ns (nanoseconds); the
    * kkperf line also gets lib_bincache_get_p50_ns/_p99_ns from
    * kk_stats_bincache_get_ns (upper bucket bounds, 1/4-octave buckets) */
   KK_STAT_LIB_BINCACHE_GET_MAX_NS,
   KK_STAT_ORIGIN_FIRST,
   KK_STAT_COUNT = KK_STAT_ORIGIN_FIRST + KK_ORIGIN_COUNT,
};

extern bool kk_stats_enabled;
/* MESA_KK_STATS value: 0 off, 1 counters, 2 counters and GPU time, 3 also
 * an encoder per application dispatch */
extern unsigned kk_stats_level;
extern uint64_t kk_stats[KK_STAT_COUNT];

/* Per-call histogram of library binary lookups (lib_bincache_get_ns) */
void kk_stats_bincache_get_ns(uint64_t ns);

void kk_stats_init(void);
/* Host time in ns on the clock of the GPUStartTime/GPUEndTime feedback
 * (mach_absolute_time), for the commit timing of kk_stats_feedback */
uint64_t kk_stats_host_ns(void);
/* Commit timing: kk_stats_commit_begin when a timed commit is made (true:
 * no other timed commit was in flight, process wide), kk_stats_commit_end at
 * the start of its completion handler */
bool kk_stats_commit_begin(void);
void kk_stats_commit_end(void);
/* Adds a completed commit to the GPU busy union and, when data->commit_ns
 * and data->handler_ns are stamped, to the commit timing of the kkperf line:
 * c2s commit -> GPU start, s2e GPU start -> end, e2h GPU end -> completion
 * handler, each as <x>_max_ns (the largest since the previous kkperf line,
 * which is printed at every present; feedback lands on the line after its
 * present) and <x>_sum_ns (cumulative), with commits_timed (cumulative) and
 * commits_time_bad (stamped commits whose times are out of order, not
 * counted). commit is stamped after the residency set update, just before
 * the Metal commit call. c2s includes waiting behind earlier work of the
 * queue; c2s_idle_max_ns / c2s_idle_sum_ns / commits_idle count only commits
 * made with no other timed commit in flight (the start latency alone). */
void kk_stats_feedback(const struct mtl_feedback_data *data);
void kk_stats_present(void);

/* GPU time categories: compute encoders by the origin that opened them
 * (0..KK_ORIGIN_COUNT-1), render encoders by attachment size, visibility
 * results and draw count bucket (KK_GPUTIME_RENDER + kk_gputime_render_cat),
 * except render encoders with at least one mesh draw, which only go by size
 * (KK_GPUTIME_RENDER_MESH + big).
 */
#define KK_GPUTIME_RENDER      KK_ORIGIN_COUNT
#define KK_GPUTIME_RENDER_MESH (KK_GPUTIME_RENDER + 16)
#define KK_GPUTIME_CAT_COUNT   (KK_GPUTIME_RENDER_MESH + 2)

static inline unsigned
kk_gputime_render_cat(bool big, bool vis, uint32_t draws)
{
   unsigned bucket = draws == 0 ? 0 : draws < 10 ? 1 : draws < 100 ? 2 : 3;
   return KK_GPUTIME_RENDER + (big << 3 | vis << 2 | bucket);
}

/* A batch takes KK_GPUTIME_MAX_ENCODERS + 1 entries of a shared counter
 * heap. Metal allows 32 counter heaps per process of at most 4096 entries
 * each, so 8 batches share a heap and at most KK_GPUTIME_MAX_HEAPS heaps are
 * used, leaving the rest to timestamp query pools. */
#define KK_GPUTIME_MAX_ENCODERS  511
#define KK_GPUTIME_HEAP_BATCHES  8
#define KK_GPUTIME_MAX_HEAPS     12

/* What ran a pipeline of a timed encoder: an application compute, task or
 * mesh shader, or a libkk program (hash is then its enum libkk_program) */
enum kk_gputime_stage {
   KK_GPUTIME_STAGE_CS,
   KK_GPUTIME_STAGE_TS,
   KK_GPUTIME_STAGE_MS,
   KK_GPUTIME_STAGE_KK,
   KK_GPUTIME_STAGE_COUNT,
};
extern const char *const kk_gputime_stage_names[KK_GPUTIME_STAGE_COUNT];

/* A pipeline's dispatches or mesh draws in one timed encoder. hash is the
 * first 8 bytes of the shader's vk_shader cache key (BLAKE3 of the SPIR-V
 * stage, layout and, for mesh, graphics state) as a little endian uint64:
 * the driver does not see the application's own shader hash. */
struct kk_gputime_pipe {
   uint64_t hash;
   /* Threadgroups of the direct ones */
   uint64_t groups;
   /* Dispatches or mesh draws, and of those the indirect ones */
   uint32_t ops, indirect;
   /* The direct one with the most threadgroups and the threadgroup size */
   uint32_t grid[3];
   uint16_t local[3];
   uint8_t stage;
};

/* The shape of a timed render encoder (kkgpupass): render area, draws,
 * sample count and attachments. att has a bit per attachment, 0-7 the color
 * attachments by Metal index, then depth and stencil; load and store hold
 * each one's enum mtl_load_action and enum mtl_store_action in the 4 bits
 * at 4 * its bit. */
#define KK_GPUTIME_PASS_DEPTH   8
#define KK_GPUTIME_PASS_STENCIL 9
struct kk_gputime_pass {
   uint32_t w, h, draws;
   uint64_t load, store;
   uint16_t att;
   uint8_t samples;
};

/* kkgpuwide: the detail of a timed render encoder with at least
 * KK_GPUTIME_WIDE_MIN_ATT attachments (bits of struct kk_gputime_pass::att)
 * and at most one draw. format (enum pipe_format), level and layer are the
 * Vulkan image view's, per struct kk_gputime_pass attachment bit; vs and fs
 * the kk_gputime_shader_hash of the pipeline shader (vertex, or task/mesh)
 * and fragment shader of its first draw, 0 for none. */
#define KK_GPUTIME_WIDE_MIN_ATT 4
#define KK_GPUTIME_WIDE_ATTS    (KK_GPUTIME_PASS_STENCIL + 1)
/* How a render encoder ended (MESA_KK_STATS=2 kkgpuwide restart kinds) */
enum kk_gputime_end {
   KK_GPUTIME_END_OTHER = 0,
   /* A compute encoder follows (cs_get_compute) */
   KK_GPUTIME_END_COMPUTE,
   /* End of recording */
   KK_GPUTIME_END_RECORDING,
   /* Split by an application barrier inside the render pass */
   KK_GPUTIME_END_SPLIT,
   /* Restarted for a render pass state change (sample locations, color
    * attachment map) */
   KK_GPUTIME_END_STATE,
   KK_GPUTIME_END_COUNT,
};
/* kind: the first encoder of a render pass instance, of one resumed with
 * VK_RENDERING_RESUMING_BIT, or a later one, which starts with load actions
 * LOAD; KK_GPUTIME_WIDE_RESTART + the enum kk_gputime_end of the render
 * encoder before it */
#define KK_GPUTIME_WIDE_BEGIN    0
#define KK_GPUTIME_WIDE_VKRESUME 1
#define KK_GPUTIME_WIDE_RESTART  2
#define KK_GPUTIME_WIDE_KINDS    (KK_GPUTIME_WIDE_RESTART + KK_GPUTIME_END_COUNT)
struct kk_gputime_wide {
   uint64_t vs, fs;
   uint16_t format[KK_GPUTIME_WIDE_ATTS];
   uint16_t layer[KK_GPUTIME_WIDE_ATTS];
   uint8_t level[KK_GPUTIME_WIDE_ATTS];
   uint8_t kind;
   /* Producer stages (enum mtl_stages) of the pending barrier flushed as a
    * consumer barrier when the encoder started, 0 for none */
   uint32_t start_wait;
};

/* Pipelines an encoder tracks; the ops of further ones are only counted */
#define KK_GPUTIME_PIPES 4
#define KK_GPUTIME_LABEL 126

/* GPU time of the encoders of one sampled recording. Owned by the command
 * buffer until it is committed, then by the commit's feedback handler, which
 * resolves the heap and returns the batch to a pool.
 *
 * Entry base is written when the command buffer starts, entry base + i + 1
 * once encoder i and everything before it completed, so encoder i is
 * credited with the difference. Encoder timestamps would miss the copies of
 * a compute encoder: Metal orders them against the dispatch stage only. */
struct kk_gputime {
   mtl_device *dev;
   mtl_counter_heap *heap;
   /* First heap entry of this batch */
   uint32_t base;
   double ns_per_tick;
   /* Encoders that got a slot; later ones count as overflow */
   uint32_t count;
   uint32_t overflow;
   struct {
      /* The encoder's lead pipeline (the most threads, then the most ops)
       * and its pipelines, 0 for none, one more when some were untracked */
      struct kk_gputime_pipe pipe;
      uint8_t pipes;
      uint8_t cat;
      char label[KK_GPUTIME_LABEL];
      /* Render encoders only */
      struct kk_gputime_pass pass;
      struct kk_gputime_wide wide;
   } enc[KK_GPUTIME_MAX_ENCODERS];
};

/* A batch for a new recording, or NULL when it is not sampled or every
 * batch is in use (counted as gputime_untimed) */
struct kk_gputime *kk_gputime_acquire(mtl_device *dev);
void kk_gputime_release(struct kk_gputime *gt);
/* Feedback handler; data->user_data is the committed batch */
void kk_gputime_feedback(struct mtl_feedback_data *data);
/* Frees the pooled batches of a device being destroyed */
void kk_gputime_device_finish(mtl_device *dev);
extern const char *const kk_stat_origin_names[KK_ORIGIN_COUNT];

static inline void
kk_stat_inc(enum kk_stat stat)
{
   if (unlikely(kk_stats_enabled))
      p_atomic_inc(&kk_stats[stat]);
}

static inline void
kk_stat_dec(enum kk_stat stat)
{
   if (unlikely(kk_stats_enabled))
      p_atomic_dec(&kk_stats[stat]);
}

static inline void
kk_stat_add(enum kk_stat stat, uint64_t value)
{
   if (unlikely(kk_stats_enabled))
      p_atomic_add(&kk_stats[stat], value);
}

/* Raises stat to value if it is below (a high-water mark) */
static inline void
kk_stat_max(enum kk_stat stat, uint64_t value)
{
   if (unlikely(kk_stats_enabled)) {
      uint64_t old = p_atomic_read(&kk_stats[stat]);
      while (old < value) {
         const uint64_t seen = p_atomic_cmpxchg(&kk_stats[stat], old, value);
         if (seen == old)
            break;
         old = seen;
      }
   }
}

/* Timestamp for kk_stat_time_end, 0 with the counters disabled */
static inline uint64_t
kk_stat_time_begin(void)
{
   return unlikely(kk_stats_enabled) ? os_time_get_nano() : 0;
}

/* Counts one event in count and the microseconds since t0 in us */
static inline void
kk_stat_time_end(enum kk_stat count, enum kk_stat us, uint64_t t0)
{
   if (unlikely(kk_stats_enabled)) {
      p_atomic_inc(&kk_stats[count]);
      p_atomic_add(&kk_stats[us], (os_time_get_nano() - t0) / 1000);
   }
}

static inline void
kk_stat_origin_inc(enum kk_stat_origin origin)
{
   kk_stat_inc(KK_STAT_ORIGIN_FIRST + origin);
}

uint64_t kk_stats_mono_ns(void);

/* MESA_KK_CENSUS=1: counters per application site, independent of
 * MESA_KK_STATS. The application names the site of the commands it records
 * next on a thread with kk_census_set_site and reads the cumulative counters
 * (never reset) with kk_census_counters. Without the variable every counter
 * site is a single predictable branch. */
#define KK_CENSUS_SITES 256

enum kk_census_field {
   /* Compute encoders opened by a request at the site; of those, opened by a
    * copy (KK_ORIGIN_COPY) and the first encoder of their command buffer */
   KK_CENSUS_OPENS,
   KK_CENSUS_COPY_OPENS,
   KK_CENSUS_FIRST_OPENS,
   /* Copy, fill, update and query commands, and the bytes they write */
   KK_CENSUS_CMDS,
   KK_CENSUS_BYTES,
   /* Application dispatches. With an earlier one in the same compute encoder
    * the two are a pair: other compute work between them, nothing, or
    * application barriers (more than one) */
   KK_CENSUS_DISPATCHES,
   KK_CENSUS_PAIRS,
   KK_CENSUS_PAIR_OTHER,
   KK_CENSUS_PAIR_NOBARRIER,
   KK_CENSUS_PAIR_BARRIER,
   KK_CENSUS_PAIR_MULTIBAR,
   /* Barrier pairs whose last barrier was recorded at this site */
   KK_CENSUS_BARRIER_PAIRS,
   KK_CENSUS_FIELDS,
};

extern bool kk_census_enabled;
extern __thread uint32_t kk_census_site;
extern uint64_t kk_census[KK_CENSUS_SITES][KK_CENSUS_FIELDS];

PUBLIC void kk_census_set_site(uint32_t site);
/* Returns the counters, [sites][fields], or NULL without MESA_KK_CENSUS */
PUBLIC const uint64_t *kk_census_counters(uint32_t *sites, uint32_t *fields);

static inline void
kk_census_add(uint32_t site, enum kk_census_field field, uint64_t value)
{
   if (unlikely(kk_census_enabled))
      p_atomic_add(&kk_census[site][field], value);
}

/* A copy, fill, update or query command at the calling thread's site */
static inline void
kk_census_cmd(uint64_t bytes)
{
   if (unlikely(kk_census_enabled)) {
      p_atomic_inc(&kk_census[kk_census_site][KK_CENSUS_CMDS]);
      p_atomic_add(&kk_census[kk_census_site][KK_CENSUS_BYTES], bytes);
   }
}

/* MESA_KK_PIPELINE_LOG=1: one kkpipe line on stderr per pipeline created by
 * vkCreateGraphicsPipelines or vkCreateComputePipelines, attributing its
 * creation time to Metal library compiles and pipeline state creation, and
 * kkarchive lines with the pipeline state archive retention. The create
 * calls record into a struct kk_pipe_log of the calling thread; without the
 * variable every recording site is a single predictable branch. */
extern bool kk_pipe_log_enabled;

enum kk_pipe_lib {
   /* In the device's library cache, possibly after waiting for another
    * thread compiling it */
   KK_PIPE_LIB_HIT,
   /* Loaded from a stored library binary */
   KK_PIPE_LIB_BINHIT,
   /* Compiled from MSL */
   KK_PIPE_LIB_MISS,
   KK_PIPE_LIB_COUNT,
};

enum kk_pipe_pso {
   KK_PIPE_PSO_ARCHIVE_HIT,
   /* Compiled and recorded for the next archive */
   KK_PIPE_PSO_ARCHIVE_MISS,
   /* Compiled without archives */
   KK_PIPE_PSO_CREATED,
   KK_PIPE_PSO_COUNT,
};

/* Where the pipeline's KK shaders came from; neither bit means the runtime
 * found them all in memory */
enum kk_pipe_src {
   KK_PIPE_SRC_COMPILE = BITFIELD_BIT(0),
   KK_PIPE_SRC_DESERIALIZE = BITFIELD_BIT(1),
};

/* Parts of the state kk_hash_graphics_state hashes into the shaders, the
 * names vdiff lists */
enum kk_pipe_field {
   KK_PIPE_FIELD_POINTS,
   KK_PIPE_FIELD_COLOR_FORMATS,
   KK_PIPE_FIELD_BLEND,
   KK_PIPE_FIELD_WRITEMASK,
   KK_PIPE_FIELD_COLOR_WRITE_ENABLES,
   KK_PIPE_FIELD_BLEND_CONSTANTS,
   KK_PIPE_FIELD_LOGIC_OP,
   KK_PIPE_FIELD_DEPTH_FORMAT,
   KK_PIPE_FIELD_DEPTH_STENCIL,
   KK_PIPE_FIELD_INPUT_ATT,
   KK_PIPE_FIELD_SAMPLE_COUNT,
   KK_PIPE_FIELD_SAMPLE_MASK,
   KK_PIPE_FIELD_SAMPLE_SHADING,
   KK_PIPE_FIELD_A2C,
   KK_PIPE_FIELD_ALPHA_TO_ONE,
   KK_PIPE_FIELD_VIEW_MASK,
   KK_PIPE_FIELD_PROVOKING,
   KK_PIPE_FIELD_FEATURES,
   KK_PIPE_FIELD_COUNT,
};

struct kk_pipe_log {
   uint64_t t0;
   /* Combined and per-stage hashes of the shader stages as the application
    * passed them */
   uint64_t nir;
   uint32_t stage_count;
   struct {
      const char *name;
      uint64_t hash;
   } stages[8];
   /* The last kk_hash_graphics_state result and its parts */
   uint64_t var;
   uint64_t fields[KK_PIPE_FIELD_COUNT];
   uint32_t libs[KK_PIPE_LIB_COUNT];
   uint32_t psos[KK_PIPE_PSO_COUNT];
   uint64_t lib_us, pso_us;
   /* Direct AIR: libraries loaded from emitted AIR (part of libs MISS),
    * NIR -> AIR emission time, shaders the emitter declined or Metal
    * rejected (then compiled from MSL) */
   uint32_t air_libs, air_fallbacks;
   uint64_t air_emit_us;
   /* Waits for a compile slot, part of lib_us and pso_us */
   uint64_t slot_us;
   /* MESA_KK_PSO_HALVES: render pipeline states compiled as two halves, the
    * halves' time and the pipeline states' own creation after them (both
    * part of pso_us) */
   uint32_t halves;
   uint64_t half_us, half_link_us;
   uint32_t src;
   /* Projection of Metal 4 render pipeline specialization (plan item 6A),
    * set with var: the variant with the blend state of attachments without
    * a format zeroed, and the variant 6A would build, valid when spec_why is
    * 0 (enum kk_pipe_spec_why) */
   bool spec_set;
   uint32_t spec_why;
   uint64_t unused_var, spec_var;
};

/* Why a pipeline cannot use fixed-function blending from an unspecialized
 * parent pipeline state */
enum kk_pipe_spec_why {
   KK_PIPE_SPEC_NO_FS_KEY = BITFIELD_BIT(0),
   /* A color format without a Metal format, or emulated by a swizzle */
   KK_PIPE_SPEC_FORMAT = BITFIELD_BIT(1),
   /* A color format whose Metal format has alpha the Vulkan one lacks */
   KK_PIPE_SPEC_ALPHA = BITFIELD_BIT(2),
   /* Blending enabled on a float format Metal cannot blend */
   KK_PIPE_SPEC_NO_BLEND = BITFIELD_BIT(3),
   KK_PIPE_SPEC_LOGIC_OP = BITFIELD_BIT(4),
   KK_PIPE_SPEC_ADVANCED = BITFIELD_BIT(5),
   KK_PIPE_SPEC_SRC1 = BITFIELD_BIT(6),
   /* A dynamic or non-identity color attachment map */
   KK_PIPE_SPEC_MAP = BITFIELD_BIT(7),
   KK_PIPE_SPEC_WHY_COUNT = 8,
};

struct vk_graphics_pipeline_state;
struct vk_color_blend_state;

/* Zeroes the blend state of the attachments without a format */
void kk_pipe_spec_unused(const VkFormat *formats,
                         struct vk_color_blend_state *cb);
/* The reasons the pipeline is not eligible for 6A; 0 when it is, then the
 * formats are reduced to their class and the attachments' blend state
 * zeroed */
uint32_t kk_pipe_spec_reduce(const struct vk_graphics_pipeline_state *state,
                             VkFormat *formats,
                             struct vk_color_blend_state *cb);

extern __thread struct kk_pipe_log *kk_pipe_cur;

/* The recording of the calling thread, NULL outside a create call */
static inline struct kk_pipe_log *
kk_pipe_log(void)
{
   return unlikely(kk_pipe_log_enabled) ? kk_pipe_cur : NULL;
}

/* Timestamp for the recording sites, 0 with the log disabled */
static inline uint64_t
kk_pipe_time_begin(void)
{
   return unlikely(kk_pipe_log_enabled) ? os_time_get_nano() : 0;
}

static inline void
kk_pipe_log_lib(enum kk_pipe_lib result, uint64_t t0)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log) {
      log->libs[result]++;
      log->lib_us += t0 ? (os_time_get_nano() - t0) / 1000 : 0;
   }
}

static inline void
kk_pipe_log_pso(enum kk_pipe_pso result, uint64_t t0)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log) {
      log->psos[result]++;
      log->pso_us += (os_time_get_nano() - t0) / 1000;
   }
}

/* MESA_KK_PSO_HALVES: a pipeline state compiled as two halves */
static inline void
kk_pipe_log_halves(uint64_t half_ns, uint64_t link_ns)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log) {
      log->halves++;
      log->half_us += half_ns / 1000;
      log->half_link_us += link_ns / 1000;
   }
}

/* A wait of ns for a compile slot */
static inline void
kk_pipe_log_slot(uint64_t ns)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log)
      log->slot_us += ns / 1000;
}

static inline void
kk_pipe_log_src(enum kk_pipe_src src)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log)
      log->src |= src;
}

/* Starts recording log on the calling thread; the caller filled in the stage
 * hashes */
void kk_pipe_log_begin(struct kk_pipe_log *log);
/* Stops recording and prints the kkpipe line */
void kk_pipe_log_end(struct kk_pipe_log *log, const char *kind, int result);

#endif /* KK_STATS_H */
