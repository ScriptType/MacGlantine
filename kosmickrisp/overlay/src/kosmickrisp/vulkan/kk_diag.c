/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * KK_DIAG counters (kk_diag.h); built only with -Dkosmickrisp-diag=true.
 */

#include "kk_diag.h"

#include "kk_cmd_buffer.h"
#include "kk_image_view.h"
#include "kk_nir_fold_gs.h"
#include "kk_queue.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "compiler/shader_enums.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { KK_DIAG_FLAT, KK_DIAG_GS, KK_DIAG_OTHER, KK_DIAG_REASONS };
static const char *const kk_diag_reason_names[KK_DIAG_REASONS] = {"flat", "gs", "other"};

enum { KK_DIAG_PERIOD = 600, KK_DIAG_PLACES = 64 };

static uint64_t kk_diag_presents;
static uint64_t kk_diag_gs_draws, kk_diag_flat_draws;
static uint64_t kk_diag_splits[KK_DIAG_REASONS];

/* GS splits per GS and pass shape; past KK_DIAG_PLACES keys they count as
 * dropped */
static struct kk_diag_place {
   uint64_t gs;
   uint32_t w, h, colors, ds;
   uint64_t count;
} kk_diag_places[KK_DIAG_PLACES];
static unsigned kk_diag_place_used;
static uint64_t kk_diag_place_dropped;
static simple_mtx_t kk_diag_mtx = SIMPLE_MTX_INITIALIZER;

/* The draw being recorded on this thread; the pipeline being compiled */
static _Thread_local struct {
   uint64_t gs;
   bool flat;
} kk_diag_tag;
static _Thread_local struct {
   uint64_t hash, air;
   uint32_t stage;
   bool set;
} kk_diag_reject;

bool
kk_diag_flat_first(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("MESA_KK_DIAG_FLAT_FIRST", false);
   return on;
}

bool
kk_diag_flat_check(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("MESA_KK_DIAG_FLAT_CHECK", false);
   return on;
}

bool
kk_diag_flat_all(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("MESA_KK_DIAG_FLAT_ALL", false);
   return on;
}

static const char *const kk_diag_flat_names[KK_DIAG_FLAT_CLASSES] = {
   "same", "step", "vertex", "unknown"};
static struct {
   uint64_t draws, indexed, indirect, strip, indices;
} kk_diag_flat_stat[KK_DIAG_FLAT_CLASSES];
static uint64_t kk_diag_flat_shaders, kk_diag_flat_unchecked;
static uint32_t *kk_diag_flat_gpu;
static uint64_t kk_diag_all_draws, kk_diag_all_instances;

void
kk_diag_draw_instances(uint64_t instances)
{
   p_atomic_inc(&kk_diag_all_draws);
   p_atomic_add(&kk_diag_all_instances, instances);
}

void
kk_diag_flat_draw(enum kk_diag_flat_class c, bool indexed, bool indirect, bool strip,
                  uint64_t indices)
{
   p_atomic_inc(&kk_diag_flat_stat[c].draws);
   if (indexed)
      p_atomic_inc(&kk_diag_flat_stat[c].indexed);
   if (indirect)
      p_atomic_inc(&kk_diag_flat_stat[c].indirect);
   if (strip)
      p_atomic_inc(&kk_diag_flat_stat[c].strip);
   p_atomic_add(&kk_diag_flat_stat[c].indices, indices);
}

void
kk_diag_flat_counters(uint32_t *counters)
{
   simple_mtx_lock(&kk_diag_mtx);
   kk_diag_flat_gpu = counters;
   simple_mtx_unlock(&kk_diag_mtx);
}

/* "uint2" of "float2", "int2", "uint2"; "ushort..." of the 16-bit types */
static bool
kk_diag_bits_type(char out[16], const char *type)
{
   static const struct {
      const char *name, *bits;
   } types[] = {{"float", "uint"},  {"uint", "uint"},     {"int", "uint"},
                {"half", "ushort"}, {"ushort", "ushort"}, {"short", "ushort"}};
   for (unsigned i = 0; i < ARRAY_SIZE(types); i++) {
      const size_t n = strlen(types[i].name);
      if (!strncmp(type, types[i].name, n) &&
          (type[n] == '\0' || (type[n] >= '2' && type[n] <= '4' && type[n + 1] == '\0'))) {
         snprintf(out, 16, "%s%s", types[i].bits, type + n);
         return true;
      }
   }
   return false;
}

void
kk_diag_flat_msl(char **code, const char *last, bool first, unsigned root_offset)
{
   char *differ = ralloc_strdup(NULL, "");
   char *paint = ralloc_strdup(NULL, "");
   unsigned inputs = 0;
   bool ok = *code != NULL, in_out = false;

   /* The declarations: flat inputs and color outputs */
   for (const char *l = *code; ok && l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
      char type[16], name[32], bits[16];
      unsigned color;
      if (!strncmp(l, "fragment ", 9))
         break;
      if (!strncmp(l, "struct ", 7))
         in_out = !strncmp(l, "struct FragmentOut", 18);
      if (sscanf(l, " vertex_value<%15[a-z0-9]> %31[a-z0-9_] [[user(", type, name) == 2) {
         if (!kk_diag_bits_type(bits, type)) {
            ok = false;
            break;
         }
         for (unsigned v = 0; v < 2; v++) {
            const char *other = v ? last : "second";
            if (v && !strcmp(last, "second"))
               break;
            ralloc_asprintf_append(&differ,
                                   "%sany(as_type<%s>(in.%s.get(vertex_index::first)) != "
                                   "as_type<%s>(in.%s.get(vertex_index::%s)))",
                                   inputs || v ? " || " : "", bits, name, bits, name, other);
         }
         inputs++;
      } else if (in_out && sscanf(l, " %15[a-z0-9] color_%u [[color(", type, &color) == 2) {
         const char *value = !strcmp(type, "float4") || !strcmp(type, "half4")   ? "(1, 0, 1, 1)"
                             : !strcmp(type, "float3") || !strcmp(type, "half3") ? "(1, 0, 1)"
                             : !strcmp(type, "float2") || !strcmp(type, "half2") ? "(1, 0)"
                                                                                 : NULL;
         if (value)
            ralloc_asprintf_append(&paint, "out.color_%u = %s%s; ", color, type, value);
      }
   }

   static const char tail[] = "    return out;\n}";
   char *end = NULL;
   if (ok && inputs) {
      for (char *p = strstr(*code, tail); p; p = strstr(p + 1, tail))
         end = p;
   }
   if (!end) {
      /* Without a color or depth output there is no "out" */
      p_atomic_inc(&kk_diag_flat_unchecked);
      if (inputs)
         fprintf(stderr, "kkflat unchecked shader (%s)\n", ok ? "no output" : "input type");
   } else {
      p_atomic_inc(&kk_diag_flat_shaders);
      char *checked = ralloc_asprintf(
         NULL,
         "%.*s"
         "    device atomic_uint *kk_flat = (device atomic_uint *)"
         "*(constant ulong *)((ulong)&buf0.contents[0] + %uul);\n"
         "    if (kk_flat) {\n"
         "        if (atomic_load_explicit(kk_flat, memory_order_relaxed) == 0u)\n"
         "            atomic_fetch_add_explicit(kk_flat, 1u, memory_order_relaxed);\n"
         "        if (%s) {\n"
         "            atomic_fetch_add_explicit(kk_flat + 1, 1u, memory_order_relaxed);\n"
         "            %s\n"
         "        }\n"
         "    }\n"
         "%s",
         (int)(end - *code), *code, root_offset, differ, paint, end);
      ralloc_free(*code);
      *code = checked;
   }

   if (first && *code) {
      char from[40];
      const int n = snprintf(from, sizeof(from), ";get(vertex_index::%s)", last);
      from[0] = '.';
      /* Only in the shader's own reads: the check comes behind them */
      char *stop = strstr(*code, "    device atomic_uint *kk_flat = ");
      char *out = ralloc_strdup(NULL, "");
      const char *at = *code;
      for (char *p = strstr(at, from); p && (!stop || p < stop); p = strstr(at, from)) {
         ralloc_asprintf_append(&out, "%.*s.get(vertex_index::first)", (int)(p - at), at);
         at = p + n;
      }
      ralloc_asprintf_append(&out, "%s", at);
      ralloc_free(*code);
      *code = out;
   }
   ralloc_free(differ);
   ralloc_free(paint);
}

static const char *const kk_diag_fold_names[] = {
   [KK_FOLD_OK] = "folded",        [KK_FOLD_OFF] = "off",
   [KK_FOLD_STAGES] = "stages",    [KK_FOLD_SHAPE] = "shape",
   [KK_FOLD_INPUTS] = "inputs",    [KK_FOLD_VSWRITE] = "vswrite",
   [KK_FOLD_REPEAT] = "repeat",    [KK_FOLD_COST] = "cost",
   [KK_FOLD_UNBUILT] = "unbuilt",  [KK_FOLD_INDIRECT] = "indirect",
   [KK_FOLD_RESTART] = "restart",  [KK_FOLD_TOPOLOGY] = "topology",
};
static_assert(ARRAY_SIZE(kk_diag_fold_names) == KK_FOLD_WHYS, "a name each");
static uint64_t kk_diag_fold_draws[KK_FOLD_WHYS];

void
kk_diag_fold_draw(unsigned why)
{
   p_atomic_inc(&kk_diag_fold_draws[why]);
}

void
kk_diag_fold_program(uint64_t gs_hash, const struct kk_fold_info *info)
{
   fprintf(stderr,
           "kkfoldgs gs=%016" PRIx64 " why=%s vertices_in=%u indices=%u cost=%u\n",
           gs_hash, kk_diag_fold_names[info->why], info->vertices_in,
           info->indices, info->cost);
}

static uint32_t
kk_diag_fold_flip(void)
{
   static int64_t presents = -1;
   if (presents < 0)
      presents = debug_get_num_option("MESA_KK_DIAG_FOLD_FLIP", 0);
   return (uint32_t)presents;
}

bool
kk_diag_fold_flip_on(void)
{
   const uint32_t flip = kk_diag_fold_flip();
   return !flip || p_atomic_read(&kk_diag_presents) / flip % 2 == 0;
}

bool
kk_diag_fold_now(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("MESA_KK_DIAG_FOLD_NOW", false);
   return on;
}

void
kk_diag_draw(uint64_t gs_hash)
{
   kk_diag_tag.gs = gs_hash;
   kk_diag_tag.flat = false;
   if (gs_hash)
      p_atomic_inc(&kk_diag_gs_draws);
}

void
kk_diag_draw_flat(bool flat_unroll)
{
   kk_diag_tag.flat = flat_unroll;
   if (flat_unroll)
      p_atomic_inc(&kk_diag_flat_draws);
}

void
kk_diag_reject_identity(const void *air, uint32_t air_size, uint64_t hash,
                        uint32_t stage_plus_one)
{
   kk_diag_reject.hash = hash;
   kk_diag_reject.stage = stage_plus_one;
   kk_diag_reject.air = 0;
   if (air && air_size) {
      blake3_hash h;
      _mesa_blake3_compute(air, air_size, h);
      memcpy(&kk_diag_reject.air, h, sizeof(kk_diag_reject.air));
   }
   kk_diag_reject.set = true;
}

void
kk_diag_unroll_split(const struct kk_cmd_buffer *cmd)
{
   const unsigned reason = kk_diag_tag.gs     ? KK_DIAG_GS
                           : kk_diag_tag.flat ? KK_DIAG_FLAT
                                              : KK_DIAG_OTHER;
   p_atomic_inc(&kk_diag_splits[reason]);
   if (reason != KK_DIAG_GS)
      return;

   const struct kk_rendering_state *r = &cmd->state.gfx.render;
   const struct kk_diag_place key = {
      .gs = kk_diag_tag.gs,
      .w = r->area.extent.width,
      .h = r->area.extent.height,
      .colors = r->color_att_count,
      .ds = (r->depth_att.iview ? 1u : 0u) | (r->stencil_att.iview ? 2u : 0u),
   };
   simple_mtx_lock(&kk_diag_mtx);
   unsigned i;
   for (i = 0; i < kk_diag_place_used; i++) {
      const struct kk_diag_place *p = &kk_diag_places[i];
      if (p->gs == key.gs && p->w == key.w && p->h == key.h && p->colors == key.colors &&
          p->ds == key.ds)
         break;
   }
   if (i == kk_diag_place_used && i < KK_DIAG_PLACES) {
      kk_diag_places[i] = key;
      kk_diag_place_used++;
   }
   if (i < KK_DIAG_PLACES)
      kk_diag_places[i].count++;
   else
      kk_diag_place_dropped++;
   simple_mtx_unlock(&kk_diag_mtx);
}

void
kk_diag_air(const char *kind, const char *reason, const char *detail, uint64_t hash)
{
   /* A rejection carries no hash of its own: the identity its site set */
   const bool id = hash == 0 && kk_diag_reject.set;
   const uint32_t stage = id ? kk_diag_reject.stage : 0;
   fprintf(stderr,
           "kkairdiag kind=%s reason=\"%s\" detail=\"%s\" kkhash=%016" PRIx64
           " stage=%s air=%016" PRIx64 "\n",
           kind, reason ? reason : "", detail ? detail : "", id ? kk_diag_reject.hash : hash,
           stage ? _mesa_shader_stage_to_abbrev(stage - 1) : "-", id ? kk_diag_reject.air : 0);
   kk_diag_reject.set = false;
}

void
kk_diag_present(void)
{
   const uint64_t n = p_atomic_inc_return(&kk_diag_presents);
   const uint32_t flip = kk_diag_fold_flip();
   if (flip && n % flip == 0)
      fprintf(stderr, "kkfoldflip presents=%" PRIu64 " mono_ns=%" PRIu64 " fold=%d\n",
              n, kk_stats_mono_ns(), n / flip % 2 == 0);
   if (n % KK_DIAG_PERIOD != 0)
      return;

   simple_mtx_lock(&kk_diag_mtx);
   uint64_t splits[KK_DIAG_REASONS];
   for (unsigned i = 0; i < KK_DIAG_REASONS; i++)
      splits[i] = p_atomic_xchg(&kk_diag_splits[i], 0);
   fprintf(stderr,
           "kkdiag presents=%" PRIu64 " period=%u flat_first=%d gs_draws=%" PRIu64
           " flat_unroll_draws=%" PRIu64,
           n, KK_DIAG_PERIOD, kk_diag_flat_first(), p_atomic_xchg(&kk_diag_gs_draws, 0),
           p_atomic_xchg(&kk_diag_flat_draws, 0));
   for (unsigned i = 0; i < KK_DIAG_REASONS; i++)
      fprintf(stderr, " unroll_split_%s=%" PRIu64, kk_diag_reason_names[i], splits[i]);
   fprintf(stderr, " gsplace_dropped=%" PRIu64 "\n", kk_diag_place_dropped);
   for (unsigned i = 0; i < kk_diag_place_used; i++) {
      const struct kk_diag_place *p = &kk_diag_places[i];
      fprintf(stderr,
              "kkgsplace presents=%" PRIu64 " gs=%016" PRIx64 " area=%ux%u colors=%u ds=%u"
              " splits=%" PRIu64 "\n",
              n, p->gs, p->w, p->h, p->colors, p->ds, p->count);
   }
   fprintf(stderr, "kkfold presents=%" PRIu64 " period=%u", n, KK_DIAG_PERIOD);
   for (unsigned i = 0; i < KK_FOLD_WHYS; i++)
      fprintf(stderr, " %s=%" PRIu64, kk_diag_fold_names[i],
              p_atomic_xchg(&kk_diag_fold_draws[i], 0));
   fprintf(stderr, "\n");
   char line[1024];
   int at = snprintf(line, sizeof(line), "kkflat presents=%" PRIu64 " period=%u flat_first=%d check=%d all=%d"
                     " draws=%" PRIu64 " instances=%" PRIu64,
                     n, KK_DIAG_PERIOD, kk_diag_flat_first(), kk_diag_flat_check(), kk_diag_flat_all(),
                     p_atomic_xchg(&kk_diag_all_draws, 0), p_atomic_xchg(&kk_diag_all_instances, 0));
   for (unsigned i = 0; i < KK_DIAG_FLAT_CLASSES; i++) {
      const char *name = kk_diag_flat_names[i];
      at += snprintf(line + at, sizeof(line) - at,
                     " %s=%" PRIu64 " %s_indexed=%" PRIu64 " %s_indirect=%" PRIu64
                     " %s_strip=%" PRIu64 " %s_indices=%" PRIu64,
                     name, p_atomic_xchg(&kk_diag_flat_stat[i].draws, 0),
                     name, p_atomic_xchg(&kk_diag_flat_stat[i].indexed, 0),
                     name, p_atomic_xchg(&kk_diag_flat_stat[i].indirect, 0),
                     name, p_atomic_xchg(&kk_diag_flat_stat[i].strip, 0),
                     name, p_atomic_xchg(&kk_diag_flat_stat[i].indices, 0));
   }
   fprintf(stderr, "%s check_shaders=%" PRIu64 " unchecked_shaders=%" PRIu64 " check_ran=%u check_differs=%u\n",
           line, p_atomic_read(&kk_diag_flat_shaders), p_atomic_read(&kk_diag_flat_unchecked),
           kk_diag_flat_gpu ? p_atomic_xchg(&kk_diag_flat_gpu[0], 0) : 0,
           kk_diag_flat_gpu ? p_atomic_xchg(&kk_diag_flat_gpu[1], 0) : 0);
   kk_diag_place_used = 0;
   kk_diag_place_dropped = 0;
   memset(kk_diag_places, 0, sizeof(kk_diag_places));
   simple_mtx_unlock(&kk_diag_mtx);
}

/* kk_diag_hold (one queue, its submits come one at a time) */
#define KK_DIAG_HOLD_MAX_MS   16000u
#define KK_DIAG_HOLD_EVENT_MS 3500u
/* Withholding: from when until when the queue waits too */
#define KK_DIAG_HOLD_INSIDE_MS  8000u
#define KK_DIAG_HOLD_OUTSIDE_MS 11500u

static struct {
   mtl_shared_event *event;
   /* The start, and the ends counted from it: a thread that is late makes
    * nothing longer */
   uint64_t start_ns;
   unsigned ms, event_ms;
   /* The first submit whose end is not told */
   uint32_t submit;
   uint64_t seen[KK_RECORD_EVENTS];
} kk_diag_held;
/* While news is withheld; changed under the lock, so that none is lost when it
 * is told */
static bool kk_diag_withheld;
static pthread_mutex_t kk_diag_withheld_mtx = PTHREAD_MUTEX_INITIALIZER;

bool
kk_diag_withhold_done(struct kk_record_row *row)
{
   if (likely(!p_atomic_read(&kk_diag_withheld)))
      return false;
   pthread_mutex_lock(&kk_diag_withheld_mtx);
   const bool withheld =
      kk_diag_withheld && row->submit >= kk_diag_held.submit;
   if (withheld)
      row->pad = 1u;
   pthread_mutex_unlock(&kk_diag_withheld_mtx);
   return withheld;
}

bool
kk_diag_withhold_seen(uint16_t event, uint64_t value)
{
   if (likely(!p_atomic_read(&kk_diag_withheld)))
      return false;
   pthread_mutex_lock(&kk_diag_withheld_mtx);
   const bool withheld = kk_diag_withheld;
   if (withheld)
      kk_diag_held.seen[event] = MAX2(kk_diag_held.seen[event], value);
   pthread_mutex_unlock(&kk_diag_withheld_mtx);
   return withheld;
}

static void
kk_diag_sleep_until(unsigned ms)
{
   const uint64_t end = kk_diag_held.start_ns + ms * 1000000ull;
   for (uint64_t now; (now = kk_stats_host_ns()) < end;) {
      const uint64_t left = end - now;
      nanosleep(&(struct timespec){left / 1000000000u, left % 1000000000u},
                NULL);
   }
}

static void
kk_diag_tell(void)
{
   unsigned count = 0;
   pthread_mutex_lock(&kk_diag_withheld_mtx);
   p_atomic_set(&kk_diag_withheld, false);
   struct kk_record_row *rows =
      (struct kk_record_row *)((char *)kk_record + KK_RECORD_HEAD);
   for (uint32_t i = 0; kk_record && i < KK_RECORD_ROWS; i++) {
      if (rows[i].pad) {
         rows[i].pad = 0u;
         p_atomic_set(&rows[i].done_ns, kk_stats_host_ns());
         count++;
      }
   }
   pthread_mutex_unlock(&kk_diag_withheld_mtx);
   for (uint32_t i = 1; kk_record && i < KK_RECORD_EVENTS; i++)
      kk_record_seen(i, kk_diag_held.seen[i]);
   fprintf(stderr, "kkhold: told again after %u ms, %u commits\n",
           kk_diag_held.ms, count);
}

static void *
kk_diag_tell_later(UNUSED void *data)
{
   kk_diag_sleep_until(kk_diag_held.ms);
   kk_diag_tell();
   return NULL;
}

static void *
kk_diag_release(UNUSED void *data)
{
   kk_diag_sleep_until(kk_diag_held.event_ms);
   mtl_shared_event_set_signaled_value(kk_diag_held.event, 1u);
   fprintf(stderr, "kkhold: released %u ms after the start\n",
           kk_diag_held.event_ms);
   return NULL;
}

static bool
kk_diag_start(void *(*run)(void *))
{
   pthread_t thread;
   if (pthread_create(&thread, NULL, run, NULL) != 0) {
      fprintf(stderr, "kkhold: no timer, nothing is held\n");
      return false;
   }
   pthread_detach(thread);
   return true;
}

/* Once per process, until ms after the start */
static void
kk_diag_wait(struct kk_queue *queue, unsigned ms)
{
   kk_diag_held.event = mtl_new_shared_event(kk_queue_device(queue)->mtl_handle);
   kk_diag_held.event_ms = ms;
   if (!kk_diag_held.event || !kk_diag_start(kk_diag_release))
      return;
   mtl_wait_for_event(queue->mtl_handle, (mtl_event *)kk_diag_held.event, 1u);
   fprintf(stderr, "kkhold: the queue waits until %u ms from submit %u\n", ms,
           queue->record.submit);
}

void
kk_diag_hold(struct kk_queue *queue, const struct vk_queue_submit *submit)
{
   static bool read, over, inside;
   static unsigned picture;
   if (!read) {
      const char *value = os_get_option("MESA_KK_DIAG_HOLD");
      read = true;
      over = !value ||
             sscanf(value, "%u@%u", &kk_diag_held.ms, &picture) != 2 ||
             !kk_diag_held.ms;
      if (value && over)
         fprintf(stderr, "kkhold: MESA_KK_DIAG_HOLD=%s is not MS@PICTURE\n",
                 value);
      kk_diag_held.ms = MIN2(kk_diag_held.ms, KK_DIAG_HOLD_MAX_MS);
   }
   struct kk_device *dev = kk_queue_device(queue);
   if (over || p_atomic_read(&dev->pictures) < picture ||
       (inside && kk_stats_host_ns() - kk_diag_held.start_ns <
                     KK_DIAG_HOLD_INSIDE_MS * 1000000ull))
      return;

   bool work = false;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      const struct kk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct kk_cmd_buffer, vk);
      /* A picture on its way to the display is not held */
      if (cmd->drawable)
         return;
      work |= cmd->metal.cmd_buf != NULL;
   }
   if (!work)
      return;

   if (inside) {
      /* A wait that comes too late finds its event signalled */
      over = true;
      if (kk_stats_host_ns() - kk_diag_held.start_ns <
          KK_DIAG_HOLD_OUTSIDE_MS * 1000000ull)
         kk_diag_wait(queue, KK_DIAG_HOLD_OUTSIDE_MS);
      return;
   }
   kk_diag_held.start_ns = kk_stats_host_ns();
   if (kk_diag_held.ms <= KK_DIAG_HOLD_EVENT_MS) {
      over = true;
      kk_diag_wait(queue, kk_diag_held.ms);
      return;
   }
   inside = kk_diag_held.ms >= KK_DIAG_HOLD_OUTSIDE_MS;
   over = !inside;
   kk_diag_held.submit = queue->record.submit;
   /* Before its end can come */
   p_atomic_set(&kk_diag_withheld, true);
   fprintf(stderr,
           "kkhold: the chip works on, its news is withheld for %u ms from "
           "submit %u, picture %u\n",
           kk_diag_held.ms, kk_diag_held.submit, p_atomic_read(&dev->pictures));
   if (!kk_diag_start(kk_diag_tell_later)) {
      over = true;
      kk_diag_tell();
   }
}
