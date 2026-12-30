/*
 * SPDX-License-Identifier: MIT
 */

#include "kk_stats.h"
#include "kk_format.h"
#include "kk_diag.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "vk_format.h"
#include "vk_graphics_state.h"

#include "util/compress.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/os_misc.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"

#include <inttypes.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

bool kk_stats_enabled;
unsigned kk_stats_level;
uint64_t kk_stats[KK_STAT_COUNT];

bool kk_pipe_log_enabled;
__thread struct kk_pipe_log *kk_pipe_cur;

bool kk_census_enabled;
__thread uint32_t kk_census_site;
uint64_t kk_census[KK_CENSUS_SITES][KK_CENSUS_FIELDS];

PUBLIC void
kk_census_set_site(uint32_t site)
{
   kk_census_site = site % KK_CENSUS_SITES;
}

PUBLIC const uint64_t *
kk_census_counters(uint32_t *sites, uint32_t *fields)
{
   kk_stats_init();
   *sites = KK_CENSUS_SITES;
   *fields = KK_CENSUS_FIELDS;
   return kk_census_enabled ? &kk_census[0][0] : NULL;
}

const char *const kk_stat_origin_names[KK_ORIGIN_COUNT] = {
   [KK_ORIGIN_OTHER] = "other",
   [KK_ORIGIN_DRAW_UNROLL] = "draw_unroll",
   [KK_ORIGIN_POST_RENDER_WRITE] = "post_render_write",
   [KK_ORIGIN_COPY] = "copy",
   [KK_ORIGIN_BLIT] = "blit",
   [KK_ORIGIN_QUERY] = "query",
   [KK_ORIGIN_DISPATCH] = "dispatch",
   [KK_ORIGIN_CLEAR] = "clear",
   [KK_ORIGIN_END_BARRIER] = "end_barrier",
};

const char *const kk_gputime_stage_names[KK_GPUTIME_STAGE_COUNT] = {
   [KK_GPUTIME_STAGE_CS] = "cs",
   [KK_GPUTIME_STAGE_TS] = "ts",
   [KK_GPUTIME_STAGE_MS] = "ms",
   [KK_GPUTIME_STAGE_KK] = "kk",
};

/* The kkperf line format: keys in this order, after mono_ns, gpu_busy_ns,
 * busy_rejected and busy_clipped_ns */
static const struct {
   const char *name;
   enum kk_stat stat;
} kk_stat_keys[] = {
   {"commits", KK_STAT_COMMITS},
   {"render_enc", KK_STAT_RENDER_ENC},
   {"compute_enc", KK_STAT_COMPUTE_ENC},
   {"draws", KK_STAT_DRAWS},
   {"end_barriers", KK_STAT_END_BARRIERS},
   {"unroll_u8", KK_STAT_UNROLL_U8},
   {"unroll_strip16", KK_STAT_UNROLL_STRIP16},
   {"unroll_fan", KK_STAT_UNROLL_FAN},
   {"unroll_robust", KK_STAT_UNROLL_ROBUST},
   {"unroll_restart", KK_STAT_UNROLL_RESTART},
   {"unroll_flat", KK_STAT_UNROLL_FLAT},
   {"unroll_adj", KK_STAT_UNROLL_ADJ},
   {"unroll_predicated", KK_STAT_UNROLL_PREDICATED},
   {"end_barrier_render_vis", KK_STAT_END_BARRIER_RENDER_VIS},
   {"end_barrier_render", KK_STAT_END_BARRIER_RENDER},
   {"end_barrier_compute", KK_STAT_END_BARRIER_COMPUTE},
   {"visibility_encoders", KK_STAT_VISIBILITY_ENCODERS},
   {"presents", KK_STAT_PRESENTS},
   {"origin_draw_unroll", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_DRAW_UNROLL},
   {"origin_post_render_write",
    KK_STAT_ORIGIN_FIRST + KK_ORIGIN_POST_RENDER_WRITE},
   {"origin_copy", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_COPY},
   {"origin_blit", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_BLIT},
   {"origin_query", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_QUERY},
   {"origin_dispatch", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_DISPATCH},
   {"origin_clear", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_CLEAR},
   {"origin_end_barrier", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_END_BARRIER},
   {"origin_other", KK_STAT_ORIGIN_FIRST + KK_ORIGIN_OTHER},
   {"post_render_write_batches", KK_STAT_POST_RENDER_WRITE_BATCHES},
   {"post_render_writes", KK_STAT_POST_RENDER_WRITES},
   {"unroll_flat_indexed", KK_STAT_UNROLL_FLAT_INDEXED},
   {"unroll_flat_indirect", KK_STAT_UNROLL_FLAT_INDIRECT},
   {"unroll_flat_strip", KK_STAT_UNROLL_FLAT_STRIP},
   {"flat_rotated", KK_STAT_FLAT_ROTATED},
   {"flat_pervertex", KK_STAT_FLAT_PERVERTEX},
   {"sparse_binds", KK_STAT_SPARSE_BINDS},
   {"dep_cs_dispatches", KK_STAT_DEP_CS_DISPATCHES},
   {"dep_cs_pairs", KK_STAT_DEP_CS_PAIRS},
   {"dep_cs_pair_other", KK_STAT_DEP_CS_PAIR_OTHER},
   {"dep_cs_pair_nobarrier", KK_STAT_DEP_CS_PAIR_NOBARRIER},
   {"dep_cs_pair_barrier", KK_STAT_DEP_CS_PAIR_BARRIER},
   {"lib_compiles", KK_STAT_LIB_COMPILES},
   {"lib_compile_us", KK_STAT_LIB_COMPILE_US},
   {"lib_hits", KK_STAT_LIB_HITS},
   {"lib_dedup_waits", KK_STAT_LIB_DEDUP_WAITS},
   {"lib_src_bytes", KK_STAT_LIB_SRC_BYTES},
   {"pso_creates", KK_STAT_PSO_CREATES},
   {"pso_us", KK_STAT_PSO_US},
   {"vis_encoders_split", KK_STAT_VIS_ENCODERS_SPLIT},
   {"lib_bincache_hits", KK_STAT_LIB_BINCACHE_HITS},
   {"lib_bincache_load_us", KK_STAT_LIB_BINCACHE_LOAD_US},
   {"lib_bincache_misses", KK_STAT_LIB_BINCACHE_MISSES},
   {"lib_bincache_store_fail", KK_STAT_LIB_BINCACHE_STORE_FAIL},
   {"pso_archive_files", KK_STAT_PSO_ARCHIVE_FILES},
   {"pso_archive_dropped", KK_STAT_PSO_ARCHIVE_DROPPED},
   {"pso_archive_hits", KK_STAT_PSO_ARCHIVE_HITS},
   {"pso_archive_misses", KK_STAT_PSO_ARCHIVE_MISSES},
   {"pso_archive_writes", KK_STAT_PSO_ARCHIVE_WRITES},
   {"pso_archive_write_fail", KK_STAT_PSO_ARCHIVE_WRITE_FAIL},
   {"copy_scatter_dispatches", KK_STAT_COPY_SCATTER_DISPATCHES},
   {"copy_scatter_regions", KK_STAT_COPY_SCATTER_REGIONS},
   {"copy_blit_regions", KK_STAT_COPY_BLIT_REGIONS},
   {"mesh_draws", KK_STAT_MESH_DRAWS},
   {"copy_image_regions", KK_STAT_COPY_IMAGE_REGIONS},
   {"copy_image_buffer_regions", KK_STAT_COPY_IMAGE_BUFFER_REGIONS},
   {"copy_image_bytes", KK_STAT_COPY_IMAGE_BYTES},
   {"copy_image_buffer_bytes", KK_STAT_COPY_IMAGE_BUFFER_BYTES},
   {"cmd_bo_creates", KK_STAT_CMD_BO_CREATES},
   {"cmd_bo_destroys", KK_STAT_CMD_BO_DESTROYS},
   {"cmd_bo_free_max", KK_STAT_CMD_BO_FREE_MAX},
   {"cmd_pools_live", KK_STAT_CMD_POOLS_LIVE},
   {"null_desc_sampled", KK_STAT_NULL_DESC_SAMPLED},
   {"null_desc_combined", KK_STAT_NULL_DESC_COMBINED},
   {"null_desc_storage", KK_STAT_NULL_DESC_STORAGE},
   {"null_desc_input_att", KK_STAT_NULL_DESC_INPUT_ATT},
   {"lib_bincache_get_ns", KK_STAT_LIB_BINCACHE_GET_NS},
   {"lib_bincache_inflate_ns", KK_STAT_LIB_BINCACHE_INFLATE_NS},
   {"lib_bincache_mtl_ns", KK_STAT_LIB_BINCACHE_MTL_NS},
   {"lib_bincache_bytes", KK_STAT_LIB_BINCACHE_BYTES},
   {"lib_bincheck_reads", KK_STAT_LIB_BINCHECK_READS},
   {"lib_bincheck_ns", KK_STAT_LIB_BINCHECK_NS},
   {"pso_archive_load_ns", KK_STAT_PSO_ARCHIVE_LOAD_NS},
   {"lib_bincache_get_max_ns", KK_STAT_LIB_BINCACHE_GET_MAX_NS},
   {"post_render_write_scans", KK_STAT_POST_RENDER_WRITE_SCANS},
   {"push_desc_uploads", KK_STAT_PUSH_DESC_UPLOADS},
   {"push_desc_bytes", KK_STAT_PUSH_DESC_BYTES},
   {"push_verify_checks", KK_STAT_PUSH_VERIFY_CHECKS},
   {"push_verify_mismatches", KK_STAT_PUSH_VERIFY_MISMATCHES},
   {"partial_area_passes", KK_STAT_PARTIAL_AREA_PASSES},
   {"sparse_barriers", KK_STAT_SPARSE_BARRIERS},
   {"dep_cmd_buffers", KK_STAT_DEP_CMD_BUFFERS},
   {"dep_render_encoders", KK_STAT_DEP_RENDER_ENCODERS},
   {"dep_compute_encoders", KK_STAT_DEP_COMPUTE_ENCODERS},
   {"dep_fence_waits", KK_STAT_DEP_FENCE_WAITS},
   {"dep_sync_waits", KK_STAT_DEP_SYNC_WAITS},
   {"dep_alias_compute", KK_STAT_DEP_ALIAS_COMPUTE},
   {"dep_alias_render", KK_STAT_DEP_ALIAS_RENDER},
   {"dep_alias_writers", KK_STAT_DEP_ALIAS_WRITERS},
   {"dep_own_waits", KK_STAT_DEP_OWN_WAITS},
   {"dep_cb_drains", KK_STAT_DEP_CB_DRAINS},
   {"dep_full_unknown", KK_STAT_DEP_FULL_UNKNOWN},
   {"dep_full_wait_all", KK_STAT_DEP_FULL_WAIT_ALL},
   {"dep_full_missing", KK_STAT_DEP_FULL_MISSING},
   {"dep_full_poisoned", KK_STAT_DEP_FULL_POISONED},
   {"dep_stage_barriers", KK_STAT_DEP_STAGE_BARRIERS},
   {"dep_cross_barriers", KK_STAT_DEP_CROSS_BARRIERS},
   {"dep_untagged", KK_STAT_DEP_UNTAGGED},
   {"residency_commits", KK_STAT_RESIDENCY_COMMITS},
   {"residency_import_commits", KK_STAT_RESIDENCY_IMPORT_COMMITS},
   {"residency_commit_ns", KK_STAT_RESIDENCY_COMMIT_NS},
   {"pipe_fail_rejected", KK_STAT_PIPE_FAIL_REJECTED},
   {"pipe_fail_given_up", KK_STAT_PIPE_FAIL_GIVEN_UP},
   {"pipe_lent", KK_STAT_PIPE_LENT},
   {"pipe_fail_service_lost", KK_STAT_PIPE_FAIL_SERVICE_LOST},
   {"tess_draws", KK_STAT_TESS_DRAWS},
   {"tess_draws_indirect", KK_STAT_TESS_DRAWS_INDIRECT},
};
static_assert(ARRAY_SIZE(kk_stat_keys) == KK_STAT_COUNT,
              "every counter must be printed");

/* Protects the GPU busy accounting and the print rate limit. */
static simple_mtx_t kk_stats_mtx = SIMPLE_MTX_INITIALIZER;
/* Length of the union of all reported [GPUStartTime, GPUEndTime] intervals,
 * in seconds */
static double kk_stats_gpu_busy_s;
/* The most recent part of that union: disjoint intervals sorted by start.
 * When it is full, the oldest interval is dropped. */
#define KK_STATS_BUSY_INTERVALS 256
static struct kk_stats_interval {
   double start, end;
} kk_stats_busy[KK_STATS_BUSY_INTERVALS];
static unsigned kk_stats_busy_count;
/* End of the newest dropped interval. Whether time before it is covered is
 * no longer known, so late feedback only counts from here on. */
static double kk_stats_busy_horizon;
/* Intervals longer than KK_STATS_BUSY_MAX_S or starting more than that before
 * the horizon: implausible timestamps, not counted. */
#define KK_STATS_BUSY_MAX_S 1.0
static uint64_t kk_stats_busy_rejected;
/* Time cut off late feedback at the horizon, in seconds */
static double kk_stats_busy_clipped_s;
static uint64_t kk_stats_last_print_ns;

/* Commit timing (kk_stats_feedback): commit -> GPU start, GPU start -> end,
 * GPU end -> completion handler. The maxima restart at every kkperf line. */
enum { KK_CT_C2S, KK_CT_S2E, KK_CT_E2H, KK_CT_COUNT };
static const char *const kk_ct_names[KK_CT_COUNT] = {"c2s", "s2e", "e2h"};
static uint64_t kk_ct_max_ns[KK_CT_COUNT], kk_ct_sum_ns[KK_CT_COUNT];
static uint64_t kk_ct_timed, kk_ct_bad;
static uint64_t kk_ct_idle_max_ns, kk_ct_idle_sum_ns, kk_ct_idle;
/* Timed commits whose completion handler has not started (atomic) */
static uint32_t kk_ct_inflight;

/* MESA_KK_STATS=2 state, protected by kk_stats_mtx. The categories add up
 * to the GPU time of the sampled command buffers. */
static unsigned kk_gputime_sample = 1;
static uint64_t kk_gputime_ns[KK_GPUTIME_CAT_COUNT];
static uint64_t kk_gputime_count[KK_GPUTIME_CAT_COUNT];
static uint64_t kk_gputime_commits, kk_gputime_invalid, kk_gputime_overflow;
/* Sampled recordings that found every batch in use */
static uint64_t kk_gputime_untimed;
static char kk_gputime_names[KK_GPUTIME_CAT_COUNT][32];

/* The most expensive single encoders since the last top list */
#define KK_GPUTIME_TOP 12
#define KK_GPUTIME_TOP_PERIOD_NS 5000000000ull
static struct {
   uint64_t ns;
   uint8_t cat;
   char label[KK_GPUTIME_LABEL];
} kk_gputime_top[KK_GPUTIME_TOP];
static unsigned kk_gputime_top_count;
static uint64_t kk_gputime_top_start_ns;
static uint64_t kk_gputime_top_start_presents;

/* GPU time per lead pipeline (struct kk_gputime_pipe) of the timed encoders
 * since the last top list, an open addressing table; encoders whose
 * pipeline found it full count as dropped */
#define KK_GPUTIME_PIPE_SLOTS 1024
#define KK_GPUTIME_PIPE_TOP   16
/* MESA_KK_STATS=3 lists more */
#define KK_GPUTIME_PIPE_TOP_SOLO 32
static struct kk_gputime_pipe_total {
   /* Its fields summed over the encoders it led, grid the largest */
   struct kk_gputime_pipe pipe;
   uint64_t ns;
   /* Encoders it led, and of those the ones without another pipeline */
   uint32_t enc, solo;
   bool used;
} kk_gputime_pipe_totals[KK_GPUTIME_PIPE_SLOTS];
static unsigned kk_gputime_pipe_used, kk_gputime_pipe_dropped;

/* MESA_KK_STATS=3: GPU time of the solo libkk encoders of at most 8 threads
 * since the last top list, the first KK_GPUTIME_REF_MAX of them kept; their
 * median is what an encoder costs beyond its work (kkgpuref) */
#define KK_GPUTIME_REF_MAX 16384
static uint32_t kk_gputime_ref_ns[KK_GPUTIME_REF_MAX];
static unsigned kk_gputime_ref_count;

/* GPU time per render encoder shape (struct kk_gputime_pass) since the
 * last top list, an open addressing table keyed by size class, attachments
 * and their load and store actions, sample count and draws bucket; encoders
 * whose shape found it full are not counted */
#define KK_GPUTIME_PASS_SLOTS 512
#define KK_GPUTIME_PASS_TOP   24
static struct kk_gputime_pass_total {
   /* The key, with w and h of the largest encoder (by pixels) and draws
    * replaced by the draws bucket */
   struct kk_gputime_pass pass;
   uint8_t size;
   uint64_t ns;
   uint32_t enc;
   bool used;
} kk_gputime_pass_totals[KK_GPUTIME_PASS_SLOTS];
static unsigned kk_gputime_pass_used;

/* GPU time per exact kkgpuwide encoder detail since the last top list, an
 * open addressing table; encoders that found it full are not counted */
#define KK_GPUTIME_WIDE_SLOTS 256
#define KK_GPUTIME_WIDE_TOP   16
/* The key, zeroed before it is filled so that memcmp compares it */
struct kk_gputime_wide_key {
   struct kk_gputime_wide wide;
   uint64_t load, store;
   uint32_t w, h, draws;
   uint16_t att;
};
static struct kk_gputime_wide_total {
   struct kk_gputime_wide_key key;
   uint64_t ns;
   uint32_t enc;
   bool used;
} kk_gputime_wide_totals[KK_GPUTIME_WIDE_SLOTS];
static unsigned kk_gputime_wide_used;

/* KK_GPUTIME_HEAP_BATCHES batches sharing one counter heap */
struct kk_gputime_heap {
   mtl_counter_heap *heap;
   struct kk_gputime batch[KK_GPUTIME_HEAP_BATCHES];
};
static struct kk_gputime_heap *kk_gputime_heaps[KK_GPUTIME_MAX_HEAPS];
static unsigned kk_gputime_heap_count;
/* Set once creating a heap failed; no further heap is attempted */
static bool kk_gputime_heap_failed;

/* Batches ready for another recording */
static struct kk_gputime
   *kk_gputime_pool[KK_GPUTIME_MAX_HEAPS * KK_GPUTIME_HEAP_BATCHES];
static unsigned kk_gputime_pool_count;
static uint32_t kk_gputime_recordings;

static void
kk_stats_init_once(void)
{
   /* Accepts the boolean spellings for level 1 */
   const char *level = os_get_option("MESA_KK_STATS");
   kk_stats_level = debug_parse_bool_option(level, false)
                       ? 1
                       : MAX2(debug_parse_num_option(level, 0), 0);
   kk_stats_enabled = kk_stats_level > 0;
#ifdef HAVE_COMPRESSION
   /* The inflate part of library binary loads (lib_bincache_inflate_ns).
    * Set before this device loads any library; an inflate on another thread
    * racing this first device creation may go uncounted. */
   if (kk_stats_enabled)
      p_atomic_set(&util_compress_time_inflate, true);
#endif
   kk_pipe_log_enabled = debug_get_bool_option("MESA_KK_PIPELINE_LOG", false);
   kk_census_enabled = debug_get_bool_option("MESA_KK_CENSUS", false);
   kk_gputime_sample = MAX2(debug_get_num_option("MESA_KK_STATS_SAMPLE", 1), 1);

   for (unsigned i = 0; i < KK_ORIGIN_COUNT; i++) {
      snprintf(kk_gputime_names[i], sizeof(kk_gputime_names[i]), "compute_%s",
               kk_stat_origin_names[i]);
   }
   static const char *const buckets[] = {"d0", "d1_9", "d10_99", "d100p"};
   for (unsigned i = 0; i < 16; i++) {
      snprintf(kk_gputime_names[KK_GPUTIME_RENDER + i],
               sizeof(kk_gputime_names[0]), "render_%s_%s_%s",
               i & 8 ? "big" : "small", i & 4 ? "vis" : "novis",
               buckets[i & 3]);
   }
   snprintf(kk_gputime_names[KK_GPUTIME_RENDER_MESH],
            sizeof(kk_gputime_names[0]), "render_small_mesh");
   snprintf(kk_gputime_names[KK_GPUTIME_RENDER_MESH + 1],
            sizeof(kk_gputime_names[0]), "render_big_mesh");
}

void
kk_stats_init(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, kk_stats_init_once);
}

bool
kk_stats_commit_begin(void)
{
   return p_atomic_inc_return(&kk_ct_inflight) == 1;
}

void
kk_stats_commit_end(void)
{
   p_atomic_dec(&kk_ct_inflight);
}

uint64_t
kk_stats_host_ns(void)
{
#ifdef __APPLE__
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
   return os_time_get_nano();
#endif
}

uint64_t
kk_stats_mono_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Lookup durations in 1/4-octave buckets: bucket 4 * e + f holds
 * [(4 + f) << (e - 2), (5 + f) << (e - 2)) for e >= 2 (exact below 4 ns) */
#define KK_BINCACHE_HIST 256
static uint64_t kk_bincache_hist[KK_BINCACHE_HIST];

static unsigned
kk_bincache_bucket(uint64_t ns)
{
   if (ns < 4)
      return ns;
   const unsigned e = 63 - __builtin_clzll(ns);
   return MIN2(4 * e + ((ns >> (e - 2)) & 3), KK_BINCACHE_HIST - 1);
}

static uint64_t
kk_bincache_bucket_end(unsigned b)
{
   if (b < 4)
      return b;
   return (uint64_t)(5 + (b & 3)) << (b / 4 - 2);
}

void
kk_stats_bincache_get_ns(uint64_t ns)
{
   if (unlikely(kk_stats_enabled)) {
      p_atomic_inc(&kk_bincache_hist[kk_bincache_bucket(ns)]);
      kk_stat_max(KK_STAT_LIB_BINCACHE_GET_MAX_NS, ns);
   }
}

/* Upper bounds of the buckets holding the 50th and 99th percentile, from
 * one snapshot of the histogram (0 without lookups) */
static void
kk_bincache_quantiles(uint64_t *p50, uint64_t *p99)
{
   uint64_t counts[KK_BINCACHE_HIST], total = 0;
   for (unsigned i = 0; i < KK_BINCACHE_HIST; i++)
      total += counts[i] = p_atomic_read(&kk_bincache_hist[i]);
   *p50 = *p99 = 0;
   if (!total)
      return;
   const uint64_t r50 = (total * 50 + 99) / 100, r99 = (total * 99 + 99) / 100;
   uint64_t seen = 0;
   bool have50 = false;
   for (unsigned i = 0; i < KK_BINCACHE_HIST; i++) {
      seen += counts[i];
      if (!have50 && seen >= r50) {
         *p50 = kk_bincache_bucket_end(i);
         have50 = true;
      }
      if (seen >= r99) {
         *p99 = kk_bincache_bucket_end(i);
         return;
      }
   }
}

/* Prints one kkperf line; called with kk_stats_mtx held, so lines reach
 * stderr in mono_ns order, one write each. */
static void
kk_stats_print_locked(uint64_t now)
{
   char line[8192];
   size_t size = sizeof(line);
   int len = snprintf(line, size,
                      "kkperf mono_ns=%" PRIu64 " gpu_busy_ns=%" PRIu64
                      " busy_rejected=%" PRIu64 " busy_clipped_ns=%" PRIu64,
                      now, (uint64_t)(kk_stats_gpu_busy_s * 1e9),
                      kk_stats_busy_rejected,
                      (uint64_t)(kk_stats_busy_clipped_s * 1e9));
   for (unsigned i = 0; i < ARRAY_SIZE(kk_stat_keys); i++) {
      len += snprintf(line + len, size - len, " %s=%" PRIu64,
                      kk_stat_keys[i].name,
                      p_atomic_read(&kk_stats[kk_stat_keys[i].stat]));
   }
   uint64_t p50, p99;
   kk_bincache_quantiles(&p50, &p99);
   len += snprintf(line + len, size - len,
                   " lib_bincache_get_p50_ns=%" PRIu64
                   " lib_bincache_get_p99_ns=%" PRIu64, p50, p99);
   for (unsigned i = 0; i < KK_CT_COUNT; i++) {
      len += snprintf(line + len, size - len,
                      " %s_max_ns=%" PRIu64 " %s_sum_ns=%" PRIu64,
                      kk_ct_names[i], kk_ct_max_ns[i], kk_ct_names[i],
                      kk_ct_sum_ns[i]);
      kk_ct_max_ns[i] = 0;
   }
   len += snprintf(line + len, size - len,
                   " c2s_idle_max_ns=%" PRIu64 " c2s_idle_sum_ns=%" PRIu64
                   " commits_idle=%" PRIu64 " commits_timed=%" PRIu64
                   " commits_time_bad=%" PRIu64,
                   kk_ct_idle_max_ns, kk_ct_idle_sum_ns, kk_ct_idle,
                   kk_ct_timed, kk_ct_bad);
   kk_ct_idle_max_ns = 0;
   if (kk_stats_level >= 2) {
      len += snprintf(line + len, size - len,
                      " gputime_commits=%" PRIu64 " gputime_invalid=%" PRIu64
                      " gputime_overflow=%" PRIu64 " gputime_untimed=%" PRIu64
                      " gputime_heaps=%u",
                      kk_gputime_commits, kk_gputime_invalid,
                      kk_gputime_overflow, kk_gputime_untimed,
                      kk_gputime_heap_count);
      for (unsigned i = 0; i < KK_GPUTIME_CAT_COUNT; i++) {
         len += snprintf(line + len, size - len,
                         " gpu_ns_%s=%" PRIu64 " count_%s=%" PRIu64,
                         kk_gputime_names[i], kk_gputime_ns[i],
                         kk_gputime_names[i], kk_gputime_count[i]);
      }
   }
   len += snprintf(line + len, size - len, "\n");
   kk_stats_last_print_ns = now;

   ssize_t ret = write(STDERR_FILENO, line, MIN2((size_t)len, size - 1));
   (void)ret;
}

/* Adds [start, end] to the busy union; called with kk_stats_mtx held. */
static void
kk_stats_add_busy_locked(double start, double end)
{
   if (!(end > start))
      return;

   if (end - start > KK_STATS_BUSY_MAX_S ||
       start < kk_stats_busy_horizon - KK_STATS_BUSY_MAX_S) {
      kk_stats_busy_rejected++;
      return;
   }

   /* Feedback older than the dropped intervals may overlap them; only the
    * part after the horizon can still be counted correctly. */
   if (start < kk_stats_busy_horizon) {
      kk_stats_busy_clipped_s += MIN2(end, kk_stats_busy_horizon) - start;
      start = kk_stats_busy_horizon;
      if (!(end > start))
         return;
   }

   /* Only count the part no stored interval covers yet; they are disjoint. */
   double covered = 0.0;
   for (unsigned i = 0; i < kk_stats_busy_count; i++) {
      const struct kk_stats_interval *b = &kk_stats_busy[i];
      double overlap = MIN2(end, b->end) - MAX2(start, b->start);
      if (overlap > 0.0)
         covered += overlap;
   }
   kk_stats_gpu_busy_s += (end - start) - covered;

   /* Absorb every stored interval that overlaps or touches [start, end] and
    * insert the result in start order. */
   struct kk_stats_interval merged[KK_STATS_BUSY_INTERVALS + 1];
   unsigned count = 0;
   for (unsigned i = 0; i < kk_stats_busy_count; i++) {
      const struct kk_stats_interval *b = &kk_stats_busy[i];
      if (b->end < start || b->start > end) {
         merged[count++] = *b;
      } else {
         start = MIN2(start, b->start);
         end = MAX2(end, b->end);
      }
   }
   unsigned pos = count;
   while (pos > 0 && merged[pos - 1].start > start) {
      merged[pos] = merged[pos - 1];
      pos--;
   }
   merged[pos] = (struct kk_stats_interval){start, end};
   count++;

   /* Drop the oldest interval when full */
   unsigned first = count > KK_STATS_BUSY_INTERVALS ? 1 : 0;
   if (first)
      kk_stats_busy_horizon = MAX2(kk_stats_busy_horizon, merged[0].end);
   kk_stats_busy_count = count - first;
   memcpy(kk_stats_busy, merged + first,
          kk_stats_busy_count * sizeof(kk_stats_busy[0]));
}

/* Called from the command buffer completion callbacks. Prints a line when
 * none was printed for a second, e.g. when nothing is presented. */
void
kk_stats_feedback(const struct mtl_feedback_data *data)
{
   if (likely(!kk_stats_enabled))
      return;

   simple_mtx_lock(&kk_stats_mtx);

   /* Feedback can arrive out of order from several threads; overlapping
    * command buffers must not be counted twice. */
   kk_stats_add_busy_locked(data->gpu_start, data->gpu_end);

   if (data->commit_ns && data->handler_ns) {
      /* Range-checked as doubles before the conversion (seconds) */
      const double c = data->commit_ns / 1e9, h = data->handler_ns / 1e9;
      if (data->gpu_start >= c && data->gpu_end >= data->gpu_start &&
          data->gpu_end <= h) {
         const uint64_t t[4] = {data->commit_ns,
                                (uint64_t)(data->gpu_start * 1e9),
                                (uint64_t)(data->gpu_end * 1e9),
                                data->handler_ns};
         for (unsigned i = 0; i < KK_CT_COUNT; i++) {
            /* Rounding of the double seconds can cross a host stamp */
            const uint64_t ns = t[i + 1] > t[i] ? t[i + 1] - t[i] : 0;
            kk_ct_sum_ns[i] += ns;
            kk_ct_max_ns[i] = MAX2(kk_ct_max_ns[i], ns);
         }
         if (data->commit_idle) {
            const uint64_t ns = t[1] > t[0] ? t[1] - t[0] : 0;
            kk_ct_idle_sum_ns += ns;
            kk_ct_idle_max_ns = MAX2(kk_ct_idle_max_ns, ns);
            kk_ct_idle++;
         }
         kk_ct_timed++;
      } else {
         kk_ct_bad++;
      }
   }

   uint64_t now = kk_stats_mono_ns();
   if (now - kk_stats_last_print_ns >= 1000000000ull)
      kk_stats_print_locked(now);

   simple_mtx_unlock(&kk_stats_mtx);
}

/* Called when a drawable present is submitted (vkQueuePresentKHR). */
void
kk_stats_present(void)
{
#ifdef KK_DIAG
   kk_diag_present();
#endif
   if (likely(!kk_stats_enabled))
      return;

   p_atomic_inc(&kk_stats[KK_STAT_PRESENTS]);

   simple_mtx_lock(&kk_stats_mtx);
   kk_stats_print_locked(kk_stats_mono_ns());
   simple_mtx_unlock(&kk_stats_mtx);
}

/* Creates a heap for KK_GPUTIME_HEAP_BATCHES more batches and pools all but
 * the returned one; kk_stats_mtx held. */
static struct kk_gputime *
kk_gputime_heap_create_locked(mtl_device *dev)
{
   const uint32_t entries = KK_GPUTIME_MAX_ENCODERS + 1;
   uint64_t freq = mtl_device_timestamp_frequency(dev);
   struct kk_gputime_heap *h = calloc(1, sizeof(*h));
   if (h)
      h->heap = mtl_new_timestamp_counter_heap(
         dev, KK_GPUTIME_HEAP_BATCHES * entries);
   if (!h || !h->heap || !freq) {
      if (h && h->heap)
         mtl_release(h->heap);
      free(h);
      kk_gputime_heap_failed = true;
      return NULL;
   }
   /* Fresh heaps are not guaranteed to read 0. The whole heap, see
    * kk_gputime_release. */
   mtl_counter_heap_invalidate(h->heap, 0, KK_GPUTIME_HEAP_BATCHES * entries);

   for (unsigned i = 0; i < KK_GPUTIME_HEAP_BATCHES; i++) {
      struct kk_gputime *gt = &h->batch[i];
      gt->dev = dev;
      gt->heap = h->heap;
      gt->base = i * entries;
      gt->ns_per_tick = 1e9 / (double)freq;
      if (i)
         kk_gputime_pool[kk_gputime_pool_count++] = gt;
   }
   kk_gputime_heaps[kk_gputime_heap_count++] = h;
   return &h->batch[0];
}

struct kk_gputime *
kk_gputime_acquire(mtl_device *dev)
{
   if (p_atomic_inc_return(&kk_gputime_recordings) % kk_gputime_sample)
      return NULL;

   struct kk_gputime *gt = NULL;
   simple_mtx_lock(&kk_stats_mtx);
   for (unsigned i = 0; i < kk_gputime_pool_count; i++) {
      if (kk_gputime_pool[i]->dev == dev) {
         gt = kk_gputime_pool[i];
         kk_gputime_pool[i] = kk_gputime_pool[--kk_gputime_pool_count];
         break;
      }
   }
   if (!gt && !kk_gputime_heap_failed &&
       kk_gputime_heap_count < KK_GPUTIME_MAX_HEAPS)
      gt = kk_gputime_heap_create_locked(dev);
   if (!gt)
      kk_gputime_untimed++;
   simple_mtx_unlock(&kk_stats_mtx);
   return gt;
}

/* The GPU must be done with the batch: completed or never committed.
 *
 * The entries are not invalidated: invalidateCounterRange ignores the range
 * location (macOS 27, AGX) and would clear the first entries of the heap,
 * which belong to another batch. A completed recording rewrote all of its
 * entries, and a stale one shows up as end < begin. */
void
kk_gputime_release(struct kk_gputime *gt)
{
   gt->count = 0;
   gt->overflow = 0;

   simple_mtx_lock(&kk_stats_mtx);
   kk_gputime_pool[kk_gputime_pool_count++] = gt;
   simple_mtx_unlock(&kk_stats_mtx);
}

/* Frees the heaps of dev whose batches are all back in the pool. A batch
 * whose completion handler has not run yet keeps its heap alive and pooled. */
void
kk_gputime_device_finish(mtl_device *dev)
{
   simple_mtx_lock(&kk_stats_mtx);
   for (unsigned i = 0; i < kk_gputime_heap_count;) {
      struct kk_gputime_heap *h = kk_gputime_heaps[i];
      const struct kk_gputime *end = h->batch + KK_GPUTIME_HEAP_BATCHES;
      unsigned pooled = 0;
      for (unsigned j = 0; j < kk_gputime_pool_count; j++) {
         if (kk_gputime_pool[j] >= h->batch && kk_gputime_pool[j] < end)
            pooled++;
      }
      if (h->batch[0].dev != dev || pooled != KK_GPUTIME_HEAP_BATCHES) {
         i++;
         continue;
      }

      for (unsigned j = 0; j < kk_gputime_pool_count;) {
         if (kk_gputime_pool[j] >= h->batch && kk_gputime_pool[j] < end)
            kk_gputime_pool[j] = kk_gputime_pool[--kk_gputime_pool_count];
         else
            j++;
      }
      mtl_release(h->heap);
      free(h);
      kk_gputime_heaps[i] = kk_gputime_heaps[--kk_gputime_heap_count];
   }
   simple_mtx_unlock(&kk_stats_mtx);
}

/* Keeps the KK_GPUTIME_TOP most expensive encoders; kk_stats_mtx held. */
static void
kk_gputime_top_add_locked(uint64_t ns, uint8_t cat, const char *label)
{
   unsigned pos = kk_gputime_top_count;
   if (pos == KK_GPUTIME_TOP) {
      if (ns <= kk_gputime_top[KK_GPUTIME_TOP - 1].ns)
         return;
      pos--;
   } else {
      kk_gputime_top_count++;
   }
   while (pos > 0 && kk_gputime_top[pos - 1].ns < ns) {
      kk_gputime_top[pos] = kk_gputime_top[pos - 1];
      pos--;
   }
   kk_gputime_top[pos].ns = ns;
   kk_gputime_top[pos].cat = cat;
   memcpy(kk_gputime_top[pos].label, label, sizeof(kk_gputime_top[0].label));
}

/* Adds an encoder's time to its lead pipeline; kk_stats_mtx held. */
static void
kk_gputime_pipe_add_locked(uint64_t ns, const struct kk_gputime_pipe *p,
                           bool solo)
{
   uint32_t mask = KK_GPUTIME_PIPE_SLOTS - 1;
   uint32_t i = (uint32_t)(p->hash ^ (p->hash >> 32) ^ p->stage) & mask;
   struct kk_gputime_pipe_total *t;
   for (;; i = (i + 1) & mask) {
      t = &kk_gputime_pipe_totals[i];
      if (!t->used) {
         if (kk_gputime_pipe_used >= KK_GPUTIME_PIPE_SLOTS * 3 / 4) {
            kk_gputime_pipe_dropped++;
            return;
         }
         *t = (struct kk_gputime_pipe_total){.pipe = *p, .used = true};
         t->pipe.groups = t->pipe.ops = t->pipe.indirect = 0;
         kk_gputime_pipe_used++;
         break;
      }
      if (t->pipe.hash == p->hash && t->pipe.stage == p->stage)
         break;
   }

   t->ns += ns;
   t->enc++;
   t->solo += solo;
   t->pipe.ops += p->ops;
   t->pipe.indirect += p->indirect;
   t->pipe.groups += p->groups;
   if ((uint64_t)p->grid[0] * p->grid[1] * p->grid[2] >
       (uint64_t)t->pipe.grid[0] * t->pipe.grid[1] * t->pipe.grid[2])
      memcpy(t->pipe.grid, p->grid, sizeof(t->pipe.grid));
}

/* Adds a render encoder's time to its shape; kk_stats_mtx held. */
static void
kk_gputime_pass_add_locked(uint64_t ns, const struct kk_gputime_pass *p)
{
   uint64_t px = (uint64_t)p->w * p->h;
   uint8_t size = px <= 256 * 256 ? 0 : px <= 1024 * 1024 ? 1 : 2;
   uint32_t draws = p->draws == 0  ? 0
                    : p->draws < 2   ? 1
                    : p->draws < 10  ? 2
                    : p->draws < 100 ? 3
                                     : 4;
   uint64_t h = p->load * 31 + p->store * 17 + p->att * 7 + p->samples * 5 +
                size * 3 + draws;
   uint32_t mask = KK_GPUTIME_PASS_SLOTS - 1;
   uint32_t i = (uint32_t)(h ^ (h >> 29)) & mask;
   struct kk_gputime_pass_total *t;
   for (;; i = (i + 1) & mask) {
      t = &kk_gputime_pass_totals[i];
      if (!t->used) {
         if (kk_gputime_pass_used >= KK_GPUTIME_PASS_SLOTS * 3 / 4)
            return;
         *t = (struct kk_gputime_pass_total){
            .pass = *p, .size = size, .used = true};
         t->pass.draws = draws;
         kk_gputime_pass_used++;
         break;
      }
      if (t->size == size && t->pass.draws == draws &&
          t->pass.att == p->att && t->pass.load == p->load &&
          t->pass.store == p->store && t->pass.samples == p->samples)
         break;
   }

   t->ns += ns;
   t->enc++;
   if (px > (uint64_t)t->pass.w * t->pass.h) {
      t->pass.w = p->w;
      t->pass.h = p->h;
   }
}

/* Adds a kkgpuwide render encoder's time to its detail; kk_stats_mtx held. */
static void
kk_gputime_wide_add_locked(uint64_t ns, const struct kk_gputime_pass *p,
                           const struct kk_gputime_wide *wide)
{
   struct kk_gputime_wide_key key;
   memset(&key, 0, sizeof(key));
   key.wide.vs = wide->vs;
   key.wide.fs = wide->fs;
   memcpy(key.wide.format, wide->format, sizeof(key.wide.format));
   memcpy(key.wide.layer, wide->layer, sizeof(key.wide.layer));
   memcpy(key.wide.level, wide->level, sizeof(key.wide.level));
   key.wide.kind = wide->kind;
   key.wide.start_wait = wide->start_wait;
   key.load = p->load;
   key.store = p->store;
   key.w = p->w;
   key.h = p->h;
   key.draws = p->draws;
   key.att = p->att;

   uint64_t h = key.wide.vs ^ key.wide.fs * 31 ^ key.load * 17 ^
                key.store * 13 ^ ((uint64_t)key.w << 20 | key.h) * 7 ^
                key.att * 5 ^ key.wide.kind * 3 ^ key.draws ^
                (uint64_t)key.wide.start_wait << 32;
   for (unsigned i = 0; i < KK_GPUTIME_WIDE_ATTS; i++)
      h = h * 0x100000001b3ull ^ key.wide.format[i] ^
          (uint64_t)key.wide.layer[i] << 16 ^ (uint64_t)key.wide.level[i] << 32;
   uint32_t mask = KK_GPUTIME_WIDE_SLOTS - 1;
   uint32_t i = (uint32_t)(h ^ (h >> 29) ^ (h >> 47)) & mask;
   struct kk_gputime_wide_total *t;
   for (;; i = (i + 1) & mask) {
      t = &kk_gputime_wide_totals[i];
      if (!t->used) {
         if (kk_gputime_wide_used >= KK_GPUTIME_WIDE_SLOTS * 3 / 4)
            return;
         memcpy(&t->key, &key, sizeof(key));
         t->used = true;
         kk_gputime_wide_used++;
         break;
      }
      if (!memcmp(&t->key, &key, sizeof(key)))
         break;
   }
   t->ns += ns;
   t->enc++;
}

/* "C:clear,D:load": the actions (4 bits each) of the attachments in att */
static void
kk_gputime_pass_actions(char *buf, size_t size, uint16_t att, uint64_t actions,
                        const char *const *names, unsigned name_count)
{
   size_t len = 0;
   buf[0] = '\0';
   u_foreach_bit(i, att) {
      unsigned a = (actions >> (4 * i)) & 0xf;
      const char kind = i < KK_GPUTIME_PASS_DEPTH      ? 'C'
                        : i == KK_GPUTIME_PASS_DEPTH ? 'D'
                                                     : 'S';
      int n = snprintf(buf + len, size - len, "%s%c:%s", len ? "," : "", kind,
                       a < name_count ? names[a] : "?");
      if (n < 0 || (size_t)n >= size - len)
         break;
      len += n;
   }
   if (!len)
      snprintf(buf, size, "none");
}

/* One kkgpupass line per render encoder shape of the KK_GPUTIME_PASS_TOP
 * with the most time, most expensive first, then an empty table;
 * kk_stats_mtx held. */
static void
kk_gputime_pass_print_locked(uint64_t now, uint64_t presents)
{
   static const char *const load_names[] = {"dontcare", "load", "clear"};
   static const char *const store_names[] = {
      "dontcare", "store", "resolve", "store_resolve", "unknown", "custom"};
   static const char *const draws_names[] = {"0", "1", "2-9", "10-99", "100+"};
   char line[640], load[160], store[192];
   bool printed[KK_GPUTIME_PASS_SLOTS] = {0};
   for (unsigned rank = 1; rank <= KK_GPUTIME_PASS_TOP; rank++) {
      const struct kk_gputime_pass_total *best = NULL;
      unsigned best_i = 0;
      for (unsigned i = 0; i < KK_GPUTIME_PASS_SLOTS; i++) {
         const struct kk_gputime_pass_total *t = &kk_gputime_pass_totals[i];
         if (t->used && !printed[i] && (!best || t->ns > best->ns)) {
            best = t;
            best_i = i;
         }
      }
      if (!best)
         break;
      printed[best_i] = true;

      const struct kk_gputime_pass *p = &best->pass;
      kk_gputime_pass_actions(load, sizeof(load), p->att, p->load, load_names,
                              ARRAY_SIZE(load_names));
      kk_gputime_pass_actions(store, sizeof(store), p->att, p->store,
                              store_names, ARRAY_SIZE(store_names));
      int len = snprintf(
         line, sizeof(line),
         "kkgpupass mono_ns=%" PRIu64 " window_ms=%" PRIu64
         " presents=%" PRIu64 " rank=%u w=%u h=%u att=%u load=%s store=%s"
         " samples=%u draws_bucket=%s enc=%u us=%.1f\n",
         now, (now - kk_gputime_top_start_ns) / 1000000, presents, rank, p->w,
         p->h, util_bitcount(p->att), load, store, p->samples,
         draws_names[p->draws], best->enc, best->ns / 1000.0);
      ssize_t ret =
         write(STDERR_FILENO, line, MIN2((size_t)len, sizeof(line) - 1));
      (void)ret;
   }
   memset(kk_gputime_pass_totals, 0, sizeof(kk_gputime_pass_totals));
   kk_gputime_pass_used = 0;
}

/* One kkgpuwide line per encoder detail of the KK_GPUTIME_WIDE_TOP with the
 * most time, most expensive first, then an empty table; kk_stats_mtx held.
 * atts lists the attachments as <kind><index>:<format>:m<level>:l<layer>:
 * <load>:<store>, kind C, D or S. start_wait is the producer stage mask
 * (enum mtl_stages, hex) of the pending barrier the encoders started with. */
static void
kk_gputime_wide_print_locked(uint64_t now, uint64_t presents)
{
   static const char *const load_names[] = {"dontcare", "load", "clear"};
   static const char *const store_names[] = {
      "dontcare", "store", "resolve", "store_resolve", "unknown", "custom"};
   static const char *const kind_names[KK_GPUTIME_WIDE_KINDS] = {
      "begin",           "vkresume",          "restart_other",
      "restart_compute", "restart_recording", "restart_split",
      "restart_state"};
   char line[1536], atts[1024];
   bool printed[KK_GPUTIME_WIDE_SLOTS] = {0};
   for (unsigned rank = 1; rank <= KK_GPUTIME_WIDE_TOP; rank++) {
      const struct kk_gputime_wide_total *best = NULL;
      unsigned best_i = 0;
      for (unsigned i = 0; i < KK_GPUTIME_WIDE_SLOTS; i++) {
         const struct kk_gputime_wide_total *t = &kk_gputime_wide_totals[i];
         if (t->used && !printed[i] && (!best || t->ns > best->ns)) {
            best = t;
            best_i = i;
         }
      }
      if (!best)
         break;
      printed[best_i] = true;

      const struct kk_gputime_wide_key *k = &best->key;
      size_t alen = 0;
      atts[0] = '\0';
      u_foreach_bit(i, k->att) {
         unsigned load = (k->load >> (4 * i)) & 0xf;
         unsigned store = (k->store >> (4 * i)) & 0xf;
         char kind[4];
         if (i < KK_GPUTIME_PASS_DEPTH)
            snprintf(kind, sizeof(kind), "C%u", i);
         else
            snprintf(kind, sizeof(kind), "%c",
                     i == KK_GPUTIME_PASS_DEPTH ? 'D' : 'S');
         int n = snprintf(
            atts + alen, sizeof(atts) - alen, "%s%s:%s:m%u:l%u:%s:%s",
            alen ? "," : "", kind,
            util_format_short_name((enum pipe_format)k->wide.format[i]),
            k->wide.level[i], k->wide.layer[i],
            load < ARRAY_SIZE(load_names) ? load_names[load] : "?",
            store < ARRAY_SIZE(store_names) ? store_names[store] : "?");
         if (n < 0 || (size_t)n >= sizeof(atts) - alen)
            break;
         alen += n;
      }
      int len = snprintf(
         line, sizeof(line),
         "kkgpuwide mono_ns=%" PRIu64 " window_ms=%" PRIu64
         " presents=%" PRIu64 " rank=%u w=%u h=%u att=%u kind=%s draws=%u"
         " vs=%016" PRIx64 " fs=%016" PRIx64
         " start_wait=0x%x atts=%s enc=%u us=%.1f us_per_enc=%.2f\n",
         now, (now - kk_gputime_top_start_ns) / 1000000, presents, rank, k->w,
         k->h, util_bitcount(k->att),
         k->wide.kind < KK_GPUTIME_WIDE_KINDS ? kind_names[k->wide.kind] : "?",
         k->draws, k->wide.vs, k->wide.fs, k->wide.start_wait, atts, best->enc,
         best->ns / 1000.0, best->ns / 1000.0 / best->enc);
      ssize_t ret =
         write(STDERR_FILENO, line, MIN2((size_t)len, sizeof(line) - 1));
      (void)ret;
   }
   memset(kk_gputime_wide_totals, 0, sizeof(kk_gputime_wide_totals));
   kk_gputime_wide_used = 0;
}

static int
kk_gputime_ref_cmp(const void *a, const void *b)
{
   uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
   return (x > y) - (x < y);
}

/* The kkgpuref line, then no samples; kk_stats_mtx held. */
static void
kk_gputime_ref_print_locked(uint64_t now, uint64_t presents)
{
   unsigned n = MIN2(kk_gputime_ref_count, KK_GPUTIME_REF_MAX);
   double median_ns = 0.0;
   if (n) {
      qsort(kk_gputime_ref_ns, n, sizeof(kk_gputime_ref_ns[0]),
            kk_gputime_ref_cmp);
      median_ns =
         ((double)kk_gputime_ref_ns[(n - 1) / 2] + kk_gputime_ref_ns[n / 2]) /
         2.0;
   }

   char line[256];
   int len = snprintf(line, sizeof(line),
                      "kkgpuref mono_ns=%" PRIu64 " window_ms=%" PRIu64
                      " presents=%" PRIu64 " solo_small_kk_enc=%u"
                      " median_us=%.2f\n",
                      now, (now - kk_gputime_top_start_ns) / 1000000, presents,
                      kk_gputime_ref_count, median_ns / 1000.0);
   ssize_t ret =
      write(STDERR_FILENO, line, MIN2((size_t)len, sizeof(line) - 1));
   (void)ret;
   kk_gputime_ref_count = 0;
}

/* One kkgpupipe line per pipeline of the KK_GPUTIME_PIPE_TOP (level 3:
 * KK_GPUTIME_PIPE_TOP_SOLO) with the most time, most expensive first, then
 * an empty table; kk_stats_mtx held. */
static void
kk_gputime_pipe_print_locked(uint64_t now, uint64_t presents)
{
   char line[512];
   bool printed[KK_GPUTIME_PIPE_SLOTS] = {0};
   const unsigned top =
      kk_stats_level >= 3 ? KK_GPUTIME_PIPE_TOP_SOLO : KK_GPUTIME_PIPE_TOP;
   for (unsigned rank = 1; rank <= top; rank++) {
      const struct kk_gputime_pipe_total *best = NULL;
      unsigned best_i = 0;
      for (unsigned i = 0; i < KK_GPUTIME_PIPE_SLOTS; i++) {
         const struct kk_gputime_pipe_total *t = &kk_gputime_pipe_totals[i];
         if (t->used && !printed[i] && (!best || t->ns > best->ns)) {
            best = t;
            best_i = i;
         }
      }
      if (!best)
         break;
      printed[best_i] = true;

      const struct kk_gputime_pipe *p = &best->pipe;
      int len = snprintf(
         line, sizeof(line),
         "kkgpupipe mono_ns=%" PRIu64 " window_ms=%" PRIu64
         " presents=%" PRIu64 " sample=%u rank=%u stage=%s hash=%016" PRIx64
         " us=%.1f enc=%u solo=%u ops=%u indirect=%u groups=%" PRIu64
         " grid=%ux%ux%u local=%ux%ux%u pipes=%u dropped=%u\n",
         now, (now - kk_gputime_top_start_ns) / 1000000, presents,
         kk_gputime_sample, rank, kk_gputime_stage_names[p->stage], p->hash,
         best->ns / 1000.0, best->enc, best->solo, p->ops, p->indirect,
         p->groups, p->grid[0], p->grid[1], p->grid[2], p->local[0],
         p->local[1], p->local[2], kk_gputime_pipe_used,
         kk_gputime_pipe_dropped);
      ssize_t ret =
         write(STDERR_FILENO, line, MIN2((size_t)len, sizeof(line) - 1));
      (void)ret;
   }
   memset(kk_gputime_pipe_totals, 0, sizeof(kk_gputime_pipe_totals));
   kk_gputime_pipe_used = 0;
   kk_gputime_pipe_dropped = 0;
}

/* One kkgputop line per entry, most expensive first; kk_stats_mtx held. */
static void
kk_gputime_top_print_locked(uint64_t now)
{
   uint64_t presents = p_atomic_read(&kk_stats[KK_STAT_PRESENTS]);
   kk_gputime_pipe_print_locked(now, presents - kk_gputime_top_start_presents);
   kk_gputime_pass_print_locked(now, presents - kk_gputime_top_start_presents);
   kk_gputime_wide_print_locked(now, presents - kk_gputime_top_start_presents);
   if (kk_stats_level >= 3)
      kk_gputime_ref_print_locked(now,
                                  presents - kk_gputime_top_start_presents);
   kk_gputime_top_start_presents = presents;

   char line[256];
   for (unsigned i = 0; i < kk_gputime_top_count; i++) {
      int len = snprintf(
         line, sizeof(line),
         "kkgputop mono_ns=%" PRIu64 " window_ms=%" PRIu64
         " rank=%u us=%.1f cat=%s label=%s\n",
         now, (now - kk_gputime_top_start_ns) / 1000000, i + 1,
         kk_gputime_top[i].ns / 1000.0,
         kk_gputime_names[kk_gputime_top[i].cat], kk_gputime_top[i].label);
      ssize_t ret =
         write(STDERR_FILENO, line, MIN2((size_t)len, sizeof(line) - 1));
      (void)ret;
   }
   kk_gputime_top_count = 0;
   kk_gputime_top_start_ns = now;
}

void
kk_gputime_feedback(struct mtl_feedback_data *data)
{
   struct kk_gputime *gt = data->user_data;
   uint64_t ts[KK_GPUTIME_MAX_ENCODERS + 1];
   uint32_t n = gt->count;

   if (data->error != MTL_COMMAND_QUEUE_ERROR_NONE ||
       (n && mtl_counter_heap_resolve(gt->heap, gt->base, n + 1, ts) != n + 1))
      n = 0;

   simple_mtx_lock(&kk_stats_mtx);
   kk_gputime_commits++;
   kk_gputime_overflow += gt->overflow;

   for (uint32_t i = 0; i < n; i++) {
      uint64_t begin = ts[i], end = ts[i + 1];
      if (!begin || !end || end < begin) {
         kk_gputime_invalid++;
         continue;
      }

      uint8_t cat = gt->enc[i].cat;
      uint64_t ns = (end - begin) * gt->ns_per_tick;
      kk_gputime_ns[cat] += ns;
      kk_gputime_count[cat]++;
      kk_gputime_top_add_locked(ns, cat, gt->enc[i].label);
      if (gt->enc[i].pipes)
         kk_gputime_pipe_add_locked(ns, &gt->enc[i].pipe,
                                    gt->enc[i].pipes == 1);
      if (cat >= KK_GPUTIME_RENDER) {
         const struct kk_gputime_pass *pass = &gt->enc[i].pass;
         kk_gputime_pass_add_locked(ns, pass);
         if (util_bitcount(pass->att) >= KK_GPUTIME_WIDE_MIN_ATT &&
             pass->draws <= 1)
            kk_gputime_wide_add_locked(ns, pass, &gt->enc[i].wide);
      }

      const struct kk_gputime_pipe *p = &gt->enc[i].pipe;
      if (kk_stats_level >= 3 && gt->enc[i].pipes == 1 &&
          p->stage == KK_GPUTIME_STAGE_KK && !p->indirect &&
          p->groups * p->local[0] * p->local[1] * p->local[2] <= 8) {
         if (kk_gputime_ref_count < KK_GPUTIME_REF_MAX)
            kk_gputime_ref_ns[kk_gputime_ref_count] = MIN2(ns, UINT32_MAX);
         kk_gputime_ref_count++;
      }
   }

   uint64_t now = kk_stats_mono_ns();
   if (!kk_gputime_top_start_ns) {
      kk_gputime_top_start_ns = now;
      kk_gputime_top_start_presents =
         p_atomic_read(&kk_stats[KK_STAT_PRESENTS]);
   } else if (now - kk_gputime_top_start_ns >= KK_GPUTIME_TOP_PERIOD_NS)
      kk_gputime_top_print_locked(now);
   simple_mtx_unlock(&kk_stats_mtx);

   kk_gputime_release(gt);
}

static const char *const kk_pipe_field_names[KK_PIPE_FIELD_COUNT] = {
   [KK_PIPE_FIELD_POINTS] = "points",
   [KK_PIPE_FIELD_COLOR_FORMATS] = "color_formats",
   [KK_PIPE_FIELD_BLEND] = "blend",
   [KK_PIPE_FIELD_WRITEMASK] = "writemask",
   [KK_PIPE_FIELD_COLOR_WRITE_ENABLES] = "color_write_enables",
   [KK_PIPE_FIELD_BLEND_CONSTANTS] = "blend_constants",
   [KK_PIPE_FIELD_LOGIC_OP] = "logic_op",
   [KK_PIPE_FIELD_DEPTH_FORMAT] = "depth_format",
   [KK_PIPE_FIELD_DEPTH_STENCIL] = "depth_stencil",
   [KK_PIPE_FIELD_INPUT_ATT] = "input_att",
   [KK_PIPE_FIELD_SAMPLE_COUNT] = "sample_count",
   [KK_PIPE_FIELD_SAMPLE_MASK] = "sample_mask",
   [KK_PIPE_FIELD_SAMPLE_SHADING] = "sample_shading",
   [KK_PIPE_FIELD_A2C] = "a2c",
   [KK_PIPE_FIELD_ALPHA_TO_ONE] = "alpha_to_one",
   [KK_PIPE_FIELD_VIEW_MASK] = "view_mask",
   [KK_PIPE_FIELD_PROVOKING] = "provoking",
   [KK_PIPE_FIELD_FEATURES] = "features",
};

/* The last variant per combined stage hash, for vdiff */
struct kk_pipe_variant {
   uint64_t var;
   uint64_t fields[KK_PIPE_FIELD_COUNT];
};
static simple_mtx_t kk_pipe_mtx = SIMPLE_MTX_INITIALIZER;
static struct hash_table_u64 *kk_pipe_variants;

void
kk_pipe_log_begin(struct kk_pipe_log *log)
{
   log->t0 = os_time_get_nano();
   kk_pipe_cur = log;
}

/* Appends the names of the fields that differ from the previous variant of
 * the same stages and remembers this one */
static int
kk_pipe_vdiff(const struct kk_pipe_log *log, char *buf, size_t size)
{
   int len = 0;
   simple_mtx_lock(&kk_pipe_mtx);
   if (!kk_pipe_variants)
      kk_pipe_variants = _mesa_hash_table_u64_create(NULL);
   struct kk_pipe_variant *prev =
      kk_pipe_variants ? _mesa_hash_table_u64_search(kk_pipe_variants, log->nir)
                       : NULL;
   if (prev == NULL) {
      len = snprintf(buf, size, "first");
      prev = calloc(1, sizeof(*prev));
      if (prev && kk_pipe_variants)
         _mesa_hash_table_u64_insert(kk_pipe_variants, log->nir, prev);
   } else {
      for (unsigned i = 0; i < KK_PIPE_FIELD_COUNT; i++) {
         if (prev->fields[i] != log->fields[i])
            len += snprintf(buf + len, size - len, "%s%s", len ? "," : "",
                            kk_pipe_field_names[i]);
      }
      /* Same variant, or one differing in nothing named */
      if (len == 0)
         len = snprintf(buf, size, prev->var == log->var ? "none" : "other");
   }
   if (prev) {
      prev->var = log->var;
      memcpy(prev->fields, log->fields, sizeof(prev->fields));
   }
   simple_mtx_unlock(&kk_pipe_mtx);
   return len;
}

void
kk_pipe_spec_unused(const VkFormat *formats, struct vk_color_blend_state *cb)
{
   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
      if (formats[i] == VK_FORMAT_UNDEFINED)
         memset(&cb->attachments[i], 0, sizeof(cb->attachments[i]));
   }
}

static bool
kk_pipe_is_src1(VkBlendFactor factor)
{
   return factor >= VK_BLEND_FACTOR_SRC1_COLOR &&
          factor <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

uint32_t
kk_pipe_spec_reduce(const struct vk_graphics_pipeline_state *state,
                    VkFormat *formats, struct vk_color_blend_state *cb)
{
   uint32_t why = cb->logic_op_enable ? KK_PIPE_SPEC_LOGIC_OP : 0;
   const bool dynamic_map =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
   VkFormat classes[MESA_VK_MAX_COLOR_ATTACHMENTS] = {0};

   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
      if (formats[i] == VK_FORMAT_UNDEFINED)
         continue;

      if (dynamic_map || (state->cal && state->cal->color_map[i] != i))
         why |= KK_PIPE_SPEC_MAP;

      const enum pipe_format format = vk_format_to_pipe_format(formats[i]);
      const struct kk_va_format *va = kk_get_va_format(format);
      if (va == NULL)
         why |= KK_PIPE_SPEC_FORMAT;
      else if (!va->is_native)
         why |= va->unswizzle.alpha == PIPE_SWIZZLE_1 ? KK_PIPE_SPEC_ALPHA
                                                      : KK_PIPE_SPEC_FORMAT;

      const bool sint = util_format_is_pure_sint(format);
      const bool uint = util_format_is_pure_uint(format);
      classes[i] = sint   ? VK_FORMAT_R32G32B32A32_SINT
                   : uint ? VK_FORMAT_R32G32B32A32_UINT
                          : VK_FORMAT_R32G32B32A32_SFLOAT;

      const struct vk_color_blend_attachment_state *att = &cb->attachments[i];
      if (!att->blend_enable)
         continue;
      if (va && !va->blend && !sint && !uint)
         why |= KK_PIPE_SPEC_NO_BLEND;
      if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT)
         why |= KK_PIPE_SPEC_ADVANCED;
      if (kk_pipe_is_src1(att->src_color_blend_factor) ||
          kk_pipe_is_src1(att->dst_color_blend_factor) ||
          kk_pipe_is_src1(att->src_alpha_blend_factor) ||
          kk_pipe_is_src1(att->dst_alpha_blend_factor))
         why |= KK_PIPE_SPEC_SRC1;
   }

   if (why == 0) {
      memcpy(formats, classes, sizeof(classes));
      memset(cb->attachments, 0, sizeof(cb->attachments));
   }
   return why;
}

static const char *const kk_pipe_spec_why_names[KK_PIPE_SPEC_WHY_COUNT] = {
   "nofs", "format", "alpha", "noblend", "logicop", "advanced", "src1", "map",
};

/* The worst outcome of the recorded library lookups or pipeline states */
static const char *
kk_pipe_lib_name(const struct kk_pipe_log *log)
{
   return log->libs[KK_PIPE_LIB_MISS]     ? "miss"
          : log->libs[KK_PIPE_LIB_BINHIT] ? "binhit"
          : log->libs[KK_PIPE_LIB_HIT]    ? "hit"
                                          : "none";
}

static const char *
kk_pipe_pso_name(const struct kk_pipe_log *log)
{
   return log->psos[KK_PIPE_PSO_ARCHIVE_MISS] ? "archive_miss"
          : log->psos[KK_PIPE_PSO_CREATED]    ? "created"
          : log->psos[KK_PIPE_PSO_ARCHIVE_HIT] ? "archive_hit"
                                               : "none";
}

void
kk_pipe_log_end(struct kk_pipe_log *log, const char *kind, int result)
{
   kk_pipe_cur = NULL;
   const uint64_t total_us = (os_time_get_nano() - log->t0) / 1000;

   uint64_t tid = 0;
   pthread_threadid_np(NULL, &tid);

   char vdiff[512];
   kk_pipe_vdiff(log, vdiff, sizeof(vdiff));

   char stages[256];
   int slen = 0;
   stages[0] = '\0';
   for (uint32_t i = 0; i < log->stage_count; i++) {
      slen += snprintf(stages + slen, sizeof(stages) - slen, "%s%s:%016" PRIx64,
                       i ? "," : "", log->stages[i].name, log->stages[i].hash);
   }

   /* Without the state, as for compute pipelines, the variant stays */
   char why[96] = "nostate";
   uint64_t spec = log->var, unused = log->var;
   if (log->spec_set) {
      int wlen = 0;
      u_foreach_bit(i, log->spec_why) {
         wlen += snprintf(why + wlen, sizeof(why) - wlen, "%s%s",
                          wlen ? "," : "", kk_pipe_spec_why_names[i]);
      }
      if (wlen == 0)
         snprintf(why, sizeof(why), "-");
      unused = log->unused_var;
      if (log->spec_why == 0)
         spec = log->spec_var;
   }
   const bool elig = log->spec_set && log->spec_why == 0;

   const char *src = log->src == (KK_PIPE_SRC_COMPILE | KK_PIPE_SRC_DESERIALIZE)
                        ? "compile+deserialize"
                     : log->src & KK_PIPE_SRC_COMPILE     ? "compile"
                     : log->src & KK_PIPE_SRC_DESERIALIZE ? "deserialize"
                                                          : "memory";

   /* The creating thread's own QoS (overrides do not show) */
   const qos_class_t qos_class = qos_class_self();
   const char *qos = qos_class >= QOS_CLASS_USER_INTERACTIVE ? "interactive"
                     : qos_class >= QOS_CLASS_USER_INITIATED ? "initiated"
                     : qos_class >= QOS_CLASS_DEFAULT        ? "default"
                     : qos_class >= QOS_CLASS_UTILITY        ? "utility"
                     : qos_class >= QOS_CLASS_BACKGROUND     ? "background"
                                                             : "unspecified";

   fprintf(stderr,
           "kkpipe kind=%s nir=%016" PRIx64 " var=%016" PRIx64
           " spec=%016" PRIx64 " elig=%d why=%s uvar=%016" PRIx64
           " lib=%s lib_us=%" PRIu64 " pso=%s pso_us=%" PRIu64
           " slot_us=%" PRIu64 " total_us=%" PRIu64 " vdiff=%s tid=%" PRIu64 " mono_ns=%" PRIu64
           " stages=%s src=%s libs=%u/%u/%u psos=%u/%u/%u air=%u air_fb=%u air_emit_us=%" PRIu64
           " halves=%u half_us=%" PRIu64 " half_link_us=%" PRIu64 " qos=%s result=%d\n",
           kind, log->nir, log->var, spec, elig, why, unused,
           kk_pipe_lib_name(log), log->lib_us,
           kk_pipe_pso_name(log), log->pso_us, log->slot_us, total_us, vdiff, tid,
           kk_stats_mono_ns(), stages[0] ? stages : "-", src,
           log->libs[KK_PIPE_LIB_HIT], log->libs[KK_PIPE_LIB_BINHIT],
           log->libs[KK_PIPE_LIB_MISS], log->psos[KK_PIPE_PSO_ARCHIVE_HIT],
           log->psos[KK_PIPE_PSO_ARCHIVE_MISS], log->psos[KK_PIPE_PSO_CREATED],
           log->air_libs, log->air_fallbacks, log->air_emit_us, log->halves, log->half_us,
           log->half_link_us, qos, result);
}
