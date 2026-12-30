/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

/* HMMA self-test. The simdgroup matrix form of hmma_f16_kk (kk_mark_hmma_hw)
 * relies on two undocumented properties: which lane holds which elements of
 * an 8x8 simdgroup_matrix (thread_elements()), and that the MMA sums in
 * sequential fp32 FMA order. Both were measured on M5 only. Layout
 * forwarding (msl_nir_forward_hmma) relies on nothing more: its conversions
 * are the same lane permutations, a conversion back and forth cancels
 * whatever the hardware does. A GPU where either property differs gets wrong
 * matrix results from the hardware form, forwarded or not.
 *
 * So once per process, before the cache keys, the emitted MSL helpers run on
 * fixed inputs (nir_to_msl.c msl_hmma_probe_source): the software helper
 * (the guest's arithmetic, the reference), the unsplit hardware helper and
 * the forwarded pieces, including a chained call that forwards D into A and
 * C, and a call with one D tile dead (the one-tile core). With direct AIR
 * (pdev->air_compute, how compute shaders are built) the same calls also run
 * as nir_to_air emits them (kk_hmma_probe_air) against the MSL reference.
 * Inputs (kk_hmma_probe_inputs): random ones, where any layout difference
 * shows, and cancelling ones, where any summation order but the sequential
 * one shows. It always checks the form that will run:
 *  - MSL hardware differs from the reference: HMMA stays on the software
 *    helper (as MESA_KK_DEBUG=nohmmahw), so no forwarding either;
 *  - MSL forwarded differs from MSL unsplit: forwarding off (as
 *    MESA_KK_DEBUG=nohmmafwd);
 *  - with direct AIR, the AIR form that would run (forwarded, else unsplit)
 *    differs: if forwarded did and unsplit is right, forwarding off; if no
 *    AIR form is right, the AIR emitter declines HMMA shaders and MSL builds
 *    them (pdev->hmma_air, its own cache key bit).
 * All three settings are in the cache keys (kk_physical_device.c). A pass is
 * remembered in the kk_metal dir (per OS build, Metal version and GPU) per
 * driver build, test revision, AIR state and wanted forwarding; anything else
 * tests again on the next start. A probe that could not run (a dispatch
 * fault, not a numeric result; twice) keeps the software helper for this
 * process. Every run writes all outputs over a preset value, so a kernel
 * that did not run cannot pass. One stderr line when HMMA is degraded;
 * MESA_KK_DEBUG=hmmaprobe logs every result and its cost;
 * hmmaprobefail / hmmaprobefailfwd corrupt one hardware / forwarded MSL
 * result (no marker read or written).
 */

#include "kk_air.h"

#include "kk_debug.h"
#include "kk_device.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_compiler.h"
#include "kosmickrisp/compiler/nir_to_air.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"

#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Bumped when the probe (kernel, inputs or checks) changes */
#define KK_HMMA_PROBE_REV 4

static uint64_t
kk_hmma_probe_rnd(uint64_t *x)
{
   *x ^= *x << 13;
   *x ^= *x >> 7;
   *x ^= *x << 17;
   return *x;
}

/* An f16 with a random mantissa, exponent field e_lo .. e_lo + e_n - 1 and
 * the given sign (random when sign < 0) */
static uint16_t
kk_hmma_probe_half(uint64_t *x, int sign, unsigned e_lo, unsigned e_n)
{
   const uint64_t r = kk_hmma_probe_rnd(x);
   const unsigned s = sign < 0 ? (unsigned)(r & 1) : (unsigned)sign;
   return (uint16_t)(s << 15 | (e_lo + (unsigned)((r >> 1) % e_n)) << 10 | ((r >> 8) & 1023));
}

/* One simdgroup's m16n8k16 operands (A 16x16, B 16x8, C 16x8 as f16 bits)
 * in the guest's fragment registers: lane L (group L / 4, thread L % 4)
 * holds A rows g, g + 8 x cols 2t, 2t + 1 (a0, a1) and + 8 (a2, a3), B rows
 * 2t, 2t + 1 (+ 8) of col g (b0, b1), C as A's first two. Groups 0, 4, 8, ...:
 * random, |x| in [2^-6, 4) (a layout difference changes nearly every
 * output). Odd groups: cancellation, per K = 8 step A[r][0] == A[r][2] in
 * [1, 2), B[2][n] == -B[0][n] ~ 2^12, the rest small: an fp32 sum in any
 * order but k = 0..7 rounds to another f16 (~97 % of the outputs for
 * reverse, pairwise or tree orders, measured).
 * Groups 2, 6, 10, ...: subnormals, A and C f16 subnormals (exponent field 0),
 * B in [1, 2^9): subnormal inputs and subnormal or low normal outputs (a form
 * that flushes f16 subnormals in or out differs; the guest keeps them).
 * No output overflows, also down the chained call. */
static void
kk_hmma_probe_inputs(uint32_t *w)
{
   uint64_t x = 0x9E3779B97F4A7C15ull;
   for (unsigned g = 0; g < MSL_HMMA_PROBE_GROUPS; g++) {
      uint16_t A[16][16], B[16][8], C[16][8];
      const bool cancel = g & 1;
      const bool subnormal = (g & 3) == 2;
      for (unsigned i = 0; i < 16 * 16; i++)
         A[i / 16][i % 16] = subnormal ? kk_hmma_probe_half(&x, -1, 0, 1)
                                       : kk_hmma_probe_half(&x, -1, 9, cancel ? 4 : 8);
      for (unsigned i = 0; i < 16 * 8; i++)
         B[i / 8][i % 8] = subnormal ? kk_hmma_probe_half(&x, -1, 15, 9)
                                     : kk_hmma_probe_half(&x, -1, 9, cancel ? 4 : 8);
      for (unsigned i = 0; i < 16 * 8; i++)
         C[i / 8][i % 8] = subnormal ? kk_hmma_probe_half(&x, -1, 0, 1)
                                     : kk_hmma_probe_half(&x, -1, 9, cancel ? 2 : 8);
      if (cancel) {
         for (unsigned s = 0; s < 16; s += 8) {
            for (unsigned r = 0; r < 16; r++)
               A[r][s] = A[r][s + 2] = kk_hmma_probe_half(&x, -1, 15, 1);
            for (unsigned n = 0; n < 8; n++) {
               B[s][n] = kk_hmma_probe_half(&x, 0, 27, 1);
               B[s + 2][n] = B[s][n] | 0x8000;
            }
         }
      }
#define PAIR(lo, hi) ((uint32_t)(lo) | (uint32_t)(hi) << 16)
      for (unsigned l = 0; l < 32; l++) {
         const unsigned r = l >> 2, t = l & 3;
         uint32_t *o = w + (g * 32 + l) * MSL_HMMA_PROBE_IN;
         o[0] = PAIR(A[r][2 * t], A[r][2 * t + 1]);
         o[1] = PAIR(A[r + 8][2 * t], A[r + 8][2 * t + 1]);
         o[2] = PAIR(A[r][2 * t + 8], A[r][2 * t + 9]);
         o[3] = PAIR(A[r + 8][2 * t + 8], A[r + 8][2 * t + 9]);
         o[4] = PAIR(B[2 * t][r], B[2 * t + 1][r]);
         o[5] = PAIR(B[2 * t + 8][r], B[2 * t + 9][r]);
         o[6] = PAIR(C[r][2 * t], C[r][2 * t + 1]);
         o[7] = PAIR(C[r + 8][2 * t], C[r + 8][2 * t + 1]);
      }
#undef PAIR
   }
}

/* The probe's AIR side, as the shaders get it (compute shaders are AIR when
 * pdev->air_compute): NIR with hmma_f16_kk on simdgroup matrices (FLAGS = 1)
 * computing the probe's first two calls; lane L of group g writes them to
 * output words 4-7 (where the MSL kernel puts its hardware results), and
 * row 0 of a third call whose row 1 is dead to word 12 (forwarded: the
 * one-tile core). forward: split and forwarded by msl_nir_forward_hmma
 * first. */
static bool
kk_hmma_probe_air(struct kk_physical_device *pdev, bool forward, struct nir_to_air_result *res)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &kk_nir_options,
                                                  "kk_hmma_probe");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
   nir_def *base = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
   nir_def *inv = nir_iadd(&b, nir_imul_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), 32),
                           nir_load_local_invocation_index(&b));
   nir_def *in = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, inv, MSL_HMMA_PROBE_IN * 4)));
   nir_def *a = nir_load_global(&b, 4, 32, in, .align_mul = 4);
   nir_def *bc = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, in, 16), .align_mul = 4);
   nir_def *bv = nir_channels(&b, bc, 0x3), *cv = nir_channels(&b, bc, 0xc);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *h1 = nir_hmma_f16_kk(&b, a, bv, cv, lane, .base = 16, .flags = 1);
   nir_def *a2 = nir_vec4(&b, nir_channel(&b, h1, 0), nir_channel(&b, h1, 1), nir_channel(&b, a, 2),
                          nir_channel(&b, a, 3));
   nir_def *h2 = nir_hmma_f16_kk(&b, a2, bv, h1, lane, .base = 16, .flags = 1);
   nir_def *out = nir_iadd(&b, base,
                           nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, inv, MSL_HMMA_PROBE_OUT * 4),
                                                      (MSL_HMMA_PROBE_OUT_BASE + 4) * 4)));
   nir_store_global(&b,
                    nir_vec4(&b, nir_channel(&b, h1, 0), nir_channel(&b, h1, 1), nir_channel(&b, h2, 0),
                             nir_channel(&b, h2, 1)),
                    out, .align_mul = 4);
   /* C rows swapped: not the first call's operands (no CSE into it) */
   nir_def *h3 = nir_hmma_f16_kk(&b, a, bv, nir_vec2(&b, nir_channel(&b, cv, 1), nir_channel(&b, cv, 0)),
                                 lane, .base = 16, .flags = 1);
   nir_store_global(&b, nir_channel(&b, h3, 0), nir_iadd_imm(&b, out, (12 - 4) * 4), .align_mul = 4);

   nir_shader *nir = b.shader;
   msl_optimize_nir_ssa(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (forward) {
      struct msl_hmma_fwd_stats st;
      msl_nir_forward_hmma(nir, MSL_HMMA_INLINE_MAX, &st);
      /* Three calls: two two-tile calls and the one-tile core */
      if (KK_DEBUG(HMMA_PROBE))
         fprintf(stderr, "kk: HMMA self-test AIR forwarded: %u tiles, %u two-tile calls\n", st.left[2],
                 st.left[4]);
   }
   struct nir_to_air_options opts = {
      .disabled_workarounds = pdev->settings.disabled_workarounds | BITFIELD64_BIT(19),
      .os_major = pdev->air_os_major,
   };
   const bool ok = nir_to_air(nir, &opts, res);
   ralloc_free(nir);
   return ok;
}

/* One run of the probe kernel (MSL, or AIR when air) on the inputs, outputs
 * preset to a value no run writes (0xffff is an f16 NaN): 0 when it ran and
 * wrote every output word in the mask `written`, else -1 with why */
static int
kk_hmma_probe_dispatch(struct kk_physical_device *pdev, const char *msl, void *air, size_t air_size,
                       uint32_t *w, uint32_t written, char *why, size_t why_size)
{
   const size_t lanes = MSL_HMMA_PROBE_GROUPS * 32;
   kk_hmma_probe_inputs(w);
   memset(w + MSL_HMMA_PROBE_OUT_BASE, 0xff, lanes * MSL_HMMA_PROBE_OUT * 4);
   if (mtl_hmma_probe_run(pdev->mtl_dev_handle, msl, air, air_size, pdev->info.msl_version,
                          MSL_HMMA_PROBE_GROUPS, w, MSL_HMMA_PROBE_OUT_BASE + lanes * MSL_HMMA_PROBE_OUT,
                          why, why_size) != 0)
      return -1;
   for (size_t l = 0; l < lanes; l++) {
      u_foreach_bit(i, written) {
         if (w[MSL_HMMA_PROBE_OUT_BASE + l * MSL_HMMA_PROBE_OUT + i] == 0xffffffffu) {
            snprintf(why, why_size, "%s run did not write lane %zu word %u", air ? "AIR" : "MSL", l, i);
            return -1;
         }
      }
   }
   return 0;
}

/* One probe run: what may be used, or ran == false (a dispatch fault, not a
 * numeric result) */
struct kk_hmma_probe_res {
   bool ran;
   bool hw;  /* hardware form (MSL) equals the reference */
   bool fwd; /* forwarded form (MSL) equals the unsplit one */
   bool air; /* the AIR form that will run equals the reference */
   char why[256];
};

/* The AIR form `fwd` against the MSL reference: 1 same, 0 differs (why
 * set), -1 could not run (why set) */
static int
kk_hmma_probe_air_check(struct kk_physical_device *pdev, bool fwd, uint32_t *w, const uint32_t *ref,
                        char *why, size_t why_size)
{
   const size_t lanes = MSL_HMMA_PROBE_GROUPS * 32;
   struct nir_to_air_result res;
   if (!kk_hmma_probe_air(pdev, fwd, &res)) {
      snprintf(why, why_size, "AIR emitter: %s %s", res.reason, res.detail);
      return -1;
   }
   /* Consumes res.metallib */
   if (kk_hmma_probe_dispatch(pdev, NULL, res.metallib, res.size, w, 0xf0 | BITFIELD_BIT(12), why,
                              why_size))
      return -1;
   for (size_t l = 0; l < lanes; l++) {
      const uint32_t *o = w + MSL_HMMA_PROBE_OUT_BASE + l * MSL_HMMA_PROBE_OUT;
      for (unsigned i = 0; i < 5; i++) {
         /* words 4-7: the two calls, 12: row 0 of the one-tile call */
         const unsigned at = i < 4 ? 4 + i : 12, want = ref[5 * l + i];
         if (o[at] != want) {
            snprintf(why, why_size, "AIR %s lane %zu word %u: %08x, reference %08x",
                     fwd ? "forwarded" : "unsplit", l, at, o[at], want);
            return 0;
         }
      }
   }
   return 1;
}

/* want_fwd: forwarding is wanted (not MESA_KK_DEBUG=nohmmafwd). Checks the
 * forms that would run: MSL hardware (else the software helper), MSL
 * forwarded when wanted, and with direct AIR the AIR form of the result
 * (forwarded, or unsplit when forwarding is off or its AIR form differs). */
static void
kk_hmma_probe_run(struct kk_physical_device *pdev, bool want_fwd, struct kk_hmma_probe_res *r)
{
   memset(r, 0, sizeof(*r));
   const size_t lanes = MSL_HMMA_PROBE_GROUPS * 32;
   const size_t nwords = MSL_HMMA_PROBE_OUT_BASE + lanes * MSL_HMMA_PROBE_OUT;
   uint32_t *w = malloc(nwords * 4), *ref = malloc(lanes * 5 * 4);
   char *msl = msl_hmma_probe_source();
   if (!w || !ref || !msl) {
      snprintf(r->why, sizeof(r->why), "out of memory");
      goto done;
   }
   if (kk_hmma_probe_dispatch(pdev, msl, NULL, 0, w, BITFIELD_MASK(MSL_HMMA_PROBE_OUT), r->why,
                              sizeof(r->why)))
      goto done;
   if (KK_DEBUG(HMMA_PROBE_FAIL))
      w[MSL_HMMA_PROBE_OUT_BASE + 5 * MSL_HMMA_PROBE_OUT + 4] ^= 1;
   if (KK_DEBUG(HMMA_PROBE_FAIL_FWD))
      w[MSL_HMMA_PROBE_OUT_BASE + 5 * MSL_HMMA_PROBE_OUT + 8] ^= 1;
   /* MSL per lane: reference 0-3, hardware 4-7, forwarded 8-11, one-tile 12
    * with its reference 13 */
   r->hw = r->fwd = true;
   for (size_t l = 0; l < lanes && r->hw; l++) {
      const uint32_t *o = w + MSL_HMMA_PROBE_OUT_BASE + l * MSL_HMMA_PROBE_OUT;
      memcpy(ref + 5 * l, o, 16);
      ref[5 * l + 4] = o[13];
      for (unsigned i = 0; i < 4 && r->hw; i++) {
         if (o[4 + i] != o[i]) {
            r->hw = false;
            snprintf(r->why, sizeof(r->why), "MSL lane %zu word %u: hardware %08x, reference %08x", l,
                     i, o[4 + i], o[i]);
         } else if (o[8 + i] != o[4 + i] && r->fwd) {
            r->fwd = false;
            snprintf(r->why, sizeof(r->why), "MSL lane %zu word %u: forwarded %08x, unsplit %08x", l,
                     i, o[8 + i], o[4 + i]);
         }
      }
      if (r->hw && r->fwd && o[12] != o[13]) {
         r->fwd = false;
         snprintf(r->why, sizeof(r->why), "MSL lane %zu: one-tile core %08x, reference %08x", l, o[12],
                  o[13]);
      }
   }
   r->ran = true;
   if (!r->hw) {
      r->fwd = false;
      goto done;
   }
   r->fwd = r->fwd && want_fwd;
   /* Without direct AIR, compute shaders are MSL: nothing more runs */
   r->air = pdev->air_compute;
   if (!r->air)
      goto done;
   char why[256] = "";
   int c = kk_hmma_probe_air_check(pdev, r->fwd, w, ref, why, sizeof(why));
   if (c == 0 && r->fwd) {
      /* The forwarded AIR differs: AIR without forwarding, if that is right */
      snprintf(r->why, sizeof(r->why), "%s", why);
      c = kk_hmma_probe_air_check(pdev, false, w, ref, why, sizeof(why));
      if (c == 1)
         r->fwd = false;
   }
   if (c == -1) {
      r->ran = false;
      snprintf(r->why, sizeof(r->why), "%s", why);
   } else if (c == 0) {
      /* No AIR form is right: HMMA shaders via MSL (verified above) */
      r->air = false;
      snprintf(r->why, sizeof(r->why), "%s", why);
   }
done:
   free(w);
   free(ref);
   ralloc_free(msl);
}

static simple_mtx_t kk_hmma_probe_mtx = SIMPLE_MTX_INITIALIZER;
/* The process's results per backend mode ([direct AIR][forwarding wanted]):
 * physical devices of another instance may have another AIR state (its own
 * AIR self-test), and a result only covers the forms it checked */
static struct kk_hmma_probe_res kk_hmma_probe_result[2][2];
static bool kk_hmma_probe_done[2][2];

void
kk_hmma_probe_init(struct kk_physical_device *pdev, const uint8_t *build_sha)
{
   const bool want_fwd = !KK_DEBUG(NO_HMMA_FWD);
   pdev->hmma_hw = !KK_DEBUG(NO_HMMA_HW);
   /* Forwarding only splits the hardware form */
   pdev->hmma_fwd = pdev->hmma_hw && want_fwd;
   pdev->hmma_air = true;
   if (!pdev->hmma_hw)
      return;

   simple_mtx_lock(&kk_hmma_probe_mtx);
   const int64_t t0 = os_time_get_nano();
   const bool fake = KK_DEBUG(HMMA_PROBE_FAIL) || KK_DEBUG(HMMA_PROBE_FAIL_FWD);
   const char *how = "process";
   const bool air = pdev->air_compute;
   if (!kk_hmma_probe_done[air][want_fwd]) {
      /* Only a full pass is remembered (per driver build, test revision,
       * AIR state and wanted forwarding): anything else tests again on the
       * next start (milliseconds) and a flaky failure never sticks */
      /* The kk_metal dir is per OS build, Metal version and GPU; the
       * workarounds change the emitted AIR */
      char name[128];
      snprintf(name, sizeof(name),
               ".hmma-probe-ok-%02x%02x%02x%02x%02x%02x%02x%02x-r%u-air%u-fwd%u-wa%016" PRIx64,
               build_sha[0], build_sha[1], build_sha[2], build_sha[3], build_sha[4], build_sha[5],
               build_sha[6], build_sha[7], KK_HMMA_PROBE_REV, pdev->air_compute, want_fwd,
               pdev->settings.disabled_workarounds | BITFIELD64_BIT(19));
      char *marker = fake ? NULL : kk_metal_cache_file(pdev->mtl_dev_handle, name);
      struct stat st;
      struct kk_hmma_probe_res *r = &kk_hmma_probe_result[air][want_fwd];
      if (marker && lstat(marker, &st) == 0 && S_ISREG(st.st_mode)) {
         how = "cached";
         *r = (struct kk_hmma_probe_res){.ran = true, .hw = true, .fwd = want_fwd,
                                         .air = pdev->air_compute};
      } else {
         how = "ran";
         kk_hmma_probe_run(pdev, want_fwd, r);
         /* A run that could not finish (compile, queue, timeout, a kernel
          * that wrote nothing): once more, from scratch */
         if (!r->ran)
            kk_hmma_probe_run(pdev, want_fwd, r);
         if (r->ran && r->hw && r->fwd == want_fwd && r->air == pdev->air_compute && marker) {
            int fd = open(marker, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
            if (fd >= 0)
               close(fd);
         }
      }
      ralloc_free(marker);
      kk_hmma_probe_done[air][want_fwd] = true;
   }
   const struct kk_hmma_probe_res r = kk_hmma_probe_result[air][want_fwd];
   const double ms = (os_time_get_nano() - t0) / 1e6;
   simple_mtx_unlock(&kk_hmma_probe_mtx);

   /* Fail closed: a probe that never ran keeps the software helper */
   pdev->hmma_hw = r.ran && r.hw;
   pdev->hmma_fwd = pdev->hmma_hw && r.fwd;
   pdev->hmma_air = !pdev->hmma_hw || !pdev->air_compute || r.air;
   const bool degraded = !pdev->hmma_hw || pdev->hmma_fwd != want_fwd || !pdev->hmma_air;
   if (degraded)
      snprintf(pdev->self_test_note, sizeof(pdev->self_test_note), "matrix%s: %s",
               r.ran ? "" : " (did not run)", r.why);
   if (degraded && strcmp(how, "process"))
      fprintf(stderr, "kk: HMMA self-test %s (%.1f ms): %s\n",
              !r.ran         ? "did not run, HMMA on the software helper"
              : !r.hw        ? "FAILED, HMMA on the software helper"
              : !pdev->hmma_air ? "FAILED on direct AIR, HMMA shaders via MSL"
                             : "forwarding differs, HMMA layout forwarding off",
              ms, r.why);
   else if (KK_DEBUG(HMMA_PROBE))
      fprintf(stderr, "kk: HMMA self-test %s (%s, %.2f ms): hw %d fwd %d air %d\n",
              degraded ? "degraded" : "passed", how, ms, pdev->hmma_hw, pdev->hmma_fwd,
              pdev->hmma_air);
}
