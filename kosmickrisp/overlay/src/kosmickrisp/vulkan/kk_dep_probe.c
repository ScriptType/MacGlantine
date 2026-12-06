/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

/* MESA_KK_DEP_FENCES self-test.
 *
 * In dependency mode encoders wait on the fences of their producers only,
 * and those edges never cross a command buffer: every command buffer begins
 * drained, by a queue consumer barrier enabled stages -> enabled stages at
 * the start of its first encoder (kk_dep_open). Metal documents consumer
 * barriers for the commands that follow them in an encoder; that the barrier
 * also holds the first encoder's attachment load or clear behind the
 * unbarriered work of the command buffer committed before is what this
 * driver measured, not something Metal promises. So the pattern is measured
 * again on the machine it runs on before the first command buffer enters
 * dependency mode (lazily, at the first kk_dep_begin; never with the mode
 * off, never at device creation): mtl_dep_probe_run races a long compute and
 * a long render producer of one command buffer against a first encoder of
 * the next that loads the attachment, clears it, or reads it or a buffer
 * from compute, on a placement heap through views, as the driver stores its
 * images and buffers.
 *
 * Only a full pass turns the mode on. It is remembered in the kk_metal dir
 * (per OS build, Metal version and GPU) per driver build, test revision and
 * stage mask of the drain. A failure, a control that did not race, a GPU
 * error (inconclusive) and a timeout are never remembered: no command buffer
 * enters dependency mode in this process (kk_dep_begin answers KK_DEP_OFF,
 * one line on stderr), and the next start tests again. A timeout leaves the
 * test's Metal objects alone.
 *
 * Without a pass the driver is in the state it is in for any command buffer
 * the recorder does not begin with kk_dep_begin: the legacy barriers order
 * everything; the first encoder drain and occlusion availability from the
 * reset on stay as the setting says (the setting is never changed: other
 * threads read it while they record), and both are correct without
 * dependency mode.
 *
 * Not covered: object and mesh stage producers (the drain names those stages
 * when the device has them; the producers here are vertex/fragment and
 * dispatch work).
 *
 * MESA_KK_DEP_PROBE=run tests again whatever is remembered (and says what it
 * found and how long it took), =fail fails without testing (the fallback's
 * test), =log says how the result came about. */

#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_instance.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_dep_probe.h"

#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Bump when the test or the drain it stands for changes */
#define KK_DEP_PROBE_REV 4u

/* 256 x 256 texels / words per producer, 96 rounds of spin each: a producer
 * of a few tenths of a millisecond that an unordered consumer overtakes in
 * most iterations. Per case 32 controls, of which at least 2 have to race
 * (else again at 4 and 16 times the spin), then 200 to 320 drained
 * iterations (20 / race rate). */
#define KK_DEP_PROBE_WIDTH  256u
#define KK_DEP_PROBE_SPIN   96u
#define KK_DEP_PROBE_ITERS  200u
#define KK_DEP_PROBE_CTRL   32u

static simple_mtx_t kk_dep_probe_mtx = SIMPLE_MTX_INITIALIZER;
/* 0: not known yet, 1: passed, 2: no dependency mode in this process */
static int kk_dep_probe_state;

bool
kk_dep_probe_ok(struct kk_device *dev)
{
   const int known = p_atomic_read(&kk_dep_probe_state);
   if (likely(known))
      return known == 1;

   struct kk_physical_device *pdev = kk_device_physical(dev);
   const uint8_t *sha = kk_physical_device_instance(pdev)->driver_build_sha;
   const char *opt = os_get_option("MESA_KK_DEP_PROBE");
   const bool force = opt && !strcmp(opt, "run");
   const bool fake = opt && !strcmp(opt, "fail");
   const bool log = force || fake || (opt && !strcmp(opt, "log"));

   simple_mtx_lock(&kk_dep_probe_mtx);
   if (!kk_dep_probe_state) {
      const int64_t t0 = os_time_get_nano();
      const uint32_t stages = kk_enabled_stages(dev);
      char name[112];
      snprintf(name, sizeof(name), ".dep-probe-ok-%02x%02x%02x%02x%02x%02x%02x%02x-r%u-s%08x", sha[0],
               sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], KK_DEP_PROBE_REV, stages);
      char *marker = fake ? NULL : kk_metal_cache_file(pdev->mtl_dev_handle, name);
      /* A forced run that does not pass must not leave an older pass */
      if (force && marker)
         unlink(marker);
      struct stat st;
      const char *how = "cached";
      char why[768] = "";
      int result = MTL_DEP_PROBE_PASS;
      if (fake) {
         how = "MESA_KK_DEP_PROBE=fail";
         result = MTL_DEP_PROBE_FAIL;
      } else if (force || !marker || lstat(marker, &st) != 0 || !S_ISREG(st.st_mode)) {
         how = "ran";
         result = mtl_dep_probe_run(dev->mtl_handle, stages, KK_DEP_PROBE_WIDTH,
                                    KK_DEP_PROBE_SPIN, KK_DEP_PROBE_ITERS, KK_DEP_PROBE_CTRL, why,
                                    sizeof(why));
         /* Only a full pass is remembered */
         if (result == MTL_DEP_PROBE_PASS && marker) {
            int fd = open(marker, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
            if (fd >= 0)
               close(fd);
         }
      }
      ralloc_free(marker);
      const double ms = (os_time_get_nano() - t0) / 1e6;
      if (result != MTL_DEP_PROBE_PASS) {
         fprintf(stderr,
                 "kk: dependency fence self-test %s (%s, %.1f ms): no dependency mode in this "
                 "process (MESA_KK_DEP_FENCES)%s%s\n",
                 result == MTL_DEP_PROBE_FAIL      ? "FAILED"
                 : result == MTL_DEP_PROBE_TIMEOUT ? "timed out"
                                                   : "inconclusive",
                 how, ms, why[0] ? ": " : "", why);
      } else if (log) {
         fprintf(stderr, "kk: dependency fence self-test passed (%s, %.2f ms)%s%s\n", how, ms,
                 why[0] ? ": " : "", why);
      }
      p_atomic_set(&kk_dep_probe_state, result == MTL_DEP_PROBE_PASS ? 1 : 2);
   }
   const bool ok = kk_dep_probe_state == 1;
   simple_mtx_unlock(&kk_dep_probe_mtx);
   return ok;
}
