/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_DEP_PROBE_H
#define MTL_DEP_PROBE_H 1

#include "mtl_types.h"

#include <stddef.h>
#include <stdint.h>

enum mtl_dep_probe_result {
   MTL_DEP_PROBE_PASS = 1,
   MTL_DEP_PROBE_FAIL = 0,
   /* A control did not race, or the test could not be set up */
   MTL_DEP_PROBE_INCONCLUSIVE = -1,
   /* The GPU did not finish in time: the test's objects are left alone */
   MTL_DEP_PROBE_TIMEOUT = -2,
};

/* MESA_KK_DEP_FENCES self-test (kk_dep_probe.c): does a queue consumer
 * barrier `stages` -> `stages` at the start of a command buffer's first
 * encoder hold that encoder (its attachment load or clear, its draws, its
 * dispatches) behind the unbarriered work of the command buffer committed
 * before it? Every case first has to race without the barrier in at least
 * a sixteenth of ctrl_iters tries (at 4 and 16 times `spin` if it does not
 * at first; ctrl_iters <= 320), then runs with it: 20 / race rate times, at
 * least `iters`. Own queue, heap and shaders;
 * `why` gets one entry per case. Metal 4. */
int mtl_dep_probe_run(mtl_device *device, uint64_t stages, uint32_t width, uint32_t spin,
                      uint32_t iters, uint32_t ctrl_iters, char *why, size_t why_size);

#endif /* MTL_DEP_PROBE_H */
