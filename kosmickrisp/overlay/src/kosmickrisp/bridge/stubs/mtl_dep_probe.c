/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#include "mtl_dep_probe.h"

int
mtl_dep_probe_run(mtl_device *device, uint64_t stages, uint32_t width, uint32_t spin, uint32_t iters,
                  uint32_t ctrl_iters, char *why, size_t why_size)
{
   if (why_size)
      why[0] = 0;
   return MTL_DEP_PROBE_INCONCLUSIVE;
}
