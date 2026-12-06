/*
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl_vk.h"

#include "kk_copy.h"

/* Copies many small, non-overlapping buffer regions in one dispatch:
 * threadgroup i copies regions[i], with the widest words all of its source,
 * destination and size are aligned to. */
KERNEL(32)
libkk_copy_scatter(global struct libkk_copy_region *regions)
{
   struct libkk_copy_region r = regions[cl_group_id.x];
   uint tid = cl_local_id.x;
   uint stride = cl_local_size.x;
   uint64_t align = r.src | r.dst | r.size_B;

   if ((align & 15) == 0) {
      global uint4 *src = (global uint4 *)r.src;
      global uint4 *dst = (global uint4 *)r.dst;
      for (uint i = tid; i < r.size_B / 16; i += stride)
         dst[i] = src[i];
   } else if ((align & 3) == 0) {
      global uint32_t *src = (global uint32_t *)r.src;
      global uint32_t *dst = (global uint32_t *)r.dst;
      for (uint i = tid; i < r.size_B / 4; i += stride)
         dst[i] = src[i];
   } else {
      global uint8_t *src = (global uint8_t *)r.src;
      global uint8_t *dst = (global uint8_t *)r.dst;
      for (uint i = tid; i < r.size_B; i += stride)
         dst[i] = src[i];
   }
}
