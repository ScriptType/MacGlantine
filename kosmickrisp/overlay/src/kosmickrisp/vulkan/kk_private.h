/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PRIVATE_H
#define KK_PRIVATE_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_log.h"
#include "vk_util.h"

#include <assert.h>

#define KK_MAX_SETS                      32
#define KK_MAX_PUSH_SIZE                 512
#define KK_MAX_DYNAMIC_BUFFERS           64
#define KK_MAX_RTS                       8
#define KK_MAX_SAMPLES                   8
#define KK_MIN_SSBO_ALIGNMENT            16
#define KK_MIN_TEXEL_BUFFER_ALIGNMENT    16
#define KK_MIN_UBO_ALIGNMENT             64
#define KK_MAX_VIEWPORTS                 16
#define KK_MAX_DESCRIPTOR_SIZE           64
#define KK_MAX_PUSH_DESCRIPTORS          32
#define KK_MAX_DESCRIPTOR_SET_SIZE       (1u << 30)
#define KK_MAX_INLINE_UNIFORM_BLOCK_SIZE (1u << 16)
#define KK_MAX_DESCRIPTORS               (1 << 20)
/* A binding with immutable multi-plane YCbCr samplers takes one descriptor per
 * plane (at most 3) for each array element, see kk_CreateDescriptorSetLayout */
#define KK_MAX_DESCRIPTOR_PLANES 3
#define KK_PUSH_DESCRIPTOR_SET_SIZE                                            \
   (KK_MAX_PUSH_DESCRIPTORS * KK_MAX_DESCRIPTOR_SIZE * KK_MAX_DESCRIPTOR_PLANES)
#define KK_SSBO_BOUNDS_CHECK_ALIGNMENT 4
#define KK_MAX_MULTIVIEW_VIEW_COUNT    32
#define KK_TEXTURE_BUFFER_WIDTH        (1u << 14)
#define KK_MAX_OCCLUSION_QUERIES       (32768)
/* MESA_KK_DEP_FENCES: fences per command buffer (encoders beyond fall back to
 * full barriers) */
#define KK_DEP_FENCES 1024u
#define KK_MIN_SAMPLE_LOCATION         (0.0f)
#define KK_MAX_SAMPLE_LOCATION         (0.9375f)

#define KK_SPARSE_ADDR_SPACE_SIZE (1ull << 39)
#define KK_BUFFER_SPARSE_TILE_SIZE 16384

/* Max size of a bound cbuf */
#define KK_MAX_CBUF_SIZE (1u << 16)

/* Null texture select dummy textures: Metal texture types (2D, 2D array,
 * 3D, cube, cube array) times sampled types (float, int, uint), see
 * kk_null_tex_index; the slot after them in the table holds the dummy
 * sampler's index */
#define KK_NULL_TEX_KINDS 5
#define KK_NULL_TEX_TYPES 3
#define KK_NULL_TEX_COUNT (KK_NULL_TEX_KINDS * KK_NULL_TEX_TYPES)
#define KK_NULL_TEX_SAMPLER KK_NULL_TEX_COUNT

/* Metal related macros */
#define KK_MTL_RESOURCE_OPTIONS                                                \
   MTL_RESOURCE_STORAGE_MODE_SHARED |                                          \
      MTL_RESOURCE_CPU_CACHE_MODE_DEFAULT_CACHE |                              \
      MTL_RESOURCE_TRACKING_MODE_UNTRACKED

struct kk_addr_range {
   uint64_t addr;
   uint64_t range;
};

#endif
