/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "util/format/u_formats.h"
#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define KK_MAX_ATTRIBS (32)
#define KK_MAX_VBUFS   (32)

/* Format-generic vertex fetch: the vertex shader reads how to fetch and
 * decode each attribute from the root table at draw time, so it depends on
 * no vertex input state. The root table fetch word of an attribute
 * (draw.attrib_fetch), zero for a missing attribute, which reads
 * (0, 0, 0, 1): */
#define KK_VBO_FETCH_STRIDE_MASK 0xffffu /* stride in bytes */
#define KK_VBO_FETCH_SIZE_SHIFT  16      /* enum kk_vbo_fetch_size */
#define KK_VBO_FETCH_COMPS_SHIFT 18      /* component count - 1 */
#define KK_VBO_FETCH_SIGNED      (1u << 20)
#define KK_VBO_FETCH_NORMALIZED  (1u << 21)
#define KK_VBO_FETCH_FLOAT       (1u << 22)
/* KK_VBO_FETCH_SIZE_PACKED: R11G11B10 float, otherwise 10_10_10_2 */
#define KK_VBO_FETCH_11_11_10    (1u << 23)
/* Red and blue swapped (BGRA) */
#define KK_VBO_FETCH_SWAP_RB     (1u << 24)
#define KK_VBO_FETCH_INSTANCED   (1u << 25)
/* The one component is alpha (A8_UNORM) */
#define KK_VBO_FETCH_ALPHA       (1u << 26)
#define KK_VBO_FETCH_VALID       (1u << 31)

enum kk_vbo_fetch_size {
   KK_VBO_FETCH_SIZE_8 = 0,
   KK_VBO_FETCH_SIZE_16 = 1,
   KK_VBO_FETCH_SIZE_32 = 2,
   /* All components in one 32-bit word */
   KK_VBO_FETCH_SIZE_PACKED = 3,
};

uint32_t kk_vbo_fetch_word(enum pipe_format format, uint32_t stride,
                           bool instanced);

bool kk_nir_lower_vbo_generic(nir_shader *shader, bool robustness2);

bool kk_vbo_supports_format(enum pipe_format format);

#ifdef __cplusplus
} /* extern C */
#endif