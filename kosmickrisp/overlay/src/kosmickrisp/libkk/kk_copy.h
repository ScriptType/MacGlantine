/*
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_COPY_H
#define KK_COPY_H

#include "compiler/libcl/libcl.h"

/* One buffer copy region of libkk_copy_scatter, by GPU address */
struct libkk_copy_region {
   uint64_t src;
   uint64_t dst;
   uint32_t size_B;
   uint32_t pad;
};

#endif /* KK_COPY_H */
