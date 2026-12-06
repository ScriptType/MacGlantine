/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_BUFFER_H
#define KK_BUFFER_H 1

#include "kk_device_memory.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_buffer.h"

struct kk_buffer {
   struct vk_buffer vk;

   struct {
      mtl_buffer *handle;
      /* Offset within handle's base address. Don't use this directly, route all
       * offset calculations through kk_buffer_mtl_offset */
      uint64_t offset;
   } metal;

   bool sparse;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

/* KK_NULL_BUFFER_SIZE zero bytes (kk_device::null_buffer_addr, in the null
 * texture BO) are the base of null buffer descriptors. Uniform buffers load
 * without a bounds check (MESA_KK_UBO_BOUNDS=clamp, offset clamped to range
 * 0 = offset 0), so a null uniform buffer reads zeros there instead of
 * address 0. */
#define KK_NULL_BUFFER_SIZE (65536 + 256)

/* null_addr: the device's null_buffer_addr, the base of a null buffer */
static inline struct kk_addr_range
kk_buffer_addr_range(const struct kk_buffer *buffer, uint64_t offset,
                     uint64_t range, uint64_t null_addr)
{
   if (buffer == NULL)
      return (struct kk_addr_range){.addr = null_addr, .range = 0};

   return (struct kk_addr_range){
      .addr = vk_buffer_address(&buffer->vk, offset),
      .range = vk_buffer_range(&buffer->vk, offset, range),
   };
}

static inline uint64_t
kk_buffer_mtl_offset(const struct kk_buffer *buffer, uint64_t offset)
{
   return buffer->metal.offset + offset;
}

static inline mtl_resource *
kk_buffer_to_mtl_resource(const struct kk_buffer *buffer)
{
   if (buffer != NULL) {
      return (mtl_resource *)buffer->metal.handle;
   }
   return NULL;
}

void kk_buffer_set_label(struct kk_buffer *buf, const char *label);

#endif // KK_BUFFER_H
