/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_POOL_H
#define KK_CMD_POOL_H

#include "kk_private.h"

#include "vk_command_pool.h"

#include "util/u_dynarray.h"

#define KK_CMD_BO_SIZE     (1024 * 128)
/* Free command buffer BOs a pool keeps by default (MESA_KK_CMD_POOL_BO_MAX) */
#define KK_CMD_POOL_BO_MAX 128

/* Recyclable command buffer BO, used for both push buffers and upload */
struct kk_cmd_bo {
   struct kk_bo *bo;

   /** Link in kk_cmd_pool::free_bos or kk_cmd_buffer::bos */
   struct list_head link;
};

/* A command allocator and the commits that still use its memory */
struct kk_cmd_allocator {
   struct kk_device *dev;
   mtl_command_allocator *handle;
   /* Committed command buffers recorded from it that have not completed */
   uint32_t pending;
   /* The command buffer that recorded into it was committed, reset or
    * destroyed */
   bool retired;
};

struct kk_cmd_pool {
   struct vk_command_pool vk;

   /** List of kk_cmd_bo */
   struct list_head free_bos;
   uint32_t num_free_bos;

   struct {
      struct util_dynarray free_cmd_bufs;
   } metal;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_cmd_pool, vk.base, VkCommandPool,
                               VK_OBJECT_TYPE_COMMAND_POOL)

static inline struct kk_device *
kk_cmd_pool_device(struct kk_cmd_pool *pool)
{
   return (struct kk_device *)pool->vk.base.device;
}

VkResult kk_cmd_pool_alloc_bo(struct kk_cmd_pool *pool,
                              struct kk_cmd_bo **bo_out);

void kk_cmd_pool_free_bo_list(struct kk_cmd_pool *pool, struct list_head *bos);

void kk_cmd_allocators_init(struct kk_device *dev);
void kk_cmd_allocators_finish(struct kk_device *dev);
struct kk_cmd_allocator *kk_cmd_allocator_get(struct kk_device *dev);
void kk_cmd_allocator_retire(struct kk_cmd_allocator *allocator);
void kk_cmd_allocator_add_commit(struct kk_cmd_allocator *allocator);
void kk_cmd_allocator_commit_done(struct kk_cmd_allocator *allocator);
mtl_command_buffer *kk_cmd_pool_get_cmd_buf(struct kk_cmd_pool *pool);
void kk_cmd_pool_return_cmd_buf(struct kk_cmd_pool *pool,
                                mtl_command_buffer *cmd_buf);

void kk_cmd_pool_set_label(struct kk_cmd_pool *pool, const char *label);

#endif /* KK_CMD_POOL_H */
