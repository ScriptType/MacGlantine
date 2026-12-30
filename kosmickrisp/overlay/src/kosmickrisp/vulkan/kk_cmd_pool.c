/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_pool.h"

#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_stats.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vk_common_entrypoints.h"

#include "util/u_call_once.h"
#include "util/u_debug.h"

/* Free command buffer BOs a pool keeps by default. Donkey Kong returns up to
 * 218 to one pool at once; with 128 it destroyed and made about 14 a picture.
 * Here and not in kk_cmd_pool.h (whose KK_CMD_POOL_BO_MAX is unused now):
 * every vulkan/ header goes into kk_codegen_hash.py, and a new hash empties
 * the shader cache of every player. */
#define KK_CMD_POOL_FREE_BOS 256

/* MESA_KK_CMD_POOL_BO_MAX: free command buffer BOs a pool keeps for reuse
 * (default KK_CMD_POOL_FREE_BOS); a BO returned to a pool holding that many is
 * destroyed. Read once (pools on any thread). */
static uint32_t kk_cmd_pool_bo_max_value;

static void
kk_cmd_pool_bo_max_init(void)
{
   kk_cmd_pool_bo_max_value = MAX2(
      debug_get_num_option("MESA_KK_CMD_POOL_BO_MAX", KK_CMD_POOL_FREE_BOS), 0);
}

static uint32_t
kk_cmd_pool_bo_max(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, kk_cmd_pool_bo_max_init);
   return kk_cmd_pool_bo_max_value;
}

static VkResult
kk_cmd_bo_create(struct kk_cmd_pool *pool, struct kk_cmd_bo **bo_out)
{
   struct kk_device *dev = kk_cmd_pool_device(pool);

   struct kk_cmd_bo *bo = vk_zalloc(&pool->vk.alloc, sizeof(*bo), 8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (bo == NULL)
      return vk_error(pool, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkResult result =
      kk_alloc_bo(dev, &pool->vk.base, KK_CMD_BO_SIZE, 0, &bo->bo);
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, bo);
      return vk_error(pool, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   kk_stat_inc(KK_STAT_CMD_BO_CREATES);
   *bo_out = bo;
   return VK_SUCCESS;
}

static void
kk_cmd_bo_destroy(struct kk_cmd_pool *pool, struct kk_cmd_bo *bo)
{
   struct kk_device *dev = kk_cmd_pool_device(pool);
   kk_destroy_bo(dev, bo->bo);
   vk_free(&pool->vk.alloc, bo);
   kk_stat_inc(KK_STAT_CMD_BO_DESTROYS);
}

static void
kk_cmd_pool_destroy_bos(struct kk_cmd_pool *pool)
{
   list_for_each_entry_safe(struct kk_cmd_bo, bo, &pool->free_bos, link)
      kk_cmd_bo_destroy(pool, bo);

   list_inithead(&pool->free_bos);
   pool->num_free_bos = 0;
}

VkResult
kk_cmd_pool_alloc_bo(struct kk_cmd_pool *pool, struct kk_cmd_bo **bo_out)
{
   struct kk_cmd_bo *bo = NULL;
   if (!list_is_empty(&pool->free_bos)) {
      bo = list_first_entry(&pool->free_bos, struct kk_cmd_bo, link);
      pool->num_free_bos--;
   }

   if (bo) {
      list_del(&bo->link);
      *bo_out = bo;
      return VK_SUCCESS;
   }

   return kk_cmd_bo_create(pool, bo_out);
}

void
kk_cmd_pool_free_bo_list(struct kk_cmd_pool *pool, struct list_head *bos)
{
   const uint32_t max = kk_cmd_pool_bo_max();
   list_for_each_entry_safe(struct kk_cmd_bo, bo, bos, link) {
      list_del(&bo->link);
      if (pool->num_free_bos >= max) {
         kk_cmd_bo_destroy(pool, bo);
      } else {
         /* LIFO: kk_cmd_pool_alloc_bo takes the head, so the BOs freed last
          * (still warm in caches and the GPU's page tables) are reused first,
          * and a pool cycles through as few of its retained BOs as it needs
          * instead of all of them in turn. */
         list_add(&bo->link, &pool->free_bos);
         pool->num_free_bos++;
      }
   }
   kk_stat_max(KK_STAT_CMD_BO_FREE_MAX, pool->num_free_bos);
}

/* An MTL4CommandAllocator grows with every command buffer recorded from it
 * until it is reset, and "you are responsible to ensure that all command
 * buffers with memory originating from this allocator instance are complete
 * before calling resetting it" (MTL4CommandAllocator.h). A command buffer
 * keeps its allocator from begin until its commit is queued or it is reset
 * or destroyed; the
 * allocator is then reset and reused once the last commit recorded from it
 * has completed. The pool is device-wide because completion handlers run on
 * Metal's threads, which must not touch a VkCommandPool.
 */
void
kk_cmd_allocators_init(struct kk_device *dev)
{
   struct kk_cmd_allocators *a = &dev->cmd_allocators;
   mtx_init(&a->mutex, mtx_plain);
   cnd_init(&a->cond);
   a->pending = 0u;
   a->free = UTIL_DYNARRAY_INIT;
}

void
kk_cmd_allocators_finish(struct kk_device *dev)
{
   struct kk_cmd_allocators *a = &dev->cmd_allocators;

   /* Completion handlers still to run touch the allocators and this lock */
   mtx_lock(&a->mutex);
   while (a->pending > 0u)
      cnd_wait(&a->cond, &a->mutex);
   mtx_unlock(&a->mutex);

   util_dynarray_foreach(&a->free, struct kk_cmd_allocator *, allocator) {
      mtl_release((*allocator)->handle);
      free(*allocator);
   }
   util_dynarray_fini(&a->free);
   cnd_destroy(&a->cond);
   mtx_destroy(&a->mutex);
}

struct kk_cmd_allocator *
kk_cmd_allocator_get(struct kk_device *dev)
{
   struct kk_cmd_allocators *a = &dev->cmd_allocators;
   struct kk_cmd_allocator *allocator = NULL;

   mtx_lock(&a->mutex);
   if (util_dynarray_num_elements(&a->free, struct kk_cmd_allocator *) > 0u)
      allocator = util_dynarray_pop(&a->free, struct kk_cmd_allocator *);
   mtx_unlock(&a->mutex);

   if (allocator == NULL) {
      allocator = calloc(1, sizeof(*allocator));
      if (allocator == NULL)
         return NULL;
      allocator->dev = dev;
      allocator->handle = mtl_new_command_allocator(dev->mtl_handle);
      if (allocator->handle == NULL) {
         free(allocator);
         return NULL;
      }
   }
   allocator->retired = false;
   return allocator;
}

static void
kk_cmd_allocator_recycle_locked(struct kk_cmd_allocator *allocator)
{
   mtl_command_allocator_reset(allocator->handle);
   util_dynarray_append(&allocator->dev->cmd_allocators.free, allocator);
}

void
kk_cmd_allocator_retire(struct kk_cmd_allocator *allocator)
{
   struct kk_cmd_allocators *a = &allocator->dev->cmd_allocators;

   mtx_lock(&a->mutex);
   allocator->retired = true;
   if (allocator->pending == 0u)
      kk_cmd_allocator_recycle_locked(allocator);
   mtx_unlock(&a->mutex);
}

/* Last thing a commit's completion handler does: the device may be destroyed
 * once the pending count reaches 0. */
void
kk_cmd_allocator_commit_done(struct kk_cmd_allocator *allocator)
{
   struct kk_cmd_allocators *a = &allocator->dev->cmd_allocators;

   mtx_lock(&a->mutex);
   assert(allocator->pending > 0u && a->pending > 0u);
   if (--allocator->pending == 0u && allocator->retired)
      kk_cmd_allocator_recycle_locked(allocator);
   if (--a->pending == 0u)
      cnd_broadcast(&a->cond);
   mtx_unlock(&a->mutex);
}

/* Call before committing a command buffer recorded from the allocator; its
 * completion handler calls kk_cmd_allocator_commit_done. */
void
kk_cmd_allocator_add_commit(struct kk_cmd_allocator *allocator)
{
   struct kk_cmd_allocators *a = &allocator->dev->cmd_allocators;

   mtx_lock(&a->mutex);
   allocator->pending++;
   a->pending++;
   mtx_unlock(&a->mutex);
}

mtl_command_buffer *
kk_cmd_pool_get_cmd_buf(struct kk_cmd_pool *pool)
{
   if (util_dynarray_num_elements(&pool->metal.free_cmd_bufs,
                                  mtl_command_buffer *) > 0u)
      return util_dynarray_pop(&pool->metal.free_cmd_bufs,
                               mtl_command_buffer *);

   struct kk_device *dev = kk_cmd_pool_device(pool);
   return mtl_new_command_buffer(dev->mtl_handle);
}

void
kk_cmd_pool_return_cmd_buf(struct kk_cmd_pool *pool,
                           mtl_command_buffer *cmd_buf)
{
   util_dynarray_append(&pool->metal.free_cmd_bufs, cmd_buf);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateCommandPool(VkDevice _device,
                     const VkCommandPoolCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkCommandPool *pCmdPool)
{
   VK_FROM_HANDLE(kk_device, device, _device);
   struct kk_cmd_pool *pool;

   pool = vk_alloc2(&device->vk.alloc, pAllocator, sizeof(*pool), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (pool == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_command_pool_init(&device->vk, &pool->vk, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, pAllocator, pool);
      return result;
   }

   pool->metal.free_cmd_bufs = UTIL_DYNARRAY_INIT;

   list_inithead(&pool->free_bos);
   pool->num_free_bos = 0;

   kk_stat_inc(KK_STAT_CMD_POOLS_LIVE);
   *pCmdPool = kk_cmd_pool_to_handle(pool);

   return VK_SUCCESS;
}

static void
kk_cmd_pool_release_mtl_objects(struct kk_cmd_pool *pool)
{
   util_dynarray_foreach(&pool->metal.free_cmd_bufs, mtl_command_buffer *,
                         cmd_buf) {
      mtl_release(*cmd_buf);
   }
   util_dynarray_clear(&pool->metal.free_cmd_bufs);
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyCommandPool(VkDevice _device, VkCommandPool commandPool,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, device, _device);
   VK_FROM_HANDLE(kk_cmd_pool, pool, commandPool);

   if (!pool)
      return;

   vk_command_pool_finish(&pool->vk);
   kk_cmd_pool_destroy_bos(pool);
   kk_cmd_pool_release_mtl_objects(pool);
   util_dynarray_fini(&pool->metal.free_cmd_bufs);
   vk_free2(&device->vk.alloc, pAllocator, pool);
   kk_stat_dec(KK_STAT_CMD_POOLS_LIVE);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_ResetCommandPool(VkDevice _device, VkCommandPool commandPool,
                    VkCommandPoolResetFlags flags)
{
   VK_FROM_HANDLE(kk_cmd_pool, pool, commandPool);

   VkResult result = vk_common_ResetCommandPool(_device, commandPool, flags);
   if (result != VK_SUCCESS)
      return result;

   if (flags & VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) {
      kk_cmd_pool_release_mtl_objects(pool);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_TrimCommandPool(VkDevice device, VkCommandPool commandPool,
                   VkCommandPoolTrimFlags flags)
{
   VK_FROM_HANDLE(kk_cmd_pool, pool, commandPool);

   vk_command_pool_trim(&pool->vk, flags);
   kk_cmd_pool_destroy_bos(pool);
}

void
kk_cmd_pool_set_label(struct kk_cmd_pool *pool, const char *label)
{
   list_for_each_entry(struct kk_cmd_bo, bo, &pool->free_bos, link)
      kk_bo_set_label(bo->bo, label);
}
