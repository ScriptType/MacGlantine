/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_queue.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_diag.h"
#include "kk_image.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_record.h"
#include "kk_stats.h"
#include "kk_sync.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_cmd_queue.h"

struct kk_commit_data {
   struct kk_queue *queue;
   struct kk_cmd_buffer *cmd;
};

static void
kk_queue_wait_for_commits(struct kk_queue *queue)
{
   mtx_lock(&queue->mutex);
   while (queue->commits_in_flight > 0u)
      cnd_wait(&queue->cond, &queue->mutex);
   mtx_unlock(&queue->mutex);
}

static void
kk_queue_release_cmd_buffer_locked(struct kk_queue *queue,
                                   struct kk_cmd_buffer *cmd)
{
   kk_cmd_buffer_ops.reset(&cmd->vk, 0u);
   util_dynarray_append(&queue->free_cmd_buffers, &cmd->vk);
}

static void
check_device_lost(struct kk_device *dev, struct mtl_feedback_data *data)
{
   if (data->error != MTL_COMMAND_QUEUE_ERROR_NONE) {
      vk_device_set_lost(
         &dev->vk, "Command queue error: %s, with message \"%s\"",
         mtl_command_queue_error_to_string(data->error), data->error_message);
   }
}

static void
commit_callback(struct mtl_feedback_data *data)
{
   kk_stats_feedback(data);
   check_device_lost((struct kk_device *)data->user_data, data);
}

static void
rerecord_commit_callback(struct mtl_feedback_data *data)
{
   struct kk_commit_data *commit = (struct kk_commit_data *)data->user_data;
   struct kk_queue *queue = commit->queue;
   struct kk_device *dev = kk_queue_device(queue);

   kk_stats_feedback(data);
   check_device_lost(dev, data);

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   kk_queue_release_cmd_buffer_locked(queue, commit->cmd);

   assert(queue->commits_in_flight > 0u);
   if (--queue->commits_in_flight == 0u) {
      kk_ResetCommandPool(kk_device_to_handle(dev),
                          kk_cmd_pool_to_handle(queue->cmd_pool), 0u);
      cnd_broadcast(&queue->cond);
   }

   mtx_unlock(&queue->mutex);

   vk_free(&dev->vk.alloc, commit);
}

static bool
kk_cmd_buffer_has_work(struct kk_cmd_buffer *cmd)
{
   return cmd->metal.cmd_buf;
}

/* Everything a commit's completion runs, in one handler so the order is
 * fixed: the caller's callback, GPU time, then the allocator, whose pending
 * count lets device destruction wait for this handler. */
struct kk_commit_feedback {
   mtl_feedback_handler_callback callback;
   void *user_data;
   struct kk_gputime *gputime;
   struct kk_cmd_allocator *allocator;
   struct kk_record_row *row;
   /* MESA_KK_STATS: kk_stats_host_ns() just before the commit, and whether
    * no other timed commit was in flight then */
   uint64_t commit_ns;
   bool idle;
};

static void
kk_commit_feedback(struct mtl_feedback_data *data)
{
   struct kk_commit_feedback fb = *(struct kk_commit_feedback *)data->user_data;
   kk_record_done(fb.row, data);
   const uint64_t handler_ns = fb.commit_ns ? kk_stats_host_ns() : 0;
   if (fb.commit_ns)
      kk_stats_commit_end();
   free(data->user_data);

   struct mtl_feedback_data d = *data;
   d.user_data = fb.user_data;
   if (fb.commit_ns) {
      d.commit_ns = fb.commit_ns;
      d.handler_ns = handler_ns;
      d.commit_idle = fb.idle;
   }
   fb.callback(&d);
   if (fb.gputime) {
      d.user_data = fb.gputime;
      kk_gputime_feedback(&d);
   }
   kk_cmd_allocator_commit_done(fb.allocator);
}

static void
kk_allocator_feedback(struct mtl_feedback_data *data)
{
   kk_cmd_allocator_commit_done(data->user_data);
}

static void
kk_queue_commit(struct kk_queue *queue, struct kk_cmd_buffer *cmd,
                mtl_feedback_handler_callback callback, void *user_data)
{
   assert(kk_cmd_buffer_has_work(cmd));

   kk_stat_inc(KK_STAT_COMMITS);
   struct kk_cmd_allocator *allocator = cmd->metal.allocator;
   kk_cmd_allocator_add_commit(allocator);
   /* Further submissions of this command buffer re-record into another one,
    * so the allocator can go back to the pool once this commit completes
    * instead of when the command buffer is reset. */
   kk_release_allocator(cmd);

   mtl_commit_options *options = mtl_new_commit_options();
   struct kk_commit_feedback *fb = malloc(sizeof(*fb));
   if (fb) {
      /* The batch now belongs to the feedback handler */
      *fb = (struct kk_commit_feedback){
         .callback = callback,
         .user_data = user_data,
         .gputime = cmd->gputime.batch,
         .allocator = allocator,
      };
      mtl_commit_options_add_feedback_handler(options, kk_commit_feedback, fb);
   } else {
      /* Out of memory: separate handlers, the allocator's added last */
      mtl_commit_options_add_feedback_handler(options, callback, user_data);
      if (cmd->gputime.batch)
         mtl_commit_options_add_feedback_handler(options, kk_gputime_feedback,
                                                 cmd->gputime.batch);
      mtl_commit_options_add_feedback_handler(options, kk_allocator_feedback,
                                              allocator);
   }
   cmd->gputime.batch = NULL;
   struct kk_device *dev = kk_queue_device(queue);
   struct kk_record_row *row =
      kk_record_commit(&queue->record, &cmd->record, cmd->drawable != NULL,
                       p_atomic_read(&dev->pictures));
   if (fb)
      fb->row = row;

   /* The commit reads the residency sets attached to the queue, and
    * MTLResidencySet is not thread-safe: other threads add and remove
    * allocations while this one commits. Hold the set's lock across the
    * commit, and apply pending changes first so everything allocated
    * before this point is in it. */
   simple_mtx_lock(&dev->residency_set.mutex);
   kk_device_make_resources_resident_locked(dev);
   if (unlikely(kk_stats_enabled) && fb) {
      fb->idle = kk_stats_commit_begin();
      fb->commit_ns = kk_stats_host_ns();
   }
   mtl_command_queue_commit(queue->mtl_handle, &cmd->metal.cmd_buf, 1u,
                            options);
   simple_mtx_unlock(&dev->residency_set.mutex);
   kk_record_handed(row, fb != NULL);
   mtl_release(options);
}

static VkResult
rerecord_and_commit_cmd_buffer(struct kk_queue *queue,
                               struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_queue_device(queue);
   struct vk_command_buffer *vk_cmd = NULL;
   struct kk_cmd_buffer *rerecord;
   VkResult result = VK_SUCCESS;

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   if (util_dynarray_num_elements(&queue->free_cmd_buffers,
                                  struct vk_command_buffer *) > 0u) {
      vk_cmd = util_dynarray_pop(&queue->free_cmd_buffers,
                                 struct vk_command_buffer *);
   } else {
      result = kk_cmd_buffer_ops.create(
         &queue->cmd_pool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY, &vk_cmd);
      if (result != VK_SUCCESS)
         goto unlock;
   }

   rerecord = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   VkCommandBuffer rerecord_handle = kk_cmd_buffer_to_handle(rerecord);
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   result = kk_BeginCommandBuffer(rerecord_handle, &begin_info);
   if (result != VK_SUCCESS)
      goto release;

   vk_cmd_queue_execute(&cmd->vk.cmd_queue, rerecord_handle,
                        &dev->vk.dispatch_table);

   result = kk_EndCommandBuffer(rerecord_handle);
   if (result != VK_SUCCESS)
      goto release;

   if (!kk_cmd_buffer_has_work(rerecord))
      goto release;

   struct kk_commit_data *commit = vk_alloc(&dev->vk.alloc, sizeof(*commit), 8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (commit == NULL) {
      result = vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto release;
   }
   commit->queue = queue;
   commit->cmd = rerecord;

   queue->commits_in_flight++;
   kk_queue_commit(queue, rerecord, rerecord_commit_callback, commit);

   mtx_unlock(&queue->mutex);
   return VK_SUCCESS;

release:
   kk_queue_release_cmd_buffer_locked(queue, rerecord);
unlock:
   mtx_unlock(&queue->mutex);
   return result;
}

static VkResult
kk_sparse_buffer_bind_memory(struct kk_queue *queue,
                             const VkSparseBufferMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(kk_buffer, buffer, bind->buffer);

   struct mtl_update_sparse_buffer_mapping_operation *ops =
      ralloc_array(NULL, struct mtl_update_sparse_buffer_mapping_operation,
                   bind->bindCount);

   /* Batch ops by heap, since Metal only allows one heap for a batch */
   uint32_t curr_op = 0;
   struct mtl_heap *curr_heap = NULL;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct mtl_heap *heap = NULL;

      if (bind->pBinds[i].memory != VK_NULL_HANDLE) {
         struct kk_device_memory *mem =
            kk_device_memory_from_handle(bind->pBinds[i].memory);
         heap = mem->bo->mtl_handle;
         /* Memory without a heap (host pointer import) cannot back pages; it
          * is not an unbind either, so the bind is skipped. */
         if (heap == NULL)
            continue;
         kk_stat_inc(KK_STAT_SPARSE_BINDS);
      }

      if (curr_heap != heap && curr_op > 0) {
         /* Flush pending ops if heap changes */
         mtl_command_queue_update_buffer_mappings(
            queue->mtl_handle, buffer->metal.handle, curr_heap, ops, curr_op);
         curr_op = 0;
      }

      curr_heap = heap;

      struct mtl_update_sparse_buffer_mapping_operation *op = &ops[curr_op];
      op->mode = heap ? MTL_SPARSE_TEXTURE_MAPPING_MODE_MAP
                      : MTL_SPARSE_TEXTURE_MAPPING_MODE_UNMAP;
      if (!heap)
         queue->sparse_unmapped_buffer = true;
      op->buffer_range.offset =
         bind->pBinds[i].resourceOffset / KK_BUFFER_SPARSE_TILE_SIZE;
      op->buffer_range.length =
         bind->pBinds[i].size / KK_BUFFER_SPARSE_TILE_SIZE;
      op->heap_offset =
         bind->pBinds[i].memoryOffset / KK_BUFFER_SPARSE_TILE_SIZE;

      ++curr_op;
   }

   if (curr_op > 0) {
      /* Flush remaining ops */
      mtl_command_queue_update_buffer_mappings(
         queue->mtl_handle, buffer->metal.handle, curr_heap, ops, curr_op);
   }

   ralloc_free(ops);

   return VK_SUCCESS;
}

/* Texture mapping ops of one image, flushed whenever the heap changes since
 * Metal takes one heap per update. */
struct kk_sparse_image_ops {
   struct kk_queue *queue;
   const struct kk_image_plane *plane;
   mtl_heap *heap;
   struct util_dynarray ops;
};

static void
kk_sparse_image_ops_flush(struct kk_sparse_image_ops *b)
{
   uint32_t count = util_dynarray_num_elements(
      &b->ops, struct mtl_update_sparse_texture_mapping_operation);
   if (count > 0) {
      /* Interposing a tier 1 scratch mapping between immediate tier 2
       * unmaps can break the next mapping on AGX. Keep any earlier request. */
      if (!b->heap && b->plane->sparse_layout.unmap_needs_flush)
         b->queue->sparse_unmapped_texture = true;
      mtl_command_queue_update_texture_mappings(
         b->queue->mtl_handle, b->plane->mtl_handle, b->heap,
         util_dynarray_begin(&b->ops), count);
      util_dynarray_clear(&b->ops);
   }
}

static void
kk_sparse_image_ops_add(struct kk_sparse_image_ops *b, VkDeviceMemory memory,
                        uint32_t level, uint32_t slice, uint64_t x, uint64_t y,
                        uint64_t w, uint64_t h, uint64_t heap_tile)
{
   mtl_heap *heap = NULL;
   if (memory != VK_NULL_HANDLE) {
      heap = kk_device_memory_from_handle(memory)->bo->mtl_handle;
      /* Memory without a heap (host pointer import) cannot back tiles; it is
       * not an unbind either, so the bind is skipped. */
      if (heap == NULL)
         return;
      kk_stat_inc(KK_STAT_SPARSE_BINDS);
   }
   if (heap != b->heap)
      kk_sparse_image_ops_flush(b);
   b->heap = heap;

   struct mtl_update_sparse_texture_mapping_operation op = {
      .mode = heap ? MTL_SPARSE_TEXTURE_MAPPING_MODE_MAP
                   : MTL_SPARSE_TEXTURE_MAPPING_MODE_UNMAP,
      .origin = {x, y, 0u},
      .size = {w, h, 1u},
      .level = level,
      .slice = slice,
      .heap_offset = heap ? heap_tile : 0u,
   };
   util_dynarray_append(&b->ops, op);
}

static struct kk_image_plane *
kk_sparse_image_ops_begin(struct kk_sparse_image_ops *b,
                          struct kk_queue *queue, VkImage _image)
{
   VK_FROM_HANDLE(kk_image, image, _image);
   struct kk_image_plane *plane = &image->planes[0];
   assert(plane->sparse);
   *b = (struct kk_sparse_image_ops){
      .queue = queue,
      .plane = plane,
      .ops = UTIL_DYNARRAY_INIT,
   };
   return plane;
}

static void
kk_sparse_image_ops_end(struct kk_sparse_image_ops *b)
{
   kk_sparse_image_ops_flush(b);
   util_dynarray_fini(&b->ops);
}

static void
kk_sparse_image_bind_memory(struct kk_queue *queue,
                            const VkSparseImageMemoryBindInfo *bind)
{
   struct kk_sparse_image_ops b;
   const struct kk_image_plane *plane =
      kk_sparse_image_ops_begin(&b, queue, bind->image);
   const struct kk_image_sparse *s = &plane->sparse_layout;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseImageMemoryBind *ib = &bind->pBinds[i];
      const uint32_t level = ib->subresource.mipLevel;
      /* The mip tail is bound through opaque binds only */
      if (level >= s->first_tail_level)
         continue;

      /* Offsets are tile aligned; extents are too or reach the level edge */
      const uint64_t x0 = ib->offset.x / s->tile_px.x;
      const uint64_t y0 = ib->offset.y / s->tile_px.y;
      const uint64_t x1 =
         MIN2(DIV_ROUND_UP(ib->offset.x + ib->extent.width, s->tile_px.x),
              s->level_tiles_x[level]);
      const uint64_t y1 =
         MIN2(DIV_ROUND_UP(ib->offset.y + ib->extent.height, s->tile_px.y),
              s->level_tiles_y[level]);
      if (x1 <= x0 || y1 <= y0)
         continue;

      kk_sparse_image_ops_add(&b, ib->memory, level,
                              ib->subresource.arrayLayer, x0, y0, x1 - x0,
                              y1 - y0,
                              ib->memoryOffset / MTL_SPARSE_TEXTURE_TILE_B);
   }

   kk_sparse_image_ops_end(&b);
}

/* Opaque binds decode KK's opaque layout (struct kk_image_sparse): per layer
 * the levels below the tail, each row-major in tiles, then one tail per
 * layer. Metal assigns heap tiles to a region in X then Y order, so a run of
 * row-major tiles splits into at most three rectangles. */
static void
kk_sparse_image_opaque_bind_memory(
   struct kk_queue *queue, const VkSparseImageOpaqueMemoryBindInfo *bind)
{
   struct kk_sparse_image_ops b;
   const struct kk_image_plane *plane =
      kk_sparse_image_ops_begin(&b, queue, bind->image);
   const struct kk_image_sparse *s = &plane->sparse_layout;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *mb = &bind->pBinds[i];
      uint64_t tile = mb->resourceOffset / MTL_SPARSE_TEXTURE_TILE_B;
      uint64_t end = MIN2(
         DIV_ROUND_UP(mb->resourceOffset + mb->size, MTL_SPARSE_TEXTURE_TILE_B),
         s->size_tiles);
      uint64_t heap_tile = mb->memoryOffset / MTL_SPARSE_TEXTURE_TILE_B;

      while (tile < end) {
         uint64_t n;
         if (tile >= s->tail_offset_tiles) {
            const uint64_t t = tile - s->tail_offset_tiles;
            const uint64_t layer = t / s->tail_tiles;
            const uint64_t x = t % s->tail_tiles;
            n = MIN2(end - tile, s->tail_tiles - x);
            kk_sparse_image_ops_add(&b, mb->memory, s->first_tail_level, layer,
                                    x, 0u, n, 1u, heap_tile);
         } else {
            const uint64_t layer = tile / s->layer_tiles;
            const uint64_t t = tile % s->layer_tiles;
            uint32_t level = 0;
            while (level + 1 < s->first_tail_level &&
                   s->level_offset_tiles[level + 1] <= t)
               level++;
            const uint64_t w = s->level_tiles_x[level];
            const uint64_t level_tiles = w * s->level_tiles_y[level];
            uint64_t idx = t - s->level_offset_tiles[level];
            n = MIN2(end - tile, level_tiles - idx);

            /* Partial first row, full rows, partial last row */
            uint64_t left = n, ht = heap_tile;
            while (left > 0) {
               const uint64_t x = idx % w, y = idx / w;
               uint64_t rw, rh;
               if (x != 0 || left < w) {
                  rw = MIN2(w - x, left);
                  rh = 1;
               } else {
                  rw = w;
                  rh = left / w;
               }
               kk_sparse_image_ops_add(&b, mb->memory, level, layer, x, y, rw,
                                       rh, ht);
               idx += rw * rh;
               ht += rw * rh;
               left -= rw * rh;
            }
         }
         tile += n;
         heap_tile += n;
      }
   }

   kk_sparse_image_ops_end(&b);
}

static VkResult
kk_queue_submit_bind_sparse_memory(struct kk_device *device,
                                   struct kk_queue *queue,
                                   struct vk_queue_submit *submission)
{
   assert(submission->command_buffer_count == 0);

   for (uint32_t i = 0; i < submission->buffer_bind_count; ++i) {
      VkResult result =
         kk_sparse_buffer_bind_memory(queue, submission->buffer_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submission->image_opaque_bind_count; ++i)
      kk_sparse_image_opaque_bind_memory(queue,
                                         submission->image_opaque_binds + i);

   for (uint32_t i = 0; i < submission->image_bind_count; ++i)
      kk_sparse_image_bind_memory(queue, submission->image_binds + i);

   /* Unmaps of tier-1 textures take effect only with the flush below. Without
    * its texture (it could not be made with the queue) they would be
    * acknowledged and not happen: the bind fails instead. */
   VkResult result = VK_SUCCESS;
   if (queue->sparse_unmapped_texture && !queue->sparse_flush_texture)
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   /* Make the unmaps take effect (see kk_queue::sparse_flush_texture) */
   if (queue->sparse_unmapped_texture && queue->sparse_flush_texture) {
      struct mtl_update_sparse_texture_mapping_operation op = {
         .mode = MTL_SPARSE_TEXTURE_MAPPING_MODE_MAP,
         .size = {1u, 1u, 1u},
      };
      mtl_command_queue_update_texture_mappings(
         queue->mtl_handle, queue->sparse_flush_texture,
         queue->sparse_flush_heap, &op, 1u);
      op.mode = MTL_SPARSE_TEXTURE_MAPPING_MODE_UNMAP;
      mtl_command_queue_update_texture_mappings(
         queue->mtl_handle, queue->sparse_flush_texture, NULL, &op, 1u);
   }
   if (queue->sparse_unmapped_buffer && queue->sparse_flush_buffer) {
      struct mtl_update_sparse_buffer_mapping_operation op = {
         .mode = MTL_SPARSE_TEXTURE_MAPPING_MODE_MAP,
         .buffer_range = {0u, 1u},
      };
      mtl_command_queue_update_buffer_mappings(
         queue->mtl_handle, queue->sparse_flush_buffer,
         queue->sparse_flush_heap, &op, 1u);
      op.mode = MTL_SPARSE_TEXTURE_MAPPING_MODE_UNMAP;
      mtl_command_queue_update_buffer_mappings(
         queue->mtl_handle, queue->sparse_flush_buffer, NULL, &op, 1u);
   }
   queue->sparse_unmapped_texture = false;
   queue->sparse_unmapped_buffer = false;

   return result;
}

static VkResult
kk_queue_submit_work(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);
   struct kk_device *dev = kk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   for (struct vk_sync_wait *wait = submit->waits,
                            *end = submit->waits + submit->wait_count;
        wait != end; ++wait) {
      struct kk_sync_timeline *sync =
         container_of(wait->sync, struct kk_sync_timeline, base);
      mtl_wait_for_event(queue->mtl_handle, sync->mtl_handle, wait->wait_value);
   }

   /* Ensure any changes to residency are propagated before we submit any
    * work. All resources should have been allocated before submission.
    * Otherwise, users are playing with fire. */
   kk_device_make_resources_resident(dev);

   if (submit->buffer_bind_count || submit->image_bind_count ||
       submit->image_opaque_bind_count) {
      VkResult result = kk_queue_submit_bind_sparse_memory(dev, queue, submit);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct kk_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i], struct kk_cmd_buffer, vk);

      if (cmd_buffer->drawable) {
         mtl_command_queue_wait_for_drawable(queue->mtl_handle,
                                             cmd_buffer->drawable);
      }

      /* Metal's command buffers are one time use, re-record multiple
       * submissions. */
      if (cmd_buffer->submitted) {
         VkResult result = rerecord_and_commit_cmd_buffer(queue, cmd_buffer);
         if (result != VK_SUCCESS)
            return result;
      } else if (kk_cmd_buffer_has_work(cmd_buffer)) {
         kk_queue_commit(queue, cmd_buffer, commit_callback, dev);
      }

      cmd_buffer->submitted = true;

      if (cmd_buffer->drawable) {
         mtl_command_queue_signal_drawable(queue->mtl_handle,
                                           cmd_buffer->drawable);
         mtl_release(cmd_buffer->drawable);
         cmd_buffer->drawable = NULL;
         p_atomic_inc(&dev->pictures);
         kk_stats_present();
      }
   }

   for (uint32_t i = 0u; i < submit->signal_count; ++i) {
      struct vk_sync_signal *signal = &submit->signals[i];
      struct kk_sync_timeline *sync =
         container_of(signal->sync, struct kk_sync_timeline, base);
      mtl_signal_event(queue->mtl_handle, sync->mtl_handle,
                       signal->signal_value);
   }

   return VK_SUCCESS;
}

static VkResult
kk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);

   /* Here for submits, sparse binds and presents alike. A submit already
    * past this goes on as a whole. */
   if (kk_record_closed())
      return VK_ERROR_DEVICE_LOST;

   kk_record_submit_begin(&queue->record, submit);
#ifdef KK_DIAG
   kk_diag_hold(queue, submit);
#endif
   VkResult result = kk_queue_submit_work(vk_queue, submit);
   kk_record_submit_end(&queue->record, result != VK_SUCCESS);
   return result;
}

VkResult
kk_queue_init(struct kk_device *dev, struct kk_queue *queue,
              const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   const VkDeviceQueueGlobalPriorityCreateInfo *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   const VkQueueGlobalPriority global_priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   /* From the Vulkan 1.3.295 spec:
    *
    *    "If the globalPriorityQuery feature is enabled and the requested
    *    global priority is not reported via
    *    VkQueueFamilyGlobalPriorityPropertiesKHR, the driver implementation
    *    must fail the queue creation. In this scenario,
    *    VK_ERROR_INITIALIZATION_FAILED is returned."
    */
   if (dev->vk.enabled_features.globalPriorityQuery &&
       global_priority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_INITIALIZATION_FAILED;

   if (global_priority > VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_NOT_PERMITTED;

   VkResult result;

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = pCreateInfo->queueFamilyIndex,
   };
   VkCommandPool pool_handle;
   result = kk_CreateCommandPool(kk_device_to_handle(dev), &pool_info, NULL,
                                 &pool_handle);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }
   queue->cmd_pool = kk_cmd_pool_from_handle(pool_handle);

   queue->free_cmd_buffers = UTIL_DYNARRAY_INIT;
   queue->commits_in_flight = 0u;
   mtx_init(&queue->mutex, mtx_plain);
   cnd_init(&queue->cond);

   queue->mtl_handle = mtl_new_command_queue(dev->mtl_handle);
   mtl_command_queue_add_residency_set(queue->mtl_handle,
                                       dev->residency_set.handle);
   mtl_command_queue_add_residency_set(queue->mtl_handle,
                                       dev->residency_set.host_imports);

   queue->sparse_flush_texture = NULL;
   queue->sparse_flush_buffer = NULL;
   queue->sparse_unmapped_texture = false;
   queue->sparse_unmapped_buffer = false;
   queue->sparse_flush_heap = mtl_new_heap(
      dev->mtl_handle, KK_BUFFER_SPARSE_TILE_SIZE, KK_MTL_RESOURCE_OPTIONS);
   if (queue->sparse_flush_heap) {
      queue->sparse_flush_buffer = mtl_new_buffer_with_length_sparse(
         dev->mtl_handle, KK_BUFFER_SPARSE_TILE_SIZE);
      if (kk_device_physical(dev)->info.sparse_image)
         queue->sparse_flush_texture =
            mtl_new_sparse_flush_texture(dev->mtl_handle);
      /* Mapping updates of non-resident resources do not apply the unmaps */
      kk_device_add_heap_to_residency_set(dev, queue->sparse_flush_heap);
      if (queue->sparse_flush_buffer)
         kk_device_add_buffer_to_residency_set(dev, queue->sparse_flush_buffer);
      if (queue->sparse_flush_texture)
         kk_device_add_buffer_to_residency_set(dev, queue->sparse_flush_texture);
   }

   kk_record_queue_add(&queue->record);
   queue->vk.driver_submit = kk_queue_submit;

   return VK_SUCCESS;
}

void
kk_queue_finish(struct kk_device *dev, struct kk_queue *queue)
{
   /* There may be in-flight command buffers, wait for them to finish. */
   kk_queue_wait_for_commits(queue);

   mtl_command_queue_remove_residency_set(queue->mtl_handle,
                                          dev->residency_set.handle);
   mtl_command_queue_remove_residency_set(queue->mtl_handle,
                                          dev->residency_set.host_imports);
   mtl_release(queue->mtl_handle);
   if (queue->sparse_flush_texture) {
      kk_device_remove_buffer_from_residency_set(dev,
                                                 queue->sparse_flush_texture);
      mtl_release(queue->sparse_flush_texture);
   }
   if (queue->sparse_flush_buffer) {
      kk_device_remove_buffer_from_residency_set(dev, queue->sparse_flush_buffer);
      mtl_release(queue->sparse_flush_buffer);
   }
   if (queue->sparse_flush_heap) {
      kk_device_remove_heap_from_residency_set(dev, queue->sparse_flush_heap);
      mtl_release(queue->sparse_flush_heap);
   }

   kk_DestroyCommandPool(kk_device_to_handle(dev),
                         kk_cmd_pool_to_handle(queue->cmd_pool), NULL);
   util_dynarray_fini(&queue->free_cmd_buffers);
   cnd_destroy(&queue->cond);
   mtx_destroy(&queue->mutex);

   vk_queue_finish(&queue->vk);
}
