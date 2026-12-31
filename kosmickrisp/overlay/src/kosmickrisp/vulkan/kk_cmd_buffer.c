/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_diag.h"
#include "kk_descriptor_set_layout.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

#include <inttypes.h>

static void
kk_descriptor_state_fini(struct kk_cmd_buffer *cmd,
                         struct kk_descriptor_state *desc)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < KK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

static void
kk_cmd_release_resources(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   kk_cmd_release_dynamic_ds_state(cmd);
   kk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   kk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);

   kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);

   /* Release all BOs used as descriptor buffers for submissions */
   util_dynarray_foreach(&cmd->large_bos, struct kk_bo *, bo) {
      kk_destroy_bo(dev, *bo);
   }
   util_dynarray_clear(&cmd->large_bos);
   util_dynarray_clear(&cmd->post_render_writes);
   util_dynarray_clear(&cmd->pending_copies);
   util_dynarray_clear(&cmd->ts_resolves);
   util_dynarray_clear(&cmd->ts_stage_map);
}

static void kk_dep_reset(struct kk_cmd_buffer *cmd);
static void kk_dep_finish(struct kk_cmd_buffer *cmd);

/* MESA_KK_LEGACY_SYNC, see struct kk_env_settings */
static inline bool
kk_cmd_buffer_legacy_sync(struct kk_cmd_buffer *cmd)
{
   return kk_device_physical(kk_cmd_buffer_device(cmd))->settings.legacy_sync;
}

/* Ends Metal command buffer recording. The allocator stays with the command
 * buffer until its commit is queued, or until it is reset or destroyed
 * (kk_release_allocator). */
static void
end_recording(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return;

   if (cmd->metal.render)
      cmd->gputime.end_reason = KK_GPUTIME_END_RECORDING;

   /* Writes still queued by the last render encoders land in one last compute
    * encoder, so host reads after submit and other command buffers see them.
    * Before the chained-stage barrier below, which then covers the batch. */
   kk_cmd_flush_post_render_writes(cmd);

   /* Add a barrier for all dependency chain stages for which we haven't seen
    * actual work because we can only track within the command buffer. */
   enum mtl_stages chained_stages_after = 0u;
   for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.chained_stages); i++) {
      if (!cmd->barrier.chained_stages[i])
         continue;

      chained_stages_after |= cmd->barrier.chained_stages[i];
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   /* MESA_KK_DEP_FENCES: the next command buffer starts by waiting for all
    * earlier work */
   if ((chained_stages_after & enabled_stages) != 0u && !cmd->dep.mode) {
      if (cmd->metal.compute != NULL) {
         mtl_barrier_after_stages(cmd->metal.compute, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else if (cmd->metal.render != NULL) {
         mtl_barrier_after_stages(cmd->metal.render, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else {
         /* Start a new compute encoder which will flush the pending barrier. */
         cmd->barrier.pending.after = chained_stages_after;
         cmd->barrier.pending.before = enabled_stages;
         cs_get_compute(cmd, KK_ORIGIN_END_BARRIER);
      }
   }

   cs_end(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);

   if (unlikely(kk_stats_enabled)) {
      kk_stat_add(KK_STAT_PUSH_DESC_UPLOADS, cmd->local_stats.push_desc_uploads);
      kk_stat_add(KK_STAT_PUSH_DESC_BYTES, cmd->local_stats.push_desc_bytes);
      kk_stat_add(KK_STAT_POST_RENDER_WRITE_SCANS,
                  cmd->local_stats.post_render_write_scans);
      kk_stat_add(KK_STAT_SPARSE_BARRIERS, cmd->local_stats.sparse_barriers);
   }
   memset(&cmd->local_stats, 0, sizeof(cmd->local_stats));
}

/* Commits recorded from the allocator may still run; it is reset and reused
 * once they have completed. */
void
kk_release_allocator(struct kk_cmd_buffer *cmd)
{
   if (cmd->metal.allocator == NULL)
      return;
   kk_cmd_allocator_retire(cmd->metal.allocator);
   cmd->metal.allocator = NULL;
}

static void
kk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   if (cmd->drawable)
      mtl_release(cmd->drawable);

   /* An abandoned recording lands no queued post-render writes or buffer
    * copies: their memory may be gone already. */
   util_dynarray_clear(&cmd->post_render_writes);
   util_dynarray_clear(&cmd->pending_copies);

   /* Ensure closed command buffer for safe returns to pool */
   end_recording(cmd);
   kk_release_allocator(cmd);
   if (cmd->metal.cmd_buf)
      kk_cmd_pool_return_cmd_buf(pool, cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;

   mtl_release(cmd->argument_table);

   vk_command_buffer_finish(&cmd->vk);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_cmd_release_resources(dev, cmd);
   if (cmd->gputime.batch)
      kk_gputime_release(cmd->gputime.batch);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->post_render_writes);
   util_dynarray_fini(&cmd->pending_copies);
   kk_dep_finish(cmd);
   util_dynarray_fini(&cmd->ts_resolves);
   util_dynarray_fini(&cmd->ts_stage_map);

   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
kk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct kk_cmd_pool *pool = container_of(vk_pool, struct kk_cmd_pool, vk);
   struct kk_device *dev = kk_cmd_pool_device(pool);
   struct kk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params){
                   .pool = &pool->vk,
                   .ops = &kk_cmd_buffer_ops,
                   .level = level,
                   .needs_cmd_queue = true,
                });
   if (result != VK_SUCCESS)
      goto alloc_fail;

   cmd->ts_resolves = UTIL_DYNARRAY_INIT;
   cmd->ts_stage_map = UTIL_DYNARRAY_INIT;
   cmd->post_render_writes = UTIL_DYNARRAY_INIT;
   cmd->pending_copies = UTIL_DYNARRAY_INIT;
   cmd->dep.op_enc = UTIL_DYNARRAY_INIT;

   {
      mtl_argument_table_descriptor *desc = mtl_new_argument_table_descriptor();
      /* Root at 0, samplers at 1 and per draw data at 2 */
      mtl_set_max_buffer_binding_count(desc, 3u);
      cmd->argument_table = mtl_new_argument_table(dev->mtl_handle, desc);
      mtl_set_address(cmd->argument_table, dev->samplers.table.bo->gpu, 1u);
      mtl_release(desc);
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.bos);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;

alloc_fail:
   vk_free(&pool->vk.alloc, cmd);
   return result;
}

static void
kk_reset_cmd_buffer_internal(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* An abandoned recording lands no queued post-render writes or buffer
    * copies: their memory may be gone already. */
   util_dynarray_clear(&cmd->post_render_writes);
   util_dynarray_clear(&cmd->pending_copies);

   /* Ensure closed command buffer so we can start it again */
   end_recording(cmd);
   kk_release_allocator(cmd);
   kk_cmd_release_resources(dev, cmd);
   cmd->gputime.end_reason = KK_GPUTIME_END_OTHER;
   cmd->gputime.render_end = KK_GPUTIME_END_OTHER;

   cmd->uploader.bo = NULL;
   cmd->uploader.offset = 0;

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->uses_heap = false;

   cmd->barrier.pending.after = 0u;
   cmd->barrier.pending.before = 0u;
   memset(cmd->barrier.chained_stages, 0, sizeof(cmd->barrier.chained_stages));
   memset(cmd->barrier.needs_consumer_barrier, 0,
          sizeof(cmd->barrier.needs_consumer_barrier));

   if (cmd->gputime.batch) {
      kk_gputime_release(cmd->gputime.batch);
      cmd->gputime.batch = NULL;
   }
}

static void
kk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);

   kk_reset_cmd_buffer_internal(cmd);
   vk_command_buffer_reset(&cmd->vk);
   cmd->submitted = false;
   cmd->one_time_submit = false;
}

const struct vk_command_buffer_ops kk_cmd_buffer_ops = {
   .create = kk_create_cmd_buffer,
   .reset = kk_reset_cmd_buffer,
   .destroy = kk_destroy_cmd_buffer,
};

VKAPI_ATTR VkResult VKAPI_CALL
kk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   /* If this is the first time starting the command buffer allocate Metal
    * resources */
   if (cmd->metal.cmd_buf == NULL) {
      cmd->metal.cmd_buf = kk_cmd_pool_get_cmd_buf(pool);

      if (cmd->metal.cmd_buf == NULL)
         goto fail_cmd;

      if (cmd->vk.base.object_name)
         mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                      cmd->vk.base.object_name);
   }

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->one_time_submit =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

   /* vk_command_buffer_begin resets the command buffer, which releases its
    * allocator. Request a new one. */
   if (cmd->metal.allocator == NULL) {
      cmd->metal.allocator = kk_cmd_allocator_get(kk_cmd_buffer_device(cmd));

      if (cmd->metal.allocator == NULL)
         goto fail_allocator;
   }
   mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator->handle);
   kk_dep_reset(cmd);
   cmd->census_encoded = false;
   cmd->record = (struct kk_record_note){0};
   cmd->cs_pairs.have_prev = false;
   cmd->cs_pairs.barriers = 0;

   if (unlikely(kk_stats_level >= 2) && !cmd->gputime.batch) {
      cmd->gputime.batch =
         kk_gputime_acquire(kk_cmd_buffer_device(cmd)->mtl_handle);
      if (cmd->gputime.batch) {
         mtl_command_buffer_write_timestamp(cmd->metal.cmd_buf,
                                            cmd->gputime.batch->heap,
                                            cmd->gputime.batch->base);
      }
   }

   return VK_SUCCESS;

fail_allocator:
   kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;
fail_cmd:
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   end_recording(cmd);

   return vk_command_buffer_end(&cmd->vk);
}

/* MESA_KK_STATS=2: gives a new encoder of a sampled recording a slot */
static void
kk_gputime_begin(struct kk_cmd_buffer *cmd, enum kk_stat_origin origin)
{
   struct kk_gputime *gt = cmd->gputime.batch;

   cmd->gputime.open = 0;
   cmd->gputime.ops = 0;
   cmd->gputime.mesh = 0;
   cmd->gputime.origins = 0;
   cmd->gputime.pipe_count = 0;
   cmd->gputime.pipe_more = 0;
   if (likely(!gt))
      return;

   if (gt->count == KK_GPUTIME_MAX_ENCODERS) {
      gt->overflow++;
      return;
   }

   uint32_t slot = gt->count++;
   cmd->gputime.open = slot + 1;
   cmd->gputime.origin = origin;
   cmd->gputime.extent = cmd->state.gfx.render.area.extent;
}

void
kk_gputime_note_pipe(struct kk_cmd_buffer *cmd, enum kk_gputime_stage stage,
                     uint64_t hash, const uint32_t *groups,
                     struct mtl_size local)
{
   struct kk_gputime_pipe *p = NULL;
   for (uint32_t i = 0; i < cmd->gputime.pipe_count; i++) {
      if (cmd->gputime.pipes[i].hash == hash &&
          cmd->gputime.pipes[i].stage == stage) {
         p = &cmd->gputime.pipes[i];
         break;
      }
   }
   if (!p) {
      if (cmd->gputime.pipe_count == KK_GPUTIME_PIPES) {
         cmd->gputime.pipe_more++;
         return;
      }
      p = &cmd->gputime.pipes[cmd->gputime.pipe_count++];
      *p = (struct kk_gputime_pipe){
         .hash = hash,
         .stage = stage,
         .local = {local.x, local.y, local.z},
      };
   }

   p->ops++;
   if (!groups) {
      p->indirect++;
      return;
   }
   uint64_t n = (uint64_t)groups[0] * groups[1] * groups[2];
   if (n > (uint64_t)p->grid[0] * p->grid[1] * p->grid[2])
      memcpy(p->grid, groups, sizeof(p->grid));
   p->groups += n;
}

/* The pipeline that ran the most threads in the open encoder, then the one
 * with the most ops, NULL without any */
static const struct kk_gputime_pipe *
kk_gputime_lead(const struct kk_cmd_buffer *cmd)
{
   const struct kk_gputime_pipe *lead = NULL;
   uint64_t lead_threads = 0;
   for (uint32_t i = 0; i < cmd->gputime.pipe_count; i++) {
      const struct kk_gputime_pipe *p = &cmd->gputime.pipes[i];
      uint64_t threads =
         p->groups * ((uint64_t)p->local[0] * p->local[1] * p->local[2]);
      if (!lead || threads > lead_threads ||
          (threads == lead_threads && p->ops > lead->ops)) {
         lead = p;
         lead_threads = threads;
      }
   }
   return lead;
}

/* kkgpuwide format, level and layer of attachment bit i */
static void
kk_gputime_wide_view(struct kk_gputime_wide *wide, unsigned i,
                     const struct kk_image_view *iview)
{
   if (!iview)
      return;
   wide->format[i] = iview->planes[0].format;
   wide->level[i] = MIN2(iview->vk.base_mip_level, UINT8_MAX);
   wide->layer[i] = MIN2(iview->vk.base_array_layer, UINT16_MAX);
}

/* MESA_KK_STATS=2: size, attachments and load actions of the timed render
 * encoder just started (kind KK_GPUTIME_WIDE_*); store actions are only
 * known once applied, the pipeline once it draws */
static void
kk_gputime_pass_begin(struct kk_cmd_buffer *cmd, uint8_t kind,
                      uint32_t start_wait)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_gputime_pass *pass = &cmd->gputime.pass;
   *pass = (struct kk_gputime_pass){
      .w = cmd->gputime.extent.width,
      .h = cmd->gputime.extent.height,
      .samples = gfx->render.samples,
   };
   struct kk_gputime_wide *wide = &cmd->gputime.wide;
   *wide = (struct kk_gputime_wide){
      .kind = kind,
      .start_wait = start_wait,
   };
   for (unsigned i = 0; i < KK_MAX_RTS; i++) {
      uint8_t logical = gfx->render.color_map[i];
      if (logical < KK_MAX_RTS)
         kk_gputime_wide_view(wide, logical, gfx->render.color_att[i].iview);
   }
   kk_gputime_wide_view(wide, KK_GPUTIME_PASS_DEPTH,
                        gfx->render.depth_att.iview);
   kk_gputime_wide_view(wide, KK_GPUTIME_PASS_STENCIL,
                        gfx->render.stencil_att.iview);
   STATIC_ASSERT(KK_GPUTIME_PASS_DEPTH == KK_MAX_RTS);
   for (unsigned i = 0; i <= KK_GPUTIME_PASS_STENCIL; i++) {
      mtl_render_pass_attachment_descriptor *att =
         i < KK_MAX_RTS ? mtl_render_pass_descriptor_get_color_attachment(
                             gfx->render_pass_descriptor, i)
         : i == KK_GPUTIME_PASS_DEPTH
            ? mtl_render_pass_descriptor_get_depth_attachment(
                 gfx->render_pass_descriptor)
            : mtl_render_pass_descriptor_get_stencil_attachment(
                 gfx->render_pass_descriptor);
      if (!mtl_render_pass_attachment_descriptor_has_texture(att))
         continue;
      pass->att |= BITFIELD_BIT(i);
      pass->load |=
         (uint64_t)mtl_render_pass_attachment_descriptor_get_load_action(att)
         << (4 * i);
      pass->store |= (uint64_t)MTL_STORE_ACTION_UNKNOWN << (4 * i);
   }
}

/* MESA_KK_STATS=2: the store action of attachment bit i of the open render
 * encoder */
static inline void
kk_gputime_pass_store(struct kk_cmd_buffer *cmd, unsigned i,
                      enum mtl_store_action action)
{
   if (unlikely(cmd->gputime.open)) {
      cmd->gputime.pass.store &= ~(0xfull << (4 * i));
      cmd->gputime.pass.store |= (uint64_t)action << (4 * i);
   }
}

/* MESA_KK_STATS=2: category and label of a timed encoder about to end; the
 * label also becomes the Metal encoder label. Returns the heap index of the
 * timestamp to write once the encoder ended, 0 if it is not timed. */
static uint32_t
kk_gputime_end(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder,
               bool render)
{
   if (likely(!cmd->gputime.open))
      return 0u;

   struct kk_gputime *gt = cmd->gputime.batch;
   uint32_t slot = cmd->gputime.open - 1;
   cmd->gputime.open = 0;

   char *label = gt->enc[slot].label;
   size_t size = sizeof(gt->enc[slot].label);
   const char *name =
      cmd->vk.base.object_name ? cmd->vk.base.object_name : "";
   int len;
   const struct kk_gputime_pipe *lead = kk_gputime_lead(cmd);
   gt->enc[slot].pipes =
      MIN2(cmd->gputime.pipe_count + !!cmd->gputime.pipe_more, UINT8_MAX);
   if (lead)
      gt->enc[slot].pipe = *lead;
   if (render) {
      VkExtent2D ext = cmd->gputime.extent;
      bool big = ext.width * ext.height >= 1280 * 720;
      bool vis = cmd->metal.render_visibility;
      gt->enc[slot].cat = cmd->gputime.mesh
                             ? KK_GPUTIME_RENDER_MESH + big
                             : kk_gputime_render_cat(big, vis, cmd->gputime.ops);
      cmd->gputime.pass.draws = cmd->gputime.ops;
      gt->enc[slot].pass = cmd->gputime.pass;
      gt->enc[slot].wide = cmd->gputime.wide;
      len = snprintf(label, size, "kk e%u render %ux%u draws=%u mesh=%u%s",
                     slot, ext.width, ext.height, cmd->gputime.ops,
                     cmd->gputime.mesh, vis ? " vis" : "");
   } else {
      gt->enc[slot].cat = cmd->gputime.origin;
      len = snprintf(label, size, "kk e%u compute %s ops=%u", slot,
                     kk_stat_origin_names[cmd->gputime.origin],
                     cmd->gputime.ops);
      /* Other origins sharing the encoder */
      uint32_t others =
         cmd->gputime.origins & ~BITFIELD_BIT(cmd->gputime.origin);
      u_foreach_bit(o, others) {
         if (len >= 0 && (size_t)len < size)
            len += snprintf(label + len, size - len, "+%s",
                            kk_stat_origin_names[o]);
      }
   }
   /* The lead pipeline: hash, its ops, largest grid and threadgroup size */
   if (lead && len >= 0 && (size_t)len < size) {
      len += snprintf(label + len, size - len,
                      " %s=%016" PRIx64 " n=%u g=%ux%ux%u l=%ux%ux%u pipes=%u%s",
                      kk_gputime_stage_names[lead->stage], lead->hash,
                      lead->ops, lead->grid[0], lead->grid[1], lead->grid[2],
                      lead->local[0], lead->local[1], lead->local[2],
                      cmd->gputime.pipe_count,
                      cmd->gputime.pipe_more ? "+" : "");
   }
   if (len >= 0 && (size_t)len < size && name[0])
      snprintf(label + len, size - len, " %s", name);
   mtl_encoder_set_label(encoder, label);
   return slot + 1;
}

static void
kk_encoder_update_debug(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   /* Since there are many Metal command buffers and encoders for each Vulkan
    * command buffer, we need to copy debug state from Vulkan to Metal when
    * new Metal objects are created. */
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(encoder, cmd->vk.base.object_name);

   util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT, label)
      mtl_encoder_push_debug_group(encoder, label->pLabelName);
}

static void
kk_cmd_flush_pending_barriers(struct kk_cmd_buffer *cmd,
                              mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   cmd->barrier.pending.after &= enabled_stages;
   cmd->barrier.pending.before &= enabled_stages;

   if (cmd->barrier.pending.before != 0u && cmd->barrier.pending.after != 0u) {
      mtl_barrier_after_queue_stages(encoder, cmd->barrier.pending.after,
                                     cmd->barrier.pending.before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      u_foreach_bit(i, (uint32_t)cmd->barrier.pending.before) {
         /* We won't need consumer barriers for these stages in the future. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         cmd->barrier.needs_consumer_barrier[index] &=
            ~cmd->barrier.pending.after;
      }
   }

   cmd->barrier.pending.before = 0u;
   cmd->barrier.pending.after = 0u;
}

/* Mapping updates of sparse textures run on the queue before this command
 * buffer; Metal requires a barrier after MTLStageResourceState before work
 * that uses the new mappings. */
static void
kk_sparse_mapping_barrier(struct kk_cmd_buffer *cmd, void *encoder)
{
   /* In every encoder: a queue barrier only holds back the work of the
    * encoder it is encoded in, and encoders no longer end with an ALL->ALL
    * barrier that would order the later ones after the first. */
   if (!p_atomic_read_relaxed(&kk_cmd_buffer_device(cmd)->sparse_image_barriers))
      return;

   if (unlikely(kk_stats_enabled))
      cmd->local_stats.sparse_barriers++;
   mtl_barrier_after_queue_stages(encoder, MTL_STAGE_RESOURCE_STATE,
                                  MTL_STAGE_ALL,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

/* MESA_KK_DEP_FENCES dependency mode, see struct kk_dep_state */

static inline enum mtl_stages
kk_dep_render_stages(struct kk_device *dev)
{
   return kk_enabled_stages(dev) & MTL_STAGES_ALL_RENDER_ENCODER;
}

static inline enum mtl_stages
kk_dep_compute_stages(struct kk_device *dev)
{
   return kk_enabled_stages(dev) & MTL_STAGES_ALL_COMPUTE_ENCODER;
}

/* The open encoder and its stages */
static inline void *
kk_dep_encoder(struct kk_cmd_buffer *cmd)
{
   return cmd->dep.enc_render ? (void *)cmd->metal.render
                              : (void *)cmd->metal.compute;
}

static inline enum mtl_stages
kk_dep_stages(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   return cmd->dep.enc_render ? kk_dep_render_stages(dev)
                              : kk_dep_compute_stages(dev);
}

static void
kk_dep_reset(struct kk_cmd_buffer *cmd)
{
   struct kk_dep_state *d = &cmd->dep;
   struct util_dynarray op_enc = d->op_enc;
   memset(d, 0, sizeof(*d));
   util_dynarray_clear(&op_enc);
   d->op_enc = op_enc;
   if (cmd->dep_map.used) {
      memset(cmd->dep_map.keys, 0, cmd->dep_map.cap * sizeof(uint64_t));
      cmd->dep_map.used = 0u;
   }
}

static void
kk_dep_finish(struct kk_cmd_buffer *cmd)
{
   util_dynarray_fini(&cmd->dep.op_enc);
   if (cmd->dep_fences) {
      for (uint32_t i = 0; i < KK_DEP_FENCES; i++) {
         if (cmd->dep_fences[i])
            mtl_release(cmd->dep_fences[i]);
      }
      free(cmd->dep_fences);
   }
   free(cmd->dep_map.keys);
   free(cmd->dep_map.vals);
}

/* The value of `key` (0 when new); NULL when out of memory */
static uint32_t *
kk_dep_map_slot(struct kk_dep_map *m, uint64_t key)
{
   if (key == 0u)
      key = 1u;
   if (m->used * 2u >= m->cap) {
      const uint32_t cap = m->cap ? m->cap * 2u : 256u;
      uint64_t *keys = calloc(cap, sizeof(uint64_t));
      uint32_t *vals = calloc(cap, sizeof(uint32_t));
      if (!keys || !vals) {
         free(keys);
         free(vals);
         return NULL;
      }
      for (uint32_t i = 0; i < m->cap; i++) {
         if (!m->keys[i])
            continue;
         uint32_t s = (uint32_t)(m->keys[i] >> 32) & (cap - 1u);
         while (keys[s])
            s = (s + 1u) & (cap - 1u);
         keys[s] = m->keys[i];
         vals[s] = m->vals[i];
      }
      free(m->keys);
      free(m->vals);
      m->keys = keys;
      m->vals = vals;
      m->cap = cap;
   }
   uint32_t s = (uint32_t)(key >> 32) & (m->cap - 1u);
   while (m->keys[s] && m->keys[s] != key)
      s = (s + 1u) & (m->cap - 1u);
   if (!m->keys[s]) {
      m->keys[s] = key;
      m->vals[s] = 0u;
      m->used++;
   }
   return &m->vals[s];
}

/* Exported: the recorder names the dependencies of every command of this
 * command buffer from now on. Only right after vkBeginCommandBuffer. Returns
 * the mode the command buffer is in (enum kk_dep_mode). */
PUBLIC uint32_t
kk_dep_begin(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const uint8_t mode = kk_device_physical(dev)->settings.dep_fences;
   if (mode == KK_DEP_OFF ||
       cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->dep.seq != 0u || cmd->metal.render || cmd->metal.compute)
      return KK_DEP_OFF;
   /* The drain every command buffer begins with, measured on this machine
    * (once; without a pass no command buffer enters dependency mode) */
   if (unlikely(!kk_dep_probe_ok(dev)))
      return KK_DEP_OFF;
   if (cmd->dep_fences == NULL) {
      cmd->dep_fences = calloc(KK_DEP_FENCES, sizeof(mtl_fence *));
      if (cmd->dep_fences == NULL)
         return KK_DEP_OFF;
   }
   kk_dep_reset(cmd);
   cmd->dep.mode = mode;
   kk_stat_inc(KK_STAT_DEP_CMD_BUFFERS);
   return mode;
}

/* Exported: the next command of `kind` is operation `tag` (tags increase
 * within a command buffer, from 1) and depends on the earlier operations
 * `producers` of this command buffer. */
PUBLIC void
kk_dep_op(VkCommandBuffer commandBuffer, uint32_t kind, uint32_t tag,
          const uint32_t *producers, uint32_t count, uint32_t flags)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_dep_state *d = &cmd->dep;
   if (!d->mode)
      return;
   d->pend_gen++;
   d->pend_kind = kind;
   d->pend_tag = tag;
   d->pend_flags = flags;
   if (count > KK_DEP_MAX_PRODUCERS || tag == 0u) {
      d->pend_flags |= tag == 0u ? KK_DEP_FLAG_FULL : KK_DEP_FLAG_WAIT_ALL;
      count = 0u;
   }
   d->pend_count = count;
   if (count)
      memcpy(d->pend_prod, producers, count * sizeof(uint32_t));
}

static void
kk_dep_want(struct kk_dep_state *d, const uint32_t *producers, uint32_t count,
            uint32_t flags)
{
   if (flags & KK_DEP_FLAG_FULL) {
      d->cur_unknown = true;
      d->unknown_pending = true;
   }
   if (flags & (KK_DEP_FLAG_FULL | KK_DEP_FLAG_WAIT_ALL))
      d->want_full = true;
   for (uint32_t i = 0; i < count; i++) {
      if (d->want_count == KK_DEP_MAX_PRODUCERS) {
         d->want_full = true;
         break;
      }
      d->want[d->want_count++] = producers[i];
   }
}

/* Exported: further producers (and flags) of the operation taken last, for
 * its commands recorded from now on (the draws of the open pass). */
PUBLIC void
kk_dep_add(VkCommandBuffer commandBuffer, const uint32_t *producers,
           uint32_t count, uint32_t flags)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_dep_state *d = &cmd->dep;
   if (!d->mode)
      return;
   if (count > KK_DEP_MAX_PRODUCERS) {
      flags |= KK_DEP_FLAG_WAIT_ALL;
      count = 0u;
   }
   /* An operation named but not taken yet gets them when it is taken */
   if (d->pend_gen != d->take_gen) {
      d->pend_flags |= flags;
      for (uint32_t i = 0; i < count; i++) {
         if (d->pend_count == KK_DEP_MAX_PRODUCERS) {
            d->pend_flags |= KK_DEP_FLAG_WAIT_ALL;
            break;
         }
         d->pend_prod[d->pend_count++] = producers[i];
      }
      return;
   }
   kk_dep_want(d, producers, count, flags);
}

void
kk_dep_take_slow(struct kk_cmd_buffer *cmd, enum kk_dep_kind kind)
{
   struct kk_dep_state *d = &cmd->dep;
   const bool tagged = d->pend_gen != d->take_gen && d->pend_kind == kind;
   d->take_gen = d->pend_gen;
   if (!tagged) {
      kk_stat_inc(KK_STAT_DEP_UNTAGGED);
      d->cur_tag = 0u;
      d->cur_unknown = true;
      d->unknown_pending = true;
      d->want_full = true;
      return;
   }
   if (!d->have_base) {
      d->tag_base = d->pend_tag;
      d->have_base = true;
   }
   d->cur_tag = d->pend_tag;
   d->cur_unknown = false;
   kk_dep_want(d, d->pend_prod, d->pend_count, d->pend_flags);
}

/* Last encoder holding work of operation `tag`, 0 if none */
static uint32_t
kk_dep_op_encoder(const struct kk_dep_state *d, uint32_t tag)
{
   const uint32_t idx = tag - d->tag_base;
   if (!d->have_base ||
       idx >= util_dynarray_num_elements(&d->op_enc, uint16_t))
      return 0u;
   return *util_dynarray_element(&d->op_enc, uint16_t, idx);
}

/* Work of the current command is recorded into the open encoder */
void
kk_dep_note_slow(struct kk_cmd_buffer *cmd)
{
   struct kk_dep_state *d = &cmd->dep;
   if (!d->enc_open)
      return;
   if (d->cur_unknown || d->cur_tag == 0u || d->unknown_pending) {
      d->enc_unknown = true;
      d->unknown_pending = false;
   }
   d->noted_seq = d->seq;
   d->noted_tag = d->cur_tag;
   if (d->cur_tag == 0u)
      return;
   const uint32_t idx = d->cur_tag - d->tag_base;
   const uint32_t n = util_dynarray_num_elements(&d->op_enc, uint16_t);
   if (idx >= n) {
      /* A wrapped or absurd tag span: give up on this command buffer */
      if (idx >= (1u << 20) ||
          !util_dynarray_grow_zero(&d->op_enc, uint16_t, idx + 1u - n)) {
         d->poisoned = true;
         return;
      }
   }
   *util_dynarray_element(&d->op_enc, uint16_t, idx) =
      (uint16_t)MIN2(d->seq, UINT16_MAX);
}

/* The open encoder waits for all earlier work of the queue (a consumer
 * barrier, also mid-encoder) */
static void
kk_dep_full_barrier(struct kk_cmd_buffer *cmd, enum kk_stat stat)
{
   struct kk_dep_state *d = &cmd->dep;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (d->enc_full || !d->enc_open)
      return;
   kk_stat_inc(stat);
   kk_stat_inc(KK_STAT_DEP_CROSS_BARRIERS);
   mtl_barrier_after_queue_stages(kk_dep_encoder(cmd), kk_enabled_stages(dev),
                                  kk_dep_stages(cmd),
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   d->enc_full = true;
}

/* The open encoder waits for encoder `seq` of this command buffer */
static void
kk_dep_wait(struct kk_cmd_buffer *cmd, uint32_t seq, enum kk_stat stat)
{
   struct kk_dep_state *d = &cmd->dep;
   if (seq == 0u || seq >= d->seq || d->enc_full || !d->enc_open)
      return;
   if (unlikely(seq >= KK_DEP_FENCES)) {
      kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_POISONED);
      return;
   }
   uint64_t *word = &d->waited[seq / 64u];
   const uint64_t bit = BITFIELD64_BIT(seq % 64u);
   if (*word & bit)
      return;
   *word |= bit;
   /* safe: the barrier at this encoder's start covers earlier compute */
   if (d->mode == KK_DEP_SAFE && !(d->is_render[seq / 64u] & bit))
      return;
   mtl_fence *fence = cmd->dep_fences[seq];
   if (unlikely(fence == NULL)) {
      kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_POISONED);
      return;
   }
   kk_stat_inc(stat);
   mtl_wait_for_fence(kk_dep_encoder(cmd), fence, kk_dep_stages(cmd));
}

/* Unknown work is recorded into the open encoder: it waits for all earlier
 * work and every later encoder waits for it */
void
kk_dep_unknown_work(struct kk_cmd_buffer *cmd)
{
   if (!cmd->dep.mode || !cmd->dep.enc_open)
      return;
   kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_UNKNOWN);
   cmd->dep.enc_unknown = true;
}

/* The open encoder uses a resource KK orders itself (an attachment
 * subresource, an occlusion query slot): after the last encoder that used it */
void
kk_dep_use(struct kk_cmd_buffer *cmd, uint64_t key)
{
   struct kk_dep_state *d = &cmd->dep;
   if (!d->mode || !d->enc_open)
      return;
   uint32_t *last = kk_dep_map_slot(&cmd->dep_map, key);
   if (unlikely(last == NULL)) {
      d->poisoned = true;
      kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_POISONED);
      return;
   }
   kk_dep_wait(cmd, *last, KK_STAT_DEP_OWN_WAITS);
   *last = d->seq;
}

static void
kk_dep_use_view(struct kk_cmd_buffer *cmd, const struct kk_image_view *iview)
{
   if (iview == NULL)
      return;
   const struct kk_rendering_state *render = &cmd->state.gfx.render;
   const struct vk_image *image = iview->vk.image;
   const bool is_3d = image->image_type == VK_IMAGE_TYPE_3D;
   uint32_t layers = is_3d ? 1u : MAX2(iview->vk.layer_count, 1u);
   if (!is_3d && render->view_mask == 0u && render->layer_count &&
       render->layer_count < layers)
      layers = render->layer_count;
   if (layers > 64u) {
      kk_dep_unknown_work(cmd);
      return;
   }
   const uint32_t base = is_3d ? 0u : iview->vk.base_array_layer;
   for (uint32_t l = 0; l < layers; l++) {
      kk_dep_use(cmd, ((uint64_t)(uintptr_t)image * 0x9E3779B97F4A7C15ull) ^
                         ((((uint64_t)iview->vk.base_mip_level << 20) |
                           (base + l)) *
                          0xC2B2AE3D27D4EB4Full));
   }
}

/* Before work of the current command in the open encoder: waits for what it
 * still wants */
void
kk_dep_apply_slow(struct kk_cmd_buffer *cmd)
{
   struct kk_dep_state *d = &cmd->dep;
   if (!d->enc_open)
      return;
   if (d->poisoned)
      kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_POISONED);
   else if (d->want_full)
      kk_dep_full_barrier(cmd, d->cur_unknown ? KK_STAT_DEP_FULL_UNKNOWN
                                              : KK_STAT_DEP_FULL_WAIT_ALL);
   for (uint32_t i = 0; i < d->want_count && !d->enc_full; i++) {
      const uint32_t seq = kk_dep_op_encoder(d, d->want[i]);
      if (seq == 0u) {
         kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_MISSING);
         break;
      }
      kk_dep_wait(cmd, seq, KK_STAT_DEP_FENCE_WAITS);
   }
   d->want_count = 0u;
   d->want_full = false;
}

/* This encoder and all later ones after all earlier work of the queue, with
 * its writes visible through every resource. Before ALL stages, not only this
 * encoder's own: later encoders of the other kind have to be held back too.
 * Metal promises beforeStages for the current encoder only; that later ones
 * obey it is measured (M5 Max, macOS 27; the drain of every command buffer
 * rests on it). */
static void
kk_dep_drain(struct kk_device *dev, void *encoder)
{
   const enum mtl_stages stages = kk_enabled_stages(dev);
   mtl_barrier_after_queue_stages(encoder, stages, stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

/* A new encoder was opened: number it, wait as the mode requires */
static void
kk_dep_encoder_begin(struct kk_cmd_buffer *cmd, bool render)
{
   struct kk_dep_state *d = &cmd->dep;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const uint32_t prev_of_op =
      d->cur_tag ? kk_dep_op_encoder(d, d->cur_tag) : 0u;
   d->seq++;
   d->enc_open = true;
   d->enc_render = render;
   d->enc_full = false;
   d->enc_unknown = false;
   d->enc_wrote = false;
   memset(d->waited, 0, sizeof(d->waited));
   if (d->seq >= KK_DEP_FENCES)
      d->poisoned = true;
   else if (render)
      d->is_render[d->seq / 64u] |= BITFIELD64_BIT(d->seq % 64u);
   /* Vulkan barriers recorded between encoders: replaced by the waits here */
   cmd->barrier.pending.after = 0u;
   cmd->barrier.pending.before = 0u;
   kk_stat_inc(render ? KK_STAT_DEP_RENDER_ENCODERS
                      : KK_STAT_DEP_COMPUTE_ENCODERS);
   if (d->seq == 1u) {
      /* The first encoder drained the queue (kk_dep_open) */
      d->enc_full = true;
   } else if (d->alias_due) {
      /* The render encoder right before this one wrote memory. All who may
       * read it wait for that encoder already; this covers them too. */
      kk_stat_inc(KK_STAT_DEP_ALIAS_RENDER);
      kk_dep_drain(dev, kk_dep_encoder(cmd));
      d->enc_full = true;
   } else if (d->poisoned) {
      kk_dep_full_barrier(cmd, KK_STAT_DEP_FULL_POISONED);
   } else {
      if (d->mode == KK_DEP_SAFE) {
         kk_stat_inc(KK_STAT_DEP_STAGE_BARRIERS);
         if (render)
            kk_stat_inc(KK_STAT_DEP_CROSS_BARRIERS);
         mtl_barrier_after_queue_stages(kk_dep_encoder(cmd),
                                        kk_dep_compute_stages(dev),
                                        kk_dep_stages(cmd),
                                        MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      /* The last encoder with unknown work waited for all before it */
      kk_dep_wait(cmd, d->sync_seq, KK_STAT_DEP_SYNC_WAITS);
      /* A pass (or a command) continued in a new encoder: after its previous
       * one, which waited for its producers so far */
      kk_dep_wait(cmd, prev_of_op, KK_STAT_DEP_FENCE_WAITS);
   }
   d->alias_due = false;
   if (render) {
      const struct kk_rendering_state *r = &cmd->state.gfx.render;
      for (uint32_t i = 0; i < r->color_att_count; i++) {
         kk_dep_use_view(cmd, r->color_att[i].iview);
         if (r->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
            kk_dep_use_view(cmd, r->color_att[i].resolve_iview);
      }
      kk_dep_use_view(cmd, r->depth_att.iview);
      if (r->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE)
         kk_dep_use_view(cmd, r->depth_att.resolve_iview);
      if (r->stencil_att.iview != r->depth_att.iview)
         kk_dep_use_view(cmd, r->stencil_att.iview);
      if (r->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
          r->stencil_att.resolve_iview != r->depth_att.resolve_iview)
         kk_dep_use_view(cmd, r->stencil_att.resolve_iview);
      kk_dep_use_view(cmd, r->fsr_att.iview);
   }
}

/* MESA_KK_DEP_ALIAS=0: fences alone, as before (the control: a write through
 * one buffer is then read stale through another over the same memory, and an
 * older write can land over a newer one) */
static bool
kk_dep_alias_enabled(void)
{
   static int on = -1;
   if (unlikely(on < 0))
      on = debug_get_bool_option("MESA_KK_DEP_ALIAS", true);
   return on;
}

/* An encoder ends that can have written memory other buffers alias (direct
 * guest memory windows of different length over the same memory). A fence
 * orders encoders, but unlike a barrier it has no visibility option.
 * Compute encoders: a barrier inside them, which waits for nobody else.
 * Render encoders (Metal has no barrier after the fragment stage inside an
 * encoder) with a draw that writes memory: the next encoder makes it visible
 * (kk_dep_encoder_begin). */
static void
kk_dep_alias_end(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder,
                 bool render)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (!kk_dep_alias_enabled())
      return;
   if (render) {
      if (!cmd->dep.enc_wrote)
         return;
      kk_stat_inc(KK_STAT_DEP_ALIAS_WRITERS);
      cmd->dep.alias_due = true;
   } else {
      kk_stat_inc(KK_STAT_DEP_ALIAS_COMPUTE);
      mtl_barrier_after_encoder_stages(encoder, kk_dep_compute_stages(dev),
                                       kk_dep_compute_stages(dev),
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
}

/* The open encoder ends */
static void
kk_dep_encoder_end(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder,
                   bool render)
{
   struct kk_dep_state *d = &cmd->dep;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   d->enc_open = false;
   kk_dep_alias_end(cmd, encoder, render);
   if (d->seq >= KK_DEP_FENCES)
      return;
   if (d->mode == KK_DEP_FULL || render) {
      mtl_fence **fence = &cmd->dep_fences[d->seq];
      if (*fence == NULL)
         *fence = mtl_new_fence(dev->mtl_handle);
      if (unlikely(*fence == NULL)) {
         d->poisoned = true;
         return;
      }
      mtl_update_fence(encoder, *fence,
                       render ? kk_dep_render_stages(dev)
                              : kk_dep_compute_stages(dev));
   }
   if (d->enc_unknown)
      d->sync_seq = d->seq;
}

/* A new encoder was opened. With the setting the first encoder of every
 * command buffer (also outside dependency mode: the previous command buffer
 * may have been in it) drains the queue: a consumer barrier ALL -> ALL at its
 * start holds this and all later work of the queue back until all earlier
 * work is complete, so dependencies never cross command buffers. */
static void
kk_dep_open(struct kk_cmd_buffer *cmd, bool render)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (cmd->dep.seq == 0u &&
       unlikely(kk_device_physical(dev)->settings.dep_fences)) {
      kk_stat_inc(KK_STAT_DEP_CB_DRAINS);
      kk_dep_drain(dev, render ? (void *)cmd->metal.render
                               : (void *)cmd->metal.compute);
   }
   if (likely(!cmd->dep.mode)) {
      cmd->dep.seq++;
      return;
   }
   kk_dep_encoder_begin(cmd, render);
   /* The encoder is opened for work of the current command (also a pass
    * without draws: its load and store actions) */
   kk_dep_land(cmd);
}

void
cs_start_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *state = &cmd->state.gfx;
   uint32_t view_mask = state->render.view_mask;
   assert(state->render_pass_descriptor);

   /* Ensure no other active encoder, aka compute */
   cs_end(cmd);

   kk_stat_inc(KK_STAT_RENDER_ENC);
   cmd->record.renders++;
   cmd->census_encoded = true;
   if (state->render.encoder_started &&
       state->occlusion.mode != MTL_VISIBILITY_RESULT_MODE_DISABLED)
      kk_stat_inc(KK_STAT_VIS_ENCODERS_SPLIT);
   /* MESA_KK_STATS=2 kkgpuwide kind */
   uint8_t kind = !state->render.encoder_started
                     ? (state->render.flags & VK_RENDERING_RESUMING_BIT
                           ? KK_GPUTIME_WIDE_VKRESUME
                           : KK_GPUTIME_WIDE_BEGIN)
                     : KK_GPUTIME_WIDE_RESTART + cmd->gputime.render_end;
   state->render.encoder_started = true;
   cmd->metal.render = mtl_new_render_command_encoder_with_descriptor(
      cmd->metal.cmd_buf, state->render_pass_descriptor);
   kk_sparse_mapping_barrier(cmd, cmd->metal.render);
   kk_dep_open(cmd, true);

   /* MESA_KK_STATS=2 kkgpuwide start_wait: what the flush below waits for */
   uint32_t start_wait = cmd->barrier.pending.before ? cmd->barrier.pending.after
                                                     : 0u;
   kk_cmd_flush_pending_barriers(cmd, cmd->metal.render);
   kk_encoder_update_debug(cmd, cmd->metal.render);
   kk_gputime_begin(cmd, KK_ORIGIN_OTHER);
   if (unlikely(cmd->gputime.open))
      kk_gputime_pass_begin(cmd, kind, start_wait & kk_enabled_stages(
                                                       kk_cmd_buffer_device(cmd)));
   /* Starting a new render pass means we already flushed and no barrier is
    * needed. */
   state->render.write_available = false;
   state->render.ds_write_available = false;
   state->render.storage_write_available = false;

   /* A new encoder starts with Metal's defaults, which Metal's validation
    * reports as already set: cull none, depth clip, no depth bias, depth
    * bounds [0, 1], stencil references 0, visibility results off, one view
    * on layer 0. Viewports, scissors and the depth/stencil state are only
    * known once set. Compute state belongs to the compute encoder. */
   struct kk_enc_state *es = &cmd->metal.enc_state;
   memset(es, 0, sizeof(*es));
   es->valid = KK_ENC_CULL | KK_ENC_DEPTH_BIAS | KK_ENC_DEPTH_CLIP |
               KK_ENC_DEPTH_BOUNDS | KK_ENC_STENCIL_REF | KK_ENC_VISIBILITY |
               KK_ENC_AMPLIFICATION;
   es->cull = MTL_CULL_MODE_NONE;
   es->depth_clip = MTL_DEPTH_CLIP_MODE_CLIP;
   es->depth_bounds[1] = 1.0f;
   es->visibility_mode = MTL_VISIBILITY_RESULT_MODE_DISABLED;
   es->amplification_count = 1u;

   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   uint32_t count = 0u;
   u_foreach_bit(id, view_mask)
      layer_ids[count++] = id;
   if (view_mask == 0u) {
      layer_ids[count++] = 0;
   }
   kk_enc_set_vertex_amplification_count(cmd, layer_ids, count);

   /* Argument table won't ever change */
   mtl_render_set_argument_table(
      cmd->metal.render, cmd->argument_table,
      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT |
         MTL_RENDER_STAGE_OBJECT | MTL_RENDER_STAGE_MESH);

   kk_cmd_buffer_dirty_all_gfx(cmd);
}

mtl_render_encoder *
cs_get_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->need_to_start_render_pass) {
      gfx->render.samples = gfx->pipeline_sample_count;
      mtl_render_pass_descriptor_set_default_raster_sample_count(
         cmd->state.gfx.render_pass_descriptor, gfx->render.samples);
      gfx->need_to_start_render_pass = false;
      cs_start_render(cmd);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   /* MESA_KK_DEP_FENCES: before work of the current command */
   kk_dep_land(cmd);

   return cmd->metal.render;
}

/* The setters below skip a value the open encoder already has; see
 * struct kk_enc_state. They act on the open render encoder. */
void
kk_enc_set_depth_stencil_state(struct kk_cmd_buffer *cmd,
                               mtl_depth_stencil_state *state)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   if ((es->valid & KK_ENC_DS) && es->ds == state)
      return;
   mtl_set_depth_stencil_state(cmd->metal.render, state);
   es->ds = state;
   es->valid |= KK_ENC_DS;
}

/* Before a depth/stencil state the encoder may hold is released: a new state
 * could be created at the same address. */
void
kk_enc_forget_depth_stencil_state(struct kk_cmd_buffer *cmd)
{
   cmd->metal.enc_state.valid &= ~KK_ENC_DS;
}

void
kk_enc_set_cull_mode(struct kk_cmd_buffer *cmd, enum mtl_cull_mode mode)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   if ((es->valid & KK_ENC_CULL) && es->cull == mode)
      return;
   mtl_set_cull_mode(cmd->metal.render, mode);
   es->cull = mode;
   es->valid |= KK_ENC_CULL;
}

void
kk_enc_set_depth_bias(struct kk_cmd_buffer *cmd, float bias,
                      float slope_scale, float clamp)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   const float v[3] = {bias, slope_scale, clamp};
   if ((es->valid & KK_ENC_DEPTH_BIAS) && !memcmp(es->depth_bias, v, sizeof(v)))
      return;
   mtl_set_depth_bias(cmd->metal.render, bias, slope_scale, clamp);
   memcpy(es->depth_bias, v, sizeof(v));
   es->valid |= KK_ENC_DEPTH_BIAS;
}

void
kk_enc_set_depth_clip_mode(struct kk_cmd_buffer *cmd,
                           enum mtl_depth_clip_mode mode)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   if ((es->valid & KK_ENC_DEPTH_CLIP) && es->depth_clip == mode)
      return;
   mtl_set_depth_clip_mode(cmd->metal.render, mode);
   es->depth_clip = mode;
   es->valid |= KK_ENC_DEPTH_CLIP;
}

void
kk_enc_set_depth_test_bounds(struct kk_cmd_buffer *cmd, float min, float max)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   const float v[2] = {min, max};
   if ((es->valid & KK_ENC_DEPTH_BOUNDS) &&
       !memcmp(es->depth_bounds, v, sizeof(v)))
      return;
   mtl_set_depth_test_bounds(cmd->metal.render, min, max);
   memcpy(es->depth_bounds, v, sizeof(v));
   es->valid |= KK_ENC_DEPTH_BOUNDS;
}

void
kk_enc_set_stencil_references(struct kk_cmd_buffer *cmd, uint32_t front,
                              uint32_t back)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   if ((es->valid & KK_ENC_STENCIL_REF) && es->stencil_ref[0] == front &&
       es->stencil_ref[1] == back)
      return;
   mtl_set_stencil_references(cmd->metal.render, front, back);
   es->stencil_ref[0] = front;
   es->stencil_ref[1] = back;
   es->valid |= KK_ENC_STENCIL_REF;
}

void
kk_enc_set_visibility_result_mode(struct kk_cmd_buffer *cmd,
                                  enum mtl_visibility_result_mode mode,
                                  size_t offset)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   if ((es->valid & KK_ENC_VISIBILITY) && es->visibility_mode == mode &&
       es->visibility_offset == offset)
      return;
   mtl_set_visibility_result_mode(cmd->metal.render, mode, offset);
   es->visibility_mode = mode;
   es->visibility_offset = offset;
   es->valid |= KK_ENC_VISIBILITY;
}

void
kk_enc_set_vertex_amplification_count(struct kk_cmd_buffer *cmd,
                                      uint32_t *layer_ids, uint32_t count)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   assert(count <= KK_MAX_MULTIVIEW_VIEW_COUNT);
   if ((es->valid & KK_ENC_AMPLIFICATION) && es->amplification_count == count &&
       !memcmp(es->amplification_ids, layer_ids, count * sizeof(*layer_ids)))
      return;
   mtl_set_vertex_amplification_count(cmd->metal.render, layer_ids, count);
   es->amplification_count = count;
   memcpy(es->amplification_ids, layer_ids, count * sizeof(*layer_ids));
   es->valid |= KK_ENC_AMPLIFICATION;
}

void
kk_enc_set_viewports(struct kk_cmd_buffer *cmd, struct mtl_viewport *viewports,
                     uint32_t count)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   assert(count <= KK_MAX_VIEWPORTS);
   if ((es->valid & KK_ENC_VIEWPORTS) && es->viewport_count == count &&
       !memcmp(es->viewports, viewports, count * sizeof(*viewports)))
      return;
   mtl_set_viewports(cmd->metal.render, viewports, count);
   es->viewport_count = count;
   memcpy(es->viewports, viewports, count * sizeof(*viewports));
   es->valid |= KK_ENC_VIEWPORTS;
}

void
kk_enc_set_scissor_rects(struct kk_cmd_buffer *cmd,
                         struct mtl_scissor_rect *rects, uint32_t count)
{
   struct kk_enc_state *es = &cmd->metal.enc_state;
   assert(count <= KK_MAX_VIEWPORTS);
   if ((es->valid & KK_ENC_SCISSORS) && es->scissor_count == count &&
       !memcmp(es->scissors, rects, count * sizeof(*rects)))
      return;
   mtl_set_scissor_rects(cmd->metal.render, rects, count);
   es->scissor_count = count;
   memcpy(es->scissors, rects, count * sizeof(*rects));
   es->valid |= KK_ENC_SCISSORS;
}

/* Compute pipelines outlive the encoder: shaders and precompiled programs
 * stay alive while a command buffer that uses them is recorded. */
void
kk_enc_set_compute_pipeline_state(struct kk_cmd_buffer *cmd,
                                  mtl_compute_encoder *encoder,
                                  mtl_compute_pipeline_state *pipeline)
{
   assert(encoder == cmd->metal.compute);
   if (cmd->metal.enc_state.compute_pipeline == pipeline)
      return;
   mtl_compute_set_pipeline_state(encoder, pipeline);
   cmd->metal.enc_state.compute_pipeline = pipeline;
}

/* Lands every queued post-render write with a single dispatch at the start
 * of the compute encoder that was just opened. The queue only grows while a
 * render encoder is open, so it is complete here. cs_get_compute put a
 * render->DISPATCH consumer barrier in front of the batch, and an intra-encoder
 * DISPATCH->DISPATCH barrier after it orders every later dispatch of this
 * encoder (query reset/copy, event set/reset, timestamps, predication,
 * unroll) after the writes; later encoders reach the GPU after this one's
 * dispatches through the application's own barriers or the chained stages. */
static void
emit_post_render_writes(struct kk_cmd_buffer *cmd)
{
   unsigned count = util_dynarray_num_elements(&cmd->post_render_writes,
                                               struct libkk_imm_write);
   if (!count)
      return;

   struct kk_ptr writes =
      kk_pool_upload(cmd, cmd->post_render_writes.data,
                     count * sizeof(struct libkk_imm_write), 8u);
   /* Empty the queue before dispatching: the dispatch re-enters
    * cs_get_compute. */
   util_dynarray_clear(&cmd->post_render_writes);
   if (unlikely(!writes.gpu))
      return;

   if (unlikely(kk_stats_enabled)) {
      kk_stat_inc(KK_STAT_POST_RENDER_WRITE_BATCHES);
      p_atomic_add(&kk_stats[KK_STAT_POST_RENDER_WRITES], count);
   }

   /* Keep the tag of the dispatch that opened this encoder, if any. */
   enum kk_stat_origin origin = cmd->precomp_origin;
   kk_precomp_origin(cmd, KK_ORIGIN_POST_RENDER_WRITE);
   /* The batch is driver work: it must not stand in for application work at
    * DISPATCH in the dependency chains, which kk_dispatch_precomp clears (a
    * chain left at the end of recording still gets its closing barrier). */
   const uint dispatch_index = mtl_stage_to_index(MTL_STAGE_DISPATCH);
   const enum mtl_stages chained = cmd->barrier.chained_stages[dispatch_index];
   libkk_write_u32_array(cmd, kk_grid_1d(count), true, writes.gpu);
   cmd->barrier.chained_stages[dispatch_index] = chained;
   cmd->precomp_origin = origin;
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

/* origin_<name> in MESA_KK_STATS counts the requests that found no compute
 * encoder open, i.e. that open one, ending the render encoder first if one is
 * active. Queued post-render writes land in that encoder; only the flush at
 * the end of recording, which has no compute work to share an encoder with,
 * counts as KK_ORIGIN_POST_RENDER_WRITE. */
mtl_compute_encoder *
cs_get_compute(struct kk_cmd_buffer *cmd, enum kk_stat_origin origin)
{
   /* Queued buffer copies land before other compute work. Other copies may
    * pass them: nothing orders them without a barrier. */
   if (origin != KK_ORIGIN_COPY)
      kk_cmd_flush_copies(cmd);

   /* Compute requests between two application dispatches (dispatch pairs) */
   cmd->cs_pairs.ops++;

   if (cmd->metal.compute == NULL)
      kk_stat_origin_inc(origin);

#ifdef KK_DIAG
   if (origin == KK_ORIGIN_DRAW_UNROLL && cmd->metal.render)
      kk_diag_unroll_split(cmd);
#endif
   /* If we are inside render, we need to force a restart later */
   if (cmd->metal.render) {
      cmd->gputime.end_reason = KK_GPUTIME_END_COMPUTE;
      kk_apply_attachment_store_ops(cmd, true);
      kk_cmd_producer_barrier(cmd, cmd->metal.render, MTL_STAGE_FRAGMENT,
                              MTL_STAGE_FRAGMENT);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }

   if (cmd->metal.compute == NULL) {
      kk_stat_inc(KK_STAT_COMPUTE_ENC);
      cmd->record.computes++;
      if (unlikely(kk_census_enabled)) {
         kk_census_add(kk_census_site, KK_CENSUS_OPENS, 1);
         kk_census_add(kk_census_site, KK_CENSUS_COPY_OPENS,
                       origin == KK_ORIGIN_COPY);
         kk_census_add(kk_census_site, KK_CENSUS_FIRST_OPENS,
                       !cmd->census_encoded);
         cmd->census_encoded = true;
      }
      cmd->cs_pairs.have_prev = false;
      cmd->cs_pairs.barriers = 0;
      cmd->metal.compute = mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      cmd->metal.enc_state.compute_pipeline = NULL;
      kk_sparse_mapping_barrier(cmd, cmd->metal.compute);
      kk_dep_open(cmd, false);
      mtl_compute_set_argument_table(cmd->metal.compute, cmd->argument_table);
      kk_encoder_update_debug(cmd, cmd->metal.compute);

      kk_gputime_begin(cmd, origin);

      /* Queued post-render writes land first in this encoder, after the
       * render encoders that queued them. */
      bool post_render_writes = util_dynarray_num_elements(
         &cmd->post_render_writes, struct libkk_imm_write) > 0u;
      if (post_render_writes && unlikely(cmd->dep.mode)) {
         /* MESA_KK_DEP_FENCES: writes nobody names, after all earlier work */
         kk_dep_unknown_work(cmd);
      } else if (post_render_writes) {
         struct kk_device *dev = kk_cmd_buffer_device(cmd);
         cmd->barrier.pending.after |=
            MTL_STAGES_ALL_RENDER_ENCODER & kk_enabled_stages(dev);
         cmd->barrier.pending.before |= MTL_STAGE_DISPATCH;
      }

      for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.needs_consumer_barrier);
           i++) {
         /* MESA_KK_DEP_FENCES: the encoder waits by itself */
         cmd->barrier.needs_consumer_barrier[i] =
            cmd->dep.mode ? 0u : MTL_STAGE_ALL;
      }

      kk_cmd_flush_pending_barriers(cmd, cmd->metal.compute);

      if (post_render_writes)
         emit_post_render_writes(cmd);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   /* MESA_KK_DEP_FENCES: before work of the current command */
   kk_dep_land(cmd);

   cmd->gputime.ops++;
   cmd->gputime.origins |= BITFIELD_BIT(origin);
   return cmd->metal.compute;
}

static void
end_encoder(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   bool is_render = encoder == cmd->metal.render;
   uint32_t gputime_index = kk_gputime_end(cmd, encoder, is_render);

   if (unlikely(kk_stats_enabled)) {
      kk_stat_inc(KK_STAT_END_BARRIERS);
      if (encoder != cmd->metal.render)
         kk_stat_inc(KK_STAT_END_BARRIER_COMPUTE);
      else if (cmd->metal.render_visibility)
         kk_stat_inc(KK_STAT_END_BARRIER_RENDER_VIS);
      else
         kk_stat_inc(KK_STAT_END_BARRIER_RENDER);
      if (encoder == cmd->metal.render)
         cmd->metal.render_visibility = false;
   }

   if (is_render) {
      cmd->gputime.render_end = cmd->gputime.end_reason;
      cmd->gputime.end_reason = KK_GPUTIME_END_OTHER;
   }

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Resolving the counter heap is part of MTL_STAGE_BLIT. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0u)
      mtl_barrier_after_stages(encoder, kk_enabled_stages(dev), MTL_STAGE_BLIT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   /* MESA_KK_LEGACY_SYNC: every encoder ends with an ALL->ALL producer
    * barrier. MESA_KK_STATS=2/3 force it on: their per-encoder GPU time is a
    * timestamp between encoders, which only times an encoder alone when the
    * next one waits for it. */
   if (unlikely(kk_cmd_buffer_legacy_sync(cmd) || kk_stats_level >= 2))
      mtl_barrier_after_stages(encoder, MTL_STAGE_ALL, MTL_STAGE_ALL,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   if (unlikely(cmd->dep.mode))
      kk_dep_encoder_end(cmd, encoder, is_render);

   mtl_end_encoding(encoder);
   mtl_release(encoder);

   if (gputime_index) {
      mtl_command_buffer_write_timestamp(
         cmd->metal.cmd_buf, cmd->gputime.batch->heap,
         cmd->gputime.batch->base + gputime_index);
   }

   /* Fold the pending timestamp counter-heap resolves into `cmd_buf` */
   util_dynarray_foreach(&cmd->ts_resolves, struct kk_ts_resolve, r) {
      mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, r->heap, r->index,
                                       1u, r->dst_addr);
   }

   util_dynarray_clear(&cmd->ts_resolves);
}

void
kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
               enum mtl_stages before_stages)
{
   /* Queued copies are work before the barrier */
   kk_cmd_flush_copies(cmd);

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   if (after_stages == 0u || before_stages == 0u)
      return;

   /* MESA_KK_DEP_FENCES: encoders wait by themselves on what they need; the
    * barrier only orders the work inside the open compute encoder */
   if (unlikely(cmd->dep.mode)) {
      if (cmd->metal.compute) {
         enum mtl_stages used_stages =
            mtl_compute_used_stages(cmd->metal.compute);
         if ((after_stages & used_stages) &&
             (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER))
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, after_stages & used_stages,
               before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      return;
   }

   if (cmd->metal.compute) {
      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);

      /* If we emit a producer barrier, we handle the stages of previous
       * encoders there. That way we can hopefully omit the consumer barrier
       * here more often. */
      enum mtl_stages consumer_before_stages =
         (used_stages & after_stages)
            ? (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER)
            : before_stages;
      enum mtl_stages producer_after_stages = (used_stages & after_stages)
                                                 ? after_stages
                                                 : (after_stages & used_stages);

      enum mtl_stages consumer_after_stages = 0u;
      u_foreach_bit(i, (uint32_t)consumer_before_stages) {
         /* Look for stage->stage combinations for which we haven't emitted a
          * consumer barrier in this encoder. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         consumer_after_stages |=
            after_stages & cmd->barrier.needs_consumer_barrier[index];
         cmd->barrier.needs_consumer_barrier[index] &= ~after_stages;
      }
      if (consumer_after_stages) {
         /* Make work from previous encoders available for commands in this
          * and subsequent encoders. */
         mtl_barrier_after_queue_stages(
            cmd->metal.compute, consumer_after_stages, consumer_before_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      if (producer_after_stages) {
         /* Make work from this and previous encoders available for subsequent
          * encoders. */
         kk_cmd_producer_barrier(cmd, cmd->metal.compute, producer_after_stages,
                                 before_stages);

         if (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER) {
            /* Make work from this encoder available for future commands in this
             * encoder. RESOURCE_ALIAS like every other barrier here: with
             * DEVICE, a later command in this encoder read stale data
             * (occlusion results short for single frames on KK 0181). The
             * exact producer/consumer pair is not isolated; it is not
             * per-buffer address aliasing (placed buffers share the heap's
             * addresses), possibly a rewrite and reread of one reused buffer
             * within the encoder. */
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, after_stages & used_stages,
               before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      /* Don't start a compute encoder for the barrier, let the next encoder
       * flush it using a consumer barrier. */
      cmd->barrier.pending.before |= before_stages;
      cmd->barrier.pending.after |= after_stages;
   }
}

enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages)
{
   /*
    * Vulkan execution dependency chains:
    * There's two pipeline barriers: STAGE A -> STAGE B + STAGE B -> STAGE C
    * STAGE C is guaranteed to wait for STAGE A even if there was never any work
    * that fits STAGE B.
    * Metal doesn't guarantee this and will just drop the barrier if there's no
    * work for a stage. So we need to work around that.
    */

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   /* Collect all chained stages for the stages we need to wait for */
   enum mtl_stages chained_stages = 0u;
   u_foreach_bit(i, (uint32_t)after_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      chained_stages |= cmd->barrier.chained_stages[index];
   }

   /* Add all chained stages to each of the stage we delay */
   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      cmd->barrier.chained_stages[index] |=
         (after_stages | chained_stages) & ~stage;
   }
   return chained_stages;
}

/* Lands the queued post-render writes now: opens a compute encoder, which
 * lands them first (see cs_get_compute), ending a render encoder if one is
 * open. */
void
kk_cmd_flush_post_render_writes(struct kk_cmd_buffer *cmd)
{
   if (util_dynarray_num_elements(&cmd->post_render_writes,
                                  struct libkk_imm_write))
      cs_get_compute(cmd, KK_ORIGIN_POST_RENDER_WRITE);
}

void
cs_end(struct kk_cmd_buffer *cmd)
{
   assert(cmd);

   kk_cmd_flush_copies(cmd);

   if (cmd->metal.render) {
      end_encoder(cmd, cmd->metal.render);
      cmd->metal.render = NULL;

      /* The stage map is only valid for the current render encoder */
      util_dynarray_clear(&cmd->ts_stage_map);
      /* Queued post-render writes wait for the next compute encoder, see
       * cs_get_compute. */
   }

   if (cmd->metal.compute) {
      end_encoder(cmd, cmd->metal.compute);
      cmd->metal.compute = NULL;
   }
}

void
kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd, uint64_t addr)
{
   mtl_set_address(cmd->argument_table, addr, 0u);
   cmd->state.root_addr = addr;
}

/* Returns true if a render pass split is required. The main cases are:
 * - Texture write -> barrier -> attachment read
 * - Attachment write -> barrier -> texture read
 * - Depth/stencil write -> barrier -> depth/stencil read (Metal limitation)
 *
 * For color attachment write -> barrier -> color attachment read there is no
 * need to split the render pass.
 *
 * TODO_KOSMICKRISP Potential improvement would be to track where the
 * attachments lie in memory and check against the buffers/images provided in
 * the barrier to avoid splitting a render pass that will never overlap the
 * attachment memory. Meaning there was no write to the attachment and therefore
 * no split is needed.
 */
static bool
kk_barrier_requires_encoder_split(struct kk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep)
{
   const VkAccessFlags2 texture_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 any_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 ds_write_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 storage_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   const bool has_ds =
      render->depth_att.iview != NULL || render->stencil_att.iview != NULL;

   VkAccessFlags2 src = 0, dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      src |= dep->pMemoryBarriers[i].srcAccessMask;
      dst |= dep->pMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      src |= dep->pBufferMemoryBarriers[i].srcAccessMask;
      dst |= dep->pBufferMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      src |= dep->pImageMemoryBarriers[i].srcAccessMask;
      dst |= dep->pImageMemoryBarriers[i].dstAccessMask;
   }

   if (src & any_write_access)
      render->write_available = true;
   if (has_ds && (src & ds_write_access))
      render->ds_write_available = true;
   if (src & storage_write_access)
      render->storage_write_available = true;

   if (render->write_available && (dst & texture_read_access))
      return true;

   return (render->ds_write_available || render->storage_write_available) &&
          (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Queued copies are work before the barrier: land them before the chained
    * stages and the encoder's used stages are looked at. */
   kk_cmd_flush_copies(cmd);

   enum mtl_stages after_stages = 0u;
   enum mtl_stages before_stages = 0u;
   vk_dependency_info_to_mtl(pDependencyInfo, &after_stages, &before_stages,
                             dev->vk.enabled_features.conditionalRendering);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   after_stages |=
      kk_cmd_add_chained_barrier_stages(cmd, after_stages, before_stages);

   /* TODO_KOSMICKRISP Lighten barriers according to the actual requested
    * barrier. To take advantage of this we need to remove the chaining of
    * encoders. */
   if (cmd->metal.render) {
      after_stages &= MTL_STAGES_ALL_RENDER_ENCODER;
      before_stages &= MTL_STAGES_ALL_RENDER_ENCODER;

      /* Multisample attachments require render pass split always. Then based on
       * the barrier and if we are using depth/stencil or not, we may have to
       * break the render pass. See comment in kk_barrier_requires_encoder_split
       */
      if (cmd->state.gfx.render.samples > 1 ||
          kk_barrier_requires_encoder_split(cmd, pDependencyInfo)) {
         kk_apply_attachment_store_ops(cmd, true);
         kk_cmd_producer_barrier(cmd, cmd->metal.render,
                                 after_stages | MTL_STAGE_FRAGMENT,
                                 before_stages | MTL_STAGE_FRAGMENT);
         cmd->gputime.end_reason = KK_GPUTIME_END_SPLIT;
         cs_end(cmd);
         cs_start_render(cmd);
      } else {
         /* Metal doesn't require a barrier for framebuffer fetch.
          * So if the barrier was just for that, we can drop it.
          * Metal allows only the pre-raster stages for `afterStages` in
          * an intra-render-encoder barrier. */
         after_stages &= MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
         if (after_stages != 0u) {
            /* Barriers in Vulkan render passes only support stages related to
             * render passes. So we can just use the intra-encoder barrier here.
             */
            mtl_barrier_after_encoder_stages(
               cmd->metal.render, after_stages, before_stages,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      /* An application barrier between two dispatches of the compute encoder
       * (MESA_KK_STATS / MESA_KK_CENSUS dispatch pairs) */
      if (cmd->metal.compute) {
         cmd->cs_pairs.barriers++;
         if (unlikely(kk_census_enabled))
            cmd->cs_pairs.barrier_site = kk_census_site;
         /* MESA_KK_LEGACY_SYNC: chain the compute encoder as before */
         if (unlikely(kk_cmd_buffer_legacy_sync(cmd)))
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
               MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      kk_cmd_barrier(cmd, after_stages, before_stages);
   }
}

static void
kk_bind_descriptor_sets(struct kk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = set->addr;
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
         desc->push_active &= ~BITFIELD_BIT(s);
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct kk_descriptor_set_layout *set_layout =
            vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count;
                 j++) {
               struct kk_buffer_address addr = set->dynamic_buffers[j];
               addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];
               desc->root.dynamic_buffers[dyn_buffer_start + j] = addr;
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= KK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_bind_descriptor_sets(&cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_bind_descriptor_sets(&cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static struct kk_push_descriptor_set *
kk_cmd_push_descriptors(struct kk_cmd_buffer *cmd,
                        struct kk_descriptor_state *desc,
                        struct kk_descriptor_set_layout *set_layout,
                        uint32_t set)
{
   assert(set < KK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      size_t size = sizeof(*desc->push[set]);
      desc->push[set] = vk_zalloc(&cmd->vk.pool->alloc, size, 8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push[set] == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->push[set]->layout = set_layout;
   desc->push[set]->extent = set_layout->non_variable_descriptor_buffer_size;
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);
   desc->push_active |= BITFIELD_BIT(set);

   return desc->push[set];
}

/* Bytes of a push set uploaded for its shaders. Push layouts larger than the
 * storage fail at creation, so the extent always fits. */
static inline uint32_t
kk_push_upload_size(const struct kk_push_descriptor_set *push_set)
{
   assert(push_set->extent <= sizeof(push_set->data));
   return MAX2(align(push_set->extent, KK_MIN_UBO_ALIGNMENT),
               KK_MIN_UBO_ALIGNMENT);
}

/* MESA_KK_PUSH_VERIFY: the bytes of a push set past its upload, saved before
 * an update and compared after it. A write there is a descriptor the shaders
 * would not see. */
struct kk_push_verify {
   uint32_t from;
   uint8_t tail[KK_PUSH_DESCRIPTOR_SET_SIZE];
};

static inline bool
kk_push_verify_enabled(struct kk_cmd_buffer *cmd)
{
   return kk_device_physical(kk_cmd_buffer_device(cmd))->settings.push_verify;
}

static void
kk_push_verify_save(const struct kk_push_descriptor_set *push_set,
                    struct kk_push_verify *v)
{
   v->from = kk_push_upload_size(push_set);
   memcpy(v->tail, push_set->data + v->from, sizeof(push_set->data) - v->from);
}

static void
kk_push_verify_check(const struct kk_push_descriptor_set *push_set,
                     const struct kk_push_verify *v)
{
   static uint32_t reported;
   const uint32_t n = sizeof(push_set->data) - v->from;

   p_atomic_inc(&kk_stats[KK_STAT_PUSH_VERIFY_CHECKS]);
   if (likely(memcmp(v->tail, push_set->data + v->from, n) == 0))
      return;

   p_atomic_inc(&kk_stats[KK_STAT_PUSH_VERIFY_MISMATCHES]);
   if (p_atomic_cmpxchg(&reported, 0u, 1u) == 0u) {
      uint32_t i = 0;
      while (v->tail[i] == push_set->data[v->from + i])
         i++;
      fprintf(stderr,
              "kk: push verify mismatch: layout extent %u B, upload %u B, "
              "first changed byte %u\n",
              push_set->extent, v->from, v->from + i);
   }
}

static void
kk_push_descriptor_set(struct kk_cmd_buffer *cmd,
                       struct kk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, info->set);
   if (unlikely(push_set == NULL))
      return;

   if (unlikely(kk_push_verify_enabled(cmd))) {
      struct kk_push_verify v;
      kk_push_verify_save(push_set, &v);
      kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                    info->pDescriptorWrites);
      kk_push_verify_check(push_set, &v);
      return;
   }

   kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }
}

static void
kk_push_constants(UNUSED struct kk_cmd_buffer *cmd,
                  struct kk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   memcpy(desc->root.push + info->offset, info->pValues, info->size);
   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      kk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      kk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
}

void
kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       cmd->state.gfx.depth_stencil_state) {
      kk_enc_forget_depth_stencil_state(cmd);
      mtl_release(cmd->state.gfx.depth_stencil_state);
   }
   cmd->state.gfx.depth_stencil_state = NULL;
}

static VkResult
kk_cmd_buffer_alloc_bo(struct kk_cmd_buffer *cmd, struct kk_cmd_bo **bo_out)
{
   VkResult result = kk_cmd_pool_alloc_bo(kk_cmd_buffer_pool(cmd), bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader.bos);
   return VK_SUCCESS;
}

struct kk_ptr
kk_pool_alloc(struct kk_cmd_buffer *cmd, uint64_t size_B, uint32_t alignment_B)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_uploader *uploader = &cmd->uploader;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size_B > KK_CMD_BO_SIZE) {
      if (unlikely(size_B > kk_device_physical(dev)->info.max_buffer_size)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return (struct kk_ptr){0};
      }
      struct kk_bo *buffer = NULL;
      const VkResult result =
         kk_alloc_bo(dev, &cmd->vk.base, size_B, alignment_B, &buffer);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return (struct kk_ptr){0};
      }
      util_dynarray_append(&cmd->large_bos, buffer);

      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = buffer->cpu,

         .buffer = buffer->map,
         .offset = 0u,
      };
   }

   assert(size_B <= KK_CMD_BO_SIZE);
   assert(alignment_B > 0);

   const uint32_t offset = align(uploader->offset, alignment_B);

   assert(offset <= KK_CMD_BO_SIZE);
   if (uploader->bo != NULL && size_B <= KK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size_B;

      return (struct kk_ptr){
         .gpu = uploader->bo->gpu + offset,
         .cpu = uploader->bo->cpu + offset,

         .buffer = uploader->bo->map,
         .offset = offset,
      };
   }

   struct kk_cmd_bo *bo;
   const VkResult result = kk_cmd_buffer_alloc_bo(cmd, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct kk_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->bo == NULL || size_B < uploader->offset) {
      uploader->bo = bo->bo;
      uploader->offset = size_B;
   }

   return (struct kk_ptr){
      .gpu = bo->bo->gpu,
      .cpu = bo->bo->cpu,

      .buffer = bo->bo->map,
      .offset = 0u,
   };
}

struct kk_ptr
kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data, uint64_t size,
               uint32_t alignment)
{
   struct kk_ptr T = kk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return (struct kk_ptr){0};

   memcpy(T.cpu, data, size);
   return T;
}

uint64_t
kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   struct kk_root_descriptor_table *root = &desc->root;
   struct kk_ptr root_ptr = kk_pool_alloc(cmd, sizeof(*root), 8u);
   if (unlikely(!root_ptr.gpu))
      return 0u;

   root->addr = root_ptr.gpu;
   root->null_tex = kk_cmd_buffer_device(cmd)->null_tex_ids;

   memcpy(root_ptr.cpu, root, sizeof(*root));
   desc->root_dirty = false;

   return root_ptr.gpu;
}

void
kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                     struct kk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct kk_push_descriptor_set *push_set = desc->push[set_idx];
      /* Only the extent the layout uses: the shaders read no further (their
       * descriptor offsets come from the layout). */
      const uint32_t size = kk_push_upload_size(push_set);
      struct kk_ptr push_gpu =
         kk_pool_upload(cmd, push_set->data, size, KK_MIN_UBO_ALIGNMENT);
      if (unlikely(!push_gpu.gpu))
         return;

      if (unlikely(kk_stats_enabled)) {
         cmd->local_stats.push_desc_uploads++;
         cmd->local_stats.push_desc_bytes += size;
      }

      desc->root.sets[set_idx] = push_gpu.gpu;
      desc->set_sizes[set_idx] = size;
   }

   desc->root_dirty = true;
   desc->push_dirty = 0;
}

void
kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                    bool pre_gfx, enum libkk_program idx, void *data,
                    size_t data_size)
{
   /* KK_WORKAROUND_19 */
   assert(grid.mode != KK_GRID_INDIRECT_LOCAL);

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_precompiled_shader *prog = &dev->precompiled_cache.shaders[idx];

   /* Consume the tag before cs_get_compute, which may flush post-render
    * writes that tag their own dispatches. */
   enum kk_stat_origin origin = cmd->precomp_origin;
   cmd->precomp_origin = KK_ORIGIN_OTHER;
   mtl_compute_encoder *encoder = cs_get_compute(cmd, origin);

   struct kk_ptr data_gpu = kk_pool_upload(cmd, data, data_size, 8u);
   if (unlikely(!data_gpu.gpu))
      return;

   mtl_set_address(cmd->argument_table, data_gpu.gpu, 0u);
   kk_enc_set_compute_pipeline_state(cmd, encoder, prog->pipeline);

   /* MESA_KK_LEGACY_SYNC: dispatch barriers around precompiled dispatches */
   const bool legacy_sync = kk_cmd_buffer_legacy_sync(cmd);
   if (unlikely(legacy_sync))
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   struct mtl_size local_size = {
      .x = prog->info.workgroup_size[0],
      .y = prog->info.workgroup_size[1],
      .z = prog->info.workgroup_size[2],
   };

   if (grid.mode == KK_GRID_DIRECT) {
      if (unlikely(cmd->gputime.open)) {
         uint32_t groups[3] = {DIV_ROUND_UP(grid.size.x, local_size.x),
                               DIV_ROUND_UP(grid.size.y, local_size.y),
                               DIV_ROUND_UP(grid.size.z, local_size.z)};
         kk_gputime_note_pipe(cmd, KK_GPUTIME_STAGE_KK, idx, groups,
                              local_size);
      }
      mtl_dispatch_threads(encoder, grid.size, local_size);
   } else {
      kk_gputime_pipe(cmd, KK_GPUTIME_STAGE_KK, idx, NULL, local_size);
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, grid.addr,
                                                     local_size);
   }
   if (unlikely(legacy_sync))
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);

   /* Rebind the existing root. */
   mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);
}

void
kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write,
             enum kk_stat_origin origin)
{
   /* If we are mid render, queue the write for when we are done. The queue
    * lands as one dispatch with unordered threads, so a later write to the
    * same address replaces the queued one. An address above every queued one
    * cannot be queued yet (query availability addresses rise with the query
    * index), so only the others search the queue. */
   if (cmd->metal.render) {
      const uint64_t addr = (uint64_t)write.address;
      if (util_dynarray_num_elements(&cmd->post_render_writes,
                                     struct libkk_imm_write) == 0 ||
          addr > cmd->post_render_write_max) {
         cmd->post_render_write_max = addr;
      } else {
         if (unlikely(kk_stats_enabled))
            cmd->local_stats.post_render_write_scans++;
         util_dynarray_foreach(&cmd->post_render_writes,
                               struct libkk_imm_write, w) {
            if (w->address == write.address) {
               w->value = write.value;
               return;
            }
         }
      }
      util_dynarray_append(&cmd->post_render_writes, write);
   } else {
      kk_precomp_origin(cmd, origin);
      libkk_write_u32(cmd, kk_grid_1d(1), true, write.address, write.value);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct kk_descriptor_state *desc =
      kk_get_descriptors_state(cmd, template->bind_point);
   struct kk_descriptor_set_layout *set_layout = vk_to_kk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);
   struct kk_push_descriptor_set *push_set = kk_cmd_push_descriptors(
      cmd, desc, set_layout, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   if (unlikely(kk_push_verify_enabled(cmd))) {
      struct kk_push_verify v;
      kk_push_verify_save(push_set, &v);
      kk_push_descriptor_set_update_template(
         push_set, set_layout, template,
         pPushDescriptorSetWithTemplateInfo->pData);
      kk_push_verify_check(push_set, &v);
      return;
   }

   kk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.address =
      pConditionalRenderingBegin->addressRange.address;
   cmd->state.cond_render.inverted = pConditionalRenderingBegin->flags &
                                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   cmd->state.cond_render.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.enabled = false;
}

static enum mtl_store_action
kk_get_attachment_store_op(const struct kk_attachment *attachment,
                           bool force_store,
                           bool rendering_to_whole_framebuffer,
                           VkImageAspectFlags aspect)
{
   bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
      attachment, rendering_to_whole_framebuffer, aspect);
   force_store |=
      attachment->resolve_mode != VK_RESOLVE_MODE_NONE && !renderpass_resolve;

   force_store |= (attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   attachment->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                  attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_store_action store_action =
      force_store
         ? MTL_STORE_ACTION_STORE
         : vk_attachment_store_op_to_mtl_store_action(attachment->store_op);

   if (renderpass_resolve) {
      if (store_action == MTL_STORE_ACTION_STORE)
         store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      else if (store_action == MTL_STORE_ACTION_DONT_CARE)
         store_action = MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   }

   return store_action;
}

void
kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store)
{
   if (!cmd->metal.render)
      return;

   struct kk_rendering_state *render = &cmd->state.gfx.render;
   mtl_render_encoder *encoder = cs_get_render(cmd);

   force_store |= render->force_attachment_store;

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = cmd->state.gfx.render.color_map[i];

      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         enum mtl_store_action store_action = kk_get_attachment_store_op(
            &render->color_att[i], force_store,
            render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_COLOR_BIT);

         mtl_render_set_color_store_action(encoder, store_action,
                                           logical_index);
         kk_gputime_pass_store(cmd, logical_index, store_action);
      }
   }
   enum mtl_store_action depth_store_action = MTL_STORE_ACTION_UNKNOWN;
   enum mtl_store_action stencil_store_action = MTL_STORE_ACTION_UNKNOWN;
   if (render->depth_att.iview) {
      depth_store_action = kk_get_attachment_store_op(
         &render->depth_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   if (render->stencil_att.iview) {
      stencil_store_action = kk_get_attachment_store_op(
         &render->stencil_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   bool ds_resolve_dont_care =
      depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE ||
      stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   bool ds_store = depth_store_action == MTL_STORE_ACTION_STORE ||
                   stencil_store_action == MTL_STORE_ACTION_STORE;
   /* Metal does not allow combining MTL_STORE_ACTION_MULTISAMPLE_RESOLVE
    * (so resolve but don't care about the MS data) for depth/stencil with
    * MTL_STORE_ACTION_STORE for the other one of depth/stencil regardless of
    * whether it's the same texture or different ones. */
   bool ds_force_ms_store = ds_resolve_dont_care && ds_store;

   if (render->depth_att.iview) {
      if (depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_depth_store_action(encoder, depth_store_action);
      kk_gputime_pass_store(cmd, KK_GPUTIME_PASS_DEPTH, depth_store_action);
   }
   if (render->stencil_att.iview) {
      if (stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_stencil_store_action(encoder, stencil_store_action);
      kk_gputime_pass_store(cmd, KK_GPUTIME_PASS_STENCIL,
                            stencil_store_action);
   }
}

bool
kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                    bool rendering_to_whole_framebuffer,
                                    VkImageAspectFlags aspect)
{
   if (!rendering_to_whole_framebuffer)
      return false;

   if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE ||
       !attachment->resolve_iview || !attachment->iview)
      return false;

   /* There appears to be a synchronization bug in Metal.
    * Producer barriers do not synchronize depth render pass resolves
    * properly, even when it's STAGE_ALL -> STAGE_ALL.
    * Force meta resolves for depth and stencil for now. */
   if (!(attachment->resolve_iview->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT))
      return false;

   /* Dynamic rendering doesn't allow different formats but the Mesa Vulkan
    * runtime does it anyway when emulating legacy render passes.
    * Just fall back to meta resolves instead of creating views on the fly. */
   if (attachment->vk_format != attachment->resolve_iview->vk.view_format)
      return false;

   if (attachment->flags &
       VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
      return false;

   enum pipe_format p_format = vk_format_to_pipe_format(attachment->vk_format);
   const struct kk_va_format *format_features = kk_get_va_format(p_format);

   if (!format_features->resolve)
      return false;

   /* From the spec:
    * The aspectMask of any image view specified for pDepthAttachment or
    * pStencilAttachment is ignored. Instead, depth attachments are
    * automatically treated as if VK_IMAGE_ASPECT_DEPTH_BIT was specified
    * for their aspect masks, and stencil attachments are automatically
    * treated as if VK_IMAGE_ASPECT_STENCIL_BIT was specified for their
    * aspect masks.
    *
    * That's why we have an extra parameter for what we use the attachment for.
    */

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MIN_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MAX_BIT;

   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   } else {
      return attachment->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT;
   }
}

/* VK_AMD_buffer_marker */
VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct libkk_imm_write write;

   /* MESA_KK_DEP_FENCES: no kk_dep_op names marker writes */
   kk_dep_untagged(cmd);
   kk_cmd_flush_copies(cmd);

   /* We accept breaking render passes here because this is a debugging tool.
    * Batching writes to execute them at the end of the render pass would defeat
    * the purpose. */
   struct mtl_compute_encoder *enc = cs_get_compute(cmd, KK_ORIGIN_OTHER);

   enum mtl_stages marker_stages = vk_pipeline_stages_to_mtl_stages(
      pInfo->stage, true, dev->vk.enabled_features.conditionalRendering);
   marker_stages |= MTL_STAGE_DISPATCH; // The order between marker writes needs
                                        // to be preserved

   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (used_stages & marker_stages)
      mtl_barrier_after_encoder_stages(
         enc, marker_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_barrier_after_queue_stages(enc, marker_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   write.value = pInfo->marker;
   write.address = pInfo->dstRange.address;
   kk_cmd_write(cmd, write, KK_ORIGIN_OTHER);
}

void
kk_cmd_buffer_set_label(struct kk_cmd_buffer *cmd, const char *label)
{
   if (cmd->metal.cmd_buf)
      mtl_command_buffer_set_label(cmd->metal.cmd_buf, label);

   if (cmd->metal.compute)
      mtl_encoder_set_label(cmd->metal.compute, label);

   if (cmd->metal.render)
      mtl_encoder_set_label(cmd->metal.render, label);
}

/* VK_EXT_debug_utils */
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);

   vk_common_CmdBeginDebugUtilsLabelEXT(_commandBuffer, pLabelInfo);

   if (cmd->metal.render)
      mtl_encoder_push_debug_group(cmd->metal.render, pLabelInfo->pLabelName);
   else if (cmd->metal.compute)
      mtl_encoder_push_debug_group(cmd->metal.compute, pLabelInfo->pLabelName);
   else
      mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                          pLabelInfo->pLabelName);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   vk_common_CmdEndDebugUtilsLabelEXT(_commandBuffer);

   if (cmd->metal.render)
      mtl_encoder_pop_debug_group(cmd->metal.render);
   else if (cmd->metal.compute)
      mtl_encoder_pop_debug_group(cmd->metal.compute);
   else
      mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (pdev->settings.gpu_capture_enabled &&
       !pdev->settings.gpu_capture_immediately) {
      if (!dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,begin_capture") == 0) {
         dev->gpu_capture_active = true;
         mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
         return;
      }

      if (dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,end_capture") == 0) {
         mtl_stop_gpu_capture();
         dev->gpu_capture_active = false;
         return;
      }
   }

   /* We purposely don't call the common implementation here. It makes
    * debug regions that last until the next vkCmdInsertDebugUtilsLabelEXT()
    * or vkCmdBeginDebugUtilsLabelEXT() call.
    * The Metal debug signpost does not need this, and it interferes
    * with propagating the begin/end debug regions to all of the
    * Metal command buffers and encoders. */
   if (cmd->metal.render)
      mtl_encoder_insert_debug_signpost(cmd->metal.render,
                                        pLabelInfo->pLabelName);

   if (cmd->metal.compute)
      mtl_encoder_insert_debug_signpost(cmd->metal.compute,
                                        pLabelInfo->pLabelName);
}
