/*
 * Copyright © 2025 LunarG, Inc
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "vulkan/vulkan_core.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vk_common_entrypoints.h"

/* Dispatches recorded by vk_meta count as the meta operation's origin */
static enum kk_stat_origin
kk_dispatch_origin(struct kk_cmd_buffer *cmd)
{
   return cmd->meta_origin != KK_ORIGIN_OTHER ? cmd->meta_origin
                                              : KK_ORIGIN_DISPATCH;
}

/* MESA_KK_STATS=3 times every vkCmdDispatch* in a compute encoder of its
 * own: work recorded before it in the open encoder (copies, clears,
 * post-render writes) ends with that encoder, and the dispatch ends its
 * own. libkk work stays grouped as at level 2. */
static inline bool
kk_dispatch_solo(const struct kk_cmd_buffer *cmd)
{
   return unlikely(kk_stats_level >= 3) && cmd->gputime.batch;
}

static mtl_compute_encoder *
kk_dispatch_encoder(struct kk_cmd_buffer *cmd)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd, kk_dispatch_origin(cmd));
   if (kk_dispatch_solo(cmd) && cmd->gputime.ops > 1) {
      cs_end(cmd);
      encoder = cs_get_compute(cmd, kk_dispatch_origin(cmd));
   }
   return encoder;
}

static void
kk_flush_compute_state(struct kk_cmd_buffer *cmd)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd, kk_dispatch_origin(cmd));

   // Fill Metal argument buffer with descriptor set addresses
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);
   if (desc->root_dirty)
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);

   kk_enc_set_compute_pipeline_state(
      cmd, encoder, cmd->state.shaders[MESA_SHADER_COMPUTE]->pipeline.cs);
}

static void
kk_predicate_compute(struct kk_cmd_buffer *cmd, uint64_t indirect_addr_out,
                     uint64_t indirect_addr_in)
{
   uint64_t cond_addr = cmd->state.cond_render.address;

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(1u);
   if (cmd->state.cond_render.inverted) {
      kk_precomp_origin(cmd, kk_dispatch_origin(cmd));
      libkk_predicate_indirect_eq_zero(cmd, grid, false, indirect_addr_out,
                                       indirect_addr_in, cond_addr, 3u, 3u);
   } else {
      kk_precomp_origin(cmd, kk_dispatch_origin(cmd));
      libkk_predicate_indirect_neq_zero(cmd, grid, false, indirect_addr_out,
                                        indirect_addr_in, cond_addr, 3u, 3u);
   }

   /* Make indirect count visible. */
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

/* MESA_KK_STATS / MESA_KK_CENSUS: an application dispatch in the open compute
 * encoder, after its state was flushed: classifies it against the previous
 * application dispatch of the encoder by what was recorded between them. */
static void
kk_cs_pair_dispatch(struct kk_cmd_buffer *cmd)
{
   if (likely(!kk_stats_enabled && !kk_census_enabled))
      return;

   const uint32_t site = kk_census_site;
   kk_stat_inc(KK_STAT_DEP_CS_DISPATCHES);
   if (kk_census_enabled)
      kk_census_add(site, KK_CENSUS_DISPATCHES, 1);

   if (cmd->cs_pairs.have_prev) {
      kk_stat_inc(KK_STAT_DEP_CS_PAIRS);
      if (kk_census_enabled)
         kk_census_add(site, KK_CENSUS_PAIRS, 1);
      /* This dispatch's own two cs_get_compute calls */
      if (cmd->cs_pairs.ops - cmd->cs_pairs.ops_mark > 2) {
         kk_stat_inc(KK_STAT_DEP_CS_PAIR_OTHER);
         if (kk_census_enabled)
            kk_census_add(site, KK_CENSUS_PAIR_OTHER, 1);
      } else if (!cmd->cs_pairs.barriers) {
         kk_stat_inc(KK_STAT_DEP_CS_PAIR_NOBARRIER);
         if (kk_census_enabled)
            kk_census_add(site, KK_CENSUS_PAIR_NOBARRIER, 1);
      } else {
         kk_stat_inc(KK_STAT_DEP_CS_PAIR_BARRIER);
         if (kk_census_enabled) {
            kk_census_add(site, KK_CENSUS_PAIR_BARRIER, 1);
            kk_census_add(site, KK_CENSUS_PAIR_MULTIBAR,
                          cmd->cs_pairs.barriers > 1);
            kk_census_add(cmd->cs_pairs.barrier_site,
                          KK_CENSUS_BARRIER_PAIRS, 1);
         }
      }
   }

   cmd->cs_pairs.have_prev = true;
   cmd->cs_pairs.barriers = 0;
   cmd->cs_pairs.ops_mark = cmd->cs_pairs.ops;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   /* Before the early return: an operation named but not taken would be
    * taken by a later dispatch */
   kk_dep_take(cmd, KK_DEP_KIND_DISPATCH);

   /* Metal validation dislikes empty disptaches */
   if (groupCountX * groupCountY * groupCountZ == 0)
      return;

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != baseGroupX;
   desc->root_dirty |= desc->root.cs.base_group[1] != baseGroupY;
   desc->root_dirty |= desc->root.cs.base_group[2] != baseGroupZ;
   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   mtl_compute_encoder *encoder = kk_dispatch_encoder(cmd);
   cmd->record.dispatches++;
   kk_record_note_pipe(&cmd->record, kk_gputime_shader_hash(cs));
   kk_gputime_pipe(cmd, KK_GPUTIME_STAGE_CS, kk_gputime_shader_hash(cs),
                   (const uint32_t[]){groupCountX, groupCountY, groupCountZ},
                   local_size);
   if (cmd->state.cond_render.enabled) {
      /* Convert to indirect for predication */
      VkDispatchIndirectCommand indirect = {
         .x = groupCountX,
         .y = groupCountY,
         .z = groupCountZ,
      };
      struct kk_ptr patched =
         kk_pool_upload(cmd, &indirect, sizeof(indirect), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, patched.gpu);

      /* Flush compute state after predication dispatch */
      kk_flush_compute_state(cmd);
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      struct mtl_size grid_size = {
         .x = groupCountX * local_size.x,
         .y = groupCountY * local_size.y,
         .z = groupCountZ * local_size.z,
      };

      kk_flush_compute_state(cmd);
      mtl_dispatch_threads(encoder, grid_size, local_size);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
   kk_cs_pair_dispatch(cmd);
   if (kk_dispatch_solo(cmd))
      cs_end(cmd);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                           const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   kk_dep_take(cmd, KK_DEP_KIND_DISPATCH);

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != 0;
   desc->root_dirty |= desc->root.cs.base_group[1] != 0;
   desc->root_dirty |= desc->root.cs.base_group[2] != 0;
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   mtl_compute_encoder *encoder = kk_dispatch_encoder(cmd);
   cmd->record.dispatches++;
   kk_record_note_pipe(&cmd->record, kk_gputime_shader_hash(cs));
   kk_record_note_indirect(&cmd->record, pInfo->addressRange.address);
   kk_gputime_pipe(cmd, KK_GPUTIME_STAGE_CS, kk_gputime_shader_hash(cs), NULL,
                   local_size);
   if (cmd->state.cond_render.enabled) {
      struct kk_ptr patched =
         kk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, pInfo->addressRange.address);

      /* Flush compute state after predication dispatch */
      kk_flush_compute_state(cmd);
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      kk_flush_compute_state(cmd);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder, pInfo->addressRange.address, local_size);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
   kk_cs_pair_dispatch(cmd);
   if (kk_dispatch_solo(cmd))
      cs_end(cmd);
}
