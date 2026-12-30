/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_diag.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_instance.h"
#include "kk_nir_lower_vbo.h"
#include "kk_physical_device.h"
#include "kk_sampler.h"
#include "kk_stats.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/compiler/nir_to_air.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#include "kk_air.h"

#include "nir_builder.h"
#include "nir_lower_blend.h"

#include "poly/nir/poly_nir.h"

#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

#include "vk_common_entrypoints.h"

#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "util/log.h"

#include <ctype.h>
#include "util/u_atomic.h"
#include "util/u_queue.h"
#define XXH_INLINE_ALL
#include "util/xxhash.h"

#include <dispatch/dispatch.h>
#include <inttypes.h>
#include <pthread/qos.h>

uint8_t kk_ubo_bounds_mode;

/* MESA_KK_UBO_BOUNDS=clamp: a uniform buffer load (64bit_global_32bit_offset,
 * no bounds check) gets its offset clamped into the descriptor's range,
 * umin(offset, max(range, size) - size): it reads inside [base, base + range)
 * whenever the range holds the load (a null descriptor: offset 0 of the
 * device's zero region) and needs no control flow or result select. A read
 * past the range returns the binding's last bytes instead of zero. A range
 * shorter than the load (not made by the emulator, whose ranges are
 * 16-aligned) reads up to size - range bytes past it from offset 0. Right
 * after nir_lower_explicit_io of the UBOs the offset source is the mov of
 * the address vec4's .w and .z is the range. */
static bool
kk_nir_clamp_ubo_offset(nir_builder *b, nir_intrinsic_instr *load,
                        UNUSED void *data)
{
   if (load->intrinsic != nir_intrinsic_load_global_constant_offset)
      return false;

   nir_def *offset = load->src[1].ssa;
   nir_alu_instr *mov =
      nir_def_is_alu(offset) ? nir_def_as_alu(offset) : NULL;
   if (!mov || mov->op != nir_op_mov || mov->src[0].swizzle[0] != 3 ||
       mov->src[0].src.ssa->num_components != 4) {
      static bool warned;
      if (!warned) {
         warned = true;
         fprintf(stderr, "kk: MESA_KK_UBO_BOUNDS=clamp: unexpected uniform "
                         "buffer address, load left unclamped\n");
      }
      return false;
   }

   const unsigned bytes = load->def.num_components * load->def.bit_size / 8;
   b->cursor = nir_before_instr(&load->instr);
   nir_def *range = nir_channel(b, mov->src[0].src.ssa, 2);
   nir_def *last = nir_iadd_imm(b, nir_umax_imm(b, range, bytes), -bytes);
   nir_src_rewrite(&load->src[1], nir_umin(b, load->src[1].ssa, last));
   /* The clamped offset is only element-aligned */
   nir_intrinsic_set_align(load, load->def.bit_size / 8, 0);
   return true;
}

static const nir_shader_compiler_options *
kk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &kk_nir_options;
}

static const struct vk_pipeline_robustness_state rs_all_supported = {
   .uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

static struct spirv_to_nir_options
kk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers, false),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers, true),
      .shared_addr_format = nir_address_format_32bit_offset,
      .task_payload_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = KK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = KK_MIN_UBO_ALIGNMENT,
   };
}

static void
kk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);
   struct kk_instance *instance = kk_physical_device_instance(pdev);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   msl_preprocess_nir(nir);

   if (instance->drirc.misc.position_always_invariant)
      NIR_PASS(_, nir, nir_propagate_invariant, true);

   /* Cannot be part of msl_preprocess_nir since clc does not expose
    * has_base_workgroup_id. Task and mesh shaders have no base workgroup, the
    * root table has draw state where compute has it. */
   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = !mesa_shader_stage_is_mesh(nir->info.stage),
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
}

static bool
has_static_depth_stencil_state(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ds)
      return false;

   return !(
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));
}

/* What the VS and the pipeline depend on. The vertex input is read from the
 * root table at draw time (generic vertex fetch): the VS reads whatever
 * format is bound. */
struct kk_vs_key {
   /* The point size write and the topology class of the Metal pipeline */
   uint8_t topology_class; /* enum mtl_primitive_topology_class */
};

static void
kk_populate_vs_key(struct kk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));
   /* Patches have no Metal topology class: the VS runs as a compute shader
    * and the tessellation shaders decide the point size write */
   key->topology_class =
      state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
         ? MTL_PRIMITIVE_TOPOLOGY_CLASS_UNSPECIFIED
         : vk_primitive_topology_to_mtl_primitive_topology_class(
              state->ia->primitive_topology);
}

/* Whether static depth/stencil state can write depth and stencil, the only
 * part of it the shaders depend on. The Metal depth/stencil state is built
 * from the dynamic state, which holds the static state of a bound pipeline. */
static void
kk_static_ds_writes(const struct vk_depth_stencil_state *ds,
                    bool *writes_depth, bool *writes_stencil)
{
   *writes_depth = ds->depth.test_enable && ds->depth.write_enable;
   *writes_stencil =
      ds->stencil.test_enable && ds->stencil.write_enable &&
      (ds->stencil.front.write_mask | ds->stencil.back.write_mask);
}

struct kk_fs_key {
   VkFormat color_formats[MESA_VK_MAX_COLOR_ATTACHMENTS];
   struct vk_color_blend_state color_blend;
   /* Bit 0: static depth/stencil state with input attachments, bit 1: it can
    * write depth, bit 2: it can write stencil */
   uint8_t static_ds_writes;
   uint32_t rasterization_samples;
   uint16_t static_sample_mask;
   bool sample_shading_enable;
   bool alpha_to_coverage_enable;
   bool alpha_to_one_enable;
   bool has_depth;
   bool has_stencil;
   bool dynamic_input_attachment_map;
   uint8_t depth_input_att;
   uint8_t stencil_input_att;
};

static void
kk_populate_fs_key(struct kk_fs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   /* Required since we [de]serialize blend, and render target swizzle for
    * non-native formats */
   memcpy(key->color_formats, state->rp->color_attachment_formats,
          sizeof(key->color_formats));

   /* kk_fs_needs_forced_depth_write */
   if (state->ial && has_static_depth_stencil_state(state)) {
      bool writes_depth, writes_stencil;
      kk_static_ds_writes(state->ds, &writes_depth, &writes_stencil);
      key->static_ds_writes =
         BITFIELD_BIT(0) | (writes_depth << 1) | (writes_stencil << 2);
   }

   /* kk_lower_fs_blend lowers blending into the shader. Blend constants are
    * read from the root table, color write enables are not used. */
   if (state->cb) {
      struct vk_color_blend_state *cb = &key->color_blend;
      *cb = *(state->cb);
      memset(cb->blend_constants, 0, sizeof(cb->blend_constants));
      cb->color_write_enables = 0;
      cb->attachment_count = 0;
      if (!cb->logic_op_enable)
         cb->logic_op = 0;
      for (uint32_t i = 0; i < ARRAY_SIZE(cb->attachments); i++) {
         /* A disabled attachment only keeps its write mask */
         struct vk_color_blend_attachment_state *att = &cb->attachments[i];
         if (!att->blend_enable) {
            const uint8_t write_mask = att->write_mask;
            memset(att, 0, sizeof(*att));
            att->write_mask = write_mask;
         }
      }
   }

   if (state->ms) {
      key->rasterization_samples = state->ms->rasterization_samples;
      key->static_sample_mask = state->ms->sample_mask;
      key->sample_shading_enable = state->ms->sample_shading_enable;
      /* kk_lower_fs lowers both into the shader */
      key->alpha_to_coverage_enable = state->ms->alpha_to_coverage_enable;
      key->alpha_to_one_enable = state->ms->alpha_to_one_enable;
   }

   /* Depth writes are removed unless there's an actual attachment */
   key->has_depth = state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   key->has_stencil =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;

   /* Values that modify if a forced depth is present or not */
   key->depth_input_att =
      state->ial ? state->ial->depth_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->stencil_input_att =
      state->ial ? state->ial->stencil_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->dynamic_input_attachment_map =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
}

enum kk_feature_key {
   KK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),
   KK_FEAT_NULL_DESCRIPTOR = BITFIELD_BIT(1),
   KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED = BITFIELD_BIT(2),
};

static enum kk_feature_key
kk_make_feature_key(const struct vk_features *feats,
                    const struct kk_physical_device *pdev)
{
   enum kk_feature_key key = 0;
   if (feats->customBorderColors)
      key |= KK_FEAT_CUSTOM_BORDER;
   if (feats->nullDescriptor)
      key |= KK_FEAT_NULL_DESCRIPTOR;
   /* Emulated in shader on M5 and below */
   if (feats->minLod && pdev->info.gpu_apple_family < 11)
      key |= KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED;
   return key;
}

/* Vulkan's last vertex of the topology's primitives */
static enum msl_flat_vertex
kk_topology_last_vertex(const struct vk_graphics_pipeline_state *state)
{
   switch (vk_primitive_topology_to_mtl_primitive_topology_class(
      state->ia->primitive_topology)) {
   case MTL_PRIMITIVE_TOPOLOGY_CLASS_LINE:
      return MSL_FLAT_VERTEX_SECOND;
   case MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE:
      return MSL_FLAT_VERTEX_THIRD;
   default:
      /* A point is its own provoking vertex */
      return MSL_FLAT_VERTEX_FIRST;
   }
}

/* Vertex the fragment shader reads flat inputs from when the last vertex may
 * provoke. Metal orders list primitives and line strips like Vulkan, so the
 * provoking vertex is the second of a line and the third of a triangle. Odd
 * strip triangles come as (i, i + 2, i + 1) instead; kk_draw reorders strips.
 * Needs per-vertex fragment inputs (Apple10) and the rasterizer fed by the
 * input assembly, a GS or tessellation does flat shading its own way. */
static enum msl_flat_vertex
kk_flat_last_vertex(const struct kk_physical_device *pdev,
                    const struct vk_graphics_pipeline_state *state,
                    bool tess_or_gs)
{
   if (pdev->info.gpu_apple_family < 10 || tess_or_gs || !state->ia ||
       !state->rs)
      return MSL_FLAT_VERTEX_FIRST;
#ifdef KK_DIAG
   if (kk_diag_flat_first())
      return MSL_FLAT_VERTEX_FIRST;
#endif

   if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) &&
       state->rs->provoking_vertex != VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
      return MSL_FLAT_VERTEX_FIRST;

   return kk_topology_last_vertex(state);
}

static enum kk_flat_last
kk_flat_last_mode(const struct vk_graphics_pipeline_state *state,
                  enum msl_flat_vertex flat_vertex)
{
   if (flat_vertex == MSL_FLAT_VERTEX_FIRST)
      return KK_FLAT_LAST_NONE;
   return BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX)
             ? KK_FLAT_LAST_VARIANT
             : KK_FLAT_LAST_ONLY;
}

#define KK_PIPE_HASH(fields, field, value)                                     \
   (fields)[KK_PIPE_FIELD_##field] =                                          \
      XXH64(&(value), sizeof(value), (fields)[KK_PIPE_FIELD_##field])

static uint64_t
kk_pipe_log_key_hash(const struct kk_vs_key *vs, const struct kk_fs_key *fs,
                     uint32_t view_mask, uint8_t flat_key,
                     enum kk_feature_key features)
{
   uint64_t h = vs ? XXH64(vs, sizeof(*vs), 0) : 0;
   h = XXH64(fs, sizeof(*fs), h);
   h = XXH64(&view_mask, sizeof(view_mask), h);
   h = XXH64(&flat_key, sizeof(flat_key), h);
   return XXH64(&features, sizeof(features), h);
}

/* Splits the keys kk_hash_graphics_state hashed into the fields vdiff
 * names. Every member of the keys goes into one field. */
static void
kk_pipe_log_state(struct kk_pipe_log *log,
                  const struct vk_graphics_pipeline_state *state,
                  const struct kk_vs_key *vs, const struct kk_fs_key *fs,
                  uint32_t view_mask, uint8_t flat_key,
                  enum kk_feature_key features, const blake3_hash var)
{
   uint64_t *f = log->fields;
   memset(log->fields, 0, sizeof(log->fields));
   memcpy(&log->var, var, sizeof(log->var));

   /* The 6A projection, see struct kk_pipe_log */
   log->spec_set = true;
   log->spec_why = KK_PIPE_SPEC_NO_FS_KEY;
   log->unused_var = log->var;
   if (fs) {
      struct kk_fs_key key = *fs;
      kk_pipe_spec_unused(key.color_formats, &key.color_blend);
      log->unused_var =
         kk_pipe_log_key_hash(vs, &key, view_mask, flat_key, features);
      log->spec_why =
         kk_pipe_spec_reduce(state, key.color_formats, &key.color_blend);
      if (log->spec_why == 0)
         log->spec_var =
            kk_pipe_log_key_hash(vs, &key, view_mask, flat_key, features);
   }

   if (vs) {
      KK_PIPE_HASH(f, POINTS, vs->topology_class);
   }

   if (fs) {
      const struct vk_color_blend_state *cb = &fs->color_blend;
      KK_PIPE_HASH(f, COLOR_FORMATS, fs->color_formats);
      KK_PIPE_HASH(f, LOGIC_OP, cb->logic_op_enable);
      KK_PIPE_HASH(f, LOGIC_OP, cb->logic_op);
      for (uint32_t i = 0; i < ARRAY_SIZE(cb->attachments); i++) {
         const struct vk_color_blend_attachment_state *a = &cb->attachments[i];
         KK_PIPE_HASH(f, WRITEMASK, a->write_mask);
         KK_PIPE_HASH(f, BLEND, a->blend_enable);
         KK_PIPE_HASH(f, BLEND, a->src_color_blend_factor);
         KK_PIPE_HASH(f, BLEND, a->dst_color_blend_factor);
         KK_PIPE_HASH(f, BLEND, a->src_alpha_blend_factor);
         KK_PIPE_HASH(f, BLEND, a->dst_alpha_blend_factor);
         KK_PIPE_HASH(f, BLEND, a->color_blend_op);
         KK_PIPE_HASH(f, BLEND, a->alpha_blend_op);
         KK_PIPE_HASH(f, BLEND, a->src_premultiplied);
         KK_PIPE_HASH(f, BLEND, a->dst_premultiplied);
         KK_PIPE_HASH(f, BLEND, a->blend_overlap);
         KK_PIPE_HASH(f, BLEND, a->clamp_results);
      }
      KK_PIPE_HASH(f, DEPTH_STENCIL, fs->static_ds_writes);
      KK_PIPE_HASH(f, DEPTH_FORMAT, fs->has_depth);
      KK_PIPE_HASH(f, DEPTH_FORMAT, fs->has_stencil);
      KK_PIPE_HASH(f, INPUT_ATT, fs->depth_input_att);
      KK_PIPE_HASH(f, INPUT_ATT, fs->stencil_input_att);
      KK_PIPE_HASH(f, INPUT_ATT, fs->dynamic_input_attachment_map);
      KK_PIPE_HASH(f, SAMPLE_COUNT, fs->rasterization_samples);
      KK_PIPE_HASH(f, SAMPLE_MASK, fs->static_sample_mask);
      KK_PIPE_HASH(f, SAMPLE_SHADING, fs->sample_shading_enable);
      KK_PIPE_HASH(f, A2C, fs->alpha_to_coverage_enable);
      KK_PIPE_HASH(f, ALPHA_TO_ONE, fs->alpha_to_one_enable);
   }

   KK_PIPE_HASH(f, VIEW_MASK, view_mask);
   KK_PIPE_HASH(f, PROVOKING, flat_key);
   KK_PIPE_HASH(f, FEATURES, features);
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled);

/* MESA_KK_MESH_PARENT: the state a mesh pipeline compiles with as an
 * unspecialized parent. In scope: a mesh pipeline with a fragment shader,
 * every color attachment a native, non-integer format without blending, no
 * logic op, identity color attachment map, no multiview, none of those
 * dynamic. The parent state has all MESA_VK_MAX_COLOR_ATTACHMENTS slots as a
 * 4-component float class format with a full write mask and no blending: the
 * fragment shader writes 4-component outputs (nothing lowered for a format or
 * a write mask), the Metal pipeline leaves pixel formats and write masks
 * unspecialized, and every attachment set of the class (formats, write
 * masks, also no attachment) shares one parent. Depth/stencil presence and
 * the sample count stay in the key. Used for both the cache key
 * (kk_hash_graphics_state) and the compile (kk_compile_shaders). */
struct kk_parent_state {
   struct vk_graphics_pipeline_state state;
   struct vk_render_pass_state rp;
   struct vk_color_blend_state cb;
};

static bool
kk_mesh_parent_state(const struct kk_physical_device *pdev,
                     VkShaderStageFlags stages,
                     const struct vk_graphics_pipeline_state *state,
                     struct kk_parent_state *out)
{
   if (!pdev->mesh_parent || !state || !state->rp ||
       !(stages & VK_SHADER_STAGE_MESH_BIT_EXT) ||
       !(stages & VK_SHADER_STAGE_FRAGMENT_BIT))
      return false;

   /* Without color attachments the runtime leaves the blend state out: the
    * parent's is made from nothing (no blending, no logic op) */
   static const struct vk_color_blend_state no_cb;
   const struct vk_render_pass_state *rp = state->rp;
   const struct vk_color_blend_state *cb = state->cb ? state->cb : &no_cb;
   if (!state->cb) {
      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED)
            return false;
      }
   }
   if ((state->mv && state->mv->view_mask) || cb->logic_op_enable ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP))
      return false;

   for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
      if (state->cal && state->cal->color_map[i] != i)
         return false;
      const VkFormat format = rp->color_attachment_formats[i];
      if (format == VK_FORMAT_UNDEFINED)
         continue;
      const enum pipe_format pformat = vk_format_to_pipe_format(format);
      const struct kk_va_format *va = kk_get_va_format(pformat);
      if (va == NULL || !va->is_native ||
          util_format_is_pure_integer(pformat) ||
          util_format_is_depth_or_stencil(pformat) ||
          cb->attachments[i].blend_enable)
         return false;
   }

   out->rp = *rp;
   out->rp.color_attachment_count = MESA_VK_MAX_COLOR_ATTACHMENTS;
   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
      out->rp.color_attachment_formats[i] = VK_FORMAT_R32G32B32A32_SFLOAT;
      out->rp.color_attachment_samples[i] =
         rp->color_attachment_samples[i] ? rp->color_attachment_samples[i]
                                         : rp->color_attachment_samples[0];
   }
   if (vk_render_pass_state_has_attachment_info(rp))
      out->rp.attachments |= MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;

   out->cb = *cb;
   out->cb.attachment_count = MESA_VK_MAX_COLOR_ATTACHMENTS;
   out->cb.logic_op = 0;
   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
      memset(&out->cb.attachments[i], 0, sizeof(out->cb.attachments[i]));
      out->cb.attachments[i].write_mask = 0xf;
   }
   out->cb.color_write_enables = BITFIELD_MASK(MESA_VK_MAX_COLOR_ATTACHMENTS);

   out->state = *state;
   out->state.rp = &out->rp;
   out->state.cb = &out->cb;
   out->state.cal = NULL;
   return true;
}

static void
kk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *enabled_features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct kk_physical_device *pdev =
      container_of(device, struct kk_physical_device, vk);

   struct kk_parent_state parent_state;
   const bool parent = kk_mesh_parent_state(pdev, stages, state, &parent_state);
   if (parent)
      state = &parent_state.state;

   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   struct kk_vs_key vs_key;
   struct kk_fs_key fs_key;
   bool has_vs_key = false, has_fs_key = false;
   uint32_t view_mask = 0;
   uint8_t flat_key = 0;

   if (stages & VK_SHADER_STAGE_VERTEX_BIT) {
      kk_populate_vs_key(&vs_key, state);
      _mesa_blake3_update(&blake3_ctx, &vs_key, sizeof(vs_key));
      has_vs_key = true;
   }

   /* Without a fragment shader the generated one and the pipeline still
    * depend on the attachments */
   if (state && !(stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      kk_populate_fs_key(&fs_key, state);
      _mesa_blake3_update(&blake3_ctx, &fs_key, sizeof(fs_key));
      has_fs_key = true;
   }

   if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
      kk_populate_fs_key(&fs_key, state);
      _mesa_blake3_update(&blake3_ctx, &fs_key, sizeof(fs_key));
      has_fs_key = true;
      view_mask = state->mv->view_mask;

      _mesa_blake3_update(&blake3_ctx, &state->mv->view_mask,
                          sizeof(state->mv->view_mask));

      const struct kk_physical_device *pdev =
         container_of(device, struct kk_physical_device, vk);
      bool tess_or_gs = stages & (VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                                  VK_SHADER_STAGE_GEOMETRY_BIT);
      enum msl_flat_vertex flat_vertex =
         kk_flat_last_vertex(pdev, state, tess_or_gs);
      flat_key = flat_vertex | (kk_flat_last_mode(state, flat_vertex) << 4);
#ifdef KK_DIAG
      flat_key |= kk_diag_flat_check() ? 0x80 : 0;
#endif
      _mesa_blake3_update(&blake3_ctx, &flat_key, sizeof(flat_key));
   }

   enum kk_feature_key feature_key =
      kk_make_feature_key(enabled_features, pdev);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   /* MESA_KK_GS_FOLD: only these pipelines carry a second vertex shader, so
    * turning it on or off keeps every other cache entry */
   if ((stages & VK_SHADER_STAGE_GEOMETRY_BIT) && pdev->settings.gs_fold) {
      const uint8_t marker = 'G';
      _mesa_blake3_update(&blake3_ctx, &marker, sizeof(marker));
   }

   /* A parent never shares a key with an ordinary pipeline of the same
    * (reduced) state: its Metal pipeline is unspecialized. The fs_key does
    * not hold everything the fragment shader's lowering reads; ordinary
    * pipelines were told apart by their formats too, parents are not. So
    * the rest of it goes in here: the color input attachment map
    * (framebuffer fetch) and the combined depth clip/clamp emulation. */
   if (parent) {
      const uint8_t marker = 'P';
      _mesa_blake3_update(&blake3_ctx, &marker, sizeof(marker));
      if (state->ial) {
         _mesa_blake3_update(&blake3_ctx, state->ial->color_map,
                             sizeof(state->ial->color_map));
         _mesa_blake3_update(&blake3_ctx, &state->ial->color_attachment_count,
                             sizeof(state->ial->color_attachment_count));
      }
      const uint8_t clip_clamp =
         kk_is_possible_both_depth_clip_clamp(state, true);
      _mesa_blake3_update(&blake3_ctx, &clip_clamp, sizeof(clip_clamp));
   }

   _mesa_blake3_final(&blake3_ctx, blake3_out);

   struct kk_pipe_log *log = kk_pipe_log();
   if (log)
      kk_pipe_log_state(log, state, has_vs_key ? &vs_key : NULL,
                        has_fs_key ? &fs_key : NULL, view_mask, flat_key,
                        feature_key, blake3_out);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct kk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct kk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool
kk_nir_swizzle_fragment_output(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output &&
       intrin->intrinsic != nir_intrinsic_load_output)
      return false;

   unsigned slot = nir_intrinsic_io_semantics(intrin).location;
   if (slot < FRAG_RESULT_DATA0)
      return false;

   const struct vk_graphics_pipeline_state *state =
      (const struct vk_graphics_pipeline_state *)data;
   VkFormat vk_format =
      state->rp->color_attachment_formats[slot - FRAG_RESULT_DATA0];
   if (vk_format == VK_FORMAT_UNDEFINED)
      return false;

   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct kk_va_format *supported_format = kk_get_va_format(format);

   /* Check if we have to apply any swizzle */
   if (!supported_format->is_native) {
      unsigned channel_unswizzle[] = {
         supported_format->unswizzle.red, supported_format->unswizzle.green,
         supported_format->unswizzle.blue, supported_format->unswizzle.alpha};

      if (intrin->intrinsic == nir_intrinsic_store_output) {
         unsigned channel_swizzle[4] = {0u};
         for (uint32_t i = 0u; i < 4; ++i)
            channel_swizzle[channel_unswizzle[i]] = i;

         b->cursor = nir_before_instr(&intrin->instr);
         nir_def *to_replace = intrin->src[0].ssa;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_swizzle,
                                         to_replace->num_components);
         nir_src_rewrite(&intrin->src[0], swizzled);
      } else {
         b->cursor = nir_after_instr(&intrin->instr);
         nir_def *to_replace = &intrin->def;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_unswizzle,
                                         to_replace->num_components);
         nir_def_rewrite_uses_after(to_replace, swizzled);
      }
      return true;
   }

   return false;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled)
{
   bool dyn_clamp =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   bool dyn_clip =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);

   /* If rasterization state is null, clamp must be dynamic, and clip must be
    * inverted from clamp if not also dynamic. Thus, they cannot match unless
    * both are dynamic. */
   if (!state->rs)
      return dyn_clamp && dyn_clip;

   /* If clip is static and inverted from clamp, they can never be the same */
   if (!dyn_clip &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP)
      return false;

   /* Need to account for:
    * - Both are dynamic
    * - Both are static and match the desired value
    * - One is dynamic and the other is static and matches the desired value
    */
   bool static_clamp_match = state->rs->depth_clamp_enable == enabled;
   bool static_clip_match =
      vk_rasterization_state_depth_clip_enable(state->rs) == enabled;
   return (dyn_clamp || static_clamp_match) && (dyn_clip || static_clip_match);
}

static void
kk_lower_vs_vbo(nir_shader *nir, const struct vk_pipeline_robustness_state *rs)
{
   assert(!(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
          "Fixed-function attributes not used in Vulkan");
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
   /* the shader_out portion of this is load-bearing even for tess eval */
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   bool robustness2 =
      rs->vertex_inputs ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
   NIR_PASS(_, nir, kk_nir_lower_vbo_generic, robustness2);
}

/* Lowering for the stage which ends up as the vertex stage on hardware */
static void
kk_lower_hw_vs(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
               bool is_point)
{
   if (is_point)
      NIR_PASS(_, nir, msl_ensure_vertex_point_size_output);
   else
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, msl_ensure_vertex_position_output);
   NIR_PASS(_, nir, nir_lower_clip_halfz_dynamic);

   /* In any situation where both clip and clamp can be disabled, we need to
    * add viewport Z transform emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, false))
      NIR_PASS(_, nir, msl_nir_lower_vs_disabled_depth_clamp_clip);

   NIR_PASS(_, nir, msl_nir_vs_io_types);
}

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i)
{
   return (state->cal) ? state->cal->color_map[i] : i;
}

static void
kk_lower_fs_blend(nir_shader *nir,
                  const struct vk_graphics_pipeline_state *state)
{
   nir_lower_blend_options opts = {
      .scalar_blend_const = false,
      .logicop_enable = state->cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(state->cb->logic_op),
   };

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");
   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      opts.rt[i].format = PIPE_FORMAT_NONE;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }

      nir_lower_blend_rt *rt = &opts.rt[logical_index];

      const struct vk_color_blend_attachment_state *att =
         &state->cb->attachments[i];
      rt->format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      rt->colormask = att->write_mask;

      if (!att->blend_enable) {
         rt->rgb.src_factor = rt->alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         rt->rgb.dst_factor = rt->alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
         rt->rgb.func = rt->alpha.func = PIPE_BLEND_ADD;
      } else if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         rt->advanced_blend = true;
         rt->blend_mode = vk_advanced_blend_op_to_pipe(att->color_blend_op);
         rt->src_premultiplied = att->src_premultiplied;
         rt->dst_premultiplied = att->dst_premultiplied;
         rt->overlap = vk_blend_overlap_to_pipe(att->blend_overlap);

         /* Unused by runtime and not supported */
         assert(!att->clamp_results);
      } else {
         rt->rgb.src_factor =
            vk_blend_factor_to_pipe(att->src_color_blend_factor);
         rt->rgb.dst_factor =
            vk_blend_factor_to_pipe(att->dst_color_blend_factor);
         rt->rgb.func = vk_blend_op_to_pipe(att->color_blend_op);

         rt->alpha.src_factor =
            vk_blend_factor_to_pipe(att->src_alpha_blend_factor);
         rt->alpha.dst_factor =
            vk_blend_factor_to_pipe(att->dst_alpha_blend_factor);
         rt->alpha.func = vk_blend_op_to_pipe(att->alpha_blend_op);
      }
   }
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_lower_blend, &opts);
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

static void
kk_lower_fs(struct kk_device *dev, nir_shader *nir,
            const struct vk_graphics_pipeline_state *state)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   nir->info.fs.uses_sample_shading |=
      state->ms && state->ms->sample_shading_enable;

   /* Must be lowered before blending */
   if (state->ms) {
      NIR_PASS(_, nir, msl_nir_lower_multisample_alpha,
               state->ms->alpha_to_coverage_enable,
               state->ms->alpha_to_one_enable);
   }

   /* msl_nir_lower_sample_shading needs to go before blending since
    * nir_lower_blend will always set uses_sample_shading to true if there's any
    * output read. I believe we do not need to lower it always, that is why it
    * goes here but need to double check. */
   if (nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, msl_nir_lower_sample_shading);

   if (state->cb)
      kk_lower_fs_blend(nir, state);

   enum pipe_format rts[MAX_DRAW_BUFFERS] = {PIPE_FORMAT_NONE};
   const struct vk_render_pass_state *rp = state->rp;
   for (uint32_t i = 0u; i < rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         rts[logical_index] =
            vk_format_to_pipe_format(rp->color_attachment_formats[i]);
      }
   }

   NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);

   if (state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED ||
       nir->info.fs.early_fragment_tests) {
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);
   }

   /* In any situation where both clip and clamp can be enabled, we need to
    * add clamp emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, true))
      NIR_PASS(_, nir, msl_nir_lower_fs_combined_depth_clamp_clip);

   /* Input attachments are treated as 2D textures. Fixes sampler dimension */
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
            NULL);

   /* Swizzle non-native formats' outputs */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_swizzle_fragment_output,
            nir_metadata_control_flow, (void *)state);

   NIR_PASS(_, nir, msl_nir_fs_io_types);

   if (state->ms && state->ms->rasterization_samples &&
       state->ms->sample_mask != UINT16_MAX) {

      /* KK_WORKAROUND_7 */
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7))) {
         if (!nir->info.fs.early_fragment_tests) {
            nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
            nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

            nir_def *sample_id = nir_load_sample_id(&b);
            nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
            nir_def *sample_mask_bit =
               nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
            nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
         }
      }
      NIR_PASS(_, nir, msl_lower_static_sample_mask, state->ms->sample_mask);
   }
   /* Check https://github.com/KhronosGroup/Vulkan-Portability/issues/54 for
    * explanation on why we need this. */
   else if (nir->info.fs.needs_full_quad_helper_invocations ||
            nir->info.fs.needs_coarse_quad_helper_invocations) {
      struct kk_physical_device *pdev = kk_device_physical(dev);

      /* Metal by default merges triangles which results in incorrect edges, see
       * mentioned issue above. The issue is that if we disable them through
       * writing to the sample mask, then derivatives are broken for multisample
       * rendering in M1 and M2 with macOS 26. This bug is fixed in macOS 27.
       *
       * This is why we are choosing the lesser evil which is incorrect edges
       * for multisampled rendering. Since CTS does not have tests for the edge
       * case with multisample, we get a clean run. This does not mean we are
       * Vulkan conformant with macOS26 for M1 and M2.
       */
      bool ms_bug_present = !ns_is_os_version_at_least(27, 0, 0) &&
                            (pdev->info.gpu_apple_family == 7 ||
                             pdev->info.gpu_apple_family == 8) &&
                            state->ms && state->ms->rasterization_samples > 1;
      if (!ms_bug_present)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }

   /* KK_WORKAROUND_5 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(5)))
      NIR_PASS(_, nir, msl_nir_fake_guard_for_discards);
   /* KK_WORKAROUND_4 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(4))) {
      NIR_PASS(_, nir, nir_lower_helper_writes, true);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   }
}

static bool
kk_fs_reads_ds_input_attachment(const nir_shader *nir, uint32_t depth_att,
                                uint32_t stencil_att, bool indices_known)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            case nir_intrinsic_image_deref_input_attachment_load: {
               if (!indices_known || !nir_src_is_const(intr->src[3]))
                  return true;
               const uint32_t idx =
                  nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[3]);
               if (idx == depth_att || idx == stencil_att)
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return false;
}

static bool
kk_fs_needs_forced_depth_write(const nir_shader *nir,
                               const struct vk_graphics_pipeline_state *state)
{
   const struct vk_input_attachment_location_state *ial = state->ial;
   if (ial == NULL)
      return false;

   const bool has_depth_ia =
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->depth_att != MESA_VK_ATTACHMENT_NO_INDEX;
   const bool has_stencil_ia =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->stencil_att != MESA_VK_ATTACHMENT_NO_INDEX;

   if (!has_depth_ia && !has_stencil_ia)
      return false;

   if (has_static_depth_stencil_state(state)) {
      bool writes_depth, writes_stencil;
      kk_static_ds_writes(state->ds, &writes_depth, &writes_stencil);
      if (!(has_depth_ia && writes_depth) && !(has_stencil_ia && writes_stencil))
         return false;
   }

   const uint32_t depth_att =
      has_depth_ia ? ial->depth_att : NIR_VARIABLE_NO_INDEX;
   const uint32_t stencil_att =
      has_stencil_ia ? ial->stencil_att : NIR_VARIABLE_NO_INDEX;

   const bool indices_known =
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   return kk_fs_reads_ds_input_attachment(nir, depth_att, stencil_att,
                                          indices_known);
}

static void
kk_lower_nir(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             enum kk_feature_key features, uint64_t hash)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (nir->info.io_lowered)
      return;

   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   /* Massage IO related variables to please Metal */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, kk_nir_lower_vs_multiview, state->mv->view_mask);

      /* kk_nir_lower_vs_multiview may create a temporary array to assign the
       * correct view index. Since we don't handle derefs, we need to get rid of
       * them. */
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, kk_nir_lower_fs_multiview, state->mv->view_mask);

      /* Run before nir_lower_input_attachments() below, which rewrites the
       * subpass loads it looks for. */
      if (kk_fs_needs_forced_depth_write(nir, state))
         NIR_PASS(_, nir, msl_ensure_depth_write);

      msl_nir_lower_input_attachments(nir, state->ial, state->cal);
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   /* Common msl texture lowering needs to happen after ycbcr lowering and
    * before descriptor lowering. */
   NIR_PASS(_, nir, msl_lower_textures, pdev->info.gpu_apple_family < 10);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            kk_buffer_addr_format(rs->storage_buffers, false));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            kk_buffer_addr_format(rs->uniform_buffers, true));
   /* MESA_KK_UBO_BOUNDS=clamp. Right after the UBO lowering every
    * load_global_constant_offset is a uniform buffer load (storage and
    * descriptor loads use other intrinsics or come later). */
   if (kk_ubo_bounds_mode == KK_UBO_BOUNDS_CLAMP &&
       rs->uniform_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_clamp_ubo_offset,
               nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode workgroup_modes = nir_var_mem_shared;
   if (mesa_shader_stage_is_mesh(nir->info.stage))
      workgroup_modes |= nir_var_mem_task_payload;

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, workgroup_modes,
            shared_var_info);

   NIR_PASS(_, nir, nir_lower_explicit_io, workgroup_modes,
            nir_address_format_32bit_offset);

   if (nir->info.stage == MESA_SHADER_TASK) {
      const nir_lower_task_shader_options task_options = {0};
      NIR_PASS(_, nir, nir_lower_task_shader, task_options);
   }

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* QMD::SHARED_MEMORY_SIZE requires an alignment of 256B so it's safe to
       * align everything up to 16B so we can write whole vec4s.
       */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   const nir_remove_dead_variables_options dead_io = {
      .can_remove_var = msl_can_remove_io_var,
   };
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            &dead_io);
   nir->info.io_lowered = true;

   /* Required before kk_nir_lower_vbo so load_input intrinsics' parents are
    * load_const, otherwise the pass will complain */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* These passes operate on lowered IO. */
   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !emulated_stage) {
      bool is_point =
         nir->info.stage == MESA_SHADER_TESS_EVAL
            ? nir->info.tess.point_mode
            : state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      kk_lower_hw_vs(nir, state, is_point);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      kk_lower_fs(dev, nir, state);
   }

   /* Before kk_nir_lower_descriptors, it loads the clip Z coefficient */
   if (mesa_shader_stage_is_mesh(nir->info.stage))
      NIR_PASS(_, nir, msl_nir_lower_mesh, true);

   if (features & KK_FEAT_CUSTOM_BORDER)
      NIR_PASS(_, nir, kk_nir_lower_custom_border);

   if (features & KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED)
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

   /* Descriptor lowering needs to happen after lowering blend since we will
    * generate a nir_intrinsic_load_blend_const_color_rgba which gets lowered by
    * the lower descriptor pass
    */
   NIR_PASS(_, nir, kk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts);

   /* KK_WORKAROUND_16 - must be called after kk_nir_lower_descriptors(), which
    * lowers all image intrinsics to be bindless */
   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   /* KK_WORKAROUND_18 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & KK_FEAT_NULL_DESCRIPTOR) {
      struct kk_null_images_stats null_stats = {0};
      NIR_PASS(_, nir, kk_nir_lower_null_images, &null_stats);
      /* MESA_KK_STATS: per shader, texture reads turned into dummy reads
       * and instructions left in a null branch */
      if (unlikely(kk_stats_enabled) &&
          (null_stats.selects || null_stats.branches)) {
         char spirv[BLAKE3_HEX_LEN];
         _mesa_blake3_format(spirv, nir->info.source_blake3);
         char stage[4] = {0};
         const char *abbrev = _mesa_shader_stage_to_abbrev(nir->info.stage);
         for (unsigned i = 0; i < 3 && abbrev[i]; i++)
            stage[i] = tolower(abbrev[i]);
         fprintf(stderr,
                 "kknulltex stage=%s kkhash=%016" PRIx64
                 " spirv_b3=%.16s select=%u branch=%u\n",
                 stage, hash, spirv, null_stats.selects, null_stats.branches);
      }
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
}

static const struct vk_shader_ops kk_shader_ops;

/* MESA_KK_AIR_LAZY_MSL: what the MSL emitter needs later (msl_compile_data::lazy) */
struct kk_msl_lazy {
   nir_shader *nir;
   struct nir_to_msl_options options;
   bool fast_math;
};

static void
kk_msl_lazy_free(struct msl_compile_data *data)
{
   if (data->lazy) {
      ralloc_free(data->lazy->nir);
      free(data->lazy);
      data->lazy = NULL;
   }
}

/* Whether the shader holds a pipeline with a folded vertex shader */
static bool
kk_has_fold(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_VERTEX &&
          (info->vs.additional_stages_bits &
           BITFIELD_BIT(MESA_SHADER_GEOMETRY)) &&
          info->fold.why == KK_FOLD_OK;
}

static void
kk_msl_free(struct msl_compile_data *data)
{
   kk_msl_lazy_free(data);
   ralloc_free(data->entrypoint_name);
   ralloc_free(data->code);
   free(data->air);
   free(data->air_stub);
   data->entrypoint_name = NULL;
   data->code = NULL;
   data->air = NULL;
   data->air_size = 0;
   data->air_stub = NULL;
   data->air_stub_size = 0;
}

/* The MSL is only needed to compile the shader's pipeline and to serialize
 * it, both done by the time a shader is dropped: it is either serialized
 * (once, into the disk cache when it is added) or came from a cache. A
 * dropped shader is no longer serialized (as in vkGetPipelineCacheData); the
 * disk cache still has it. keep_fold: not what kk_fold_note_cut builds from. */
static void
kk_shader_drop_msl(struct kk_shader *shader, bool keep_fold)
{
   keep_fold = keep_fold && kk_has_fold(&shader->info);
   if (kk_shader_holds_pipeline(&shader->info)) {
      u_foreach_bit(i, shader->info.vs.additional_stages_bits) {
         if (!keep_fold || i != MESA_SHADER_FRAGMENT)
            kk_msl_free(&shader->msl_data[i]);
      }
   }
   kk_msl_free(&shader->msl_data[shader->info.stage]);
   kk_msl_free(&shader->gs_main);
   kk_msl_free(&shader->fs_flat_last);
   if (!keep_fold)
      kk_msl_free(&shader->fold_vs);
}

/* One child of a mesh parent: the attachment state it is specialized for */
struct kk_mesh_child_entry {
   enum mtl_pixel_format formats[MAX_DRAW_BUFFERS];
   uint8_t write_masks[MAX_DRAW_BUFFERS];
   mtl_render_pipeline_state *child;
   /* Reserved for a later exact-state pipeline of the same state, compiled
    * in the background (a full compile, recorded into the archive) for a
    * fragment shader whose work the unspecialized parent cannot drop (the
    * alpha of a 3-channel format): once set, draws bind it instead of the
    * child. Nothing sets it yet; kk_mesh_child() and kk_shader_destroy()
    * already handle it. */
   mtl_render_pipeline_state *full;
};

struct kk_mesh_children {
   simple_mtx_t lock;
   uint32_t count, capacity;
   struct kk_mesh_child_entry *entries;
};

mtl_render_pipeline_state *
kk_mesh_child(struct kk_device *dev, struct kk_shader *shader,
              const enum mtl_pixel_format *formats,
              const uint8_t *write_masks, VkResult *error)
{
   struct kk_mesh_children *c = shader->pipeline.gfx.children;
   mtl_render_pipeline_state *result = NULL;
   /* A refusal (child NULL) is Metal's answer for this state: kept */
   *error = VK_ERROR_UNKNOWN;

   simple_mtx_lock(&c->lock);
   for (uint32_t i = 0; i < c->count; i++) {
      struct kk_mesh_child_entry *e = &c->entries[i];
      if (!memcmp(e->formats, formats, sizeof(e->formats)) &&
          !memcmp(e->write_masks, write_masks, sizeof(e->write_masks))) {
         result = e->full ? e->full : e->child;
         simple_mtx_unlock(&c->lock);
         return result;
      }
   }

   if (c->count == c->capacity) {
      const uint32_t capacity = c->capacity ? 2 * c->capacity : 4;
      struct kk_mesh_child_entry *entries =
         realloc(c->entries, capacity * sizeof(*entries));
      if (entries == NULL) {
         /* Not kept: the next draw tries again */
         simple_mtx_unlock(&c->lock);
         *error = VK_ERROR_OUT_OF_HOST_MEMORY;
         return NULL;
      }
      c->entries = entries;
      c->capacity = capacity;
   }

   const uint64_t t0 = os_time_get_nano();
   mtl_compile_interrupted_reset();
   result = mtl_new_mesh_render_pipeline_specialized(
      kk_device_get_compiler(dev), shader->pipeline.gfx.render, formats,
      write_masks, MAX_DRAW_BUFFERS,
      shader->info.vs.has_ms ? shader->info.vs.sample_count : 0);
   const uint64_t ns = os_time_get_nano() - t0;
   /* A refused state is kept too (child NULL): not tried again; one the
    * lost compiler service failed is not (the next draw tries again) */
   if (result || !mtl_compile_interrupted()) {
      struct kk_mesh_child_entry *e = &c->entries[c->count++];
      memcpy(e->formats, formats, sizeof(e->formats));
      memcpy(e->write_masks, write_masks, sizeof(e->write_masks));
      e->child = result;
      e->full = NULL;
   }
   const uint32_t count = c->count;
   simple_mtx_unlock(&c->lock);

   if (unlikely(kk_pipe_log_enabled)) {
      fprintf(stderr,
              "kkchild parent=%p n=%u us=%" PRIu64 " ok=%d formats=%u,%u,%u,%u"
              " masks=%x,%x,%x,%x\n",
              (void *)shader->pipeline.gfx.render, count, ns / 1000,
              result != NULL, formats[0], formats[1], formats[2], formats[3],
              write_masks[0], write_masks[1], write_masks[2], write_masks[3]);
   }
   return result;
}

static void kk_fold_job_cancel(struct kk_fold_job *job);

static void
kk_shader_destroy(struct vk_device *vk_dev, struct kk_shader *shader,
                  const VkAllocationCallbacks *pAllocator)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   if (shader->fold_build.job)
      kk_fold_job_cancel(shader->fold_build.job);

   struct kk_pipeline_handles *pipe = &shader->pipeline;

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      mtl_release(pipe->cs);
      pipe->cs = NULL;
   } else if (kk_shader_holds_pipeline(&shader->info)) {
      /* Pre-render compute pipelines. */
      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
         mtl_release(pipe->gfx.pre_render[i]);
         pipe->gfx.pre_render[i] = NULL;
      }
      pipe->gfx.pre_render_count = 0u;

      /* Children before their parent */
      if (pipe->gfx.children) {
         struct kk_mesh_children *c = pipe->gfx.children;
         for (uint32_t i = 0; i < c->count; i++) {
            if (c->entries[i].child)
               mtl_release(c->entries[i].child);
            if (c->entries[i].full)
               mtl_release(c->entries[i].full);
         }
         free(c->entries);
         simple_mtx_destroy(&c->lock);
         free(c);
         pipe->gfx.children = NULL;
      }

      /* Graphics pipeline. */
      mtl_release(pipe->gfx.render);
      if (pipe->gfx.render_flat_last)
         mtl_release(pipe->gfx.render_flat_last);
      if (pipe->gfx.render_fold)
         mtl_release(pipe->gfx.render_fold);
      pipe->gfx.render = NULL;
      pipe->gfx.render_flat_last = NULL;
      pipe->gfx.render_fold = NULL;

      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i)
         mtl_release(pipe->gfx.pre_render[i]);
   }

   kk_shader_drop_msl(shader, false);
   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static bool
gather_vs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   BITSET_WORD *attribs_read = data;
   BITSET_SET(attribs_read, (io.location - VERT_ATTRIB_GENERIC0));
   return false;
}

/* Flat user varyings a fragment shader reads; info->flat_vars names them
 * unless info->flat_unknown */
static void
gather_fs_flat_inputs(nir_shader *nir, struct kk_shader_info *info)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            uint32_t var;
            const enum msl_flat_input in =
               msl_nir_flat_input(nir_instr_as_intrinsic(instr), &var);
            if (in == MSL_FLAT_INPUT_NONE)
               continue;
            info->fs.uses_flat_varyings = true;
            info->fs.flat_vars |= var;
            info->fs.flat_unknown |= in == MSL_FLAT_INPUT_UNKNOWN;
         }
      }
   }
}

static void
gather_shader_info(struct kk_shader *shader, nir_shader *nir,
                   const struct vk_graphics_pipeline_state *state)
{
   shader->info.stage = nir->info.stage;
   shader->info.uses_per_draw_data = msl_gather_uses_per_draw_data(nir);
   shader->info.writes_memory = nir->info.writes_memory;
   shader->info.num_cull_distances = nir->info.cull_distance_array_size;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                                 &shader->info.vs.attribs_read);
      shader->info.outputs_written = nir->info.outputs_written;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      gather_fs_flat_inputs(nir, &shader->info);
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      shader->info.cs.local_size.x = nir->info.workgroup_size[0];
      shader->info.cs.local_size.y = nir->info.workgroup_size[1];
      shader->info.cs.local_size.z = nir->info.workgroup_size[2];
   } else if (mesa_shader_stage_is_mesh(nir->info.stage)) {
      uint16_t *size = nir->info.stage == MESA_SHADER_TASK
                          ? shader->info.mesh.object_size
                          : shader->info.mesh.mesh_size;
      for (unsigned i = 0; i < 3; i++)
         size[i] = nir->info.workgroup_size[i];
      shader->info.mesh.payload_size = nir->info.task_payload_size;
      if (nir->info.stage == MESA_SHADER_MESH)
         shader->info.mesh.prim = nir->info.mesh.primitive_type;
   }
}

static void
modify_nir_info(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* Vertex attribute fetch is done in shader through argument buffers. */
      nir->info.inputs_read = 0u;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;

      /* These values are part of the declaration and go with IO. We only
       * require the instrunctions to understand interpolation mode. */
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
}

static bool
lower_vertex_id_zero_base(struct nir_builder *b, nir_intrinsic_instr *intrin,
                          void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_rewrite_uses(&intrin->def, id);

   return true;
}

static bool
kk_nir_lower_vertex_id_zero_base(struct nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base,
                                              nir_metadata_control_flow, NULL);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_GLOBAL_INVOCATION_ID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   }
   return progress;
}

/* nir_intrinsic_hmma_f16_kk runs on simdgroup matrices (FLAGS = 1) unless
 * KK_DEBUG=nohmmahw or the HMMA self-test failed (pdev->hmma_hw,
 * kk_hmma_probe.c). simdgroup_multiply_accumulate
 * needs every lane of the simdgroup, so only in compute shaders whose
 * workgroups are whole simdgroups. Every call site there: the guest's
 * mma.sync is .aligned, so a converged warp is the guest's contract, which
 * the software form's shuffles rely on as well.
 */
static void
kk_mark_hmma_hw(nir_shader *nir, bool hmma_hw)
{
   const unsigned threads = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   if (!hmma_hw || nir->info.stage != MESA_SHADER_COMPUTE ||
       nir->info.workgroup_size_variable || threads == 0 || threads % 32)
      return;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_hmma_f16_kk)
               nir_intrinsic_set_flags(nir_instr_as_intrinsic(instr), 1);
         }
      }
   }
}

/* Fast math ("arm R"), fragment and compute shaders only: every
 * float op except comparisons, isfinite/isnormal, fmin/fmax and fsin/fcos
 * loses its float controls (no math_mode scope, fast functions, no
 * KK_WORKAROUND_14 select, native fract and mix); fmin/fmax/fsin/fcos keep
 * only NaN preservation (precise:: without the signed-zero select: a NaN
 * still loses against max(x, 0), only +0/-0 ordering goes); comparisons
 * keep theirs (KK_WORKAROUND_14's safe scope). The library compiles with
 * MTLMathModeRelaxed and without preserveInvariance, which otherwise keeps
 * every scope from contracting and reassociating: Metal may contract,
 * reassociate and ignore the sign of zero, but never assumes no NaN or Inf
 * (unlike MTLMathModeFast, which folds x * 0 or x - x to literals).
 * nir_to_air emits the same flags (nir_to_air_options::fast_math).
 * Fragment shaders that write depth and internal shaders (vk_meta, the
 * empty fallback FS) stay exact, as do shaders with the HMMA helper
 * (kk_has_hmma). The library options ride on a first MSL line
 * (kk_msl_math_mode), so the library keys, the disk cache and the pipeline
 * state recipes carry them. Vertex, tessellation, geometry, task and mesh
 * shaders (also when lowered to compute) stay exact: positions of a depth
 * pre-pass and an EQUAL-depth colour pass drawn with different shaders must
 * match, and only NoContraction keeps them equal when positions are not
 * invariant. Runs after HMMA recognition (vk_spirv_to_nir), which hashes
 * the float controls, and before either emitter. */
#define KK_MSL_LIB_RELAXED "// kk fast math: library relaxed\n"

static void
kk_nir_fast_math(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const unsigned valid = nir_op_infos[alu->op].valid_fp_math_ctrl;
            switch (alu->op) {
            case nir_op_fisfinite:
            case nir_op_fisnormal:
               break;
            case nir_op_fmin:
            case nir_op_fmax:
            case nir_op_fsin:
            case nir_op_fcos:
               alu->fp_math_ctrl = nir_fp_preserve_nan & valid;
               break;
            default:
               if (nir_alu_instr_is_comparison(alu))
                  break;
               alu->fp_math_ctrl = nir_fp_fast_math;
               break;
            }
         }
      }
   }
}

/* Shaders with MacGlantine's HMMA helper (the OoT video network) keep their
 * exact options: the relaxed library changes the flags of its matrix,
 * conversion, fma and rint calls */
static bool
kk_has_hmma(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_hmma_f16_kk)
               return true;
         }
      }
   }
   return false;
}

/* The library options of an MSL (see kk_nir_fast_math) */
static enum mtl_math_mode
kk_msl_math_mode(const char *msl)
{
   if (!strncmp(msl, KK_MSL_LIB_RELAXED, strlen(KK_MSL_LIB_RELAXED)))
      return (enum mtl_math_mode)(MTL_MATH_MODE_RELAXED | MTL_MATH_MODE_NO_INVARIANCE);
   return MTL_MATH_MODE_FAST;
}

/* The MSL text of a shader whose NIR both emitters could take (after
 * kk_air_emit): data->code and the entry point's name. */
static void
kk_msl_from_nir(nir_shader *nir, struct nir_to_msl_options *options,
                bool fast_math, struct msl_compile_data *data)
{
   msl_finalize_nir(nir);
   modify_nir_info(nir);

   data->code = nir_to_msl(nir, options);
   if (fast_math && data->code) {
      char *tagged = ralloc_asprintf(NULL, "%s%s", KK_MSL_LIB_RELAXED, data->code);
      if (tagged) {
         ralloc_free(data->code);
         data->code = tagged;
      }
   }
   if (kk_nonce())
      ralloc_asprintf_append(&data->code, "// kknonce %s\n", kk_nonce());
   const char *entrypoint_name = nir_shader_get_entrypoint(nir)->function->name;

   /* We need to steal so it doesn't get destroyed with the nir. Needs to happen
    * after nir_to_msl since that's where we rename the entrypoint.
    */
   ralloc_steal(NULL, (void *)entrypoint_name);
   ralloc_free(data->entrypoint_name);
   data->entrypoint_name = (char *)entrypoint_name;
}

/* A border between two steps of a pipeline create: whether it ends here (its
 * kk_pipeline_stop_info mark is set). step: the one that just ran. When that
 * was slow to see the stop, its name goes to the log. */
static bool
kk_stop_look(const char *step)
{
   if (likely(!nir_stopped()))
      return false;
   const uint64_t late_ns = kk_stats_mono_ns() - *nir_stop_mark;
   if (late_ns > 1000000000ull && late_ns < 1ull << 40)
      fprintf(stderr, "kk: a stopped pipeline create ends %.1f s after the stop, last step: %s\n",
              late_ns / 1e9, step);
   return true;
}

/* Consumes nir. hash and stage name the MESA_KK_DEBUG=msl dump: the
 * kk_gputime_shader_hash of the shader (0 when it has no cache key) and its
 * Vulkan stage; stage also limits fast math. flat_vary: filled for a vertex
 * shader, may be NULL. */
static void
kk_compile_msl(struct kk_physical_device *pdev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state,
               enum msl_flat_vertex flat_vertex, struct msl_compile_data *data,
               uint64_t hash, mesa_shader_stage stage, const bool apply_wa19,
               struct msl_flat_vary *flat_vary)
{
   NIR_PASS(_, nir, kk_nir_lower_poly);
   kk_mark_hmma_hw(nir, pdev->hmma_hw);

   uint64_t disabled_workarounds = pdev->settings.disabled_workarounds;
   if (!apply_wa19)
      disabled_workarounds |= BITFIELD64_BIT(19);

   /* Both emitters take the same options */
   struct nir_to_msl_options translate_options = {
      .mem_ctx = NULL,
      .disabled_workarounds = disabled_workarounds,
      .flat_vertex = flat_vertex,
   };

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         /* If the attachment is unused, default to 4 to avoid issues with alpha
          * to coverage with unused attachments. */
         translate_options.rts_component_count[i] = 4;
      }
      for (uint32_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         enum pipe_format format =
            vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
         if (format != PIPE_FORMAT_NONE) {
            translate_options.rts_component_count[logical_index] =
               util_format_get_nr_components(format);
         }
      }
   }

#ifdef KK_DIAG
   /* MESA_KK_DIAG_FLAT_CHECK: flat inputs become per-vertex values, MSL only */
   const enum msl_flat_vertex diag_last =
      stage == MESA_SHADER_FRAGMENT && kk_diag_flat_check() &&
            pdev->info.gpu_apple_family >= 10 && state && state->ia
         ? kk_topology_last_vertex(state)
         : MSL_FLAT_VERTEX_FIRST;
   if (diag_last != MSL_FLAT_VERTEX_FIRST)
      translate_options.flat_vertex = diag_last;
#endif

   if (nir_stopped()) {
      ralloc_free(nir);
      return;
   }
   /* nir_to_air takes the shader in SSA, nir_to_msl out of it */
   msl_optimize_nir_ssa(nir);
   if (flat_vary)
      msl_nir_gather_flat_vary(nir, flat_vary);
   /* nir_to_air reads the system values, the fast math choice the outputs
    * (modify_nir_info gathers again after nir_to_msl's way out of SSA) */
   if ((pdev->air_compute && nir->info.stage == MESA_SHADER_COMPUTE) ||
       (pdev->air_graphics && (nir->info.stage == MESA_SHADER_VERTEX ||
                               nir->info.stage == MESA_SHADER_FRAGMENT)) ||
       (pdev->air_mesh && mesa_shader_stage_is_mesh(nir->info.stage)) ||
       stage == MESA_SHADER_FRAGMENT)
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   /* stage is the Vulkan stage, also for pre-rasterization stages lowered
    * to compute. Both emitters get the same flags. */
   const bool fast_math =
      !nir->info.internal &&
      (stage == MESA_SHADER_COMPUTE ||
       (stage == MESA_SHADER_FRAGMENT &&
        !(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))) &&
      !kk_has_hmma(nir);
   if (fast_math)
      kk_nir_fast_math(nir);
   void *dump = kk_air_dump_begin(nir, &translate_options, fast_math);
   /* After the dump: kkair_replay runs it on the dumped NIR too */
   if (pdev->hmma_fwd)
      msl_nir_forward_hmma(nir, MSL_HMMA_INLINE_MAX, NULL);
   /* The hardware vertex shader of a tessellation or geometry pipeline
    * stays MSL (kk_compile_graphics_pipeline): no AIR for it */
#ifdef KK_DIAG
   data->diag_hash = hash;
   data->diag_stage = nir->info.stage + 1;
   if (diag_last == MSL_FLAT_VERTEX_FIRST)
#endif
   if ((nir->info.stage != MESA_SHADER_VERTEX || stage == MESA_SHADER_VERTEX) && !nir_stopped())
      kk_air_emit(pdev, nir, &translate_options, fast_math, data, hash);
   /* Also when nir_to_air declined because of the stop: no MSL instead */
   if (!dump && nir_stopped()) {
      ralloc_free(nir);
      return;
   }
   /* A compute shader with AIR: no MSL text unless Metal rejects the AIR
    * (kk_compile_compute_pipeline). Both emitters name the entry point the
    * same. Not while a dump or the MSL log wants the text. */
   if (pdev->air_lazy_msl && data->air && !dump && !KK_DEBUG(MSL) &&
       stage == MESA_SHADER_COMPUTE && nir->info.stage == MESA_SHADER_COMPUTE) {
      struct kk_msl_lazy *lazy = malloc(sizeof(*lazy));
      char *name = lazy ? ralloc_strdup(NULL, "main_entrypoint") : NULL;
      if (name) {
         lazy->nir = nir;
         lazy->options = translate_options;
         lazy->fast_math = fast_math;
         data->lazy = lazy;
         data->entrypoint_name = name;
         return;
      }
      free(lazy);
   }

   kk_msl_from_nir(nir, &translate_options, fast_math, data);
#ifdef KK_DIAG
   if (diag_last != MSL_FLAT_VERTEX_FIRST)
      kk_diag_flat_msl(&data->code,
                       diag_last == MSL_FLAT_VERTEX_SECOND ? "second" : "third",
                       flat_vertex == MSL_FLAT_VERTEX_FIRST,
                       offsetof(struct kk_root_descriptor_table, diag_flat_check));
#endif

   {
      static const char *const dump_stages[] = {
         [MESA_SHADER_VERTEX] = "vs",   [MESA_SHADER_TESS_CTRL] = "tcs",
         [MESA_SHADER_TESS_EVAL] = "tes", [MESA_SHADER_GEOMETRY] = "gs",
         [MESA_SHADER_FRAGMENT] = "fs", [MESA_SHADER_COMPUTE] = "cs",
         [MESA_SHADER_TASK] = "ts",     [MESA_SHADER_MESH] = "ms",
      };
      /* The stage the MSL was emitted as (a VS lowered to compute is cs) */
      const mesa_shader_stage emitted = nir->info.stage;
      kk_air_dump_end(dump, data->code, hash,
                      emitted < ARRAY_SIZE(dump_stages) && dump_stages[emitted]
                         ? dump_stages[emitted]
                         : "x");
   }

   if (KK_DEBUG(MSL)) {
      /* The kkgpupipe stage names for compute, task and mesh shaders */
      static const char *const stage_names[] = {
         [MESA_SHADER_VERTEX] = "vs",   [MESA_SHADER_TESS_CTRL] = "tcs",
         [MESA_SHADER_TESS_EVAL] = "tes", [MESA_SHADER_GEOMETRY] = "gs",
         [MESA_SHADER_FRAGMENT] = "fs", [MESA_SHADER_COMPUTE] = "cs",
         [MESA_SHADER_TASK] = "ts",     [MESA_SHADER_MESH] = "ms",
      };
      mesa_logi("// kkhash=%016" PRIx64 " stage=%s\n%s\n", hash,
                stage < ARRAY_SIZE(stage_names) && stage_names[stage]
                   ? stage_names[stage]
                   : "?",
                data->code);
   }

   ralloc_free(nir);
}

static VkResult
kk_compile_shader(struct kk_device *dev, nir_shader *nir,
                  struct kk_shader *prev_stage,
                  const struct vk_pipeline_robustness_state *robustness,
                  const struct vk_graphics_pipeline_state *state,
                  enum msl_flat_vertex flat_vertex, uint64_t hash,
                  const VkAllocationCallbacks *pAllocator,
                  struct kk_shader **shader_out, bool apply_wa19)
{
   assert(nir->info.io_lowered && "nir must have lowered io");
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_shader *shader;
   VkResult result = VK_SUCCESS;

   if (kk_stop_look("lowering")) {
      ralloc_free(nir);
      return VK_ERROR_UNKNOWN;
   }

   mesa_shader_stage stage = nir->info.stage;
   mesa_shader_stage next_stage = nir->info.next_stage;
   shader = vk_shader_zalloc(&dev->vk, &kk_shader_ops, stage, pAllocator,
                             sizeof(*shader));
   if (shader == NULL) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   gather_shader_info(shader, nir, state);

   unsigned num_cull_distances =
      prev_stage ? prev_stage->info.num_cull_distances : 0;
   /* A GS lowers clip and cull distances on its rasterization VS instead; the
    * stage feeding it has none after linking */
   if (stage != MESA_SHADER_GEOMETRY)
      msl_nir_lower_clip_cull_distance(nir, num_cull_distances);

   /* When using poly to emulate tessellation or GS, the VS and TCS are turned
    * to compute shaders that will be dispatched before the draw call. The TES
    * becomes a VS, or a compute shader when a GS follows. A GS becomes a
    * compute pass plus a VS that rasterizes its output. */
   if (stage == MESA_SHADER_VERTEX) {
      /* VBO lowering needs to go here otherwise, the linking step removes all
       * inputs since we read vertex attributes from UBOs. */
      kk_lower_vs_vbo(nir, robustness);
      if (next_stage != MESA_SHADER_FRAGMENT) {
         /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
          * 32-bit, which we support. Lower vertex outputs to scalar. */
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);

         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, nir, kk_nir_lower_vertex_id_zero_base);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, poly_nir_lower_sw_vs);
      } else
         /* Metal's instance_id contains base_instance. When the emulation path
          * is taken, since we launch compute, they correctly get translated.
          * For the non-emulated path we need to subtract base_instance... */
         NIR_PASS(_, nir, msl_nir_lower_instance_id);
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TCS inputs & outputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_shader_in | nir_var_shader_out, NULL, NULL);

      NIR_PASS(_, nir, poly_nir_lower_tcs, false);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      shader->info.tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->info.tess.tcs_per_vertex_outputs =
         poly_tcs_per_vertex_outputs(nir);
      shader->info.tess.tcs_nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
   } else if (stage == MESA_SHADER_TESS_EVAL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TES inputs to scalar, and outputs too
       * when a GS reads them from memory. */
      nir_variable_mode modes = nir_var_shader_in;
      if (next_stage == MESA_SHADER_GEOMETRY)
         modes |= nir_var_shader_out;
      NIR_PASS(_, nir, nir_lower_io_to_scalar, modes, NULL, NULL);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      bool to_hw_vs = next_stage != MESA_SHADER_GEOMETRY;
      /* This destroys info so it needs to happen after the gather */
      NIR_PASS(_, nir, poly_nir_lower_tes, to_hw_vs);
      if (!to_hw_vs) {
         shader->info.outputs_written = nir->info.outputs_written;
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   } else if (stage == MESA_SHADER_GEOMETRY) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower GS inputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
      NIR_PASS(_, nir, poly_nir_lower_gs, &count, &rast, &pre_gs,
               &shader->info.gs);

      /* Only transform feedback and pipeline statistics need these, and KK
       * exposes neither */
      ralloc_free(count);
      ralloc_free(pre_gs);

      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      nir->xfb_info = NULL;
      kk_compile_msl(pdev, nir, state, MSL_FLAT_VERTEX_FIRST,
                     &shader->gs_main, hash, stage, apply_wa19, NULL);

      /* From here on, nir is the rasterization VS of the GS */
      nir = rast;

      /* poly selects the rasterized vertex through shader_temp variables,
       * localize them so msl_optimize_nir turns them into SSA */
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      kk_lower_hw_vs(nir, state, shader->info.gs.mode == MESA_PRIM_POINTS);
      msl_nir_lower_clip_cull_distance(nir, 0);
      /* Descriptors were lowered with the GS, this lowers the system values
       * the hardware vertex lowering added */
      NIR_PASS(_, nir, kk_nir_lower_descriptors, robustness, 0, NULL);
   }

   /* A statically last provoking vertex only needs the per-vertex FS, a
    * dynamic one gets it as a variant beside the [[flat]] one */
   enum msl_flat_vertex main_flat_vertex = MSL_FLAT_VERTEX_FIRST;
   if (stage == MESA_SHADER_FRAGMENT && shader->info.fs.uses_flat_varyings) {
      shader->info.fs.flat_last = kk_flat_last_mode(state, flat_vertex);
      if (shader->info.fs.flat_last == KK_FLAT_LAST_VARIANT)
         kk_compile_msl(pdev, nir_shader_clone(NULL, nir), state, flat_vertex,
                        &shader->fs_flat_last, hash, stage, false, NULL);
      else if (shader->info.fs.flat_last == KK_FLAT_LAST_ONLY)
         main_flat_vertex = flat_vertex;
   }

   /* KK_WORKAROUND_19 Only the stages that feed tessellation control or
    * geometry will be dispatched through the buggy Metal entry point. */
   apply_wa19 &= next_stage == MESA_SHADER_TESS_CTRL ||
                 next_stage == MESA_SHADER_GEOMETRY;
   kk_compile_msl(pdev, nir, state, main_flat_vertex,
                  &shader->msl_data[stage], hash, stage, apply_wa19,
                  stage == MESA_SHADER_VERTEX ? &shader->flat_vary : NULL);

   /* Stopped under it: the AIR or MSL may be missing, which no cache may
    * keep */
   if (kk_stop_look("translation")) {
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return VK_ERROR_UNKNOWN;
   }

   *shader_out = shader;

   return result;
}

static const struct vk_pipeline_robustness_state rs_none = {
   .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

VkResult
kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                      const VkAllocationCallbacks *alloc,
                      struct kk_shader **shader_out)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   if (nir->options == NULL)
      nir->options = kk_get_nir_options((struct vk_physical_device *)&pdev->vk,
                                        nir->info.stage, &rs_none);

   struct kk_shader *shader = NULL;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   VkResult result =
      kk_compile_shader(dev, nir, NULL, &rs_none, NULL, MSL_FLAT_VERTEX_FIRST,
                        0u, alloc, &shader, false);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;

   return VK_SUCCESS;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress && !nir_stopped());
}

/* The vertex and the geometry shader of a pipeline as one hardware vertex
 * shader, before either is lowered for the compute path; NULL with the reason
 * in info */
static nir_shader *
kk_fold_shaders(const nir_shader *vs, const nir_shader *gs,
                const struct vk_pipeline_robustness_state *vs_robustness,
                const struct vk_graphics_pipeline_state *state,
                struct kk_fold_info *info)
{
   if (state->mv->view_mask) {
      *info = (struct kk_fold_info){.why = KK_FOLD_STAGES};
      return NULL;
   }

   nir_shader *v = nir_shader_clone(NULL, vs);
   nir_shader *g = nir_shader_clone(NULL, gs);
   kk_lower_vs_vbo(v, vs_robustness);
   NIR_PASS(_, v, msl_nir_lower_instance_id);
   NIR_PASS(_, v, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, g, nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out, NULL, NULL);
   /* Unrolls the loops around its emits (the driver's own options never do) */
   const nir_shader_compiler_options *own_options = g->options;
   nir_shader_compiler_options unroll_options = *own_options;
   unroll_options.max_unroll_iterations = 32;
   g->options = &unroll_options;
   nir_opts(g, NULL);
   g->options = own_options;

   nir_shader *nir = kk_nir_fold_gs(v, g, info);
   ralloc_free(v);
   ralloc_free(g);
   if (nir == NULL)
      return NULL;

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   kk_lower_hw_vs(nir, state, info->prim == MESA_PRIM_POINTS);
   msl_nir_lower_clip_cull_distance(nir, 0);
   /* The system values the two lowerings above added */
   NIR_PASS(_, nir, kk_nir_lower_descriptors, vs_robustness, 0, NULL);
   return nir;
}

static nir_shader *
get_empty_nir(struct kk_device *dev, mesa_shader_stage stage,
              const struct vk_graphics_pipeline_state *state,
              enum kk_feature_key features)
{
   nir_shader *nir = nir_shader_create(
      NULL, stage,
      kk_get_nir_options(&kk_device_physical(dev)->vk, stage, NULL));
   nir->info.internal = true;

   nir_function *function = nir_function_create(nir, "main_entrypoint");
   function->is_entrypoint = true;
   nir_function_impl_create(function);

   const struct vk_pipeline_robustness_state no_robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .null_uniform_buffer_descriptor = false,
      .null_storage_buffer_descriptor = false,
   };
   kk_lower_nir(dev, nir, false, &no_robustness, 0u, NULL, state, features,
                0u);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static mtl_compute_pipeline_state *
kk_compile_compute_msl(struct kk_device *device, const char *code,
                       const char *entrypoint_name,
                       uint32_t local_size_threads)
{
   mtl_compiler *compiler = kk_device_get_compiler(device);
   mtl_library *library = kk_device_get_library(
      device, compiler, code, kk_msl_math_mode(code),
      MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
   if (library == NULL)
      return NULL;

   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, entrypoint_name);
   uint64_t t0 = kk_stat_time_begin();
   mtl_compute_pipeline_state *pipeline =
      mtl_new_compute_pipeline_state(compiler, function, local_size_threads);
   kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
   mtl_release(function);
   mtl_release(library);
   return pipeline;
}

/* Direct AIR: the pipeline from the shader's AIR, NULL when Metal rejects
 * it (the caller falls back to MSL) */
static mtl_compute_pipeline_state *
kk_compile_compute_air(struct kk_device *device,
                       const struct msl_compile_data *data,
                       uint32_t local_size_threads)
{
   mtl_compiler *compiler = kk_device_get_compiler(device);
   mtl_library *library =
      kk_device_get_air_library(device, data->air, data->air_size);
   if (library == NULL) {
#ifdef KK_DIAG
      kk_diag_reject_identity(data->air, data->air_size, data->diag_hash, data->diag_stage);
#endif
      kk_air_note_reject("library", 0);
      return NULL;
   }
   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, data->entrypoint_name);
   uint64_t t0 = kk_stat_time_begin();
   mtl_compute_pipeline_state *pipeline =
      mtl_new_compute_pipeline_state(compiler, function, local_size_threads);
   kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
   mtl_release(function);
   mtl_release(library);
   /* MESA_KK_AIR_FORCE_REJECT=1 (test of the MSL fallback): as if Metal had
    * rejected every compute pipeline state made from AIR */
   if (kk_device_physical(device)->air_force_reject && pipeline) {
      mtl_release(pipeline);
      pipeline = NULL;
   }
#ifdef KK_DIAG
   if (pipeline == NULL)
      kk_diag_reject_identity(data->air, data->air_size, data->diag_hash, data->diag_stage);
#endif
   if (pipeline == NULL)
      kk_air_note_reject("pipeline state", 0);
   return pipeline;
}

/* The result of a pipeline Metal gave no pipeline state for, by the reason the
 * compile of this thread ran into (since mtl_compile_interrupted_reset). Only
 * the first is an answer about the shader; the other two may work later. Not
 * all are in Vulkan's list for pipeline creation: the emulator is the only
 * client and names them (pipeline_helper.h, BuildFailureText). */
static VkResult
kk_compile_failure(void)
{
   /* MESA_KK_COMPILE_DEADLINE_S */
   if (mtl_compile_timed_out()) {
      kk_stat_inc(KK_STAT_PIPE_FAIL_GIVEN_UP);
      return VK_ERROR_UNKNOWN;
   }
   /* MTLCompilerService went away under every attempt */
   if (mtl_compile_interrupted()) {
      kk_stat_inc(KK_STAT_PIPE_FAIL_SERVICE_LOST);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   kk_stat_inc(KK_STAT_PIPE_FAIL_REJECTED);
   return VK_ERROR_INVALID_SHADER_NV;
}

static VkResult
kk_compile_compute_pipeline(struct kk_device *device,
                            struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe)
{
   mtl_compile_interrupted_reset();
   if (data->air && kk_device_physical(device)->air_compute &&
       !kk_device_air_is_rejected(device, data->air, data->air_size)) {
      mtl_compute_pipeline_state *air =
         kk_compile_compute_air(device, data, local_size_threads);
      if (air) {
         kk_msl_lazy_free(data);
         *pipe = air;
         return VK_SUCCESS;
      }
      /* Given up at the deadline: no MSL attempt (it would take as long),
       * and not a rejection */
      if (mtl_compile_timed_out())
         return kk_compile_failure();
      /* Not again: recorded for later processes (the shader cache keeps the
       * AIR), and a shader serialized from here on carries only MSL. Not
       * when the compiler service was lost under it. */
      if (!mtl_compile_interrupted())
         kk_device_air_mark_rejected(device, data->air, data->air_size);
   }
   /* The AIR stays (serialized for later sessions) when only the service
    * was lost under it */
   if (data->air && !mtl_compile_interrupted()) {
      free(data->air);
      data->air = NULL;
      data->air_size = 0;
   }
   /* MESA_KK_AIR_LAZY_MSL: the MSL is due now */
   if (data->lazy) {
      struct kk_msl_lazy *lazy = data->lazy;
      data->lazy = NULL;
      kk_msl_from_nir(lazy->nir, &lazy->options, lazy->fast_math, data);
      ralloc_free(lazy->nir);
      free(lazy);
   }
   /* A cached shader that carried only AIR: the caller's deserialization
    * fails and the shader is compiled again, from MSL this time */
   if (data->code == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_compute_pipeline_state *pipeline = kk_compile_compute_msl(
      device, data->code, data->entrypoint_name, local_size_threads);

   /* The HMMA helpers are noinline functions (nir_to_msl.c). Should a Metal
    * compiler reject that, retry once with them inlinable. */
   static const char noinline[] = "__attribute__((noinline))";
   if (pipeline == NULL && !mtl_compile_timed_out() &&
       strstr(data->code, noinline)) {
      char *code = strdup(data->code);
      if (code == NULL)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      for (char *p = strstr(code, noinline); p; p = strstr(p, noinline))
         memset(p, ' ', sizeof(noinline) - 1);
      mesa_logw("kk: compute pipeline failed to build, retrying without noinline");
      pipeline = kk_compile_compute_msl(device, code, data->entrypoint_name,
                                        local_size_threads);
      free(code);
   }

   if (pipeline == NULL)
      return kk_compile_failure();

   *pipe = pipeline;

   return VK_SUCCESS;
}

static mtl_depth_stencil_state *
kk_compile_ds_state(struct kk_device *device, struct kk_shader_info *info)
{
   mtl_stencil_descriptor *front = NULL;
   mtl_stencil_descriptor *back = NULL;
   mtl_depth_stencil_descriptor *descriptor =
      mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_write_enabled(
      descriptor, info->vs.has_depth_write);
   mtl_depth_stencil_descriptor_set_depth_compare_function(
      descriptor, info->vs.depth_compare_op);

   if (info->vs.has_stencil_test) {
      back = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         back, info->vs.stencil_back.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         back, info->vs.stencil_back.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         back, info->vs.stencil_back.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         back, info->vs.stencil_back.compare);
      mtl_stencil_descriptor_set_read_mask(back,
                                           info->vs.stencil_back.compare_mask);
      mtl_stencil_descriptor_set_write_mask(back,
                                            info->vs.stencil_back.write_mask);
      mtl_depth_stencil_descriptor_set_back_face_stencil(descriptor, back);

      front = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         front, info->vs.stencil_front.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         front, info->vs.stencil_front.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         front, info->vs.stencil_front.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         front, info->vs.stencil_front.compare);
      mtl_stencil_descriptor_set_read_mask(front,
                                           info->vs.stencil_front.compare_mask);
      mtl_stencil_descriptor_set_write_mask(front,
                                            info->vs.stencil_front.write_mask);
      mtl_depth_stencil_descriptor_set_front_face_stencil(descriptor, front);
   }

   mtl_depth_stencil_state *state =
      mtl_new_depth_stencil_state(device->mtl_handle, descriptor);

   if (front)
      mtl_release(front);
   if (back)
      mtl_release(back);
   mtl_release(descriptor);

   return state;
}

static void
kk_gather_ds_info(const struct vk_depth_stencil_state *ds, bool has_depth,
                  bool has_stencil, struct kk_shader_info *info)
{
   /* Depth */
   if (has_depth && ds->depth.test_enable) {
      info->vs.has_depth_write = ds->depth.write_enable;
      info->vs.depth_compare_op = ds->depth.compare_op;
   } else {
      info->vs.has_depth_write = false;
      info->vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }

   /* Stencil */
   info->vs.has_stencil_test = has_stencil && ds->stencil.test_enable;
   if (info->vs.has_stencil_test) {
      info->vs.stencil_back.depth_fail = ds->stencil.back.op.depth_fail;
      info->vs.stencil_back.fail = ds->stencil.back.op.fail;
      info->vs.stencil_back.pass = ds->stencil.back.op.pass;
      info->vs.stencil_back.compare = ds->stencil.back.op.compare;
      info->vs.stencil_back.compare_mask = ds->stencil.back.compare_mask;
      info->vs.stencil_back.write_mask = ds->stencil.back.write_mask;

      info->vs.stencil_front.depth_fail = ds->stencil.front.op.depth_fail;
      info->vs.stencil_front.fail = ds->stencil.front.op.fail;
      info->vs.stencil_front.pass = ds->stencil.front.op.pass;
      info->vs.stencil_front.compare = ds->stencil.front.op.compare;
      info->vs.stencil_front.compare_mask = ds->stencil.front.compare_mask;
      info->vs.stencil_front.write_mask = ds->stencil.front.write_mask;
   }
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil)
{
   struct kk_shader_info info = {};
   kk_gather_ds_info(ds, has_depth, has_stencil, &info);
   return kk_compile_ds_state(device, &info);
}

static void
kk_msl_copy(struct msl_compile_data *dst, const struct msl_compile_data *src)
{
   dst->code = src->code ? ralloc_strdup(NULL, src->code) : NULL;
   dst->entrypoint_name = ralloc_strdup(NULL, src->entrypoint_name);
#ifdef KK_DIAG
   dst->diag_hash = src->diag_hash;
   dst->diag_stage = src->diag_stage;
#endif
   /* Direct AIR: the stage's AIR goes along (a failed copy only means
    * this stage compiles from MSL) */
   if (src->air && (dst->air = malloc(src->air_size)) != NULL) {
      memcpy(dst->air, src->air, src->air_size);
      dst->air_size = src->air_size;
      if (src->air_stub && (dst->air_stub = malloc(src->air_stub_size)) != NULL) {
         memcpy(dst->air_stub, src->air_stub, src->air_stub_size);
         dst->air_stub_size = src->air_stub_size;
      }
   }
}

static_assert(offsetof(struct kk_root_descriptor_table, draw.attrib_fetch) == MSL_ROOT_ATTRIB_FETCH,
              "root table offset known to the compiler");
static_assert(KK_VBO_FETCH_INSTANCED == MSL_ATTRIB_FETCH_INSTANCED, "fetch word bit known to the compiler");

/* Which vertex of a primitive the flat inputs of fs may come from (enum
 * kk_flat_vary), for the pipeline info of vs, which feeds it directly */
static void
kk_link_flat_vary(struct kk_shader_info *info, const struct msl_flat_vary *vary,
                  const struct kk_shader_info *fs)
{
   info->vs.flat_vary = KK_FLAT_VARY_UNKNOWN;
   info->vs.flat_attribs = 0u;
   if (!vary->known || fs->fs.flat_unknown ||
       (fs->fs.flat_vars & ~vary->written))
      return;
   if (fs->fs.flat_vars & vary->per_vertex) {
      info->vs.flat_vary = KK_FLAT_VARY_VERTEX;
      return;
   }
   info->vs.flat_vary = KK_FLAT_VARY_ATTRIBS;
   u_foreach_bit(i, fs->fs.flat_vars)
      info->vs.flat_attribs |= vary->attribs[i];
}

/* Copies all msl shader data to the vertex and gathers information for pipeline
 * compilation. */
static void
gather_graphics_pipeline_create_info(
   const struct vk_graphics_pipeline_state *state, struct kk_shader **shaders,
   uint32_t shader_count)
{
   assert(state && shader_count >= 2 &&
          "state, vertex and fragment shaders are a must");
   struct kk_shader *vs = shaders[0];
   struct kk_shader_info *info = &vs->info;

   /* Render pass data */
   const struct vk_render_pass_state *rp = state->rp;
   bool has_depth = rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   bool has_stencil = rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   {
      info->vs.color_attachment_count = rp->color_attachment_count;
      for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         info->vs.rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
      }
      for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         VkFormat format = state->rp->color_attachment_formats[i];
         info->vs.rt_formats[logical_index] =
            format == VK_FORMAT_UNDEFINED
               ? MTL_PIXEL_FORMAT_INVALID
               : vk_format_to_mtl_pixel_format(format);
      }
      info->vs.d_format =
         has_depth ? vk_format_to_mtl_pixel_format(rp->depth_attachment_format)
                   : MTL_PIXEL_FORMAT_INVALID;
      info->vs.s_format =
         has_stencil
            ? vk_format_to_mtl_pixel_format(rp->stencil_attachment_format)
            : MTL_PIXEL_FORMAT_INVALID;

      info->vs.view_mask = state->mv->view_mask;
   }

   info->vs.has_ms = state->ms != NULL;
   info->vs.sample_count = 1u;
   if (info->vs.has_ms) {
      const struct vk_multisample_state *ms = state->ms;
      info->vs.sample_count = ms->rasterization_samples;
   }

   /* We need to store all other stage sources in the vertex too otherwise we
    * won't be able to create the whole pipeline correctly. */
   struct kk_shader *gs = NULL;
   for (uint32_t i = 1; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      mesa_shader_stage stage = s->info.stage;
      kk_msl_copy(&vs->msl_data[stage], &s->msl_data[stage]);

      info->vs.additional_stages_bits |= BITFIELD_BIT(stage);

      if (s->info.stage == MESA_SHADER_TESS_CTRL)
         info->vs.tess_local_thread_size = s->info.tess.tcs_output_patch_size;

      if (s->info.stage == MESA_SHADER_FRAGMENT) {
         info->vs.flat_last = s->info.fs.flat_last;
         if (info->vs.flat_last == KK_FLAT_LAST_VARIANT)
            kk_msl_copy(&vs->fs_flat_last, &s->fs_flat_last);
         /* Not with a tessellator, GS or mesh shader in between */
         if (vs->info.stage == MESA_SHADER_VERTEX && shader_count == 2)
            kk_link_flat_vary(info, &vs->flat_vary, &s->info);
      }

      if (s->info.stage == MESA_SHADER_GEOMETRY) {
         kk_msl_copy(&vs->gs_main, &s->gs_main);
         gs = s;
      }

      if (s->info.stage == MESA_SHADER_MESH) {
         memcpy(info->mesh.mesh_size, s->info.mesh.mesh_size,
                sizeof(info->mesh.mesh_size));
         info->mesh.prim = s->info.mesh.prim;
         info->mesh.payload_size =
            MAX2(info->mesh.payload_size, s->info.mesh.payload_size);
      }
   }

   /* Mesh pipelines have no input assembly: the class of the mesh shader's
    * output primitive */
   if (mesa_shader_stage_is_mesh(vs->info.stage)) {
      info->vs.topology =
         info->mesh.prim == MESA_PRIM_POINTS  ? MTL_PRIMITIVE_TOPOLOGY_CLASS_POINT
         : info->mesh.prim == MESA_PRIM_LINES ? MTL_PRIMITIVE_TOPOLOGY_CLASS_LINE
                                              : MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE;
      return;
   }

   uint8_t topology = state->ia->primitive_topology;
   if (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_TESS_CTRL)) {
      /* TODO_KOSMICKRISP Hackity hack */
      struct kk_shader *tesc = shaders[1];
      struct kk_shader *tese = shaders[2];

      struct kk_tess_info info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (info.points) {
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      } else if (info.mode == TESS_PRIMITIVE_ISOLINES) {
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      } else {
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      }
   }

   if (gs) {
      /* Only the topology class matters here */
      enum mesa_prim prim = u_reduced_prim(gs->info.gs.mode);
      if (prim == MESA_PRIM_POINTS)
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      else if (prim == MESA_PRIM_LINES)
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      else
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }

   info->vs.topology =
      vk_primitive_topology_to_mtl_primitive_topology_class(topology);
}

static mtl_library *
kk_get_fast_library(struct kk_device *device, mtl_compiler *compiler,
                    const char *msl)
{
   return kk_device_get_library(device, compiler, msl, kk_msl_math_mode(msl),
                                MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
}

/* A library of one pipeline compiled on a GCD worker while the creating
 * thread compiles the other stages, so a pipeline waits for its slowest
 * library instead of their sum. Whoever claims the job first compiles it:
 * the worker, or the creating thread once it needs the library and no worker
 * has started, which keeps library cache hits from waiting for a worker.
 * Both hold a reference, the last one frees the job. The library compiles
 * through kk_device_get_library like any other, its compile admission
 * applies per library. */
struct kk_library_job {
   struct kk_device *dev;
   const char *msl;
   mtl_library *library;
   /* Why a worker's compile gave no library (kk_compile_failure) */
   bool interrupted, timed_out;
   /* mtl_compile_stop_mark of the creating thread */
   const uint64_t *stop_mark;
   /* MESA_KK_PIPELINE_LOG recording of a worker compile, merged into the
    * creating thread's by kk_library_job_finish */
   bool record;
   struct kk_pipe_log log;
   uint32_t claimed;
   uint32_t refs;
   struct util_queue_fence done;
};

static void
kk_library_job_unref(struct kk_library_job *job)
{
   if (p_atomic_dec_zero(&job->refs)) {
      util_queue_fence_destroy(&job->done);
      free(job);
   }
}

/* Library jobs queued or running on GCD workers, process-wide. A worker
 * blocks while its library waits for a compile slot or compiles, so with
 * many pipeline threads unbounded jobs would park dozens of GCD threads
 * behind the few compile slots. Past the bound the creating thread compiles
 * its libraries itself, as without parallel compiles. */
#define KK_MAX_LIBRARY_JOBS 4u
static uint32_t kk_library_jobs;

static void
kk_library_job_run(void *data)
{
   struct kk_library_job *job = data;
   if (p_atomic_cmpxchg(&job->claimed, 0u, 1u) == 0u) {
      kk_pipe_cur = job->record ? &job->log : NULL;
      mtl_compile_interrupted_reset();
      mtl_compile_set_stop_mark(job->stop_mark);
      job->library = kk_get_fast_library(
         job->dev, kk_device_get_compiler(job->dev), job->msl);
      mtl_compile_set_stop_mark(NULL);
      job->interrupted = mtl_compile_interrupted();
      job->timed_out = mtl_compile_timed_out();
      kk_pipe_cur = NULL;
      util_queue_fence_signal(&job->done);
   }
   p_atomic_dec(&kk_library_jobs);
   kk_library_job_unref(job);
}

/* NULL when the job cannot start: the caller compiles the library itself */
static struct kk_library_job *
kk_library_job_start(struct kk_device *dev, const char *msl)
{
   if (p_atomic_inc_return(&kk_library_jobs) > KK_MAX_LIBRARY_JOBS) {
      p_atomic_dec(&kk_library_jobs);
      return NULL;
   }

   struct kk_library_job *job = calloc(1, sizeof(*job));
   if (job == NULL) {
      p_atomic_dec(&kk_library_jobs);
      return NULL;
   }

   job->dev = dev;
   job->msl = msl;
   job->record = kk_pipe_log() != NULL;
   job->stop_mark = mtl_compile_stop_mark();
   job->refs = 2u;
   util_queue_fence_init(&job->done);
   util_queue_fence_reset(&job->done);

   dispatch_async_f(dispatch_get_global_queue(qos_class_self(), 0), job,
                    kk_library_job_run);
   return job;
}

/* Waits for a job a worker claimed and merges the worker's recording: the
 * creating thread spent the wait on the library, part of which the worker
 * may have spent waiting for a compile slot */
static mtl_library *
kk_library_job_wait(struct kk_library_job *job)
{
   const uint64_t t0 = kk_pipe_time_begin();
   util_queue_fence_wait(&job->done);
   if (job->library == NULL)
      mtl_compile_note(job->interrupted, job->timed_out);

   struct kk_pipe_log *log = kk_pipe_log();
   if (log && job->record) {
      const uint64_t waited_us = (os_time_get_nano() - t0) / 1000;
      for (uint32_t i = 0; i < KK_PIPE_LIB_COUNT; i++)
         log->libs[i] += job->log.libs[i];
      log->lib_us += waited_us;
      log->slot_us += MIN2(job->log.slot_us, waited_us);
   }
   return job->library;
}

/* Returns the job's library, which the caller must mtl_release(), or NULL on
 * failure. A NULL job compiles msl on the calling thread. */
static mtl_library *
kk_library_job_finish(struct kk_device *dev, struct kk_library_job *job,
                      const char *msl)
{
   if (job == NULL)
      return kk_get_fast_library(dev, kk_device_get_compiler(dev), msl);

   mtl_library *library;
   if (p_atomic_cmpxchg(&job->claimed, 0u, 1u) == 0u) {
      library =
         kk_get_fast_library(dev, kk_device_get_compiler(dev), job->msl);
      util_queue_fence_signal(&job->done);
   } else {
      library = kk_library_job_wait(job);
   }
   kk_library_job_unref(job);
   return library;
}

/* Drops a job whose library is not needed any more: one no worker started
 * is not compiled, a started one is waited for */
static void
kk_library_job_cancel(struct kk_device *dev, struct kk_library_job *job)
{
   if (job == NULL)
      return;

   if (p_atomic_cmpxchg(&job->claimed, 0u, 1u) == 0u) {
      util_queue_fence_signal(&job->done);
   } else {
      mtl_library *library = kk_library_job_wait(job);
      if (library)
         mtl_release(library);
   }
   kk_library_job_unref(job);
}

static mtl_function_descriptor *
kk_new_function(struct kk_device *device, struct kk_library_job *job,
                const struct msl_compile_data *data, mtl_library **library)
{
   *library = kk_library_job_finish(device, job, data->code);
   if (*library == NULL)
      return NULL;
   return mtl_new_library_function_descriptor(*library, data->entrypoint_name);
}

/* Whether a vertex, fragment, mesh or object stage may try its AIR: it has
 * some (direct AIR) and Metal never rejected its library */
static bool
kk_air_stage_ok(struct kk_device *device, const struct msl_compile_data *data)
{
   return data->air && kk_device_physical(device)->air_graphics &&
          !kk_device_air_is_rejected(device, data->air, data->air_size);
}

/* A render or mesh pipeline attempt with AIR stages, recorded in the AIR
 * reject list when Metal rejects the pipeline state: its stages (whether AIR,
 * and the hash of the AIR or MSL), the variant and the pipeline state that
 * shapes it. Only this combination falls back to MSL in later processes. */
struct kk_air_combo {
   uint8_t bytes[4 * (1 + BLAKE3_OUT_LEN) + 128];
   size_t size;
};

static void
kk_air_combo_add(struct kk_air_combo *c, const void *data, size_t size)
{
   if (c->size + size <= sizeof(c->bytes)) {
      memcpy(c->bytes + c->size, data, size);
      c->size += size;
   }
}

static void
kk_air_combo_init(struct kk_air_combo *c, const struct kk_shader_info *info,
                  uint8_t variant)
{
   c->size = 0;
   kk_air_combo_add(c, "kk-air-pso", 10);
   kk_air_combo_add(c, &variant, 1);
   kk_air_combo_add(c, info->vs.rt_formats, sizeof(info->vs.rt_formats));
   kk_air_combo_add(c, &info->vs.topology, sizeof(info->vs.topology));
   kk_air_combo_add(c, &info->vs.view_mask, sizeof(info->vs.view_mask));
   const uint8_t ms = info->vs.has_ms;
   kk_air_combo_add(c, &ms, 1);
   kk_air_combo_add(c, &info->vs.sample_count, sizeof(info->vs.sample_count));
   kk_air_combo_add(c, info->mesh.object_size, sizeof(info->mesh.object_size));
   kk_air_combo_add(c, info->mesh.mesh_size, sizeof(info->mesh.mesh_size));
   kk_air_combo_add(c, &info->mesh.payload_size, sizeof(info->mesh.payload_size));
}

static void
kk_air_combo_stage(struct kk_air_combo *c, const struct msl_compile_data *data,
                   bool air)
{
   blake3_hash h;
   if (air)
      _mesa_blake3_compute(data->air, data->air_size, h);
   else
      _mesa_blake3_compute(data->code, data->code ? strlen(data->code) : 0, h);
   const uint8_t a = air;
   kk_air_combo_add(c, &a, 1);
   kk_air_combo_add(c, h, sizeof(h));
}

/* Direct AIR: the AIR library of a vertex or fragment stage, NULL when
 * the stage has no AIR (declined, or AIR off) or Metal rejected it before;
 * the caller then compiles the MSL. A library Metal rejects is recorded. */
static mtl_library *
kk_air_stage_library(struct kk_device *device,
                     const struct msl_compile_data *data)
{
   if (!kk_air_stage_ok(device, data))
      return NULL;
   mtl_library *library =
      kk_device_get_air_library(device, data->air, data->air_size);
   if (library == NULL) {
      kk_device_air_mark_rejected(device, data->air, data->air_size);
#ifdef KK_DIAG
      kk_diag_reject_identity(data->air, data->air_size, data->diag_hash, data->diag_stage);
#endif
      kk_air_note_reject("library", 0);
   }
   return library;
}

/* MESA_KK_PSO_HALVES: the function of a stage's AIR stub in a library of its
 * own (the caller releases both), NULL without a stub. Not cached: loading
 * a metallib takes microseconds. */
static mtl_function_descriptor *
kk_air_stub_function(struct kk_device *device,
                     const struct msl_compile_data *data,
                     mtl_library **library)
{
   *library = NULL;
   if (data->air_stub == NULL)
      return NULL;
   void *copy = malloc(data->air_stub_size);
   if (copy == NULL)
      return NULL;
   memcpy(copy, data->air_stub, data->air_stub_size);
   /* Takes copy */
   *library =
      mtl_new_library_with_data(device->mtl_handle, copy, data->air_stub_size);
   if (*library == NULL)
      return NULL;
   mtl_function_descriptor *fn =
      mtl_new_library_function_descriptor(*library, data->entrypoint_name);
   if (fn == NULL) {
      mtl_release(*library);
      *library = NULL;
   }
   return fn;
}

/* Metal rejected a render pipeline with AIR stages: the stage comes from
 * its MSL for this pipeline (one retry). Not recorded: the culprit may be
 * the pairing, and the stage works in other pipelines. */
static void
kk_air_stage_to_msl(struct kk_device *device,
                    const struct msl_compile_data *data,
                    mtl_library **library, mtl_function_descriptor **fn)
{
   mtl_release(*fn);
   mtl_release(*library);
   *fn = NULL;
   *library = kk_get_fast_library(device, kk_device_get_compiler(device),
                                  data->code);
   if (*library)
      *fn = mtl_new_library_function_descriptor(*library, data->entrypoint_name);
}

/* Task (object), mesh and fragment shader in a Metal mesh render pipeline.
 * The first stage holds it like a vertex shader holds a render pipeline. */
static VkResult
kk_compile_mesh_pipeline(struct kk_device *device, struct kk_shader *first)
{
   mtl_compile_interrupted_reset();
   struct kk_pipeline_handles *pipe = &first->pipeline;
   const struct kk_shader_info *info = &first->info;
   mtl_compiler *compiler = kk_device_get_compiler(device);
   mtl_library *libs[3] = {NULL};
   mtl_function_descriptor *fns[3] = {NULL};
   VkResult result = VK_SUCCESS;

   const mesa_shader_stage stages[3] = {MESA_SHADER_TASK, MESA_SHADER_MESH,
                                        MESA_SHADER_FRAGMENT};
   const bool has_task = info->stage == MESA_SHADER_TASK;
   /* Stages with AIR (direct AIR) load at once, unless Metal rejected
    * this combination before */
   bool try_air[3] = {false};
   struct kk_air_combo combo;
   for (uint32_t i = has_task ? 0 : 1; i < 3; i++)
      try_air[i] = kk_air_stage_ok(device, &first->msl_data[stages[i]]);
   if (try_air[0] || try_air[1] || try_air[2]) {
      kk_air_combo_init(&combo, info, 2);
      for (uint32_t i = has_task ? 0 : 1; i < 3; i++)
         kk_air_combo_stage(&combo, &first->msl_data[stages[i]], try_air[i]);
      if (kk_device_air_is_rejected(device, combo.bytes, combo.size))
         try_air[0] = try_air[1] = try_air[2] = false;
   }
   bool is_air[3] = {false};
   for (uint32_t i = has_task ? 0 : 1; i < 3; i++) {
      const struct msl_compile_data *d = &first->msl_data[stages[i]];
      libs[i] = try_air[i] ? kk_air_stage_library(device, d) : NULL;
      is_air[i] = libs[i] != NULL;
      if (is_air[i])
         fns[i] = mtl_new_library_function_descriptor(libs[i], d->entrypoint_name);
   }
   const bool any_air = is_air[0] || is_air[1] || is_air[2];

   /* The first MSL stage compiles on this thread, the others in parallel */
   struct kk_library_job *jobs[3] = {NULL};
   bool first_msl = true;
   for (uint32_t i = has_task ? 0 : 1; i < 3; i++) {
      if (is_air[i])
         continue;
      if (!first_msl)
         jobs[i] = kk_library_job_start(device, first->msl_data[stages[i]].code);
      first_msl = false;
   }

   for (uint32_t i = has_task ? 0 : 1; i < 3; i++) {
      if (is_air[i])
         continue;
      fns[i] = kk_new_function(device, jobs[i], &first->msl_data[stages[i]],
                               &libs[i]);
      jobs[i] = NULL;
      if (fns[i] == NULL) {
         result = kk_compile_failure();
         for (uint32_t j = i + 1; j < 3; j++)
            kk_library_job_cancel(device, jobs[j]);
         goto out;
      }
   }

   mtl_render_pipeline_descriptor *desc =
      mtl_new_mesh_render_pipeline_descriptor();
   mtl_mesh_render_pipeline_descriptor_set_shaders(desc, fns[0], fns[1],
                                                   fns[2]);
   /* The object function always takes a payload argument */
   uint32_t payload_length = align(info->mesh.payload_size, 16u);
   if (info->stage == MESA_SHADER_TASK)
      payload_length = MAX2(payload_length, 16u);
   const uint16_t *object = info->mesh.object_size;
   const uint16_t *mesh = info->mesh.mesh_size;
   mtl_mesh_render_pipeline_descriptor_set_threads(
      desc, object[0] * object[1] * object[2], mesh[0] * mesh[1] * mesh[2],
      payload_length);

   for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (info->mesh.parent)
         mtl_render_pipeline_descriptor_set_color_attachment_unspecialized(desc,
                                                                           i);
      else if (info->vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         mtl_render_pipeline_descriptor_set_color_attachment_format(
            desc, i, info->vs.rt_formats[i]);
   }

   if (info->vs.has_ms)
      mtl_render_pipeline_descriptor_set_raster_sample_count(
         desc, info->vs.sample_count);

   uint64_t t0 = kk_stat_time_begin();
   pipe->gfx.render = mtl_new_render_pipeline(compiler, desc);
   kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
   /* No MSL attempt after one given up at the deadline: it would take as
    * long */
   if (pipe->gfx.render == NULL && any_air && !mtl_compile_timed_out()) {
#ifdef KK_DIAG
      kk_diag_reject_identity(first->msl_data[MESA_SHADER_MESH].air,
                              first->msl_data[MESA_SHADER_MESH].air_size,
                              first->msl_data[MESA_SHADER_MESH].diag_hash,
                              first->msl_data[MESA_SHADER_MESH].diag_stage);
#endif
      kk_air_note_reject("mesh pipeline state", 0);
      kk_air_combo_init(&combo, info, 2);
      for (uint32_t i = has_task ? 0 : 1; i < 3; i++)
         kk_air_combo_stage(&combo, &first->msl_data[stages[i]], is_air[i]);
      bool ok = true;
      for (uint32_t i = 0; i < 3; i++) {
         if (is_air[i]) {
            kk_air_stage_to_msl(device, &first->msl_data[stages[i]], &libs[i],
                                  &fns[i]);
            ok &= fns[i] != NULL;
         }
      }
      if (ok) {
         mtl_mesh_render_pipeline_descriptor_set_shaders(desc, fns[0], fns[1],
                                                         fns[2]);
         t0 = kk_stat_time_begin();
         pipe->gfx.render = mtl_new_render_pipeline(compiler, desc);
         kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
      }
      /* Recorded only when MSL works: else the failure was not AIR's (nor
       * when the compiler service was lost under the AIR attempt) */
      if (pipe->gfx.render && !mtl_compile_interrupted())
         kk_device_air_mark_rejected(device, combo.bytes, combo.size);
   }
   if (pipe->gfx.render == NULL)
      result = kk_compile_failure();
   else if (info->mesh.parent) {
      pipe->gfx.children = calloc(1, sizeof(*pipe->gfx.children));
      if (pipe->gfx.children == NULL)
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      else
         simple_mtx_init(&pipe->gfx.children->lock, mtx_plain);
   }

   mtl_release(desc);
out:
   for (uint32_t i = 0; i < 3; i++) {
      if (fns[i])
         mtl_release(fns[i]);
      if (libs[i])
         mtl_release(libs[i]);
   }
   return result;
}

/* A render pipeline descriptor with everything but the functions */
static mtl_render_pipeline_descriptor *
kk_new_render_descriptor(const struct kk_shader_info *info)
{
   mtl_render_pipeline_descriptor *descriptor =
      mtl_new_render_pipeline_descriptor();

   /* Layered rendering in Metal requires setting primitive topology class */
   mtl_render_pipeline_descriptor_set_input_primitive_topology(
      descriptor, info->vs.topology);

   /* If color attachments are reordered there might be unused / invalid gaps
    * in the array so need to check them all, not just first
    * color_attachment_count entries.
    */
   for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (info->vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         mtl_render_pipeline_descriptor_set_color_attachment_format(
            descriptor, i, info->vs.rt_formats[i]);
   }

   if (info->vs.view_mask) {
      uint32_t max_amplification = util_bitcount(info->vs.view_mask);
      mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
         descriptor, max_amplification);
   }

   if (info->vs.has_ms) {
      mtl_render_pipeline_descriptor_set_raster_sample_count(
         descriptor, info->vs.sample_count);
   }

   return descriptor;
}

static VkResult
kk_compile_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   mtl_compile_interrupted_reset();
   if (mesa_shader_stage_is_mesh(vs->info.stage))
      return kk_compile_mesh_pipeline(device, vs);

   VkResult result = VK_SUCCESS;
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   mesa_shader_stage vs_stage = MESA_SHADER_VERTEX;

   /* The fragment libraries compile in parallel with all other stages; AIR
    * ones (direct AIR) load at once */
   const struct msl_compile_data *fs_data = &vs->msl_data[MESA_SHADER_FRAGMENT];
   const bool has_flat = vs->info.vs.flat_last == KK_FLAT_LAST_VARIANT;
   /* Only a plain vertex stage as AIR: the rasterization vertex shader of a
    * tessellation or geometry pipeline stays MSL */
   const bool plain_vs = util_bitcount(vs->info.vs.additional_stages_bits) == 1;
   /* The stage rasterizing with the fragment shader (the pre-render loop
    * below ends on it): the one the combination keys name */
   mesa_shader_stage raster_stage = MESA_SHADER_VERTEX;
   {
      uint32_t bits = vs->info.vs.additional_stages_bits;
      for (uint32_t i = 0; i + 1 < (uint32_t)util_bitcount(vs->info.vs.additional_stages_bits); i++)
         raster_stage = u_bit_scan(&bits);
   }
   const struct msl_compile_data *vsd = &vs->msl_data[raster_stage];
   bool vs_try = plain_vs && kk_air_stage_ok(device, vsd);
   bool fs_try = kk_air_stage_ok(device, fs_data);
   bool flat_try = has_flat && kk_air_stage_ok(device, &vs->fs_flat_last);
   /* Combinations Metal rejected before go MSL right away */
   struct kk_air_combo combo;
   if (vs_try || fs_try) {
      kk_air_combo_init(&combo, &vs->info, 0);
      kk_air_combo_stage(&combo, vsd, vs_try);
      kk_air_combo_stage(&combo, fs_data, fs_try);
      if (kk_device_air_is_rejected(device, combo.bytes, combo.size))
         vs_try = fs_try = false;
   }
   /* The flat-last variant: its fragment shader, then (with that one as
    * MSL) its vertex shader drop to MSL when the combination was rejected */
   bool flat_vs_msl = false;
   if (has_flat && (vs_try || flat_try)) {
      kk_air_combo_init(&combo, &vs->info, 1);
      kk_air_combo_stage(&combo, vsd, vs_try);
      kk_air_combo_stage(&combo, &vs->fs_flat_last, flat_try);
      if (kk_device_air_is_rejected(device, combo.bytes, combo.size))
         flat_try = false;
   }
   if (vs_try && has_flat && !flat_try) {
      kk_air_combo_init(&combo, &vs->info, 1);
      kk_air_combo_stage(&combo, vsd, true);
      kk_air_combo_stage(&combo, &vs->fs_flat_last, false);
      flat_vs_msl = kk_device_air_is_rejected(device, combo.bytes, combo.size);
   }
   mtl_library *fs_air = fs_try ? kk_air_stage_library(device, fs_data) : NULL;
   mtl_library *flat_air =
      flat_try ? kk_air_stage_library(device, &vs->fs_flat_last) : NULL;
   struct kk_library_job *fs_job =
      fs_air ? NULL : kk_library_job_start(device, fs_data->code);
   struct kk_library_job *flat_job =
      has_flat && !flat_air
         ? kk_library_job_start(device, vs->fs_flat_last.code)
         : NULL;

   /* When tessellation or geometry shaders are present, the pair that will be
    * used for the Metal render pipeline will be the fragment shader and the
    * previous stage. This means that any shader before that needs to be a
    * compute pipeline to be launched before the render pipeline. */
   uint32_t stages_bits = vs->info.vs.additional_stages_bits;
   pipe->gfx.pre_render_count = util_bitcount(stages_bits) - 1u;
   for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
      uint32_t local_thread_size = vs_stage == MESA_SHADER_TESS_CTRL
                                      ? vs->info.vs.tess_local_thread_size
                                      : KK_POLY_WG_SIZE;
      result = kk_compile_compute_pipeline(device, &vs->msl_data[vs_stage],
                                           local_thread_size,
                                           &pipe->gfx.pre_render[i]);

      if (result != VK_SUCCESS)
         goto cancel_fs;
      vs_stage = u_bit_scan(&stages_bits);
   }

   /* The GS compute pass is the last pre-render pipeline, its rasterization VS
    * pairs with the FS. */
   if (vs->info.vs.additional_stages_bits &
       BITFIELD_BIT(MESA_SHADER_GEOMETRY)) {
      result = kk_compile_compute_pipeline(
         device, &vs->gs_main, KK_POLY_WG_SIZE,
         &pipe->gfx.pre_render[pipe->gfx.pre_render_count++]);
      if (result != VK_SUCCESS)
         goto cancel_fs;
   }

   mtl_compiler *compiler = kk_device_get_compiler(device);
   const struct msl_compile_data *vs_data = &vs->msl_data[vs_stage];
   mtl_library *vertex_library =
      vs_try && vs_stage == MESA_SHADER_VERTEX
         ? kk_air_stage_library(device, vs_data)
         : NULL;
   const bool vs_is_air = vertex_library != NULL;
   if (vertex_library == NULL)
      vertex_library = kk_get_fast_library(device, compiler, vs_data->code);
   if (vertex_library == NULL) {
      result = kk_compile_failure();
      goto cancel_fs;
   }

   mtl_function_descriptor *vertex_function =
      mtl_new_library_function_descriptor(vertex_library,
                                          vs_data->entrypoint_name);

   const bool fs_is_air = fs_air != NULL;
   mtl_library *fragment_library =
      fs_air ? fs_air : kk_library_job_finish(device, fs_job, fs_data->code);
   fs_air = NULL;
   fs_job = NULL;
   if (fragment_library == NULL) {
      result = kk_compile_failure();
      goto destroy_vertex;
   }
   mtl_function_descriptor *fragment_function =
      mtl_new_library_function_descriptor(fragment_library,
                                          fs_data->entrypoint_name);

   mtl_render_pipeline_descriptor *pipeline_descriptor =
      kk_new_render_descriptor(&vs->info);
   mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                    vertex_function);
   mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                      fragment_function);

   /* MESA_KK_PSO_HALVES: both stages AIR with stubs. Only for this pipeline
    * state: the flat-last variant has another fragment shader, a retry MSL
    * stages. */
   mtl_library *vs_stub_library = NULL, *fs_stub_library = NULL;
   mtl_function_descriptor *vs_stub = NULL, *fs_stub = NULL;
   if (vs_is_air && fs_is_air) {
      vs_stub = kk_air_stub_function(device, vs_data, &vs_stub_library);
      if (vs_stub)
         fs_stub = kk_air_stub_function(device, fs_data, &fs_stub_library);
      if (fs_stub)
         mtl_render_pipeline_descriptor_set_stage_stubs(pipeline_descriptor,
                                                        vs_stub, fs_stub);
   }

   uint64_t t0 = kk_stat_time_begin();
   /* Its own AIR attempt: losses of the pre-render compute pipelines are
    * not its */
   mtl_compile_interrupted_reset();
   pipe->gfx.render = mtl_new_render_pipeline(compiler, pipeline_descriptor);
   kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
   if (fs_stub)
      mtl_render_pipeline_descriptor_set_stage_stubs(pipeline_descriptor, NULL,
                                                     NULL);
   if (vs_stub)
      mtl_release(vs_stub);
   if (fs_stub)
      mtl_release(fs_stub);
   if (vs_stub_library)
      mtl_release(vs_stub_library);
   if (fs_stub_library)
      mtl_release(fs_stub_library);
   /* The vertex shader the descriptor holds is AIR (until a retry) */
   bool vs_air_now = vs_is_air;
   /* No MSL attempt after one given up at the deadline */
   if (pipe->gfx.render == NULL && (vs_is_air || fs_is_air) &&
       !mtl_compile_timed_out()) {
#ifdef KK_DIAG
      kk_diag_reject_identity(vsd->air, vsd->air_size, vsd->diag_hash, vsd->diag_stage);
#endif
      kk_air_note_reject("render pipeline state", 0);
      kk_air_combo_init(&combo, &vs->info, 0);
      kk_air_combo_stage(&combo, vsd, vs_is_air);
      kk_air_combo_stage(&combo, fs_data, fs_is_air);
      vs_air_now = false;
      if (vs_is_air) {
         kk_air_stage_to_msl(device, vs_data, &vertex_library,
                               &vertex_function);
         mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                          vertex_function);
      }
      if (fs_is_air) {
         kk_air_stage_to_msl(device, fs_data, &fragment_library,
                               &fragment_function);
         mtl_render_pipeline_descriptor_set_fragment_shader(
            pipeline_descriptor, fragment_function);
      }
      if (vertex_function && fragment_function) {
         t0 = kk_stat_time_begin();
         pipe->gfx.render =
            mtl_new_render_pipeline(compiler, pipeline_descriptor);
         kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
      }
      /* Recorded only when MSL works: else the failure was not AIR's (nor
       * when the compiler service was lost under the AIR attempt) */
      if (pipe->gfx.render && !mtl_compile_interrupted())
         kk_device_air_mark_rejected(device, combo.bytes, combo.size);
   }
   if (pipe->gfx.render == NULL)
      result = kk_compile_failure();

   if (result == VK_SUCCESS && has_flat) {
      const bool flat_is_air = flat_air != NULL;
      mtl_library *flat_library =
         flat_air ? flat_air
                  : kk_library_job_finish(device, flat_job, vs->fs_flat_last.code);
      flat_air = NULL;
      flat_job = NULL;
      /* The variant's own MSL vertex shader, when its AIR one must not be
       * used here (the main pipeline keeps the AIR one) */
      mtl_library *msl_vl = NULL;
      mtl_function_descriptor *msl_vf = NULL;
      bool flat_vs_air = vs_air_now, flat_record = false;
      if (flat_library != NULL) {
         mtl_function_descriptor *flat_function =
            mtl_new_library_function_descriptor(
               flat_library, vs->fs_flat_last.entrypoint_name);
         mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                            flat_function);
         /* Its own AIR attempt: earlier losses are not its */
         mtl_compile_interrupted_reset();
         for (unsigned attempt = 0; attempt < 2; attempt++) {
            if (flat_vs_air && (flat_vs_msl || attempt == 1)) {
               msl_vl = kk_get_fast_library(device, compiler, vs_data->code);
               if (msl_vl)
                  msl_vf = mtl_new_library_function_descriptor(
                     msl_vl, vs_data->entrypoint_name);
               if (!msl_vf)
                  break;
               mtl_render_pipeline_descriptor_set_vertex_shader(
                  pipeline_descriptor, msl_vf);
               flat_vs_air = false;
            }
            if (!flat_function)
               break;
            t0 = kk_stat_time_begin();
            pipe->gfx.render_flat_last =
               mtl_new_render_pipeline(compiler, pipeline_descriptor);
            kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
            /* Given up at the deadline: no MSL attempt (as long again) */
            if (pipe->gfx.render_flat_last != NULL ||
                (!flat_is_air && !flat_vs_air) || attempt == 1 ||
                mtl_compile_timed_out())
               break;
            /* Every AIR stage of this variant from MSL; the combination is
             * recorded */
#ifdef KK_DIAG
            kk_diag_reject_identity(vsd->air, vsd->air_size, vsd->diag_hash, vsd->diag_stage);
#endif
            kk_air_note_reject("render pipeline state", 0);
            kk_air_combo_init(&combo, &vs->info, 1);
            kk_air_combo_stage(&combo, vsd, flat_vs_air);
            kk_air_combo_stage(&combo, &vs->fs_flat_last, flat_is_air);
            flat_record = true;
            if (flat_is_air) {
               kk_air_stage_to_msl(device, &vs->fs_flat_last, &flat_library,
                                   &flat_function);
               if (flat_function)
                  mtl_render_pipeline_descriptor_set_fragment_shader(
                     pipeline_descriptor, flat_function);
            }
         }
         /* Recorded only when MSL works: else the failure was not AIR's */
         if (flat_record && pipe->gfx.render_flat_last &&
             !mtl_compile_interrupted())
            kk_device_air_mark_rejected(device, combo.bytes, combo.size);
         if (msl_vf)
            mtl_release(msl_vf);
         if (msl_vl)
            mtl_release(msl_vl);
         if (flat_function)
            mtl_release(flat_function);
         if (flat_library)
            mtl_release(flat_library);
      }
      if (pipe->gfx.render_flat_last == NULL)
         result = kk_compile_failure();
   }

   mtl_release(pipeline_descriptor);
   if (fragment_function)
      mtl_release(fragment_function);
   if (fragment_library)
      mtl_release(fragment_library);
destroy_vertex:
   if (vertex_function)
      mtl_release(vertex_function);
   if (vertex_library)
      mtl_release(vertex_library);
cancel_fs:
   kk_library_job_cancel(device, fs_job);
   kk_library_job_cancel(device, flat_job);
   if (fs_air)
      mtl_release(fs_air);
   if (flat_air)
      mtl_release(flat_air);

   return result;
}

/* render_fold of a VS: its pipeline with the folded vertex shader. NULL when
 * Metal refuses it or the compile is lost (mtl_compile_interrupted,
 * mtl_compile_timed_out). */
static mtl_render_pipeline_state *
kk_compile_fold_pipeline(struct kk_device *device, const struct kk_shader *vs)
{
   const struct msl_compile_data *fs_data = &vs->msl_data[MESA_SHADER_FRAGMENT];
   mtl_compiler *compiler = kk_device_get_compiler(device);
   mtl_render_pipeline_state *pipeline = NULL;
   mtl_function_descriptor *vs_function = NULL, *fs_function = NULL;

   mtl_library *vs_library =
      kk_get_fast_library(device, compiler, vs->fold_vs.code);
   mtl_library *fs_library = kk_air_stage_library(device, fs_data);
   bool fs_is_air = fs_library != NULL;
   if (!fs_is_air)
      fs_library = kk_get_fast_library(device, compiler, fs_data->code);
   if (vs_library)
      vs_function = mtl_new_library_function_descriptor(
         vs_library, vs->fold_vs.entrypoint_name);
   if (fs_library)
      fs_function = mtl_new_library_function_descriptor(
         fs_library, fs_data->entrypoint_name);

   while (vs_function && fs_function) {
      mtl_render_pipeline_descriptor *descriptor =
         kk_new_render_descriptor(&vs->info);
      mtl_render_pipeline_descriptor_set_vertex_shader(descriptor, vs_function);
      mtl_render_pipeline_descriptor_set_fragment_shader(descriptor,
                                                         fs_function);
      uint64_t t0 = kk_stat_time_begin();
      pipeline = mtl_new_render_pipeline(compiler, descriptor);
      kk_stat_time_end(KK_STAT_PSO_CREATES, KK_STAT_PSO_US, t0);
      mtl_release(descriptor);
      if (pipeline || !fs_is_air || mtl_compile_interrupted() ||
          mtl_compile_timed_out())
         break;
      fs_is_air = false;
      kk_air_stage_to_msl(device, fs_data, &fs_library, &fs_function);
   }

   if (vs_function)
      mtl_release(vs_function);
   if (fs_function)
      mtl_release(fs_function);
   if (vs_library)
      mtl_release(vs_library);
   if (fs_library)
      mtl_release(fs_library);
   return pipeline;
}

/* The background build of a shader's render_fold. Whoever sets claimed first
 * has it: the queue, or the shader's destruction, which waits for a running
 * one. Both hold a reference. */
struct kk_fold_job {
   struct kk_device *dev;
   struct kk_shader *shader;
   uint32_t claimed;
   uint32_t done; /* the shader is not touched any more */
   uint32_t refs;
   /* mtl_compile_set_stop_mark of the build: when its shader's destruction
    * began to wait for it */
   uint64_t stop;
};

/* One build at a time, behind everything a draw waits for */
static dispatch_queue_t kk_fold_queue;

static void
kk_fold_queue_init(void *data)
{
   kk_fold_queue = dispatch_queue_create_with_target(
      "kk.fold", DISPATCH_QUEUE_SERIAL,
      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
}

static void
kk_fold_job_unref(struct kk_fold_job *job)
{
   if (p_atomic_dec_zero(&job->refs))
      free(job);
}

/* A shader is being destroyed, and no picture was presented since: most
 * likely the application ends. Builds begun now would only be waited for. */
static bool
kk_fold_builds_held(struct kk_device *dev)
{
   return p_atomic_read(&dev->fold_held) == p_atomic_read(&dev->pictures) + 1u;
}

static void
kk_fold_job_build(struct kk_fold_job *job)
{
   struct kk_shader *shader = job->shader;
   if (kk_fold_builds_held(job->dev)) {
      /* Not a try: its draws may ask again */
      shader->fold_build.tries--;
      p_atomic_set(&shader->fold_build.started, 0u);
      return;
   }

   mtl_compile_interrupted_reset();
#ifdef KK_DIAG
   const uint64_t begin_ns = kk_stats_mono_ns();
#endif
   mtl_compile_set_stop_mark(&job->stop);
   mtl_render_pipeline_state *pipeline =
      kk_compile_fold_pipeline(job->dev, shader);
   mtl_compile_set_stop_mark(NULL);
#ifdef KK_DIAG
   /* A build given up when its shader goes is no failure */
   if (pipeline || !p_atomic_read(&job->stop))
      fprintf(stderr, "kkfoldbuild ok=%d ms=%.1f picture=%u\n",
              pipeline != NULL, (kk_stats_mono_ns() - begin_ns) / 1e6,
              p_atomic_read(&job->dev->pictures));
#endif
   if (pipeline) {
      p_atomic_set(&shader->pipeline.gfx.render_fold, pipeline);
      return;
   }

   if (p_atomic_read(&job->stop))
      return;

   /* Only kept in this shader object: no cache learns of it */
   const bool lost = mtl_compile_interrupted() || mtl_compile_timed_out();
   const bool again = lost && shader->fold_build.tries < KK_FOLD_TRIES;
   fprintf(stderr, "kk: a folded geometry pipeline %s%s\n",
           lost ? "was lost in the compiler" : "was refused by Metal",
           again ? ", will try again" : "; its draws keep the old path");
   if (again)
      p_atomic_set(&shader->fold_build.started, 0u);
}

static void
kk_fold_job_run(void *data)
{
   struct kk_fold_job *job = data;
   if (p_atomic_cmpxchg(&job->claimed, 0u, 1u) == 0u) {
      kk_fold_job_build(job);
      p_atomic_set(&job->done, 1u);
   }
   kk_fold_job_unref(job);
}

static void
kk_fold_nothing(void *data)
{
}

static void
kk_fold_job_cancel(struct kk_fold_job *job)
{
   if (p_atomic_cmpxchg(&job->claimed, 0u, 1u) != 0u &&
       !p_atomic_read(&job->done)) {
      p_atomic_set(&job->dev->fold_held, p_atomic_read(&job->dev->pictures) + 1u);
      p_atomic_set(&job->stop, kk_stats_mono_ns());
      /* Behind the running build, which gets this thread's priority (a fence
       * would not raise it); the held ones between take no time */
      dispatch_sync_f(kk_fold_queue, NULL, kk_fold_nothing);
   }
   kk_fold_job_unref(job);
}

void
kk_fold_note_cut(struct kk_device *dev, struct kk_shader *shader)
{
   if (p_atomic_read_relaxed(&shader->fold_build.started))
      return;
   const uint32_t picture = p_atomic_read_relaxed(&dev->pictures);
   if (p_atomic_read_relaxed(&shader->fold_build.picture) != picture) {
      p_atomic_set(&shader->fold_build.picture, picture);
      p_atomic_set(&shader->fold_build.cuts, 0u);
   }
   const bool now = unlikely(dev->fold_mode == KK_FOLD_MODE_NOW);
   if (p_atomic_inc_return(&shader->fold_build.cuts) <
          (now ? 1u : KK_FOLD_MIN_CUTS) ||
       p_atomic_cmpxchg(&shader->fold_build.started, 0u, 1u) != 0u)
      return;

   struct kk_fold_job *job = calloc(1, sizeof(*job));
   if (job == NULL)
      return;
   job->dev = dev;
   job->shader = shader;
   job->refs = 2u;
   /* An earlier build of it is over */
   if (shader->fold_build.job)
      kk_fold_job_unref(shader->fold_build.job);
   shader->fold_build.job = job;
   shader->fold_build.tries++;

   static dispatch_once_t once;
   dispatch_once_f(&once, NULL, kk_fold_queue_init);
   if (now)
      dispatch_sync_f(kk_fold_queue, job, kk_fold_job_run);
   else
      dispatch_async_f(kk_fold_queue, job, kk_fold_job_run);
}

struct kk_primitive_id_forward {
   unsigned slot;
   bool per_primitive;
};

static bool
move_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct kk_primitive_id_forward *fwd = data;

   /* Metal requires the vertex output and fragment input types to match */
   if (intr->intrinsic == nir_intrinsic_load_primitive_id &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      /* A mesh shader writes it per primitive */
      nir_def *id =
         fwd->per_primitive
            ? nir_load_per_primitive_input(b, 1, 32, nir_imm_int(b, 0),
                                           .dest_type = nir_type_uint32,
                                           .io_semantics.location = fwd->slot)
            : nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                             .dest_type = nir_type_uint32,
                             .io_semantics.location = fwd->slot);
      nir_def_replace(&intr->def, id);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_primitive_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   sem.location = fwd->slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_src_type(intr, nir_type_uint32);
   return true;
}

/* Metal's primitive_id attribute numbers the primitives the GS rasterization
 * pass draws, not the value the GS writes. Pass that value as a flat varying
 * in a slot neither shader uses instead. A mesh shader's primitive ID goes
 * the same way, as a per-primitive varying: nir_opt_varyings_bulk would drop
 * it otherwise, the fragment shader reads a system value. */
static void
kk_forward_gs_primitive_id(nir_shader *gs, nir_shader *fs)
{
   assert(gs->info.io_lowered && fs->info.io_lowered);

   uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (used & BITFIELD64_BIT(slot)))
      --slot;

   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       slot < VARYING_SLOT_VAR0)
      return;

   struct kk_primitive_id_forward fwd = {
      .slot = slot,
      .per_primitive = gs->info.stage == MESA_SHADER_MESH,
   };

   /* Makes progress only if the FS reads the primitive ID */
   if (!nir_shader_intrinsics_pass(fs, move_primitive_id,
                                   nir_metadata_control_flow, &fwd))
      return;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, &fwd);

   BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   fs->info.inputs_read |= BITFIELD64_BIT(slot);
   gs->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_ID;
   gs->info.outputs_written |= BITFIELD64_BIT(slot);
   if (fwd.per_primitive) {
      fs->info.per_primitive_inputs |= BITFIELD64_BIT(slot);
      gs->info.per_primitive_outputs &= ~VARYING_BIT_PRIMITIVE_ID;
      gs->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
   }
}

/* Size of a stage after KK's lowering and the cross-stage optimizations,
 * for the bound in kk_compile_shaders */
struct kk_nir_size {
   uint32_t instrs, blocks, phis, ifs, loops;
};

static struct kk_nir_size
kk_nir_size(nir_shader *nir)
{
   struct kk_nir_size sz = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         sz.blocks++;
         nir_foreach_instr(instr, block) {
            sz.instrs++;
            sz.phis += instr->type == nir_instr_type_phi;
         }
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_if)
            sz.ifs++;
         if (next && next->type == nir_cf_node_loop)
            sz.loops++;
      }
   }
   return sz;
}

/* A graphics stage with more phis than this is refused before Metal sees
 * it. The biggest OoT mesh programs (1.4-2 MB of SPIR-V; after KK's
 * lowering 28k-40k instructions, 6.7k-8.8k phis) kept Metal's backend busy
 * for minutes per attempt with ~7 GB of MTLCompilerService and then failed,
 * killing every compile in flight. Instruction counts do not tell them
 * apart (an ordinary OoT mesh program has 30.7k), phis do: the other task,
 * mesh and fragment stages of the 1293 OoT task/mesh pipelines and of the
 * recorded OoT/MKW caches have at most 3015. Compute is not bounded (an
 * ordinary OoT kernel has 6048 phis): the compile deadline covers it.
 * MESA_KK_MAX_STAGE_PHIS overrides the bound (0: none). */
#define KK_MAX_STAGE_PHIS_DEFAULT 5000u

static uint32_t
kk_max_stage_phis(void)
{
   /* Read once; a race only reads the environment twice */
   static uint32_t bound;
   uint32_t v = p_atomic_read(&bound);
   if (v == 0) {
      const char *env = getenv("MESA_KK_MAX_STAGE_PHIS");
      v = env ? (uint32_t)strtoul(env, NULL, 10) : KK_MAX_STAGE_PHIS_DEFAULT;
      if (v == 0)
         v = UINT32_MAX;
      p_atomic_set(&bound, v);
   }
   return v;
}

static VkResult
kk_compile_shaders(struct vk_device *device, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *enabled_features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   VkResult result = VK_SUCCESS;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   enum kk_feature_key features = kk_make_feature_key(enabled_features, pdev);

   kk_pipe_log_src(KK_PIPE_SRC_COMPILE);

   /* MESA_KK_MESH_PARENT: compile the parent state, as hashed */
   VkShaderStageFlags stages = 0;
   for (uint32_t i = 0u; i < shader_count; ++i)
      stages |= mesa_to_vk_shader_stage(infos[i].stage);
   struct kk_parent_state parent_state;
   const bool parent = kk_mesh_parent_state(pdev, stages, state, &parent_state);
   if (parent)
      state = &parent_state.state;

   /* Vulkan doesn't enforce a fragment shader to build pipelines. We may need
    * to create one. */
   nir_shader *nir_shaders[shader_count + 1u];
   struct kk_shader *shaders[shader_count + 1u];

   /* Lower shaders, notably lowering IO. This is a prerequisite for intershader
    * optimization. */
   const struct vk_pipeline_robustness_state *vertex_robustness = &rs_none;
   for (uint32_t i = 0u; i < shader_count; ++i) {
      const struct vk_shader_compile_info *info = &infos[i];
      nir_shader *nir = info->nir;
      nir_shaders[i] = nir;
      if (kk_stop_look(i ? "lowering" : "SPIR-V")) {
         for (uint32_t j = 0; j < shader_count; j++)
            ralloc_free(infos[j].nir);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return VK_ERROR_UNKNOWN;
      }

      /* Stages before the tessellator or a GS run as compute */
      bool emulated_stage =
         info->next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_GEOMETRY_BIT);

      msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
      /* kk_gputime_shader_hash of the shader-to-be, for kknulltex */
      uint64_t hash = 0;
      if (info->cache_key)
         memcpy(&hash, info->cache_key, sizeof(hash));
      kk_lower_nir(dev, nir, emulated_stage, info->robustness,
                   info->set_layout_count, info->set_layouts, state, features,
                   hash);

      if (nir->info.stage == MESA_SHADER_VERTEX)
         vertex_robustness = info->robustness;

      nir_shaders[i] = nir;
   }

   /* Since we don't support GPL nor shader objects and Metal render pipelines
    * require both vertex and fragment, we may need to provide a pass-through
    * fragment. */
   uint32_t total_shaders = shader_count;
   if (state && infos[shader_count - 1u].stage != MESA_SHADER_FRAGMENT) {
      nir_shaders[shader_count] =
         get_empty_nir(dev, MESA_SHADER_FRAGMENT, state, features);
      total_shaders += 1u;
   }

   /* KK_WORKAROUND_19 kk_compile_shader narrows this down to the stages that
    * need it */
   const bool apply_wa19 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));

   /* nir_opt_varyings_bulk removes a GS or mesh shader primitive ID output
    * that the FS does not read as an input. The FS is last and the GS or mesh
    * shader right before it. */
   if (total_shaders >= 2u &&
       (nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_GEOMETRY ||
        nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_MESH)) {
      kk_forward_gs_primitive_id(nir_shaders[total_shaders - 2u],
                                 nir_shaders[total_shaders - 1u]);
   }

   for (unsigned pass = 0; pass < 2; pass++) {
      if (kk_stop_look(pass ? "linking" : "lowering")) {
         for (uint32_t j = 0; j < total_shaders; j++)
            ralloc_free(nir_shaders[j]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return VK_ERROR_UNKNOWN;
      }
      nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL, NULL);
   }
   /* The second pass is required because some dEQP-VK.glsl.matrix.sub.dynamic.*
    * would fail otherwise due to vertex outputting vec4 while fragments reading
    * vec3 when in reality only vec3 is needed. */

   /* The size bound, before any emission or Metal compile */
   int too_big = -1;
   uint32_t too_big_phis = 0;
   const bool size_debug = getenv("MESA_KK_AIR_DEBUG") != NULL;
   for (uint32_t i = 0; i < total_shaders; i++) {
      if (!size_debug && (nir_shaders[i]->info.stage == MESA_SHADER_COMPUTE ||
                          kk_max_stage_phis() == UINT32_MAX))
         continue;
      const struct kk_nir_size sz = kk_nir_size(nir_shaders[i]);
      if (size_debug)
         fprintf(stderr, "kkbound stage=%s instrs=%u blocks=%u phis=%u ifs=%u loops=%u\n",
                 _mesa_shader_stage_to_abbrev(nir_shaders[i]->info.stage),
                 sz.instrs, sz.blocks, sz.phis, sz.ifs, sz.loops);
      if (nir_shaders[i]->info.stage != MESA_SHADER_COMPUTE &&
          sz.phis > kk_max_stage_phis() && too_big < 0) {
         too_big = i;
         too_big_phis = sz.phis;
      }
   }
   if (too_big >= 0) {
      fprintf(stderr,
              "kk: pipeline refused: its %s stage has %u phis (bound %u, "
              "MESA_KK_MAX_STAGE_PHIS)\n",
              _mesa_shader_stage_to_abbrev(nir_shaders[too_big]->info.stage),
              too_big_phis, kk_max_stage_phis());
      for (uint32_t j = 0; j < total_shaders; j++)
         ralloc_free(nir_shaders[j]);
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      return VK_ERROR_INVALID_SHADER_NV;
   }

   enum msl_flat_vertex flat_vertex = MSL_FLAT_VERTEX_FIRST;
   if (state) {
      bool tess_or_gs = false;
      for (uint32_t i = 0; i < total_shaders; i++) {
         mesa_shader_stage stage = nir_shaders[i]->info.stage;
         tess_or_gs |=
            stage == MESA_SHADER_TESS_EVAL || stage == MESA_SHADER_GEOMETRY;
      }
      flat_vertex = kk_flat_last_vertex(pdev, state, tess_or_gs);
   }

   struct kk_fold_info fold_info = {.why = KK_FOLD_OFF};
   struct msl_compile_data fold_vs = {0};
   if (state && pdev->settings.gs_fold && total_shaders == 3u &&
       nir_shaders[0]->info.stage == MESA_SHADER_VERTEX &&
       nir_shaders[1]->info.stage == MESA_SHADER_GEOMETRY) {
      nir_shader *fold = kk_fold_shaders(nir_shaders[0], nir_shaders[1],
                                         vertex_robustness, state, &fold_info);
      if (fold && kk_nir_size(fold).phis > kk_max_stage_phis()) {
         ralloc_free(fold);
         fold = NULL;
         fold_info.why = KK_FOLD_COST;
      }
      uint64_t hash = 0;
      if (infos[1].cache_key)
         memcpy(&hash, infos[1].cache_key, sizeof(hash));
      if (fold)
         kk_compile_msl(pdev, fold, state, MSL_FLAT_VERTEX_FIRST, &fold_vs,
                        hash, MESA_SHADER_GEOMETRY, false, NULL);
#ifdef KK_DIAG
      kk_diag_fold_program(hash, &fold_info);
#endif
   }

   for (uint32_t i = 0; i < total_shaders; i++) {
      struct kk_shader *prev_stage = i > 0 ? shaders[i - 1] : NULL;
      /* kk_gputime_shader_hash of the shader-to-be, for MESA_KK_DEBUG=msl */
      uint64_t hash = 0;
      if (i < shader_count && infos[i].cache_key)
         memcpy(&hash, infos[i].cache_key, sizeof(hash));
      result =
         kk_compile_shader(dev, nir_shaders[i], prev_stage, vertex_robustness,
                           state, flat_vertex, hash, pAllocator, &shaders[i],
                           apply_wa19);

      if (result != VK_SUCCESS) {
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            kk_shader_destroy(&dev->vk, shaders[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < total_shaders; j++)
            ralloc_free(nir_shaders[j]);
         kk_msl_free(&fold_vs);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }
   }

   /* Compile pipeline:
    * 1. Compute pipeline
    * 2. Graphics with all stages (since we don't support GPL nor shader
    * objects for now). This will be addressed later.
    */
   if (shaders[0]->vk.stage == MESA_SHADER_COMPUTE) {
      struct kk_shader *s = shaders[0];
      uint32_t local_size_threads = s->info.cs.local_size.x *
                                    s->info.cs.local_size.y *
                                    s->info.cs.local_size.z;
      result =
         kk_compile_compute_pipeline(dev, &s->msl_data[MESA_SHADER_COMPUTE],
                                     local_size_threads, &s->pipeline.cs);
   } else {
      gather_graphics_pipeline_create_info(state, shaders, total_shaders);
      shaders[0]->info.mesh.parent = parent;
      shaders[0]->info.fold = fold_info;
      shaders[0]->fold_vs = fold_vs;
      result = kk_compile_graphics_pipeline(dev, shaders[0]);

      /* Free generated fragment shader */
      if (shader_count != total_shaders)
         kk_shader_destroy(&dev->vk, shaders[shader_count], pAllocator);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0; i < shader_count; i++) {
         kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
      }

      /* Memset the output array */
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
   } else {
      memcpy(shaders_out, shaders, shader_count * sizeof(*shaders_out));
   }

   return result;
}

/* A GS and the VS holding its pipeline also carry the GS compute pass. */
static bool
kk_has_gs_main(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_GEOMETRY ||
          (info->stage == MESA_SHADER_VERTEX &&
           (info->vs.additional_stages_bits &
            BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
}

static void
kk_msl_serialize(const struct msl_compile_data *data, struct blob *blob)
{
   uint32_t entrypoint_length = strlen(data->entrypoint_name) + 1;
   /* 0: AIR only (MESA_KK_AIR_LAZY_MSL) */
   uint32_t code_length = data->code ? strlen(data->code) + 1 : 0;
   blob_write_uint32(blob, entrypoint_length);
   blob_write_uint32(blob, code_length);
   blob_write_bytes(blob, data->entrypoint_name, entrypoint_length);
   if (code_length)
      blob_write_bytes(blob, data->code, code_length);
   blob_write_uint32(blob, data->air ? data->air_size : 0);
   if (data->air)
      blob_write_bytes(blob, data->air, data->air_size);
}

static simple_mtx_t kk_msl_drop_lock = SIMPLE_MTX_INITIALIZER;

static bool
kk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   /* Serializing and dropping exclude each other: a pipeline cache's
    * serialization can run while the shader is added to the disk cache */
   simple_mtx_lock(&kk_msl_drop_lock);
   /* Dropped (an AIR-only compute shader has no code either, but its AIR) */
   if (shader->msl_data[shader->info.stage].code == NULL &&
       shader->msl_data[shader->info.stage].air == NULL) {
      simple_mtx_unlock(&kk_msl_drop_lock);
      return false;
   }

   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   kk_msl_serialize(&shader->msl_data[shader->info.stage], blob);
   if (kk_shader_holds_pipeline(&shader->info)) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         kk_msl_serialize(&shader->msl_data[stage], blob);
      }
   }
   if (kk_has_gs_main(&shader->info))
      kk_msl_serialize(&shader->gs_main, blob);
   if (shader->info.stage == MESA_SHADER_VERTEX &&
       shader->info.vs.flat_last == KK_FLAT_LAST_VARIANT)
      kk_msl_serialize(&shader->fs_flat_last, blob);
   if (kk_has_fold(&shader->info))
      kk_msl_serialize(&shader->fold_vs, blob);

   const bool ok = !blob->out_of_memory;
   /* Only the disk-cache add writes a growable blob. vkGetPipelineCacheData
    * writes fixed ones (a size query and the copy) and must keep the MSL. */
   if (ok && !blob->fixed_allocation)
      kk_shader_drop_msl((struct kk_shader *)shader, true);
   simple_mtx_unlock(&kk_msl_drop_lock);
   return ok;
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data)
{
   const uint32_t entrypoint_length = blob_read_uint32(blob);
   const uint32_t code_length = blob_read_uint32(blob);
   data->entrypoint_name = ralloc_array(NULL, char, entrypoint_length);
   if (data->entrypoint_name == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (code_length) {
      data->code = ralloc_array(NULL, char, code_length);
      if (data->code == NULL)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   blob_copy_bytes(blob, (void *)data->entrypoint_name, entrypoint_length);
   if (code_length)
      blob_copy_bytes(blob, (void *)data->code, code_length);
   const uint32_t air_size = blob_read_uint32(blob);
   if (air_size > (size_t)(blob->end - blob->current))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   if (air_size && !blob->overrun) {
      data->air = malloc(air_size);
      if (data->air == NULL)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      data->air_size = air_size;
      blob_copy_bytes(blob, data->air, air_size);
   }

   if (blob->overrun)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   return VK_SUCCESS;
}

static VkResult
kk_deserialize_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shader_out)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   kk_pipe_log_src(KK_PIPE_SRC_DESERIALIZE);

   struct kk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader *shader = vk_shader_zalloc(
      &dev->vk, &kk_shader_ops, info.stage, pAllocator, sizeof(*shader));
   if (shader == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = kk_msl_deserialize(blob, &shader->msl_data[info.stage]);
   if (result != VK_SUCCESS)
      goto fail;

   shader->info = info;

   if (kk_shader_holds_pipeline(&shader->info)) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         result = kk_msl_deserialize(blob, &shader->msl_data[stage]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (kk_has_gs_main(&info)) {
      result = kk_msl_deserialize(blob, &shader->gs_main);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.stage == MESA_SHADER_VERTEX &&
       info.vs.flat_last == KK_FLAT_LAST_VARIANT) {
      result = kk_msl_deserialize(blob, &shader->fs_flat_last);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (kk_has_fold(&info)) {
      result = kk_msl_deserialize(blob, &shader->fold_vs);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.stage == MESA_SHADER_COMPUTE) {
      uint32_t local_size_threads = shader->info.cs.local_size.x *
                                    shader->info.cs.local_size.y *
                                    shader->info.cs.local_size.z;
      result = kk_compile_compute_pipeline(
         dev, &shader->msl_data[MESA_SHADER_COMPUTE], local_size_threads,
         &shader->pipeline.cs);
   } else if (kk_shader_holds_pipeline(&info)) {
      result = kk_compile_graphics_pipeline(dev, shader);
   }

   if (result != VK_SUCCESS)
      goto fail;

   /* It came from a cache, which keeps it */
   kk_shader_drop_msl(shader, true);
   *shader_out = &shader->vk;

   return VK_SUCCESS;

fail:
   kk_shader_destroy(&dev->vk, shader, pAllocator);
   return vk_error(dev, result);
}

void
kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
}

static void
kk_cmd_bind_graphics_shader(struct kk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   cmd->state.shaders[stage] = shader;
   cmd->state.dirty_shaders |= BITFIELD_BIT(stage);

   /* Relevant pipeline data is only stored in the shader holding it. Stages
    * bind in pipeline order, a task shader before its mesh shader. */
   if (shader == NULL || !kk_shader_holds_pipeline(&shader->info))
      return;

   /* The depth/stencil state is always built from the dynamic state, binding
    * a pipeline sets its static state there. Not dynamic, there is none yet
    * (command buffer start, meta). */
   assert(cmd->state.gfx.is_depth_stencil_dynamic ||
          cmd->state.gfx.depth_stencil_state == NULL);
   cmd->state.gfx.is_depth_stencil_dynamic = true;
   cmd->state.gfx.dirty |= KK_DIRTY_VB;

   cmd->state.gfx.pipeline_sample_count = shader->info.vs.sample_count;
}

static void
kk_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct kk_cmd_buffer *cmd =
      container_of(cmd_buffer, struct kk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct kk_shader *shader = container_of(shaders[i], struct kk_shader, vk);

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         kk_cmd_bind_compute_shader(cmd, shader);
      else
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

static VkResult
kk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   return vk_outarray_status(&out);
}

static VkResult
kk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static VkResult
kk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static void
kk_vk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   kk_shader_destroy(vk_dev, container_of(vk_shader, struct kk_shader, vk),
                     pAllocator);
}

static const struct vk_shader_ops kk_shader_ops = {
   .destroy = kk_vk_shader_destroy,
   .serialize = kk_shader_serialize,
   .get_executable_properties = kk_shader_get_executable_properties,
   .get_executable_statistics = kk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      kk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops kk_device_shader_ops = {
   .get_nir_options = kk_get_nir_options,
   .get_spirv_options = kk_get_spirv_options,
   .lower_calls_before_inlining = msl_nir_lower_hmma_calls,
   .preprocess_nir = kk_preprocess_nir,
   .hash_state = kk_hash_graphics_state,
   .compile =
      kk_compile_shaders, /* This will only generate the MSL string we need
                             to use for actual library generation */
   .deserialize = kk_deserialize_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = kk_cmd_bind_shaders,
};

/* MESA_KK_PIPELINE_LOG: hashes a stage as the application passed it, before
 * any state is lowered into it */
static void
kk_pipe_log_stage(struct kk_pipe_log *log, struct mesa_blake3 *nir_ctx,
                  VkPipelineCreateFlags2KHR flags,
                  const VkPipelineShaderStageCreateInfo *stage)
{
   blake3_hash hash;
   vk_pipeline_hash_shader_stage(flags, stage, NULL, hash);
   _mesa_blake3_update(nir_ctx, hash, sizeof(hash));

   if (log->stage_count < ARRAY_SIZE(log->stages)) {
      log->stages[log->stage_count].name =
         _mesa_shader_stage_to_abbrev(vk_to_mesa_shader_stage(stage->stage));
      memcpy(&log->stages[log->stage_count].hash, hash,
             sizeof(log->stages[0].hash));
      log->stage_count++;
   }
}

static void
kk_pipe_log_nir_final(struct kk_pipe_log *log, struct mesa_blake3 *nir_ctx)
{
   blake3_hash hash;
   _mesa_blake3_final(nir_ctx, hash);
   memcpy(&log->nir, hash, sizeof(log->nir));
}

/* With the log enabled the pipelines are created one at a time, each in its
 * own recording, with the result semantics of the common entry points */
static VkResult
kk_create_graphics_pipelines(VkDevice _device, VkPipelineCache pipelineCache,
                             uint32_t createInfoCount,
                             const VkGraphicsPipelineCreateInfo *pCreateInfos,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipeline *pPipelines)
{
   if (likely(!kk_pipe_log_enabled))
      return vk_common_CreateGraphicsPipelines(_device, pipelineCache,
                                               createInfoCount, pCreateInfos,
                                               pAllocator, pPipelines);

   VkResult first_error_or_success = VK_SUCCESS;
   memset(pPipelines, 0, createInfoCount * sizeof(*pPipelines));

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *info = &pCreateInfos[i];
      const VkPipelineCreateFlags2KHR flags =
         vk_graphics_pipeline_create_flags(info);

      struct kk_pipe_log log = {0};
      struct mesa_blake3 nir_ctx;
      _mesa_blake3_init(&nir_ctx);
      bool mesh = false;
      for (uint32_t s = 0; s < info->stageCount; s++) {
         kk_pipe_log_stage(&log, &nir_ctx, flags, &info->pStages[s]);
         mesh |= info->pStages[s].stage & (VK_SHADER_STAGE_TASK_BIT_EXT |
                                           VK_SHADER_STAGE_MESH_BIT_EXT);
      }
      kk_pipe_log_nir_final(&log, &nir_ctx);

      kk_pipe_log_begin(&log);
      VkResult result = vk_common_CreateGraphicsPipelines(
         _device, pipelineCache, 1, info, pAllocator, &pPipelines[i]);
      kk_pipe_log_end(&log, mesh ? "mesh" : "gfx", result);

      if (result == VK_SUCCESS)
         continue;
      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
      if (result != VK_PIPELINE_COMPILE_REQUIRED ||
          (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR))
         return result;
   }

   return first_error_or_success;
}

static VkResult
kk_create_compute_pipelines(VkDevice _device, VkPipelineCache pipelineCache,
                            uint32_t createInfoCount,
                            const VkComputePipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines);

/* Whether a create info carries KK_STRUCTURE_TYPE_PIPELINE_WARM_UP_INFO */
static bool
kk_pipeline_warm_up(const void *pNext)
{
   for (const VkBaseInStructure *s = pNext; s; s = s->pNext) {
      if (s->sType == KK_STRUCTURE_TYPE_PIPELINE_WARM_UP_INFO)
         return true;
   }
   return false;
}

/* The kk_pipeline_stop_info mark of a create info, NULL without one */
static const uint64_t *
kk_pipeline_stop_mark(const void *pNext)
{
   for (const VkBaseInStructure *s = pNext; s; s = s->pNext) {
      if (s->sType == KK_STRUCTURE_TYPE_PIPELINE_STOP_INFO)
         return ((const struct kk_pipeline_stop_info *)s)->stopped_ns;
   }
   return NULL;
}

/* For the creates on this thread until the next call */
static void
kk_set_stop_mark(const uint64_t *mark)
{
   nir_stop_mark = mark;
   mtl_compile_set_stop_mark(mark);
}

/* A call with a warm-up create info compiles all of its pipelines as
 * warm-ups (the pipeline states compile on this thread). The stop mark of the
 * first one counts for the call. */
VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkGraphicsPipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   bool warm_up = false;
   for (uint32_t i = 0; i < createInfoCount && !warm_up; i++)
      warm_up = kk_pipeline_warm_up(pCreateInfos[i].pNext);
   const uint64_t *const stop_mark =
      createInfoCount ? kk_pipeline_stop_mark(pCreateInfos[0].pNext) : NULL;
   if (stop_mark)
      kk_set_stop_mark(stop_mark);
   if (unlikely(warm_up))
      mtl_pso_cache_set_warm_up(true);
   const VkResult result =
      kk_create_graphics_pipelines(_device, pipelineCache, createInfoCount,
                                   pCreateInfos, pAllocator, pPipelines);
   if (unlikely(warm_up))
      mtl_pso_cache_set_warm_up(false);
   if (stop_mark)
      kk_set_stop_mark(NULL);
   return result;
}

/* As kk_CreateGraphicsPipelines */
VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache,
                          uint32_t createInfoCount,
                          const VkComputePipelineCreateInfo *pCreateInfos,
                          const VkAllocationCallbacks *pAllocator,
                          VkPipeline *pPipelines)
{
   bool warm_up = false;
   for (uint32_t i = 0; i < createInfoCount && !warm_up; i++)
      warm_up = kk_pipeline_warm_up(pCreateInfos[i].pNext);
   const uint64_t *const stop_mark =
      createInfoCount ? kk_pipeline_stop_mark(pCreateInfos[0].pNext) : NULL;
   if (stop_mark)
      kk_set_stop_mark(stop_mark);
   if (unlikely(warm_up))
      mtl_pso_cache_set_warm_up(true);
   const VkResult result =
      kk_create_compute_pipelines(_device, pipelineCache, createInfoCount,
                                  pCreateInfos, pAllocator, pPipelines);
   if (unlikely(warm_up))
      mtl_pso_cache_set_warm_up(false);
   if (stop_mark)
      kk_set_stop_mark(NULL);
   return result;
}

static VkResult
kk_create_compute_pipelines(VkDevice _device, VkPipelineCache pipelineCache,
                            uint32_t createInfoCount,
                            const VkComputePipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   if (likely(!kk_pipe_log_enabled))
      return vk_common_CreateComputePipelines(_device, pipelineCache,
                                              createInfoCount, pCreateInfos,
                                              pAllocator, pPipelines);

   VkResult first_error_or_success = VK_SUCCESS;
   memset(pPipelines, 0, createInfoCount * sizeof(*pPipelines));

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *info = &pCreateInfos[i];
      const VkPipelineCreateFlags2KHR flags =
         vk_compute_pipeline_create_flags(info);

      struct kk_pipe_log log = {0};
      struct mesa_blake3 nir_ctx;
      _mesa_blake3_init(&nir_ctx);
      kk_pipe_log_stage(&log, &nir_ctx, flags, &info->stage);
      kk_pipe_log_nir_final(&log, &nir_ctx);

      kk_pipe_log_begin(&log);
      VkResult result = vk_common_CreateComputePipelines(
         _device, pipelineCache, 1, info, pAllocator, &pPipelines[i]);
      kk_pipe_log_end(&log, "compute", result);

      if (result == VK_SUCCESS)
         continue;
      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
      if (result != VK_PIPELINE_COMPILE_REQUIRED ||
          (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR))
         return result;
   }

   return first_error_or_success;
}
