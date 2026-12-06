/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * Copyright (C) 2020-2021 Collabora, Ltd.
 * Copyright © 2020 Valve Corporation
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "kk_shader.h"
#include "kk_cmd_buffer.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

static nir_def *
tex_handle_to_resource_id(nir_builder *b, nir_def *handle)
{
   /* Work backwards from the handle to the descriptor address it was loaded
    * from, and load the plain resource ID */
   const nir_instr *instr = nir_def_instr_const(handle);
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return nir_load_global_constant(b, 1, 64, intr->src[0].ssa);
}

static nir_def *
get_is_null(nir_builder *b, nir_instr *instr, nir_def **def)
{
   *def = NULL;
   nir_def *handle = NULL;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_bindless_image_sparse_load:
      case nir_intrinsic_bindless_image_store:
      case nir_intrinsic_bindless_image_atomic:
      case nir_intrinsic_bindless_image_atomic_swap:
      case nir_intrinsic_bindless_image_size:
      case nir_intrinsic_bindless_image_samples:
      case nir_intrinsic_bindless_image_levels:
         if (nir_intrinsic_infos[intr->intrinsic].has_dest)
            *def = &intr->def;

         handle = intr->src[0].ssa;
         break;

      default:
         break;
      }
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      *def = &tex->def;

      handle = nir_get_tex_src(tex, nir_tex_src_texture_handle);
   }

   if (!handle)
      return NULL;

   nir_def *resource_id = tex_handle_to_resource_id(b, handle);
   return nir_ieq_imm(b, resource_id, 0);
}

/* Null texture select: the address of the dummy texture resource IDs,
 * followed by the dummy sampler's index (kk_root_descriptor_table::null_tex) */
static nir_def *
null_tex_table(nir_builder *b)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   return nir_build_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root,
                   offsetof(struct kk_root_descriptor_table, null_tex)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
}

/* The address of the resource ID of dummy texture index */
static nir_def *
null_tex_addr(nir_builder *b, unsigned index)
{
   return nir_iadd_imm(b, null_tex_table(b), index * sizeof(uint64_t));
}

/* The sampler table index of the dummy sampler */
static nir_def *
null_sampler_index(nir_builder *b, unsigned bit_size)
{
   return nir_build_load_global_constant(
      b, 1, bit_size,
      nir_iadd_imm(b, null_tex_table(b),
                   KK_NULL_TEX_SAMPLER * sizeof(uint64_t)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
}

/* The load_sampler_handle_kk of a tex instruction, NULL if it has none */
static nir_intrinsic_instr *
sampler_handle(nir_tex_instr *tex)
{
   int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (s < 0)
      return NULL;
   nir_instr *instr = nir_def_instr(tex->src[s].src.ssa);
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_sampler_handle_kk ? intr
                                                                  : NULL;
}

/* The texture handle a select can redirect: a load_texture_handle_kk with a
 * dummy of its Metal texture type, else NULL */
static nir_intrinsic_instr *
selectable_handle(nir_def *handle, int *index)
{
   nir_instr *instr = nir_def_instr(handle);
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_texture_handle_kk)
      return NULL;
   *index = kk_null_tex_index(nir_intrinsic_image_dim(intr),
                              nir_intrinsic_image_array(intr),
                              nir_intrinsic_dest_type(intr));
   return *index >= 0 ? intr : NULL;
}

/* A tex instruction whose null descriptor result a dummy read gives exactly:
 * sampling, explicit LOD or gradient sampling, fetch and gather of a non
 * shadow, non sparse texture without texel offsets */
static bool
tex_selectable(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }
   if (tex->is_shadow || tex->is_sparse ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_comparator) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_ms_index) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0)
      return false;
   if (tex->op == nir_texop_tg4 &&
       nir_tex_instr_has_explicit_tg4_offsets((nir_tex_instr *)tex))
      return false;
   return true;
}

/* The coordinates a null descriptor reads the dummy at: texel 0 for a
 * fetch, else the middle of the 2x2(x2) texture (the +X face for a cube),
 * where any filter and gather footprint stays inside it; layer 0 */
static nir_def *
null_coord(nir_builder *b, const nir_tex_instr *tex, nir_def *coord)
{
   if (tex->op == nir_texop_txf)
      return nir_imm_zero(b, coord->num_components, coord->bit_size);

   nir_def *comps[4];
   unsigned spatial = coord->num_components - tex->is_array;
   for (unsigned i = 0; i < coord->num_components; i++) {
      double v = 0.0;
      if (i < spatial)
         v = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? (i == 0) : 0.5;
      comps[i] = nir_imm_floatN_t(b, v, coord->bit_size);
   }
   return nir_vec(b, comps, coord->num_components);
}

/* handle loaded again from bcsel(is_null, dummy index, its descriptor) */
static nir_def *
reload_handle(nir_builder *b, nir_intrinsic_instr *handle, nir_def *is_null,
              unsigned index)
{
   /* The address first: the clone goes in after it */
   nir_def *addr =
      nir_bcsel(b, is_null, null_tex_addr(b, index), handle->src[0].ssa);
   nir_intrinsic_instr *load =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &handle->instr));
   nir_builder_instr_insert(b, &load->instr);
   nir_src_rewrite(&load->src[0], addr);
   return &load->def;
}

static void
select_src(nir_builder *b, nir_src *src, nir_def *is_null, nir_def *value)
{
   nir_src_rewrite(src, nir_bcsel(b, is_null, value, src->ssa));
}

/* Reads the dummy instead of the null texture: the handle is reloaded from
 * the selected descriptor address and the instruction runs unconditionally */
static bool
lower_select(nir_builder *b, nir_instr *instr, nir_def *is_null)
{
   int index;
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!tex_selectable(tex))
         return false;
      int h = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
      nir_intrinsic_instr *handle = selectable_handle(tex->src[h].src.ssa, &index);
      if (!handle)
         return false;
      /* Everything but a fetch samples: the application's sampler may filter
       * linearly (prohibited on the integer dummies) or come from a never
       * written descriptor (sampler index 0, maybe no sampler), so a null
       * texture samples with the dummy sampler */
      nir_intrinsic_instr *sampler = NULL;
      if (tex->op != nir_texop_txf) {
         sampler = sampler_handle(tex);
         if (!sampler)
            return false;
      }

      nir_src_rewrite(&tex->src[h].src,
                      reload_handle(b, handle, is_null, index));
      if (sampler) {
         nir_def *app_index = sampler->src[0].ssa;
         nir_def *sel = nir_bcsel(b, is_null,
                                  null_sampler_index(b, app_index->bit_size),
                                  app_index);
         int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
         nir_src_rewrite(&tex->src[s].src, nir_load_sampler_handle_kk(b, sel));
      }

      int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      select_src(b, &tex->src[c].src, is_null,
                 null_coord(b, tex, tex->src[c].src.ssa));
      /* Level 0 and no footprint beyond a texel: gradients, bias, LOD and
       * minimum LOD 0 */
      static const nir_tex_src_type zeroed[] = {
         nir_tex_src_ddx, nir_tex_src_ddy, nir_tex_src_bias, nir_tex_src_lod,
         nir_tex_src_min_lod,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(zeroed); i++) {
         int z = nir_tex_instr_src_index(tex, zeroed[i]);
         if (z < 0)
            continue;
         nir_def *v = tex->src[z].src.ssa;
         select_src(b, &tex->src[z].src, is_null,
                    nir_imm_zero(b, v->num_components, v->bit_size));
      }
      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_bindless_image_load)
      return false;
   nir_intrinsic_instr *handle = selectable_handle(intr->src[0].ssa, &index);
   if (!handle)
      return false;

   nir_src_rewrite(&intr->src[0], reload_handle(b, handle, is_null, index));
   /* Texel 0 of sample 0 and level 0 */
   for (unsigned i = 1; i <= 3; i++) {
      nir_def *v = intr->src[i].ssa;
      select_src(b, &intr->src[i], is_null,
                 nir_imm_zero(b, v->num_components, v->bit_size));
   }
   return true;
}

static bool
lower(nir_builder *b, nir_instr *instr, void *data)
{
   struct kk_null_images_stats *stats = data;
   b->cursor = nir_before_instr(instr);

   nir_def *def;
   nir_def *is_null = get_is_null(b, instr, &def);

   if (!is_null)
      return false;

   if (lower_select(b, instr, is_null)) {
      stats->selects++;
      return true;
   }
   stats->branches++;

   nir_def *zero = NULL;
   nir_if *nif = nir_push_if(b, nir_inot(b, is_null));
   nir_instr_remove(instr);
   nir_builder_instr_insert(b, instr);
   if (def) {
      nir_push_else(b, nif);
      zero = nir_imm_zero(b, def->num_components, def->bit_size);
   }
   nir_pop_if(b, nif);

   if (def) {
      nir_def *phi = nir_if_phi(b, def, zero);

      /* We can't use nir_def_rewrite_uses_after on phis, so use the global
       * version and fixup the phi manually
       */
      nir_def_rewrite_uses(def, phi);

      nir_instr *phi_instr = nir_def_instr(phi);
      nir_phi_instr *phi_as_phi = nir_instr_as_phi(phi_instr);
      nir_phi_src *phi_src =
         nir_phi_get_src_from_block(phi_as_phi, instr->block);
      nir_src_rewrite(&phi_src->src, def);
   }

   return true;
}

bool
kk_nir_lower_null_images(nir_shader *shader,
                         struct kk_null_images_stats *stats)
{
   return nir_shader_instructions_pass(shader, lower, nir_metadata_none, stats);
}
