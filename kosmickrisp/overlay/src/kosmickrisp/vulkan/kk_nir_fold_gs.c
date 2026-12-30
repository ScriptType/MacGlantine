/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * A vertex and a geometry program folded into one hardware vertex shader, so
 * that the draw needs no compute work and does not end the render pass.
 * See kk_nir_fold_gs.h.
 */

#include "kk_nir_fold_gs.h"

#include "nir_builder.h"

#include "util/hash_table.h"

#define KK_FOLD_SLOTS (VARYING_SLOT_MAX * 4)

/* An output or input component, one variable each */
struct fold_vars {
   nir_function_impl *impl;
   nir_variable *var[KK_FOLD_SLOTS];
};

/* The geometry program's output, known without running it */
struct fold_shape {
   unsigned vertices;
   unsigned count; /* of topology */
   /* Output vertex of each index: provoking vertex first, for the first and
    * the last vertex of the primitive provoking. Metal's [[flat]] takes the
    * first. */
   uint8_t topology[2][KK_FOLD_MAX_INDICES];
};

static nir_variable *
fold_var(struct fold_vars *vars, unsigned slot)
{
   if (!vars->var[slot])
      vars->var[slot] = nir_local_variable_create(vars->impl, glsl_uint_type(),
                                                  "fold");
   return vars->var[slot];
}

/* The component an IO intrinsic accesses, -1 if it is not a plain 32-bit
 * scalar at a constant place */
static int
fold_slot(const nir_intrinsic_instr *intr)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const nir_src *offset = nir_get_io_offset_src((nir_intrinsic_instr *)intr);
   const bool store = intr->intrinsic == nir_intrinsic_store_output;
   const nir_def *def = store ? intr->src[0].ssa : &intr->def;

   if (!nir_src_is_const(*offset) || def->bit_size != 32 ||
       def->num_components != 1 || sem.high_16bits)
      return -1;

   const uint64_t slot =
      (sem.location + nir_src_as_uint(*offset)) * 4ull +
      nir_intrinsic_component(intr);
   return slot < KK_FOLD_SLOTS ? (int)slot : -1;
}

/* A write that leaves memory the same however often the same primitive does
 * it: plain stores, and atomics that settle, their result unused */
static bool
fold_write_repeats(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global:
      return true;
   case nir_intrinsic_global_atomic:
      break;
   default:
      return false;
   }

   if (!nir_def_is_unused(&intr->def))
      return false;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
      return true;
   default:
      return false;
   }
}

/* Memory other shader invocations, or this one, may have written */
static bool
fold_reads_writable(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_bounded:
      return !(nir_intrinsic_access(intr) &
               (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
      return true;
   default:
      return false;
   }
}

/* Anything with an effect that is not named elsewhere */
static bool
fold_has_effect(const nir_intrinsic_instr *intr)
{
   return !(nir_intrinsic_infos[intr->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE);
}

static enum kk_fold_why
fold_check_vs(const nir_shader *vs)
{
   nir_foreach_function_impl(impl, vs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump &&
                nir_instr_as_jump(instr)->type == nir_jump_halt)
               return KK_FOLD_SHAPE;
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output) {
               if (fold_slot(intr) < 0)
                  return KK_FOLD_INPUTS;
            } else if (intr->intrinsic == nir_intrinsic_load_output) {
               return KK_FOLD_INPUTS;
            } else if (intr->intrinsic != nir_intrinsic_store_deref &&
                       intr->intrinsic != nir_intrinsic_store_scratch &&
                       fold_has_effect(intr)) {
               return KK_FOLD_VSWRITE;
            }
         }
      }
   }
   return KK_FOLD_OK;
}

/* Adds the primitives of the strip [first, end) */
static bool
fold_add_strip(struct fold_shape *shape, enum mesa_prim prim, unsigned first,
               unsigned end)
{
   const unsigned size = mesa_vertices_per_prim(prim);

   for (unsigned v = first; v + size <= end; v++) {
      if (shape->count + size > KK_FOLD_MAX_INDICES)
         return false;

      uint8_t *f = &shape->topology[0][shape->count];
      uint8_t *l = &shape->topology[1][shape->count];
      /* Every second triangle of a strip is turned to keep its winding */
      const unsigned odd = (v - first) & 1;
      switch (size) {
      case 1:
         f[0] = l[0] = v;
         break;
      case 2:
         f[0] = v, f[1] = v + 1;
         l[0] = v + 1, l[1] = v;
         break;
      default:
         f[0] = v, f[1] = v + 1 + odd, f[2] = v + 2 - odd;
         l[0] = v + 2, l[1] = v + odd, l[2] = v + 1 - odd;
         break;
      }
      shape->count += size;
   }
   return true;
}

static enum kk_fold_why
fold_check_gs(const nir_shader *gs, enum mesa_prim prim,
              struct fold_shape *shape)
{
   bool writes = false, reads = false;
   unsigned strip = 0;

   nir_foreach_function_impl(impl, gs) {
      nir_foreach_block(block, impl) {
         /* Reached exactly once */
         const bool always = block->cf_node.parent == &impl->cf_node;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump &&
                nir_instr_as_jump(instr)->type == nir_jump_halt)
               return KK_FOLD_SHAPE;
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_emit_vertex:
               if (nir_intrinsic_stream_id(intr) != 0)
                  return KK_FOLD_STAGES;
               if (!always || shape->vertices >= gs->info.gs.vertices_out)
                  return KK_FOLD_SHAPE;
               shape->vertices++;
               break;
            case nir_intrinsic_end_primitive:
               if (nir_intrinsic_stream_id(intr) != 0)
                  return KK_FOLD_STAGES;
               if (!always ||
                   !fold_add_strip(shape, prim, strip, shape->vertices))
                  return KK_FOLD_SHAPE;
               strip = shape->vertices;
               break;
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).gs_streams)
                  return KK_FOLD_STAGES;
               if (fold_slot(intr) < 0)
                  return KK_FOLD_INPUTS;
               break;
            case nir_intrinsic_load_per_vertex_input:
               if (!nir_src_is_const(intr->src[0]) || fold_slot(intr) < 0)
                  return KK_FOLD_INPUTS;
               break;
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_output:
               return KK_FOLD_INPUTS;
            case nir_intrinsic_store_deref:
            case nir_intrinsic_store_scratch:
            case nir_intrinsic_barrier:
               break;
            default:
               reads |= fold_reads_writable(intr);
               if (!fold_has_effect(intr))
                  break;
               if (!fold_write_repeats(intr))
                  return KK_FOLD_REPEAT;
               writes = true;
               break;
            }
         }
      }
   }

   /* A primitive's second run would read what its first one wrote */
   if (writes && reads)
      return KK_FOLD_REPEAT;

   if (!fold_add_strip(shape, prim, strip, shape->vertices) ||
       shape->count == 0 ||
       shape->count * gs->info.gs.invocations > KK_FOLD_MAX_INDICES)
      return KK_FOLD_SHAPE;

   return KK_FOLD_OK;
}

static unsigned
fold_instrs(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl)
         n += exec_list_length(&block->instr_list);
   }
   return n;
}

/* The vertex number (without the base) of element el of the draw */
static nir_def *
fold_fetch_index(nir_builder *b, nir_def *params, nir_def *index_size,
                 nir_def *el)
{
   nir_push_if(b, nir_ine_imm(b, index_size, 0));
   nir_def *count = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, params, offsetof(struct kk_fold_params, index_count)));
   nir_def *base = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, params, offsetof(struct kk_fold_params, index_buffer)));
   nir_def *in = nir_umin(b, el, nir_iadd_imm(b, count, -1));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, nir_imul(b, in, index_size)));

   /* The aligned word that holds the index, for every index size */
   nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, nir_u2u32(b, addr), 3), 3);
   nir_def *word =
      nir_load_global_constant(b, 1, 32, nir_iand_imm(b, addr, ~3ull));
   nir_def *mask = nir_ushr(
      b, nir_imm_int(b, -1),
      nir_isub_imm(b, 32, nir_ishl_imm(b, index_size, 3)));
   nir_def *index = nir_iand(b, nir_ushr(b, word, shift), mask);
   /* Past the binding: index 0 */
   index = nir_bcsel(b, nir_ult(b, el, count), index, nir_imm_int(b, 0));
   nir_pop_if(b, NULL);

   return nir_if_phi(b, index, el);
}

/* Appends a copy of a program at the end of the shader being built */
static void
fold_append(nir_builder *b, const nir_shader *nir)
{
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_inline_function_impl(
      b, nir_shader_get_entrypoint((nir_shader *)nir), NULL, remap);
   ralloc_free(remap);
   b->cursor = nir_after_impl(b->impl);
}

/* Ties the vertex program's copy to its input vertex. id is the shader's own
 * vertex ID; earlier copies have nothing left to tie. */
static void
fold_link_vs(nir_builder *b, struct fold_vars *out, const nir_def *id,
             nir_def *number, nir_def *base)
{
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_store_output:
            b->cursor = nir_before_instr(instr);
            nir_store_var(b, fold_var(out, fold_slot(intr)), intr->src[0].ssa,
                          0x1);
            nir_instr_remove(instr);
            break;
         case nir_intrinsic_load_vertex_id:
            if (&intr->def == id)
               break;
            b->cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_iadd(b, number, base));
            break;
         case nir_intrinsic_load_vertex_id_zero_base:
            nir_def_replace(&intr->def, number);
            break;
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_base_vertex:
            nir_def_replace(&intr->def, base);
            break;
         default:
            break;
         }
      }
   }
   b->cursor = nir_after_impl(b->impl);
}

struct fold_output {
   nir_variable *picked;
   nir_io_semantics sem;
   nir_alu_type type;
   unsigned base, component, offset;
};

/* Ties the geometry program's copy to its primitive and keeps the outputs
 * of the output vertex named by want */
static void
fold_link_gs(nir_builder *b, struct fold_vars *in, unsigned vertices_in,
             struct fold_output *outputs, nir_def *prim, nir_def *invocation,
             nir_def *want)
{
   struct fold_vars now = {.impl = b->impl};
   unsigned vertex = 0;

   /* Every output starts as 0, also in the vertices before its first write */
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;

         struct fold_output *o = &outputs[fold_slot(intr)];
         if (o->picked)
            continue;
         o->picked =
            nir_local_variable_create(b->impl, glsl_uint_type(), "picked");
         o->sem = nir_intrinsic_io_semantics(intr);
         o->type = nir_intrinsic_src_type(intr);
         o->base = nir_intrinsic_base(intr);
         o->component = nir_intrinsic_component(intr);
         o->offset = nir_src_as_uint(*nir_get_io_offset_src(intr));
      }
   }
   b->cursor = nir_before_impl(b->impl);
   for (unsigned s = 0; s < KK_FOLD_SLOTS; s++) {
      if (outputs[s].picked) {
         nir_store_var(b, outputs[s].picked, nir_imm_int(b, 0), 0x1);
         nir_store_var(b, fold_var(&now, s), nir_imm_int(b, 0), 0x1);
      }
      for (unsigned v = 0; v < vertices_in; v++) {
         if (in[v].var[s])
            nir_store_var(b, in[v].var[s], nir_imm_int(b, 0), 0x1);
      }
   }

   nir_foreach_block(block, b->impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input: {
            b->cursor = nir_before_instr(instr);
            const unsigned v = nir_src_as_uint(intr->src[0]);
            nir_variable *var =
               v < vertices_in ? in[v].var[fold_slot(intr)] : NULL;
            /* Not written by the vertex program */
            nir_def_replace(&intr->def, var ? nir_load_var(b, var)
                                            : nir_imm_int(b, 0));
            break;
         }
         case nir_intrinsic_store_output:
            b->cursor = nir_before_instr(instr);
            nir_store_var(b, fold_var(&now, fold_slot(intr)), intr->src[0].ssa,
                          0x1);
            nir_instr_remove(instr);
            break;
         case nir_intrinsic_emit_vertex: {
            b->cursor = nir_before_instr(instr);
            nir_def *hit = nir_ieq_imm(b, want, vertex++);
            for (unsigned s = 0; s < KK_FOLD_SLOTS; s++) {
               nir_variable *picked = outputs[s].picked;
               if (picked)
                  nir_store_var(b, picked,
                                nir_bcsel(b, hit,
                                          nir_load_var(b, now.var[s]),
                                          nir_load_var(b, picked)),
                                0x1);
            }
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_end_primitive:
            nir_instr_remove(instr);
            break;
         case nir_intrinsic_load_primitive_id:
            nir_def_replace(&intr->def, prim);
            break;
         case nir_intrinsic_load_invocation_id:
            nir_def_replace(&intr->def, invocation);
            break;
         default:
            break;
         }
      }
   }
   b->cursor = nir_after_impl(b->impl);
}

/* topology[corner] */
static nir_def *
fold_lookup(nir_builder *b, const uint8_t *topology, unsigned count,
            nir_def *corner)
{
   nir_def *v = nir_imm_int(b, topology[0]);
   for (unsigned i = 1; i < count; i++)
      v = nir_bcsel(b, nir_ieq_imm(b, corner, i),
                    nir_imm_int(b, topology[i]), v);
   return v;
}

nir_shader *
kk_nir_fold_gs(const nir_shader *vs, const nir_shader *gs,
               struct kk_fold_info *info)
{
   const enum mesa_prim prim = u_decomposed_prim(gs->info.gs.output_primitive);
   const unsigned vertices_in = gs->info.gs.vertices_in;
   struct fold_shape shape = {0};

   *info = (struct kk_fold_info){0};

   if (gs->xfb_info || vs->xfb_info ||
       (vs->constant_data_size && gs->constant_data_size) ||
       vertices_in == 0 || vertices_in > 3) {
      info->why = KK_FOLD_STAGES;
      return NULL;
   }

   info->why = fold_check_vs(vs);
   if (info->why == KK_FOLD_OK)
      info->why = fold_check_gs(gs, prim, &shape);
   if (info->why != KK_FOLD_OK)
      return NULL;

   const unsigned invocations = gs->info.gs.invocations;
   info->prim = prim;
   info->vertices_in = vertices_in;
   info->indices = shape.count * invocations;
   info->cost =
      info->indices * (vertices_in * fold_instrs(vs) + fold_instrs(gs));
   if (info->cost > KK_FOLD_MAX_COST) {
      info->why = KK_FOLD_COST;
      return NULL;
   }

   /* The geometry program's shader without its body */
   nir_shader *nir = nir_shader_clone(NULL, gs);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list old;
   nir_cf_extract(&old, nir_before_impl(impl), nir_after_impl(impl));
   nir_cf_delete(&old);
   nir->info.stage = MESA_SHADER_VERTEX;
   memset(&nir->info.vs, 0, sizeof(nir->info.vs));
   nir->info.float_controls_execution_mode |=
      vs->info.float_controls_execution_mode;
   nir->scratch_size = MAX2(vs->scratch_size, gs->scratch_size);
   if (vs->constant_data_size) {
      nir->constant_data =
         ralloc_memdup(nir, vs->constant_data, vs->constant_data_size);
      nir->constant_data_size = vs->constant_data_size;
   }

   nir_builder build = nir_builder_at(nir_after_impl(impl));
   nir_builder *b = &build;

   nir_def *id = nir_load_vertex_id(b);
   nir_def *primitive = nir_udiv_imm(b, id, info->indices);
   nir_def *rest =
      nir_isub(b, id, nir_imul_imm(b, primitive, info->indices));
   nir_def *invocation = nir_udiv_imm(b, rest, shape.count);
   nir_def *corner =
      nir_isub(b, rest, nir_imul_imm(b, invocation, shape.count));
   nir_def *want = fold_lookup(b, shape.topology[0], shape.count, corner);
   if (memcmp(shape.topology[0], shape.topology[1], shape.count)) {
      nir_def *last = fold_lookup(b, shape.topology[1], shape.count, corner);
      want = nir_bcsel(b, nir_ine_imm(b, nir_load_provoking_last(b), 0), last,
                       want);
   }

   nir_def *params = nir_load_geometry_param_buffer_poly(b);
   nir_def *index_size = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, params, offsetof(struct kk_fold_params, index_size)));
   nir_def *base = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, params, offsetof(struct kk_fold_params, base_vertex)));
   nir_def *first = nir_imul_imm(b, primitive, vertices_in);

   nir_def *number[3];
   for (unsigned v = 0; v < vertices_in; v++)
      number[v] =
         fold_fetch_index(b, params, index_size, nir_iadd_imm(b, first, v));

   struct fold_vars in[3] = {{0}};
   struct fold_output *outputs =
      rzalloc_array(NULL, struct fold_output, KK_FOLD_SLOTS);
   for (unsigned v = 0; v < vertices_in; v++) {
      in[v].impl = impl;
      fold_append(b, vs);
      fold_link_vs(b, &in[v], id, number[v], base);
   }
   fold_append(b, gs);
   fold_link_gs(b, in, vertices_in, outputs, primitive, invocation, want);

   /* The passes that adjust the position expect one store of all of it */
   struct fold_output *pos = &outputs[VARYING_SLOT_POS * 4];
   const struct fold_output *known = NULL;
   nir_def *xyzw[4];
   for (unsigned c = 0; c < 4; c++) {
      if (pos[c].picked)
         known = &pos[c];
      xyzw[c] = pos[c].picked ? nir_load_var(b, pos[c].picked)
                              : nir_imm_int(b, 0);
   }
   if (known)
      nir_store_output(b, nir_vec(b, xyzw, 4), nir_imm_int(b, known->offset),
                       .base = known->base, .component = 0,
                       .write_mask = 0xf, .src_type = known->type,
                       .io_semantics = known->sem);

   for (unsigned s = 0; s < KK_FOLD_SLOTS; s++) {
      const struct fold_output *o = &outputs[s];
      if (o->picked && s / 4 != VARYING_SLOT_POS)
         nir_store_output(b, nir_load_var(b, o->picked),
                          nir_imm_int(b, o->offset), .base = o->base,
                          .component = o->component, .write_mask = 0x1,
                          .src_type = o->type, .io_semantics = o->sem);
   }
   ralloc_free(outputs);

   /* The copies brought their own indices, liveness needs unique ones */
   nir_index_ssa_defs(impl);
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);
   nir->info.io_lowered = true;
   return nir;
}
