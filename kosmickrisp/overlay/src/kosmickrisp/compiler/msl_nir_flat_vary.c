/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

/* What can make the outputs of a vertex shader differ between the vertices of
 * one instance? Metal's [[flat]] takes the first vertex of a primitive; a draw
 * whose last vertex provokes needs its indices reordered (and its render pass
 * split) only if a flat value differs between the vertices.
 *
 * Runs on the final SSA NIR, where attributes are already fetches through the
 * root table. Every value gets a set of causes: attribute slots that are
 * fetched per vertex, or "vertex" for anything that differs per vertex
 * whatever the draw. Causes flow through data and control. The shader is only
 * read. Everything the pass does not know makes the whole shader unknown:
 * a wrong "same" shows a wrong picture, a wrong "differs" only costs a
 * reorder, as before. */

#include "nir_to_msl.h"
#include "nir.h"

/* Bits 0-31: attribute slots; then: */
#define VARY_VERTEX (1ull << 32)

struct vary_ctx {
   uint64_t *defs;   /* by nir_def::index */
   uint64_t *blocks; /* by nir_block::index: what decides whether it runs */
   uint64_t out[32];
   uint32_t written;
   const char *unknown;
   bool progress;
};

static uint64_t
src_vary(const struct vary_ctx *ctx, const nir_src *src)
{
   return ctx->defs[src->ssa->index];
}

static bool
or_src(nir_src *src, void *data)
{
   uint64_t **s = data;
   *s[0] |= s[1][src->ssa->index];
   return true;
}

static uint64_t
srcs_vary(const struct vary_ctx *ctx, nir_instr *instr)
{
   uint64_t vary = 0;
   uint64_t *s[2] = {&vary, ctx->defs};
   nir_foreach_src(instr, or_src, s);
   return vary;
}

static void
set_vary(struct vary_ctx *ctx, uint64_t *dst, uint64_t vary)
{
   if (vary & ~*dst) {
      *dst |= vary;
      ctx->progress = true;
   }
}

/* cond tests the "per instance" bit of an attribute's fetch word (the choice
 * kk_nir_lower_vbo_generic emits): returns the attribute's slot, else -1.
 * *instanced: the value cond has for a per-instance attribute. */
static int
instanced_test(nir_def *def, bool *instanced)
{
   nir_scalar cond = nir_get_scalar(def, 0);
   *instanced = true;
   if (def->num_components != 1)
      return -1;
   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      cond = nir_scalar_chase_alu_src(cond, 0);
      *instanced = !*instanced;
   }
   if (!nir_scalar_is_alu(cond))
      return -1;
   const nir_op op = nir_scalar_alu_op(cond);
   if (op != nir_op_ine && op != nir_op_ieq)
      return -1;
   if (op == nir_op_ieq)
      *instanced = !*instanced;

   nir_scalar masked = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar zero = nir_scalar_chase_alu_src(cond, 1);
   if (nir_scalar_is_const(masked))
      SWAP(masked, zero);
   if (!nir_scalar_is_const(zero) || nir_scalar_as_uint(zero) != 0 ||
       !nir_scalar_is_alu(masked) || nir_scalar_alu_op(masked) != nir_op_iand)
      return -1;

   nir_scalar word = nir_scalar_chase_alu_src(masked, 0);
   nir_scalar bit = nir_scalar_chase_alu_src(masked, 1);
   if (nir_scalar_is_const(word))
      SWAP(word, bit);
   if (!nir_scalar_is_const(bit) ||
       nir_scalar_as_uint(bit) != MSL_ATTRIB_FETCH_INSTANCED ||
       !nir_scalar_is_intrinsic(word) || word.comp != 0 ||
       word.def->bit_size != 32 ||
       nir_scalar_intrinsic_op(word) != nir_intrinsic_load_global_constant)
      return -1;

   nir_scalar addr = nir_get_scalar(
      nir_def_as_intrinsic(word.def)->src[0].ssa, 0);
   if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_iadd)
      return -1;
   nir_scalar root = nir_scalar_chase_alu_src(addr, 0);
   nir_scalar offs = nir_scalar_chase_alu_src(addr, 1);
   if (nir_scalar_is_const(root))
      SWAP(root, offs);
   if (!nir_scalar_is_const(offs) || !nir_scalar_is_intrinsic(root) ||
       nir_scalar_intrinsic_op(root) != nir_intrinsic_load_buffer_ptr_kk ||
       nir_intrinsic_binding(nir_def_as_intrinsic(root.def)) != 0)
      return -1;
   const uint64_t o = nir_scalar_as_uint(offs) - MSL_ROOT_ATTRIB_FETCH;
   return o < 32 * 4 && o % 4 == 0 ? (int)(o / 4) : -1;
}

/* vary comes from the side of the choice only a per-vertex attribute takes */
static uint64_t
per_vertex_side(uint64_t vary, int slot)
{
   return slot >= 0 && (vary & VARY_VERTEX) ? 1ull << slot : vary;
}

static void
visit_alu(struct vary_ctx *ctx, nir_alu_instr *alu, uint64_t ctrl)
{
   uint64_t vary = srcs_vary(ctx, &alu->instr);
   if (alu->op == nir_op_bcsel && alu->def.num_components == 1) {
      bool instanced;
      nir_scalar cond = nir_scalar_resolved(alu->src[0].src.ssa,
                                            alu->src[0].swizzle[0]);
      const int slot = instanced_test(cond.def, &instanced);
      if (slot >= 0) {
         const unsigned vertex_side = instanced ? 2 : 1;
         vary = src_vary(ctx, &alu->src[0].src) |
                src_vary(ctx, &alu->src[3 - vertex_side].src) |
                per_vertex_side(src_vary(ctx, &alu->src[vertex_side].src), slot);
      }
   }
   set_vary(ctx, &ctx->defs[alu->def.index], vary | ctrl);
}

static void
visit_phi(struct vary_ctx *ctx, nir_phi_instr *phi, uint64_t ctrl)
{
   /* The join of an if on an attribute's rate: its per-vertex side */
   nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
   nir_block *vertex_side = NULL;
   int slot = -1;
   if (prev && prev->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(prev);
      bool instanced;
      slot = instanced_test(nif->condition.ssa, &instanced);
      if (slot >= 0)
         vertex_side = instanced ? nir_if_last_else_block(nif)
                                 : nir_if_last_then_block(nif);
   }

   uint64_t vary = ctrl;
   nir_foreach_phi_src(src, phi) {
      const uint64_t v = src_vary(ctx, &src->src) | ctx->blocks[src->pred->index];
      vary |= src->pred == vertex_side ? per_vertex_side(v, slot) : v;
   }
   set_vary(ctx, &ctx->defs[phi->def.index], vary);
}

static void
visit_store_output(struct vary_ctx *ctx, nir_intrinsic_instr *intr,
                   uint64_t ctrl)
{
   const nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   const nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*offset)) {
      ctx->unknown = "indirect output";
      return;
   }
   const unsigned loc = io.location + nir_src_as_uint(*offset);
   if (loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31)
      return;
   ctx->written |= BITFIELD_BIT(loc - VARYING_SLOT_VAR0);
   set_vary(ctx, &ctx->out[loc - VARYING_SLOT_VAR0],
            src_vary(ctx, &intr->src[0]) | ctrl);
}

static void
visit_intrinsic(struct vary_ctx *ctx, nir_intrinsic_instr *intr, uint64_t ctrl)
{
   uint64_t vary = 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
      visit_store_output(ctx, intr, ctrl);
      return;

   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_vertex_id_zero_base:
      vary = VARY_VERTEX;
      break;

   /* The same for every vertex of an instance */
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_buffer_ptr_kk:
   case nir_intrinsic_load_per_draw_ptr_kk:
      break;

   /* Reads: the same address or coordinates read the same memory. The
    * shader itself writes none (any store ends in the default). */
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_sampler_handle_kk:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_size:
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_ATOMIC))) {
         ctx->unknown = "volatile read";
         return;
      }
      vary = srcs_vary(ctx, &intr->instr);
      break;

   default:
      ctx->unknown = nir_intrinsic_infos[intr->intrinsic].name;
      return;
   }
   set_vary(ctx, &ctx->defs[intr->def.index], vary | ctrl);
}

static void
visit_block(struct vary_ctx *ctx, nir_block *block, uint64_t ctrl)
{
   set_vary(ctx, &ctx->blocks[block->index], ctrl);
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
         visit_alu(ctx, nir_instr_as_alu(instr), ctrl);
         break;
      case nir_instr_type_load_const:
      case nir_instr_type_undef: /* printed as 0 */
         break;
      case nir_instr_type_phi:
         visit_phi(ctx, nir_instr_as_phi(instr), ctrl);
         break;
      case nir_instr_type_intrinsic:
         visit_intrinsic(ctx, nir_instr_as_intrinsic(instr), ctrl);
         break;
      case nir_instr_type_tex: {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (nir_tex_instr_has_implicit_derivative(tex))
            ctx->unknown = "implicit derivative";
         set_vary(ctx, &ctx->defs[tex->def.index], srcs_vary(ctx, instr) | ctrl);
         break;
      }
      case nir_instr_type_jump: {
         /* break and continue are the loop's (loop_vary) */
         const nir_jump_type type = nir_instr_as_jump(instr)->type;
         if (type != nir_jump_break && type != nir_jump_continue)
            ctx->unknown = "jump";
         break;
      }
      default:
         ctx->unknown = "instruction type";
         break;
      }
   }
}

/* Every condition inside a loop can decide how often it runs, and so all it
 * computes, also for the code behind it */
static uint64_t
loop_vary(const struct vary_ctx *ctx, struct exec_list *list)
{
   uint64_t vary = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         vary |= src_vary(ctx, &nif->condition) |
                 loop_vary(ctx, &nif->then_list) |
                 loop_vary(ctx, &nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         vary |= loop_vary(ctx, &nir_cf_node_as_loop(node)->body);
      }
   }
   return vary;
}

static void
visit_cf_list(struct vary_ctx *ctx, struct exec_list *list, uint64_t ctrl)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         visit_block(ctx, nir_cf_node_as_block(node), ctrl);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         const uint64_t c = ctrl | src_vary(ctx, &nif->condition);
         visit_cf_list(ctx, &nif->then_list, c);
         visit_cf_list(ctx, &nif->else_list, c);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop))
            ctx->unknown = "continue construct";
         visit_cf_list(ctx, &loop->body, ctrl | loop_vary(ctx, &loop->body));
         break;
      }
      default:
         ctx->unknown = "control flow";
         break;
      }
   }
}

void
msl_nir_gather_flat_vary(nir_shader *nir, struct msl_flat_vary *vary)
{
   memset(vary, 0, sizeof(*vary));
   vary->unknown = "not a vertex shader";
   if (nir->info.stage != MESA_SHADER_VERTEX)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index);
   struct vary_ctx ctx = {
      .defs = calloc(MAX2(impl->ssa_alloc, 1u), sizeof(uint64_t)),
      .blocks = calloc(MAX2(impl->num_blocks, 1u), sizeof(uint64_t)),
   };
   vary->unknown = "out of memory";
   if (ctx.defs && ctx.blocks) {
      do {
         ctx.progress = false;
         visit_cf_list(&ctx, &impl->body, 0);
      } while (ctx.progress && !ctx.unknown);
      vary->unknown = ctx.unknown;
   }
   free(ctx.defs);
   free(ctx.blocks);
   if (vary->unknown)
      return;

   vary->known = true;
   vary->written = ctx.written;
   for (unsigned i = 0; i < 32; i++) {
      vary->attribs[i] = (uint32_t)ctx.out[i];
      if (ctx.out[i] & VARY_VERTEX)
         vary->per_vertex |= BITFIELD_BIT(i);
   }
}

enum msl_flat_input
msl_nir_flat_input(nir_intrinsic_instr *intr, uint32_t *vars)
{
   *vars = 0;
   if (intr->intrinsic != nir_intrinsic_load_input)
      return MSL_FLAT_INPUT_NONE;

   const nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   /* Metal attributes of the whole primitive, not varyings: the primitive and
    * view are the same whichever vertex provokes, and layer/viewport are
    * written uniformly per primitive by any sane VS. */
   switch (io.location) {
   case VARYING_SLOT_PRIMITIVE_ID:
   case VARYING_SLOT_LAYER:
   case VARYING_SLOT_VIEWPORT:
   case VARYING_SLOT_VIEW_INDEX:
      return MSL_FLAT_INPUT_NONE;
   default:
      break;
   }

   const nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*offset))
      return MSL_FLAT_INPUT_UNKNOWN;
   const unsigned loc = io.location + nir_src_as_uint(*offset);
   if (loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31)
      return MSL_FLAT_INPUT_UNKNOWN;
   *vars = BITFIELD_BIT(loc - VARYING_SLOT_VAR0);
   return MSL_FLAT_INPUT_VAR;
}
