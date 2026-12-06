/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

/* MacGlantine lowers each guest HMMA.F16 (m16n8k8 / m16n8k16 warp MMA with f16
 * accumulation) to a call of one shared SPIR-V helper function marked
 * DontInline (emit_spirv_tensor.cpp). The common Vulkan code and
 * msl_preprocess_nir inline it anyway, so a program with hundreds of HMMA
 * sites gets hundreds of copies of the helper's loop, and Metal takes minutes
 * to compile it.
 *
 * This pass runs right after spirv_to_nir, before any inlining. It recognises
 * the helper by its exact NIR (a hash over the signature, the locals and the
 * whole body, with opcodes and enums by name so a Mesa renumbering keeps it)
 * and replaces each call with nir_intrinsic_hmma_f16_kk. nir_to_msl then emits
 * the helper once per shader as an MSL function and calls it: on simdgroup
 * matrices (kk_hmma_hw_k8/k16) where kk_shader.c allows it, else the software
 * form (kk_hmma_f16_k8/k16).
 *
 * Both MSL forms reimplement the SPIR-V helper of exactly the recognised
 * version. Any other body (another emulator version, other NIR from a Mesa
 * change, other float controls) does not match, and the function is inlined
 * as before. To accept a new helper version, check that both forms in
 * nir_to_msl.c still computes exactly what it does, then add its hash below
 * (the "not recognised" message prints it).
 */

#include "nir_to_msl.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/hash_table.h"

static const struct {
   unsigned k;
   const char *hash;
} known_helpers[] = {
   {8, "3779a895888b6b97f1b332e29c43ba44f41c641c6b5aca8d8f81428d0d95bcfb"},
   {16, "08f88adb2b4ff8798257c909b207409acd069ed4d38e6bdd91f11fa6857cd925"},
};

struct fingerprint {
   struct mesa_blake3 ctx;
   nir_function_impl *impl;
   bool ok;
};

static void
fp_u32(struct fingerprint *fp, uint32_t v)
{
   _mesa_blake3_update(&fp->ctx, &v, sizeof(v));
}

static void
fp_u64(struct fingerprint *fp, uint64_t v)
{
   _mesa_blake3_update(&fp->ctx, &v, sizeof(v));
}

static void
fp_str(struct fingerprint *fp, const char *s)
{
   _mesa_blake3_update(&fp->ctx, s, strlen(s) + 1);
}

static void
fp_type(struct fingerprint *fp, const struct glsl_type *type)
{
   fp_str(fp, type ? glsl_get_type_name(type) : "");
}

/* Enum values go in by name, so a renumbering in a Mesa update does not
 * change the hash; an unknown value hashes as its number. */
static void
fp_named(struct fingerprint *fp, uint32_t v, const char *const *names,
         unsigned count)
{
   if (v < count && names[v])
      fp_str(fp, names[v]);
   else
      fp_u32(fp, v);
}

#define FP_NAMED(fp, v, ...)                                                   \
   do {                                                                        \
      static const char *const names_[] = {__VA_ARGS__};                      \
      fp_named(fp, v, names_, ARRAY_SIZE(names_));                             \
   } while (0)

/* Bitmasks bit by bit, by name */
static void
fp_bits(struct fingerprint *fp, uint32_t bits, const uint32_t *values,
        const char *const *names, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      if (bits & values[i])
         fp_str(fp, names[i]);
      bits &= ~values[i];
   }
   fp_u32(fp, bits);
}

static void
fp_modes(struct fingerprint *fp, nir_variable_mode modes)
{
   static const uint32_t values[] = {
      nir_var_shader_in,  nir_var_shader_out, nir_var_shader_temp,
      nir_var_function_temp, nir_var_uniform, nir_var_mem_ubo,
      nir_var_system_value, nir_var_mem_ssbo, nir_var_mem_shared,
      nir_var_mem_global, nir_var_mem_push_const, nir_var_mem_constant,
      nir_var_image,
   };
   static const char *const names[] = {
      "shader_in", "shader_out", "shader_temp", "function_temp", "uniform",
      "mem_ubo", "system_value", "mem_ssbo", "mem_shared", "mem_global",
      "mem_push_const", "mem_constant", "image",
   };
   fp_bits(fp, modes, values, names, ARRAY_SIZE(values));
}

static void
fp_fp_math(struct fingerprint *fp, uint32_t ctrl)
{
   static const uint32_t values[] = {
      nir_fp_preserve_signed_zero, nir_fp_preserve_inf, nir_fp_preserve_nan,
      nir_fp_no_contract, nir_fp_no_reassoc, nir_fp_no_transform,
   };
   static const char *const names[] = {
      "preserve_signed_zero", "preserve_inf", "preserve_nan",
      "no_contract", "no_reassoc", "no_transform",
   };
   fp_bits(fp, ctrl, values, names, ARRAY_SIZE(values));
}

static void
fp_def(struct fingerprint *fp, const nir_def *def)
{
   fp_u32(fp, def->index);
   fp_u32(fp, def->num_components);
   fp_u32(fp, def->bit_size);
}

static void
fp_src(struct fingerprint *fp, const nir_src *src)
{
   fp_u32(fp, src->ssa->index);
}

/* Variables by position: impl locals, or the shader variable's mode, system
 * value and type (the helper reads SubgroupLocalInvocationId). The helper's
 * locals have no initializers. */
static void
fp_var(struct fingerprint *fp, const nir_variable *var)
{
   unsigned i = 0;
   nir_foreach_function_temp_variable(local, fp->impl) {
      if (local == var) {
         fp_str(fp, "local");
         fp_u32(fp, i);
         fp_type(fp, var->type);
         return;
      }
      i++;
   }
   fp_modes(fp, var->data.mode);
   if (var->data.mode == nir_var_system_value)
      fp_str(fp, gl_system_value_name(var->data.location));
   else
      fp->ok = false;
   fp_type(fp, var->type);
}

static void
fp_instr(struct fingerprint *fp, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      fp_str(fp, "alu");
      fp_str(fp, nir_op_infos[alu->op].name);
      fp_fp_math(fp, alu->fp_math_ctrl);
      fp_str(fp, alu->no_signed_wrap ? "nsw" : "");
      fp_str(fp, alu->no_unsigned_wrap ? "nuw" : "");
      fp_def(fp, &alu->def);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         fp_src(fp, &alu->src[i].src);
         _mesa_blake3_update(&fp->ctx, alu->src[i].swizzle,
                             sizeof(alu->src[i].swizzle));
      }
      break;
   }
   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      fp_str(fp, "deref");
      fp_modes(fp, deref->modes);
      fp_type(fp, deref->type);
      fp_def(fp, &deref->def);
      switch (deref->deref_type) {
      case nir_deref_type_var:
         fp_str(fp, "var");
         fp_var(fp, deref->var);
         break;
      case nir_deref_type_array:
         fp_str(fp, "array");
         fp_src(fp, &deref->parent);
         fp_src(fp, &deref->arr.index);
         break;
      case nir_deref_type_struct:
         fp_str(fp, "struct");
         fp_src(fp, &deref->parent);
         fp_u32(fp, deref->strct.index);
         break;
      case nir_deref_type_cast:
         fp_str(fp, "cast");
         fp_src(fp, &deref->parent);
         break;
      default:
         fp->ok = false;
         break;
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      fp_str(fp, "intrinsic");
      fp_str(fp, info->name);
      fp_u32(fp, intr->num_components);
      if (info->has_dest)
         fp_def(fp, &intr->def);
      for (unsigned i = 0; i < info->num_srcs; i++)
         fp_src(fp, &intr->src[i]);
      for (unsigned i = 0; i < info->num_indices; i++) {
         /* The helper's indices are counts, masks and access flags */
         fp_str(fp, nir_intrinsic_index_names[info->indices[i]]);
         fp_u32(fp, intr->const_index[i]);
      }
      break;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *load = nir_instr_as_load_const(instr);
      fp_str(fp, "load_const");
      fp_def(fp, &load->def);
      for (unsigned i = 0; i < load->def.num_components; i++)
         fp_u64(fp, nir_const_value_as_uint(load->value[i], load->def.bit_size));
      break;
   }
   case nir_instr_type_undef:
      fp_str(fp, "undef");
      fp_def(fp, &nir_instr_as_undef(instr)->def);
      break;
   case nir_instr_type_jump:
      fp_str(fp, "jump");
      FP_NAMED(fp, nir_instr_as_jump(instr)->type,
               [nir_jump_return] = "return", [nir_jump_halt] = "halt",
               [nir_jump_break] = "break", [nir_jump_continue] = "continue",
               [nir_jump_goto] = "goto", [nir_jump_goto_if] = "goto_if");
      break;
   default:
      /* Calls, phis, textures: not in the helper */
      fp->ok = false;
      break;
   }
}

static void
fp_cf_list(struct fingerprint *fp, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         fp_str(fp, "block");
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            fp_instr(fp, instr);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         fp_str(fp, "if");
         fp_src(fp, &nif->condition);
         FP_NAMED(fp, nif->control,
                  [nir_selection_control_none] = "none",
                  [nir_selection_control_flatten] = "flatten",
                  [nir_selection_control_dont_flatten] = "dont_flatten",
                  [nir_selection_control_divergent_always_taken] =
                     "divergent_always_taken");
         fp_cf_list(fp, &nif->then_list);
         fp_str(fp, "else");
         fp_cf_list(fp, &nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         fp_str(fp, "loop");
         FP_NAMED(fp, loop->control, [nir_loop_control_none] = "none",
                  [nir_loop_control_unroll] = "unroll",
                  [nir_loop_control_dont_unroll] = "dont_unroll");
         fp_cf_list(fp, &loop->body);
         fp_str(fp, "continue_construct");
         fp_cf_list(fp, &loop->continue_list);
         break;
      }
      default:
         fp->ok = false;
         break;
      }
      fp_str(fp, "end");
   }
}

static bool
param_is(const nir_parameter *param, unsigned num_components)
{
   return !param->is_return && param->num_components == num_components &&
          param->bit_size == 32;
}

/* Returns K (8 or 16) when func is the recognised helper, 0 otherwise. */
static unsigned
match_helper(nir_function *func)
{
   const nir_parameter *params = func->params;
   const struct glsl_type *ret = func->num_params ? params[0].type : NULL;
   if (func->is_entrypoint || !func->impl || !func->dont_inline ||
       func->num_params != 4 || !params[0].is_return || !ret ||
       glsl_without_array(ret) != ret || !glsl_type_is_vector(ret) ||
       glsl_get_base_type(ret) != GLSL_TYPE_UINT ||
       glsl_get_vector_elements(ret) != 2 || !param_is(&params[1], 4) ||
       !param_is(&params[2], 2) || !param_is(&params[3], 2))
      return 0;

   /* The helper has no OpName today; a named function must say it is one */
   if (func->name && strncmp(func->name, "eglantine_hmma", 14))
      return 0;

   struct fingerprint fp = {.impl = func->impl, .ok = true};
   _mesa_blake3_init(&fp.ctx);
   nir_index_ssa_defs(func->impl);
   for (unsigned i = 0; i < func->num_params; i++) {
      fp_u32(&fp, params[i].num_components);
      fp_u32(&fp, params[i].bit_size);
      fp_u32(&fp, params[i].is_return);
      fp_type(&fp, params[i].type);
   }
   nir_foreach_function_temp_variable(var, func->impl) {
      fp_type(&fp, var->type);
      if (var->constant_initializer || var->pointer_initializer)
         fp.ok = false;
   }
   fp_cf_list(&fp, &func->impl->body);

   blake3_hash hash;
   _mesa_blake3_final(&fp.ctx, hash);
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, hash);

   if (fp.ok) {
      for (unsigned i = 0; i < ARRAY_SIZE(known_helpers); i++) {
         if (!strcmp(hex, known_helpers[i].hash))
            return known_helpers[i].k;
      }
   }

   static uint32_t reported;
   if (!p_atomic_xchg(&reported, 1))
      fprintf(stderr,
              "kk: HMMA-like helper not recognised (hash %s), inlining it\n",
              fp.ok ? hex : "n/a");
   return 0;
}

static void
replace_call(nir_builder *b, nir_call_instr *call, unsigned k)
{
   b->cursor = nir_before_instr(&call->instr);
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *d = nir_hmma_f16_kk(b, call->params[1].ssa, call->params[2].ssa,
                                call->params[3].ssa, lane, .base = k);
   nir_store_deref(b, nir_src_as_deref(call->params[0]), d, 0x3);
   nir_instr_remove(&call->instr);
}

bool
msl_nir_lower_hmma_calls(nir_shader *nir)
{
   struct hash_table *helpers = NULL;
   nir_foreach_function(func, nir) {
      unsigned k = match_helper(func);
      if (!k)
         continue;
      if (!helpers)
         helpers = _mesa_pointer_hash_table_create(NULL);
      _mesa_hash_table_insert(helpers, func, (void *)(uintptr_t)k);
   }
   if (!helpers)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_call)
               continue;
            nir_call_instr *call = nir_instr_as_call(instr);
            struct hash_entry *entry =
               _mesa_hash_table_search(helpers, call->callee);
            if (!entry)
               continue;
            replace_call(&b, call, (uintptr_t)entry->data);
            impl_progress = true;
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   _mesa_hash_table_destroy(helpers, NULL);
   return progress;
}

/* HMMA layout forwarding. Each hmma_f16_kk on simdgroup matrices (FLAGS = 1)
 * converts A, B and C from the Nvidia fragment layout to the
 * simdgroup_matrix thread_elements() layout and D back, 12 shuffles per call,
 * and most of them are redundant: a network feeds one call's D into the
 * next one's A or C, C is often zero, and weights are reused. This pass
 * splits every such call into its pieces, per 32-bit register:
 *
 *    zz_hmma_a_kk   A or C register to matrix (one shuffle)
 *    zz_hmma_b_kk   B register to matrix (two shuffles)
 *    zz_hmma_core_kk   one 8x8 D tile: an MMA per K = 8 step, each rounded
 *                   to f16 (the helper's midpoint rounding)
 *    zz_hmma_core2_kk  both D tiles of a call
 *    zz_hmma_d_kk   D matrix to register (one shuffle)
 *
 * and while doing so
 *  - takes the matrix a D conversion came from instead of converting it
 *    back (A and C share D's layout: the conversions are inverse lane
 *    permutations),
 *  - turns a constant A or C (zero C) into the same constant, and a constant
 *    B whose two halves are equal,
 *  - reuses a conversion of the same SSA value that dominates the call.
 * Dead code elimination then drops conversions back that nothing reads and
 * D tiles nobody uses. All of it is the helper's arithmetic on the same
 * values: bit-identical, under the helper's contract that every lane takes
 * part in every call (the guest's mma.sync is .aligned), which then holds
 * where each piece sits (at the call) and where a reused conversion was made
 * (an earlier call). SSA values only: a loop-carried value is a phi, never
 * the same value as the previous iteration's.
 *
 * The cores are inline (FLAGS = 1) up to inline_max calls in the shader,
 * else shared noinline functions: one call for both D tiles of a site
 * (zz_hmma_core2_kk, as the unsplit helper), or for the one tile left alive.
 * Inline is slightly faster code, but the Metal backend's time grows with it
 * (the video network has up to 768 calls), see MSL_HMMA_INLINE_MAX.
 * MESA_KK_DEBUG=nohmmafwd keeps the unsplit call.
 */
struct hmma_conv {
   nir_intrinsic_op op;
   unsigned comp;
   nir_def *lane;
   nir_def *mat;
};

struct hmma_fwd {
   nir_builder b;
   /* nir_def * of the converted value -> util_dynarray of hmma_conv */
   struct hash_table *convs;
   void *mem;
   struct msl_hmma_fwd_stats *stats;
};

/* Both are the lane's own index (the layout permutations are functions of
 * it), as msl_nir_lower_hmma_calls passes it */
static bool
hmma_same_lane(nir_def *x, nir_def *y)
{
   nir_intrinsic_instr *a = nir_def_as_intrinsic_or_null(x);
   nir_intrinsic_instr *b = nir_def_as_intrinsic_or_null(y);
   return a && b && a->intrinsic == nir_intrinsic_load_subgroup_invocation &&
          b->intrinsic == nir_intrinsic_load_subgroup_invocation;
}

static nir_def *
hmma_to_mat(struct hmma_fwd *f, nir_scalar s, nir_intrinsic_op op, nir_def *lane)
{
   nir_builder *b = &f->b;
   const bool is_b = op == nir_intrinsic_zz_hmma_b_kk;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      /* Every lane holds it: the A/C permutation keeps it, the B one only
       * when it repeats its low half in the high one */
      const uint32_t v = nir_scalar_as_uint(s);
      if (!is_b || (v & 0xffff) == (v >> 16)) {
         f->stats->consts++;
         return nir_imm_int(b, v);
      }
   }
   nir_intrinsic_instr *d = nir_def_as_intrinsic_or_null(s.def);
   if (!is_b && d && d->intrinsic == nir_intrinsic_zz_hmma_d_kk &&
       hmma_same_lane(d->src[1].ssa, lane)) {
      f->stats->forwarded++;
      return d->src[0].ssa;
   }

   struct hash_entry *he = _mesa_hash_table_search(f->convs, s.def);
   struct util_dynarray *list;
   if (he) {
      list = he->data;
   } else {
      list = ralloc(f->mem, struct util_dynarray);
      util_dynarray_init(list, f->mem);
      _mesa_hash_table_insert(f->convs, s.def, list);
   }
   nir_block *here = nir_cursor_current_block(b->cursor);
   util_dynarray_foreach(list, struct hmma_conv, c) {
      /* An earlier conversion in this block lies before the cursor (calls
       * are split in order); one in another block must dominate */
      nir_block *at = nir_def_block(c->mat);
      if (c->op == op && c->comp == s.comp && hmma_same_lane(c->lane, lane) &&
          (at == here || nir_block_dominates(at, here))) {
         f->stats->reused++;
         return c->mat;
      }
   }
   nir_def *x = nir_channel(b, s.def, s.comp);
   nir_def *mat = is_b ? nir_zz_hmma_b_kk(b, x, lane) : nir_zz_hmma_a_kk(b, x, lane);
   struct hmma_conv c = {op, s.comp, lane, mat};
   util_dynarray_append(list, c);
   f->stats->converted[is_b]++;
   return mat;
}

static void
hmma_split(struct hmma_fwd *f, nir_intrinsic_instr *in, bool inline_core)
{
   nir_builder *b = &f->b;
   b->cursor = nir_before_instr(&in->instr);
   const unsigned steps = nir_intrinsic_base(in) / 8;
   nir_def *lane = in->src[3].ssa;
   const nir_intrinsic_op A = nir_intrinsic_zz_hmma_a_kk, B = nir_intrinsic_zz_hmma_b_kk;

   /* B tile i of step k is register k of B; A tile of D row r at step k is
    * register r + 2k of A; C and D row r are register r */
   nir_def *bm[2], *am[2][2], *d[2];
   for (unsigned k = 0; k < steps; k++)
      bm[k] = hmma_to_mat(f, nir_get_scalar(in->src[1].ssa, k), B, lane);
   for (unsigned r = 0; r < 2; r++) {
      for (unsigned k = 0; k < steps; k++)
         am[r][k] = hmma_to_mat(f, nir_get_scalar(in->src[0].ssa, r + 2 * k), A, lane);
   }
   nir_def *c[2];
   for (unsigned r = 0; r < 2; r++)
      c[r] = hmma_to_mat(f, nir_get_scalar(in->src[2].ssa, r), A, lane);
   if (inline_core) {
      for (unsigned r = 0; r < 2; r++) {
         nir_def *core = nir_zz_hmma_core_kk(b, nir_vec(b, am[r], steps), nir_vec(b, bm, steps), c[r],
                                             .flags = 1);
         d[r] = nir_zz_hmma_d_kk(b, core, lane);
      }
   } else {
      /* One call for both tiles, as the unsplit helper (K = 8 repeats its
       * tiles in the unused step-1 slots) */
      nir_def *a4[4] = {am[0][0], am[1][0], am[0][steps - 1], am[1][steps - 1]};
      nir_def *b2[2] = {bm[0], bm[steps - 1]};
      nir_def *core = nir_zz_hmma_core2_kk(b, nir_vec(b, a4, 4), nir_vec(b, b2, 2), nir_vec(b, c, 2),
                                           .base = steps * 8);
      for (unsigned r = 0; r < 2; r++)
         d[r] = nir_zz_hmma_d_kk(b, nir_channel(b, core, r), lane);
   }
   nir_def_replace(&in->def, nir_vec2(b, d[0], d[1]));
   f->stats->sites++;
}

bool
msl_nir_forward_hmma(nir_shader *nir, unsigned inline_max, struct msl_hmma_fwd_stats *stats)
{
   struct msl_hmma_fwd_stats dummy;
   if (!stats)
      stats = &dummy;
   memset(stats, 0, sizeof(*stats));

   unsigned sites = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_hmma_f16_kk &&
                nir_intrinsic_flags(nir_instr_as_intrinsic(instr)))
               sites++;
         }
      }
   }
   if (!sites)
      return false;
   stats->inline_core = sites <= inline_max;

   nir_foreach_function_impl(impl, nir) {
      struct hmma_fwd f = {.b = nir_builder_create(impl), .stats = stats};
      f.mem = ralloc_context(NULL);
      f.convs = _mesa_pointer_hash_table_create(f.mem);
      nir_metadata_require(impl, nir_metadata_dominance);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_hmma_f16_kk || !nir_intrinsic_flags(in) ||
                (nir_intrinsic_base(in) != 8 && nir_intrinsic_base(in) != 16))
               continue;
            hmma_split(&f, in, stats->inline_core);
            impl_progress = true;
         }
      }
      ralloc_free(f.mem);
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);

   /* A two-tile call with one tile dead becomes a one-tile call (the last
    * layer of a network reads half of D), which can leave a tile of the
    * calls feeding it dead in turn */
   for (bool narrowed = !stats->inline_core; narrowed;) {
      narrowed = false;
      nir_foreach_function_impl(impl, nir) {
         nir_builder b = nir_builder_create(impl);
         bool impl_narrowed = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               const nir_component_mask_t read = in->intrinsic == nir_intrinsic_zz_hmma_core2_kk
                                                    ? nir_def_components_read(&in->def)
                                                    : 0;
               if (read != 1 && read != 2)
                  continue;
               const unsigned r = read == 2, steps = nir_intrinsic_base(in) / 8;
               b.cursor = nir_before_instr(instr);
               nir_def *a = steps == 2 ? nir_channels(&b, in->src[0].ssa, (1 | 4) << r)
                                       : nir_channel(&b, in->src[0].ssa, r);
               nir_def *bt = nir_channels(&b, in->src[1].ssa, steps == 2 ? 3 : 1);
               nir_def *core = nir_zz_hmma_core_kk(&b, a, bt, nir_channel(&b, in->src[2].ssa, r), .flags = 0);
               nir_def_replace(&in->def, nir_vec2(&b, core, core));
               impl_narrowed = true;
            }
         }
         narrowed |= nir_progress(impl_narrowed, impl, nir_metadata_control_flow);
      }
      if (narrowed) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_zz_hmma_a_kk: stats->left[0]++; break;
            case nir_intrinsic_zz_hmma_b_kk: stats->left[1]++; break;
            case nir_intrinsic_zz_hmma_core_kk: stats->left[2]++; break;
            case nir_intrinsic_zz_hmma_d_kk: stats->left[3]++; break;
            case nir_intrinsic_zz_hmma_core2_kk: stats->left[2] += 2; stats->left[4]++; break;
            default: break;
            }
         }
      }
   }
   return true;
}
