/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "nir_to_msl.h"
#include "msl_private.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_to_air.h"

static const char *
get_stage_string(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return "vertex";
   case MESA_SHADER_FRAGMENT:
      return "fragment";
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
      return "kernel";
   case MESA_SHADER_TASK:
      return "[[object]]";
   case MESA_SHADER_MESH:
      return "[[mesh]]";
   default:
      assert(0);
      return "";
   }
}

static const char *
get_entrypoint_name(nir_shader *shader)
{
   return nir_shader_get_entrypoint(shader)->function->name;
}

static const char *sysval_table[SYSTEM_VALUE_MAX] = {
   [SYSTEM_VALUE_SUBGROUP_SIZE] =
      "uint gl_SubGroupSize [[threads_per_simdgroup]]",
   [SYSTEM_VALUE_SUBGROUP_INVOCATION] =
      "uint gl_SubGroupInvocation [[thread_index_in_simdgroup]]",
   [SYSTEM_VALUE_NUM_SUBGROUPS] =
      "uint gl_NumSubGroups [[simdgroups_per_threadgroup]]",
   [SYSTEM_VALUE_SUBGROUP_ID] =
      "uint gl_SubGroupID [[simdgroup_index_in_threadgroup]]",
   [SYSTEM_VALUE_WORKGROUP_ID] =
      "uint3 gl_WorkGroupID [[threadgroup_position_in_grid]]",
   [SYSTEM_VALUE_LOCAL_INVOCATION_ID] =
      "uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]]",
   [SYSTEM_VALUE_GLOBAL_INVOCATION_ID] =
      "uint3 gl_GlobalInvocationID [[thread_position_in_grid]]",
   [SYSTEM_VALUE_NUM_WORKGROUPS] =
      "uint3 gl_NumWorkGroups [[threadgroups_per_grid]]",
   [SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
      "uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]]",
   [SYSTEM_VALUE_VERTEX_ID] = "uint gl_VertexID [[vertex_id]]",
   [SYSTEM_VALUE_INSTANCE_ID] = "uint gl_InstanceID [[instance_id]]",
   [SYSTEM_VALUE_BASE_INSTANCE] = "uint gl_BaseInstance [[base_instance]]",
   [SYSTEM_VALUE_FRAG_COORD] = "float4 gl_FragCoord [[position]]",
   [SYSTEM_VALUE_POINT_COORD] = "float2 gl_PointCoord [[point_coord]]",
   [SYSTEM_VALUE_FRONT_FACE] = "bool gl_FrontFacing [[front_facing]]",
   [SYSTEM_VALUE_LAYER_ID] = "uint gl_Layer [[render_target_array_index]]",
   [SYSTEM_VALUE_SAMPLE_ID] = "uint gl_SampleID [[sample_id]]",
   [SYSTEM_VALUE_SAMPLE_MASK_IN] = "uint gl_SampleMask [[sample_mask]]",
   [SYSTEM_VALUE_PRIMITIVE_ID] = "uint gl_PrimitiveID [[primitive_id]]",
   [SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD] =
      "float3 gl_BaryCoord [[barycentric_coord]]",
   [SYSTEM_VALUE_AMPLIFICATION_ID_KK] =
      "uint mtl_AmplificationID [[amplification_id]]",
   [SYSTEM_VALUE_FIRST_VERTEX] = "uint gl_FirstVertex [[base_vertex]]",
};
static const char *sysval_sample_mask_in_post_depth_coverage =
   "uint gl_SampleMask [[sample_mask, post_depth_coverage]]";

static void
emit_sysvals(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   bool is_frag_with_post_depth_coverage =
      ctx->shader->info.stage == MESA_SHADER_FRAGMENT &&
      ctx->shader->info.fs.post_depth_coverage;

   unsigned i;
   BITSET_FOREACH_SET(i, shader->info.system_values_read, SYSTEM_VALUE_MAX) {
      const char *sysval;
      if (is_frag_with_post_depth_coverage && i == SYSTEM_VALUE_SAMPLE_MASK_IN)
         sysval = sysval_sample_mask_in_post_depth_coverage;
      else
         sysval = sysval_table[i];

      assert(sysval);
      P_IND(ctx, "%s,\n", sysval);
   }
}

static bool
mesh_has_primitive_members(nir_shader *shader)
{
   uint64_t per_primitive =
      shader->info.outputs_written & shader->info.per_primitive_outputs;
   u_foreach_bit64(location, per_primitive) {
      if (msl_mesh_output_is_member(shader, location))
         return true;
   }
   return false;
}

static void
emit_inputs(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   switch (shader->info.stage) {
   case MESA_SHADER_FRAGMENT:
      P_IND(ctx, "FragmentIn in [[stage_in]],\n");
      break;
   case MESA_SHADER_TASK:
      P_IND(ctx, "object_data uchar *payload [[payload]],\n");
      P_IND(ctx, "mesh_grid_properties mesh_grid,\n");
      break;
   case MESA_SHADER_MESH:
      if (ctx->uses_task_payload)
         P_IND(ctx, "const object_data uchar *payload [[payload]],\n");
      P_IND(ctx,
            "metal::mesh<VertexOut, PrimitiveOut, %u, %u, "
            "metal::topology::%s> mesh_out,\n",
            shader->info.mesh.max_vertices_out,
            shader->info.mesh.max_primitives_out, msl_mesh_topology(shader));
      break;
   default:
      break;
   }
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(19))) {
      P_IND(ctx, "threadgroup uint32_t *kk_wa19_tg [[threadgroup(0)]],\n");
   }
   P_IND(ctx, "constant Buffer &buf0 [[buffer(0)]],\n");
   P_IND(ctx, "constant SamplerTable &sampler_table [[buffer(1)]]");
   if (ctx->uses_per_draw_data) {
      P(ctx, ",\n");
      P_IND(ctx, "constant Buffer &per_draw [[buffer(2)]]\n");
   } else {
      P(ctx, "\n");
   }
}

static const char *
output_type(nir_shader *shader)
{
   switch (shader->info.stage) {
   case MESA_SHADER_VERTEX:
      return "VertexOut";
   case MESA_SHADER_FRAGMENT:
      return "FragmentOut";
   default:
      return "void";
   }
}

static void
emit_local_vars(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (shader->info.stage == MESA_SHADER_MESH) {
      unsigned max_vertices = shader->info.mesh.max_vertices_out;
      unsigned max_primitives = shader->info.mesh.max_primitives_out;
      if (ctx->mesh_fuse_vertices) {
         for (unsigned i = 0; i < ctx->mesh_vertex_groups; i++)
            P_IND(ctx, "VertexOut mesh_v%u;\n", i);
      } else {
         P_IND(ctx, "threadgroup VertexOut mesh_vtx[%u];\n", max_vertices);
      }
      if (ctx->mesh_fuse_primitives) {
         for (unsigned i = 0; i < ctx->mesh_primitive_groups; i++) {
            if (mesh_has_primitive_members(shader))
               P_IND(ctx, "PrimitiveOut mesh_p%u;\n", i);
            P_IND(ctx, "uchar3 mesh_i%u;\n", i);
         }
      } else {
         if (mesh_has_primitive_members(shader))
            P_IND(ctx, "threadgroup PrimitiveOut mesh_prim[%u];\n",
                  max_primitives);
         P_IND(ctx, "threadgroup uchar mesh_idx[%u];\n",
               msl_mesh_prim_verts(shader) * max_primitives);
      }
      P_IND(ctx, "threadgroup uint mesh_count[2];\n");
   }
   if (shader->info.shared_size) {
      P_IND(ctx, "threadgroup char shared_data[%d];\n",
            shader->info.shared_size);
   }
   if (shader->scratch_size) {
      /* KK_WORKAROUND_1 */
      if (ctx->disabled_workarounds & BITFIELD64_BIT(1)) {
         P_IND(ctx, "uchar scratch[%d];\n", shader->scratch_size);
      } else {
         P_IND(ctx, "uchar scratch[%d] = {0};\n", shader->scratch_size);
      }
   }
}

static bool
is_register(nir_def *def)
{
   return ((nir_def_is_intrinsic(def)) &&
           (nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_load_reg));
}

static void
writemask_to_msl(struct nir_to_msl_ctx *ctx, unsigned write_mask,
                 unsigned num_components)
{
   if (num_components != util_bitcount(write_mask)) {
      P(ctx, ".");
      for (unsigned i = 0; i < num_components; i++)
         if ((write_mask >> i) & 1)
            P(ctx, "%c", "xyzw"[i]);
   }
}

static void
src_to_msl(struct nir_to_msl_ctx *ctx, nir_src *src)
{
   /* Pointer types cannot use as_type casting */
   const char *bitcast = msl_bitcast_for_src(ctx->types, src);
   if (nir_src_is_const(*src)) {
      msl_src_as_const(ctx, src);
      return;
   }
   if (nir_src_is_undef(*src)) {
      if (src->ssa->num_components == 1) {
         P(ctx, "00");
      } else {
         P(ctx, "%s(", msl_type_for_src(ctx->types, src));
         for (int i = 0; i < src->ssa->num_components; i++) {
            if (i)
               P(ctx, ", ");
            P(ctx, "00");
         }
         P(ctx, ")");
      }
      return;
   }

   if (bitcast)
      P(ctx, "as_type<%s>(", bitcast);
   if (is_register(src->ssa)) {
      nir_intrinsic_instr *instr = nir_def_as_intrinsic(src->ssa);
      if (src->ssa->bit_size != 1u) {
         P(ctx, "as_type<%s>(r%d)", msl_type_for_def(ctx->types, src->ssa),
           instr->src[0].ssa->index);
      } else {
         P(ctx, "%s(r%d)", msl_type_for_def(ctx->types, src->ssa),
           instr->src[0].ssa->index);
      }
   } else if (nir_src_is_const(*src)) {
      msl_src_as_const(ctx, src);
   } else {
      P(ctx, "t%d", src->ssa->index);
   }
   if (bitcast)
      P(ctx, ")");
}

static void
alu_src_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr, int srcn)
{
   nir_alu_src *src = &instr->src[srcn];
   src_to_msl(ctx, &src->src);
   if (!nir_alu_has_trivial_src(instr, srcn) &&
       src->src.ssa->num_components > 1) {
      int num_components = nir_src_num_components(src->src);
      assert(num_components <= 4);

      P(ctx, ".");
      for (int i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!nir_alu_instr_channel_used(instr, srcn, i))
            continue;
         P(ctx, "%c", "xyzw"[src->swizzle[i]]);
      }
   }
}

static void
alu_funclike(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr, const char *name)
{
   const nir_op_info *info = &nir_op_infos[instr->op];
   P(ctx, "%s(", name);
   for (int i = 0; i < info->num_inputs; i++) {
      alu_src_to_msl(ctx, instr, i);
      if (i < info->num_inputs - 1)
         P(ctx, ", ");
   }
   P(ctx, ")");
}

static void
alu_funclike_precise(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr,
                     const char *name)
{
   /* Metal's precise:: functions are fp32 only */
   if (instr->def.bit_size == 32 && (nir_alu_instr_is_inf_preserve(instr) ||
                                     nir_alu_instr_is_nan_preserve(instr)))
      P(ctx, "precise::");

   alu_funclike(ctx, instr, name);
}

#define ALU_BINOP(op)                                                          \
   do {                                                                        \
      alu_src_to_msl(ctx, instr, 0);                                           \
      P(ctx, " %s ", op);                                                      \
      alu_src_to_msl(ctx, instr, 1);                                           \
   } while (0)

static bool
alu_has_const_src(const nir_alu_instr *instr, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      if (nir_src_is_const(instr->src[i].src))
         return true;
   return false;
}

/* A constant operand with no +0 or -0 in the components the op reads */
static bool
alu_src_is_nonzero_const(const nir_alu_instr *instr, unsigned srcn)
{
   if (!nir_src_is_const(instr->src[srcn].src))
      return false;
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      if (nir_src_comp_as_float(instr->src[srcn].src,
                                instr->src[srcn].swizzle[c]) == 0.0)
         return false;
   }
   return true;
}

static void
alu_fcmp_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr,
                const char *op)
{
   /* KK_WORKAROUND_17 Follow up to KK_WORKAROUND_14 since the safe pragma is
    * not enough in macOS26 */
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(17))) {
      /* fneu is unordered (true on NaN), the others are ordered. */
      bool ordered = instr->op != nir_op_fneu;
      for (unsigned i = 0; i < 2; i++) {
         P(ctx, ordered ? "!isnan(" : "isnan(");
         alu_src_to_msl(ctx, instr, i);
         P(ctx, ordered ? ") && " : ") || ");
      }
   }
   ALU_BINOP(op);
}

static void
alu_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr)
{
   switch (instr->op) {
   case nir_op_isign:
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " == 0 ? 0.0 : ((");
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " < 0) ? -1 : 1)");
      break;
   case nir_op_iadd:
   case nir_op_fadd:
      ALU_BINOP("+");
      break;
   case nir_op_uadd_sat:
   case nir_op_iadd_sat:
      alu_funclike(ctx, instr, "addsat");
      break;
   case nir_op_isub:
   case nir_op_fsub:
      ALU_BINOP("-");
      break;
   case nir_op_imul:
   case nir_op_fmul:
      if (!(ctx->disabled_workarounds & BITFIELD64_BIT(14)) &&
          (nir_alu_instr_is_inf_preserve(instr) ||
           nir_alu_instr_is_nan_preserve(instr)) &&
          alu_has_const_src(instr, 2))
         P(ctx, "!&buf0.contents[0] ? 1 : ")
      ALU_BINOP("*");
      break;
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_fdiv:
      ALU_BINOP("/");
      break;
   case nir_op_irem:
      ALU_BINOP("%");
      break;
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr: {
      const char *op = instr->op == nir_op_ishl ? "<<" : ">>";
      if (instr->def.bit_size >= 32) {
         ALU_BINOP(op);
      } else {
         /* NIR masks before Metal promotes narrow operands to int. */
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, " %s (", op);
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, " & %uu)", instr->def.bit_size - 1);
      }
      break;
   }
   case nir_op_ige:
   case nir_op_uge:
      ALU_BINOP(">=");
      break;
   case nir_op_fge:
      alu_fcmp_to_msl(ctx, instr, ">=");
      break;
   case nir_op_ilt:
   case nir_op_ult:
      ALU_BINOP("<");
      break;
   case nir_op_flt:
      alu_fcmp_to_msl(ctx, instr, "<");
      break;
   case nir_op_iand:
      ALU_BINOP("&");
      break;
   case nir_op_ior:
      ALU_BINOP("|");
      break;
   case nir_op_ixor:
      ALU_BINOP("^");
      break;
   case nir_op_bitfield_insert:
      alu_funclike(ctx, instr, "insert_bits");
      break;
   case nir_op_ibitfield_extract:
   case nir_op_ubitfield_extract:
      alu_funclike(ctx, instr, "extract_bits");
      break;
   case nir_op_bitfield_reverse:
      alu_funclike(ctx, instr, "reverse_bits");
      break;
   case nir_op_bit_count:
      alu_funclike(ctx, instr, "popcount");
      break;
   case nir_op_uclz:
      alu_funclike(ctx, instr, "clz");
      break;
   case nir_op_ieq:
      ALU_BINOP("==");
      break;
   case nir_op_feq:
      /* "x == x" is a special case checking for non-NANs */
      if (nir_alu_srcs_equal(instr, instr, 0, 1)) {
         P(ctx, "!isnan(");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ")");
      } else
         alu_fcmp_to_msl(ctx, instr, "==");
      break;
   case nir_op_ine:
      ALU_BINOP("!=");
      break;
   case nir_op_fneu:
      /* "x != x" is a special case checking for NANs */
      if (nir_alu_srcs_equal(instr, instr, 0, 1)) {
         P(ctx, "isnan(");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ")");
      } else
         alu_fcmp_to_msl(ctx, instr, "!=");
      break;
   case nir_op_umax:
   case nir_op_imax:
      alu_funclike(ctx, instr, "max");
      break;
   case nir_op_umin:
   case nir_op_imin:
      alu_funclike(ctx, instr, "min");
      break;
   case nir_op_umod:
   case nir_op_imod:
      ALU_BINOP("%");
      break;
   case nir_op_imul_high:
   case nir_op_umul_high:
      alu_funclike(ctx, instr, "mulhi");
      break;
   case nir_op_usub_sat:
      alu_funclike(ctx, instr, "subsat");
      break;
   case nir_op_fsat:
      alu_funclike(ctx, instr, "saturate");
      break;
   /* Functions from <metal_relational> */
   case nir_op_fisfinite:
      alu_funclike(ctx, instr, "isfinite");
      break;
   case nir_op_fisnormal:
      alu_funclike(ctx, instr, "isnormal");
      break;
   /* Functions from <metal_math> */
   case nir_op_iabs:
   case nir_op_fabs:
      alu_funclike_precise(ctx, instr, "abs");
      break;
   case nir_op_fceil:
      alu_funclike_precise(ctx, instr, "ceil");
      break;
   case nir_op_fcos:
      alu_funclike_precise(ctx, instr, "cos");
      break;
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
      alu_funclike(ctx, instr, "dot");
      break;
   case nir_op_fexp2:
      alu_funclike_precise(ctx, instr, "exp2");
      break;
   case nir_op_ffloor:
      alu_funclike_precise(ctx, instr, "floor");
      break;
   case nir_op_ffma:
      alu_funclike_precise(ctx, instr, "fma");
      break;
   case nir_op_ffract:
      /* Metal's fract returns values [0, 1] disregarding INFs and NANs */
      if (nir_alu_instr_is_inf_preserve(instr) ||
          nir_alu_instr_is_nan_preserve(instr)) {
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, " - ");
         alu_funclike(ctx, instr, "floor");
      } else
         alu_funclike(ctx, instr, "fract");
      break;
   case nir_op_flog2:
      alu_funclike_precise(ctx, instr, "log2");
      break;
   case nir_op_flrp:
      /* Metal defines mix as "a + (b – a) * c" OR "a * (1 - c) + b * c". The
       * former preserves signed zeroes while the latter does for cases like
       * a = b = c = -0.0f
       *
       * former: b - a       = (-0) + (+0) = +0
       *         c * (b - a) = (-0) * (+0) = -0
       *         a + (-0)    = (-0) + (-0) = -0
       *
       * latter: a * (1 - c) = (-0) *  1   = -0
       *         b * c       = (-0) * (-0) = +0
       *         (-0) + (+0)               = +0
       *
       * This means that we need to manually do the lerp when we have to
       * preserve signed zeroes...
       *
       * Test that caught the issue:
       * dEQP-VK.spirv_assembly.instruction.compute.float_controls2.fp*.input_args.reflect_testedWithout_NSZ_arg1_minusZero_arg2_one_res_minusZero_*
       */
      if (nir_alu_instr_is_signed_zero_preserve(instr) ||
          nir_alu_instr_is_inf_preserve(instr) ||
          nir_alu_instr_is_nan_preserve(instr)) {
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, " + (");
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, " - ");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ") * (");
         if (!(ctx->disabled_workarounds & BITFIELD64_BIT(14)) &&
             (nir_alu_instr_is_inf_preserve(instr) ||
              nir_alu_instr_is_nan_preserve(instr)) &&
             alu_has_const_src(instr, 3))
            P(ctx, "!&buf0.contents[0] ? 1 : ")
         alu_src_to_msl(ctx, instr, 2);
         P(ctx, ")");
      } else {
         alu_funclike(ctx, instr, "mix");
      }
      break;
   case nir_op_fmax:
   case nir_op_fmin: {
      /* Metal does not preserve signed zeroes for min/max, do that ourselves
       * by convertin min(x, y) to:
       * "x == y ? as_type<floatT>(uintT(as_type<uintT>(x) | as_type<uintT>(y)))
       *         : fmin(x, y)"
       * and max(x, y) to:
       * "x == y ? as_type<floatT>(uintT(as_type<uintT>(x) & as_type<uintT>(y)))
       *         : fmax(x, y)"
       *
       * The "uintT(bitwise OR/AND)" is needed otherwise Metal will promote the
       * value to int which then won't be able to demote for 16-bit values...
       */
      const bool is_min = instr->op == nir_op_fmin;
      /* Only +0 against -0 needs it: not with a nonzero constant operand */
      if (nir_alu_instr_is_signed_zero_preserve(instr) &&
          !alu_src_is_nonzero_const(instr, 0) &&
          !alu_src_is_nonzero_const(instr, 1)) {
         const char *ftype = msl_type_for_def(ctx->types, &instr->def);
         const char *utype = msl_uint_type(instr->def.bit_size, 1);
         alu_fcmp_to_msl(ctx, instr, "==");
         P(ctx, " ? as_type<%s>(%s(as_type<%s>(", ftype, utype, utype);
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ") %s as_type<%s>(", is_min ? "|" : "&", utype);
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, "))) : ");
      }
      alu_funclike_precise(ctx, instr, is_min ? "fmin" : "fmax");
      break;
   }
   case nir_op_frem:
      alu_funclike_precise(ctx, instr, "fmod");
      break;
   case nir_op_fpow:
      alu_funclike_precise(ctx, instr, "pow");
      break;
   case nir_op_fround_even:
      alu_funclike(ctx, instr, "rint");
      break;
   case nir_op_frsq:
      alu_funclike_precise(ctx, instr, "rsqrt");
      break;
   case nir_op_fsign:
      alu_funclike(ctx, instr, "sign");
      break;
   case nir_op_fsqrt:
      alu_funclike_precise(ctx, instr, "sqrt");
      break;
   case nir_op_fsin:
      alu_funclike_precise(ctx, instr, "sin");
      break;
   case nir_op_ldexp:
      alu_funclike_precise(ctx, instr, "ldexp");
      break;
   case nir_op_ftrunc:
      alu_funclike(ctx, instr, "trunc");
      break;
   case nir_op_pack_snorm_4x8:
      alu_funclike(ctx, instr, "pack_float_to_snorm4x8");
      break;
   case nir_op_pack_unorm_4x8:
      alu_funclike(ctx, instr, "pack_float_to_unorm4x8");
      break;
   case nir_op_pack_snorm_2x16:
      alu_funclike(ctx, instr, "pack_float_to_snorm2x16");
      break;
   case nir_op_pack_unorm_2x16:
      alu_funclike(ctx, instr, "pack_float_to_unorm2x16");
      break;
   case nir_op_unpack_snorm_4x8:
      alu_funclike(ctx, instr, "unpack_snorm4x8_to_float");
      break;
   case nir_op_unpack_unorm_4x8:
      alu_funclike(ctx, instr, "unpack_unorm4x8_to_float");
      break;
   case nir_op_unpack_snorm_2x16:
      alu_funclike(ctx, instr, "unpack_snorm2x16_to_float");
      break;
   case nir_op_unpack_unorm_2x16:
      alu_funclike(ctx, instr, "unpack_unorm2x16_to_float");
      break;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_b2b1:
   case nir_op_b2b32:
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2i64:
   case nir_op_b2f16:
   case nir_op_i2f16:
   case nir_op_u2f16:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
      alu_funclike(ctx, instr, msl_type_for_def(ctx->types, &instr->def));
      break;
   case nir_op_frcp:
      P(ctx, "1/");
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_inot:
      if (instr->src[0].src.ssa->bit_size == 1) {
         P(ctx, "!");
      } else {
         P(ctx, "~");
      }
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_ineg:
   case nir_op_fneg:
      P(ctx, "-");
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_mov:
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_b2f32:
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " ? 1.0 : 0.0");
      break;
   case nir_op_bcsel:
      alu_src_to_msl(ctx, instr, 0);
      /* KK_WORKAROUND_10 All shaders will have buf0 bound. Must come after the
       * condition, see docs. */
      if (!(ctx->disabled_workarounds & BITFIELD_BIT(10)) &&
          ctx->shader->info.stage == MESA_SHADER_COMPUTE)
         P(ctx, " && (ulong)&buf0.contents[0]");
      P(ctx, " ? ");
      alu_src_to_msl(ctx, instr, 1);
      P(ctx, " : ");
      alu_src_to_msl(ctx, instr, 2);
      break;
   default:
      P(ctx, "ALU %s", nir_op_infos[instr->op].name);
   }
}

#undef ALU_BINOP

static const char *
texture_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      return "1d";
   case GLSL_SAMPLER_DIM_2D:
      return "2d";
   case GLSL_SAMPLER_DIM_3D:
      return "3d";
   case GLSL_SAMPLER_DIM_CUBE:
      return "cube";
   case GLSL_SAMPLER_DIM_BUF:
      return "_buffer";
   case GLSL_SAMPLER_DIM_MS:
      return "2d_ms";
   default:
      fprintf(stderr, "Bad texture dim %d\n", dim);
      assert(!"Bad texture dimension");
      return "BAD";
   }
}

static const char *
tex_type_name(nir_alu_type ty)
{
   switch (ty) {
   case nir_type_int16:
      return "short";
   case nir_type_int32:
      return "int";
   case nir_type_uint16:
      return "ushort";
   case nir_type_uint32:
      return "uint";
   case nir_type_float16:
      return "half";
   case nir_type_float32:
      return "float";
   default:
      return "BAD";
   }
}

static bool
instrinsic_needs_dest_type(nir_intrinsic_instr *instr)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[instr->intrinsic];
   nir_intrinsic_op op = instr->intrinsic;
   if (op == nir_intrinsic_decl_reg || op == nir_intrinsic_load_reg ||
       /* Atomic swaps have a custom codegen */
       op == nir_intrinsic_global_atomic_swap ||
       op == nir_intrinsic_shared_atomic_swap ||
       op == nir_intrinsic_bindless_image_atomic_swap)
      return false;
   return info->has_dest;
}

static const char *
msl_pipe_format_to_msl_type(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R16_FLOAT:
      return "half";
   case PIPE_FORMAT_R32_FLOAT:
      return "float";
   case PIPE_FORMAT_R8_UINT:
      return "uchar";
   case PIPE_FORMAT_R16_UINT:
      return "ushort";
   case PIPE_FORMAT_R32_UINT:
      return "uint";
   case PIPE_FORMAT_R64_UINT:
      return "unsigned long";
   case PIPE_FORMAT_R8_SINT:
      return "char";
   case PIPE_FORMAT_R16_SINT:
      return "short";
   case PIPE_FORMAT_R32_SINT:
      return "int";
   case PIPE_FORMAT_R64_SINT:
      return "long";
   default:
      assert(0);
      return "";
   }
}

static const char *
component_str(uint8_t num_components)
{
   switch (num_components) {
   default:
   case 1:
      return "";
   case 2:
      return "2";
   case 3:
      return "3";
   case 4:
      return "4";
   }
}

static void
round_src_component_to_uint(struct nir_to_msl_ctx *ctx, nir_src *src,
                            char component)
{
   bool is_float = msl_src_is_float(ctx, src);
   if (is_float) {
      P(ctx, "uint(max(int(rint(");
   }
   src_to_msl(ctx, src);
   P(ctx, ".%c", component);
   if (is_float) {
      P(ctx, ")), int(0)))");
   }
}

static void
texture_src_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_src *coord,
                          uint32_t num_components, bool is_cube, bool is_array)
{
   src_to_msl(ctx, coord);

   uint32_t coord_components =
      num_components - (uint32_t)is_array - (uint32_t)is_cube;
   if (coord_components < coord->ssa->num_components) {
      const char *swizzle = "xyzw";
      uint32_t i = 0;
      P(ctx, ".");
      for (i = 0; i < coord_components; i++)
         P(ctx, "%c", swizzle[i]);

      if (is_cube) {
         P(ctx, ", ");
         round_src_component_to_uint(ctx, coord, swizzle[i++]);
      }
      if (is_array) {
         P(ctx, ", ");
         round_src_component_to_uint(ctx, coord, swizzle[i++]);
      }
   }
}

static void
image_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   unsigned comps = 0;
   bool is_array = nir_intrinsic_image_array(instr);
   bool is_cube = false;
   switch (nir_intrinsic_image_dim(instr)) {
   case GLSL_SAMPLER_DIM_BUF:
   case GLSL_SAMPLER_DIM_1D:
      comps = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      comps = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      comps = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      comps = 3;
      is_cube = true;
      break;
   default:
      assert(!"Bad dimension for image");
      break;
   }
   if (is_array)
      comps += 1;

   texture_src_coord_swizzle(ctx, &instr->src[1], comps, is_cube, is_array);
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us build a packed format for storage.
 */
static void
src_to_packed(struct nir_to_msl_ctx *ctx, nir_src *src, const char *type,
              uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "%s(", type);
   } else {
      P(ctx, "packed_%s(", type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type and then it builds the
 * non-packed type for Metal usage.
 */
static void
src_to_packed_load(struct nir_to_msl_ctx *ctx, nir_src *src,
                   const char *addressing, const char *type,
                   uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "*(%s %s*)(", addressing, type);
   } else {
      P(ctx, "%s(*(%s packed_%s*)", type, addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type and then it builds the
 * non-packed type for Metal usage.
 */
static void
src_to_packed_load_offset(struct nir_to_msl_ctx *ctx, nir_src *src,
                          nir_src *offset, const char *addressing,
                          const char *type, uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "*(%s %s*)((", addressing, type);
   } else {
      P(ctx, "%s(*(%s packed_%s*)(", type, addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, " + ");
   src_to_msl(ctx, offset);
   P(ctx, "))");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type for storage.
 */
static void
src_to_packed_store(struct nir_to_msl_ctx *ctx, nir_src *src,
                    const char *addressing, const char *type,
                    uint32_t num_components)
{
   if (num_components == 1) {
      P_IND(ctx, "(*(%s %s*)", addressing, type);
   } else {
      P_IND(ctx, "(*(%s packed_%s*)", addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

static const char *
atomic_op_to_msl(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_fadd:
      return "atomic_fetch_add";
   case nir_atomic_op_umin:
   case nir_atomic_op_imin:
   case nir_atomic_op_fmin:
      return "atomic_fetch_min";
   case nir_atomic_op_umax:
   case nir_atomic_op_imax:
   case nir_atomic_op_fmax:
      return "atomic_fetch_max";
   case nir_atomic_op_iand:
      return "atomic_fetch_and";
   case nir_atomic_op_ior:
      return "atomic_fetch_or";
   case nir_atomic_op_ixor:
      return "atomic_fetch_xor";
   case nir_atomic_op_xchg:
      return "atomic_exchange";
   case nir_atomic_op_cmpxchg:
   case nir_atomic_op_fcmpxchg:
      return "atomic_compare_exchange_weak";
   default:
      UNREACHABLE("Unhandled atomic op");
   }
}

static void
atomic_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
              const char *scope, bool shared)
{
   const char *atomic_op = atomic_op_to_msl(nir_intrinsic_atomic_op(instr));
   const char *mem_order = "memory_order_relaxed";

   P(ctx, "%s_explicit((%s atomic_%s*)", atomic_op, scope,
     msl_type_for_def(ctx->types, &instr->def));
   if (shared)
      P(ctx, "&shared_data[%u + ", nir_intrinsic_base(instr));
   src_to_msl(ctx, &instr->src[0]);
   if (shared)
      P(ctx, "]");
   P(ctx, ", ");
   src_to_msl(ctx, &instr->src[1]);
   P(ctx, ", %s", mem_order);
   P(ctx, ");\n");
}

static void
atomic_swap_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
                   const char *scope, bool shared)
{
   const char *atomic_op = atomic_op_to_msl(nir_intrinsic_atomic_op(instr));
   const char *mem_order = "memory_order_relaxed";
   const char *type = msl_type_for_def(ctx->types, &instr->def);

   P_IND(ctx, "%s ta%d = ", type, instr->def.index);
   src_to_msl(ctx, &instr->src[1]);
   P(ctx, "; %s_explicit((%s atomic_%s*)", atomic_op, scope, type);
   if (shared)
      P(ctx, "&shared_data[%u + ", nir_intrinsic_base(instr));
   src_to_msl(ctx, &instr->src[0]);
   if (shared)
      P(ctx, "]");
   P(ctx, ", ");
   P(ctx, "&ta%d, ", instr->def.index);
   src_to_msl(ctx, &instr->src[2]);
   P(ctx, ", %s, %s);", mem_order, mem_order);
   P(ctx, "%s t%d = ta%d;\n", type, instr->def.index, instr->def.index);
}

static void
memory_modes_to_msl(struct nir_to_msl_ctx *ctx, nir_variable_mode modes)
{
   bool requires_or = false;
   u_foreach_bit(i, modes) {
      nir_variable_mode single_mode = (1 << i);
      if (requires_or)
         P(ctx, " | ");
      switch (single_mode) {
      case nir_var_image:
         P(ctx, "mem_flags::mem_texture");
         break;
      case nir_var_mem_ssbo:
      case nir_var_mem_global:
         P(ctx, "mem_flags::mem_device");
         break;
      case nir_var_function_temp:
         P(ctx, "mem_flags::mem_none");
         break;
      case nir_var_mem_shared:
         /* The task payload lives beside the threadgroup memory, and SPIR-V
          * has no separate semantics bit for it */
         if (ctx->shader->info.stage == MESA_SHADER_TASK) {
            P(ctx, "mem_flags::mem_threadgroup | mem_flags::mem_object_data");
         } else {
            P(ctx, "mem_flags::mem_threadgroup");
         }
         break;
      case nir_var_mem_task_payload:
         P(ctx, "mem_flags::mem_object_data");
         break;
      case nir_var_shader_out:
         /* Mesh shaders stage their outputs in threadgroup memory */
         if (ctx->shader->info.stage == MESA_SHADER_MESH) {
            P(ctx, "mem_flags::mem_threadgroup");
         } else {
            P(ctx, "mem_flags::mem_none");
         }
         break;
      default:
         UNREACHABLE("bad_memory_mode");
      }
      requires_or = true;
   }
   if (!requires_or)
      P(ctx, "mem_flags::mem_none");
}

static void
msl_interpolant_method(struct nir_to_msl_ctx *ctx, nir_src *src)
{
   nir_intrinsic_instr *interpolation_intrin = nir_src_as_intrinsic(*src);
   switch (interpolation_intrin->intrinsic) {
   case nir_intrinsic_load_barycentric_at_offset:
      P(ctx, ".interpolate_at_offset(")
      src_to_msl(ctx, &interpolation_intrin->src[0u]);
      /* Need to add 0.5f since GLSL.std.450 marks the pixel center as the
       * coordinate while Metal is at top-left. */
      P(ctx, " + 0.5f)");
      break;
   case nir_intrinsic_load_barycentric_centroid:
      P(ctx, ".interpolate_at_centroid()");
      break;
   case nir_intrinsic_load_barycentric_at_sample:
      P(ctx, ".interpolate_at_sample(");
      src_to_msl(ctx, &interpolation_intrin->src[0u]);
      P(ctx, ")");
      break;
   case nir_intrinsic_load_barycentric_pixel:
      P(ctx, ".interpolate_at_center()");
      break;
   default:
      break;
   }
}

static void
msl_emit_texture_type(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   assert(instr->intrinsic == nir_intrinsic_load_texture_handle_kk ||
          instr->intrinsic == nir_intrinsic_load_depth_texture_kk);

   const char *dim = texture_dim(nir_intrinsic_image_dim(instr));
   const char *arrayed = nir_intrinsic_image_array(instr) ? "_array" : "";

   if (instr->intrinsic == nir_intrinsic_load_texture_handle_kk) {
      const char *access = "";
      const char *coherent = nir_intrinsic_access(instr) & ACCESS_COHERENT
                                ? ", memory_coherence_device"
                                : "";
      switch (nir_intrinsic_flags(instr)) {
      case MSL_ACCESS_READ:
         access = ", access::read";
         break;
      case MSL_ACCESS_WRITE:
         access = ", access::write";
         break;
      case MSL_ACCESS_READ_WRITE:
         access = ", access::read_write";
         /* TODO_KOSMICKRISP We shouldn't need this line below but it doesn't
          * seem we get the correct access values for what should be device
          * coherent textures from NIR. Example test:
          * dEQP-VK.memory_model.message_passing.ext.u32.coherent.fence_fence.atomicwrite.device.payload_local.image.guard_local.buffer.comp
          * This test declares the texture as devicecoherent, but in NIR it
          * appears as resctrict only with no coherent.
          */
         coherent = ", memory_coherence_device";
         break;
      }
      P(ctx, "texture%s%s<%s%s%s>", dim, arrayed,
        tex_type_name(nir_intrinsic_dest_type(instr)), access, coherent);
   } else if (instr->intrinsic == nir_intrinsic_load_depth_texture_kk) {
      P(ctx, "depth%s%s<float>", dim, arrayed);
   }
}

static const char *
global_access_qualifier(struct nir_to_msl_ctx *ctx,
                        enum gl_access_qualifier access)
{
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(6)))
      return "coherent device";
   if (access & ACCESS_VOLATILE) {
      /* KK_WORKAROUND_15 */
      const bool drop_coherent =
         !(ctx->disabled_workarounds & BITFIELD64_BIT(15));
      if ((access & ACCESS_COHERENT) && !drop_coherent)
         return "volatile coherent device";
      return "volatile device";
   }
   return access & ACCESS_COHERENT ? "coherent device" : "device";
}

/* Whether a mesh output index is the local invocation index plus a constant
 * offset */
static bool
mesh_index_offset(nir_shader *shader, nir_def *def, uint32_t *offset)
{
   if (def->num_components != 1)
      return false;

   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   *offset = 0u;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a)) {
         *offset = nir_scalar_as_uint(a);
         s = b;
      } else if (nir_scalar_is_const(b)) {
         *offset = nir_scalar_as_uint(b);
         s = a;
      } else {
         return false;
      }
   }

   if (!nir_scalar_is_intrinsic(s))
      return false;
   switch (nir_scalar_intrinsic_op(s)) {
   case nir_intrinsic_load_local_invocation_index:
      return true;
   case nir_intrinsic_load_local_invocation_id:
      return s.comp == 0 && shader->info.workgroup_size[1] == 1 &&
             shader->info.workgroup_size[2] == 1;
   default:
      return false;
   }
}

static bool
block_is_in_loop(nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static int
compare_mesh_group_offsets(const void *a, const void *b)
{
   const struct msl_mesh_group *ga = *(const struct msl_mesh_group **)a;
   const struct msl_mesh_group *gb = *(const struct msl_mesh_group **)b;
   return ga->offset < gb->offset ? -1 : ga->offset > gb->offset;
}

/* Whether the groups of one kind write distinct vertices or primitives from
 * one block each, outside loops: each index is the invocation index plus an
 * offset, and offsets are a workgroup apart. Eden's mesh epilogue does that:
 * every invocation copies whole vertices (index = invocation + k * threads)
 * one after another. */
static bool
mesh_groups_are_distinct(nir_shader *shader, struct util_dynarray *groups)
{
   unsigned threads = shader->info.workgroup_size[0] *
                      shader->info.workgroup_size[1] *
                      shader->info.workgroup_size[2];
   unsigned count =
      util_dynarray_num_elements(groups, struct msl_mesh_group *);
   struct msl_mesh_group **sorted = util_dynarray_begin(groups);
   qsort(sorted, count, sizeof(*sorted), compare_mesh_group_offsets);
   for (unsigned i = 0; i < count; i++) {
      if (block_is_in_loop(sorted[i]->block))
         return false;
      if (i > 0 && sorted[i]->offset - sorted[i - 1]->offset < threads)
         return false;
   }
   return true;
}

/* A Metal mesh takes whole vertices and primitives. When each one is written
 * by a single invocation in one block (see mesh_groups_are_distinct), the
 * stores go to a local struct handed to the mesh after the last of them,
 * which saves the threadgroup staging and the epilogue's copy. Otherwise the
 * outputs are staged in threadgroup memory (mesh_vtx, mesh_prim, mesh_idx)
 * and mesh_epilogue_kk copies them. */
static void
msl_gather_mesh_groups(struct nir_to_msl_ctx *ctx, nir_function_impl *impl)
{
   nir_shader *shader = ctx->shader;
   struct util_dynarray groups[2];
   util_dynarray_init(&groups[0], ctx->mesh_groups);
   util_dynarray_init(&groups[1], ctx->mesh_groups);
   bool fuse[2] = {true, true};
   struct hash_table *by_index[2] = {
      _mesa_pointer_hash_table_create(ctx->mesh_groups),
      _mesa_pointer_hash_table_create(ctx->mesh_groups),
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_output:
            fuse[0] = false;
            break;
         case nir_intrinsic_load_per_primitive_output:
            fuse[1] = false;
            break;
         case nir_intrinsic_mesh_epilogue_kk:
            ctx->mesh_clip_z = &intr->src[0];
            break;
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_store_per_primitive_output: {
            unsigned kind =
               intr->intrinsic == nir_intrinsic_store_per_primitive_output;
            nir_def *index = intr->src[1].ssa;
            struct hash_entry *entry =
               _mesa_hash_table_search(by_index[kind], index);
            struct msl_mesh_group *group;
            if (entry) {
               group = entry->data;
               if (group->block != block)
                  fuse[kind] = false;
            } else {
               group = rzalloc(ctx->mesh_groups, struct msl_mesh_group);
               group->number = util_dynarray_num_elements(
                  &groups[kind], struct msl_mesh_group *);
               group->per_primitive = kind;
               group->index = index;
               group->block = block;
               if (!mesh_index_offset(shader, index, &group->offset))
                  fuse[kind] = false;
               util_dynarray_append(&groups[kind], group);
               _mesa_hash_table_insert(by_index[kind], index, group);
            }
            group->last = intr;
            if (nir_intrinsic_io_semantics(intr).location ==
                VARYING_SLOT_PRIMITIVE_INDICES)
               group->has_indices = true;
            _mesa_hash_table_insert(ctx->mesh_groups, intr, group);
            break;
         }
         default:
            break;
         }
      }
   }

   for (unsigned kind = 0; kind < 2; kind++) {
      if (fuse[kind])
         fuse[kind] = mesh_groups_are_distinct(shader, &groups[kind]);
   }

   /* The clip space conversion is done when a vertex is complete, with the
    * coefficient msl_nir_lower_mesh() loads at the start */
   ctx->mesh_fuse_vertices =
      fuse[0] && ctx->mesh_clip_z &&
      (nir_src_is_const(*ctx->mesh_clip_z) ||
       nir_def_block(ctx->mesh_clip_z->ssa) == nir_start_block(impl));
   ctx->mesh_fuse_primitives = fuse[1];
   ctx->mesh_vertex_groups =
      util_dynarray_num_elements(&groups[0], struct msl_mesh_group *);
   ctx->mesh_primitive_groups =
      util_dynarray_num_elements(&groups[1], struct msl_mesh_group *);
}

/* Ends a vertex or primitive written in one block, see
 * msl_gather_mesh_groups() */
void
msl_gather_mesh_plan(nir_shader *shader, struct nir_to_air_mesh_info *info,
                     struct nir_to_air_mesh_store *stores, unsigned max)
{
   struct nir_to_msl_ctx ctx = {.shader = shader};
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   memset(info, 0, sizeof(*info));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_task_payload)
            info->uses_task_payload = true;
      }
   }
   if (shader->info.stage != MESA_SHADER_MESH)
      return;
   ctx.mesh_groups = _mesa_pointer_hash_table_create(NULL);
   msl_gather_mesh_groups(&ctx, impl);
   info->fuse_vertices = ctx.mesh_fuse_vertices;
   info->fuse_primitives = ctx.mesh_fuse_primitives;
   info->vertex_groups = ctx.mesh_vertex_groups;
   info->primitive_groups = ctx.mesh_primitive_groups;
   hash_table_foreach(ctx.mesh_groups, e) {
      const struct msl_mesh_group *g = e->data;
      if (info->num_stores < max) {
         struct nir_to_air_mesh_store *st = &stores[info->num_stores];
         st->instr = e->key;
         st->group = g->number;
         st->per_primitive = g->per_primitive;
         st->has_indices = g->has_indices;
         st->last = g->last == e->key;
      }
      info->num_stores++;
   }
   ralloc_free(ctx.mesh_groups);
}

static void
mesh_group_end_to_msl(struct nir_to_msl_ctx *ctx,
                      const struct msl_mesh_group *group)
{
   if (!group->per_primitive) {
      P_IND(ctx, "mesh_v%u.position.z = fma(-mesh_v%u.position.z, ",
            group->number, group->number);
      src_to_msl(ctx, ctx->mesh_clip_z);
      P(ctx, ", fma(mesh_v%u.position.w, ", group->number);
      src_to_msl(ctx, ctx->mesh_clip_z);
      P(ctx, ", mesh_v%u.position.z));\n", group->number);
      if (msl_mesh_default_point_size(ctx->shader))
         P_IND(ctx, "mesh_v%u.point_size = 1.0f;\n", group->number);
      P_IND(ctx, "mesh_out.set_vertex(");
      src_to_msl(ctx, &group->last->src[1]);
      P(ctx, ", mesh_v%u);\n", group->number);
      return;
   }

   if (mesh_has_primitive_members(ctx->shader)) {
      P_IND(ctx, "mesh_out.set_primitive(");
      src_to_msl(ctx, &group->last->src[1]);
      P(ctx, ", mesh_p%u);\n", group->number);
   }
   if (group->has_indices) {
      const unsigned n = msl_mesh_prim_verts(ctx->shader);
      for (unsigned v = 0; v < n; v++) {
         P_IND(ctx, "mesh_out.set_index(%uu * ", n);
         src_to_msl(ctx, &group->last->src[1]);
         P(ctx, " + %uu, mesh_i%u.%c);\n", v, group->number, "xyz"[v]);
      }
   }
}

/* store_per_{vertex,primitive}_output of a mesh shader: writes the staged
 * vertex or primitive in threadgroup memory, or the local one of its group
 * (msl_gather_mesh_groups). */
static void
mesh_output_store_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   nir_io_semantics io = nir_intrinsic_io_semantics(instr);
   uint32_t location = io.location + nir_src_as_uint(instr->src[2]);
   uint32_t write_mask = nir_intrinsic_write_mask(instr);
   uint32_t component = nir_intrinsic_component(instr);
   uint32_t num_components = instr->num_components;
   bool per_primitive =
      instr->intrinsic == nir_intrinsic_store_per_primitive_output;
   struct hash_entry *entry = _mesa_hash_table_search(ctx->mesh_groups, instr);
   const struct msl_mesh_group *group = entry->data;
   bool fused = per_primitive ? ctx->mesh_fuse_primitives
                              : ctx->mesh_fuse_vertices;

   if (location == VARYING_SLOT_PRIMITIVE_INDICES) {
      /* The primitive's 1, 2 or 3 indices, one byte each */
      u_foreach_bit(i, write_mask) {
         if (fused) {
            P_IND(ctx, "mesh_i%u.%c", group->number, "xyz"[component + i]);
         } else {
            P_IND(ctx, "mesh_idx[%uu * ", msl_mesh_prim_verts(ctx->shader));
            src_to_msl(ctx, &instr->src[1]);
            P(ctx, " + %uu]", component + i);
         }
         P(ctx, " = uchar(");
         src_to_msl(ctx, &instr->src[0]);
         if (num_components > 1u)
            P(ctx, ".%c", "xyzw"[i]);
         P(ctx, ");\n");
      }
      if (fused && group->last == instr)
         mesh_group_end_to_msl(ctx, group);
      return;
   }

   /* Point size, clip and cull distances are not part of a Metal mesh */
   if (!msl_mesh_output_is_member(ctx->shader, location)) {
      if (fused && group->last == instr)
         mesh_group_end_to_msl(ctx, group);
      return;
   }

   if (fused) {
      P_IND(ctx, "mesh_%c%u.", per_primitive ? 'p' : 'v', group->number);
   } else {
      P_IND(ctx, "%s[", per_primitive ? "mesh_prim" : "mesh_vtx");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "].");
   }
   msl_mesh_output_name(ctx, location);
   uint32_t dst_num_components =
      location == VARYING_SLOT_POS ? 4u
                                   : ctx->outputs_info[location].num_components;
   if (dst_num_components > 1u) {
      P(ctx, ".");
      for (unsigned i = 0; i < num_components; i++)
         if ((write_mask >> i) & 1)
            P(ctx, "%c", "xyzw"[component + i]);
   }
   P(ctx, " = ");
   src_to_msl(ctx, &instr->src[0]);
   if (num_components > 1u) {
      P(ctx, ".");
      for (unsigned i = 0; i < num_components; i++)
         if ((write_mask >> i) & 1)
            P(ctx, "%c", "xyzw"[i]);
   }
   P(ctx, ";\n");
   if (fused && group->last == instr)
      mesh_group_end_to_msl(ctx, group);
}

/* load_per_{vertex,primitive}_output of a mesh shader: reads back the staged
 * vertex or primitive. */
static void
mesh_output_load_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   nir_io_semantics io = nir_intrinsic_io_semantics(instr);
   uint32_t location = io.location + nir_src_as_uint(instr->src[1]);
   uint32_t component = nir_intrinsic_component(instr);
   const char *type = msl_type_for_def(ctx->types, &instr->def);

   if (location == VARYING_SLOT_PRIMITIVE_INDICES) {
      P(ctx, "%s(", type);
      for (unsigned i = 0; i < instr->num_components; i++) {
         P(ctx, "%smesh_idx[%uu * ", i ? ", " : "",
           msl_mesh_prim_verts(ctx->shader));
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, " + %uu]", component + i);
      }
      P(ctx, ");\n");
      return;
   }

   if (!msl_mesh_output_is_member(ctx->shader, location)) {
      P(ctx, "%s(0);\n", type);
      return;
   }

   bool per_primitive =
      instr->intrinsic == nir_intrinsic_load_per_primitive_output;
   P(ctx, "%s(%s[", type, per_primitive ? "mesh_prim" : "mesh_vtx");
   src_to_msl(ctx, &instr->src[0]);
   P(ctx, "].");
   msl_mesh_output_name(ctx, location);
   uint32_t src_num_components =
      location == VARYING_SLOT_POS ? 4u
                                   : ctx->outputs_info[location].num_components;
   if (src_num_components > 1u) {
      P(ctx, ".");
      for (unsigned i = 0; i < instr->num_components; i++)
         P(ctx, "%c", "xyzw"[component + i]);
   }
   P(ctx, ");\n");
}

/* See mesh_epilogue_kk: copies the staged outputs into the Metal mesh. The
 * counts are clamped since Vulkan leaves larger ones undefined and Metal
 * faults on them. */
static void
mesh_epilogue_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   nir_shader *shader = ctx->shader;
   unsigned threads = shader->info.workgroup_size[0] *
                      shader->info.workgroup_size[1] *
                      shader->info.workgroup_size[2];
   unsigned max_vertices = shader->info.mesh.max_vertices_out;
   unsigned max_primitives = shader->info.mesh.max_primitives_out;

   P_IND(ctx, "{\n");
   ctx->indentlevel++;
   P_IND(ctx, "const float mesh_clip_z = ");
   src_to_msl(ctx, &instr->src[0]);
   P(ctx, ";\n");
   P_IND(ctx, "const uint mesh_lid = ");
   src_to_msl(ctx, &instr->src[1]);
   P(ctx, ";\n");
   P_IND(ctx, "const uint mesh_nv = min(mesh_count[0], %uu);\n", max_vertices);
   P_IND(ctx, "const uint mesh_np = min(mesh_count[1], %uu);\n",
         max_primitives);
   P_IND(ctx, "if (mesh_lid == 0u)\n");
   P_IND(ctx, "    mesh_out.set_primitive_count(mesh_np);\n");
   if (!ctx->mesh_fuse_vertices) {
      P_IND(ctx, "for (uint i = mesh_lid; i < mesh_nv; i += %uu) {\n",
            threads);
      ctx->indentlevel++;
      P_IND(ctx, "VertexOut v = mesh_vtx[i];\n");
      /* nir_lower_clip_halfz_dynamic: z = lerp(z, w, c) */
      P_IND(ctx, "v.position.z = fma(-v.position.z, mesh_clip_z, "
                 "fma(v.position.w, mesh_clip_z, v.position.z));\n");
      if (msl_mesh_default_point_size(shader))
         P_IND(ctx, "v.point_size = 1.0f;\n");
      P_IND(ctx, "mesh_out.set_vertex(i, v);\n");
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
   }
   if (!ctx->mesh_fuse_primitives) {
      P_IND(ctx, "for (uint i = mesh_lid; i < mesh_np; i += %uu) {\n",
            threads);
      ctx->indentlevel++;
      if (mesh_has_primitive_members(shader))
         P_IND(ctx, "mesh_out.set_primitive(i, mesh_prim[i]);\n");
      const unsigned n = msl_mesh_prim_verts(shader);
      for (unsigned v = 0; v < n; v++)
         P_IND(ctx,
               "mesh_out.set_index(%uu * i + %uu, mesh_idx[%uu * i + %uu]);\n",
               n, v, n, v);
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
   }
   ctx->indentlevel--;
   P_IND(ctx, "}\n");
}

static void
intrinsic_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   /* These instructions are only used to understand interpolation modes, they
    * don't generate any code. */
   if (instr->intrinsic == nir_intrinsic_load_barycentric_pixel ||
       instr->intrinsic == nir_intrinsic_load_barycentric_centroid ||
       instr->intrinsic == nir_intrinsic_load_barycentric_sample ||
       instr->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
       instr->intrinsic == nir_intrinsic_load_barycentric_at_offset)
      return;

   const nir_intrinsic_info *info = &nir_intrinsic_infos[instr->intrinsic];
   if (instrinsic_needs_dest_type(instr)) {
      P_IND(ctx, "t%d = ", instr->def.index);
   }
   switch (instr->intrinsic) {
   case nir_intrinsic_decl_reg: {
      const char *reg_type = msl_uint_type(nir_intrinsic_bit_size(instr),
                                           nir_intrinsic_num_components(instr));
      P_IND(ctx, "%s r%d = %s(0);\n", reg_type, instr->def.index, reg_type);
   } break;
   case nir_intrinsic_load_reg:
      // register loads get inlined into the uses
      break;
   case nir_intrinsic_store_reg:
      P_IND(ctx, "r%d", instr->src[1].ssa->index);
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      /* Registers don't store the component count, so get it from the value we
       * are assigning */
      if (instr->src[0].ssa->bit_size == 1u) {
         P(ctx, " = bool%s((", component_str(instr->num_components));
      } else if (nir_src_is_const(instr->src[0])) {
         /* Const vector types already build the type */
         if (instr->src[0].ssa->num_components > 1) {
            P(ctx, " = as_type<%s>((",
              msl_uint_type(instr->src[0].ssa->bit_size,
                            instr->src[0].ssa->num_components));
         } else {
            P(ctx, " = as_type<%s>(%s(",
              msl_uint_type(instr->src[0].ssa->bit_size,
                            instr->src[0].ssa->num_components),
              msl_type_for_src(ctx->types, &instr->src[0]));
         }
      } else {
         P(ctx, " = as_type<%s>((",
           msl_uint_type(instr->src[0].ssa->bit_size,
                         instr->src[0].ssa->num_components));
      }
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "));\n");
      break;
   case nir_intrinsic_load_subgroup_size:
      P(ctx, "gl_SubGroupSize;\n");
      break;
   case nir_intrinsic_load_subgroup_invocation:
      P(ctx, "gl_SubGroupInvocation;\n");
      break;
   case nir_intrinsic_load_num_subgroups:
      P(ctx, "gl_NumSubGroups;\n");
      break;
   case nir_intrinsic_load_subgroup_id:
      P(ctx, "gl_SubGroupID;\n");
      break;
   case nir_intrinsic_load_workgroup_id:
      P(ctx, "gl_WorkGroupID;\n");
      break;
   case nir_intrinsic_load_local_invocation_id:
      P(ctx, "gl_LocalInvocationID;\n");
      break;
   case nir_intrinsic_load_global_invocation_id:
      P(ctx, "gl_GlobalInvocationID;\n");
      break;
   case nir_intrinsic_load_num_workgroups:
      P(ctx, "gl_NumWorkGroups;\n");
      break;
   case nir_intrinsic_load_local_invocation_index:
      P(ctx, "gl_LocalInvocationIndex;\n");
      break;
   case nir_intrinsic_load_frag_coord:
      P(ctx, "gl_FragCoord;\n");
      break;
   case nir_intrinsic_load_point_coord:
      P(ctx, "gl_PointCoord;\n");
      break;
   case nir_intrinsic_load_first_vertex:
      P(ctx, "gl_FirstVertex;\n");
      break;
   case nir_intrinsic_load_vertex_id:
      P(ctx, "gl_VertexID;\n");
      break;
   case nir_intrinsic_load_instance_id:
      P(ctx, "gl_InstanceID;\n");
      break;
   case nir_intrinsic_load_base_instance:
      P(ctx, "gl_BaseInstance;\n");
      break;
   /* load_helper_invocation is undefined after a demote, so we can just assume
    * it'll be called before that and map it to simd_is_helper_thread. */
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
      P(ctx, "simd_is_helper_thread();\n");
      break;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      P(ctx, "dfdx(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      P(ctx, "dfdy(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_front_face:
      P(ctx, "gl_FrontFacing;\n");
      break;
   case nir_intrinsic_load_layer_id:
      P(ctx, "gl_Layer;\n");
      break;
   case nir_intrinsic_load_sample_id:
      P(ctx, "gl_SampleID;\n");
      break;
   case nir_intrinsic_load_sample_mask_in:
      P(ctx, "gl_SampleMask;\n");
      break;
   case nir_intrinsic_load_primitive_id:
      P(ctx, "gl_PrimitiveID;\n");
      break;
   case nir_intrinsic_load_barycentric_coord_pixel:
      P(ctx, "gl_BaryCoord;\n");
      break;
   case nir_intrinsic_load_sample_pos:
      P(ctx, "get_sample_position(gl_SampleID);\n");
      break;
   case nir_intrinsic_load_amplification_id_kk:
      P(ctx, "mtl_AmplificationID;\n");
      break;
   case nir_intrinsic_load_interpolated_input: {
      unsigned idx = nir_src_as_uint(instr->src[1u]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t location = io.location + idx;

      msl_input_name(ctx, location, component);
      if (ctx->inputs_info[location].uses_interpolant)
         msl_interpolant_method(ctx, &instr->src[0u]);
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_input: {
      unsigned idx = nir_src_as_uint(instr->src[0u]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t location = io.location + idx;

      msl_input_name(ctx, location, component);
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_sample_pos_from_id: {
      P(ctx, "get_sample_position(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_load_output: {
      /* Should have been constant folded by now to 0 */
      assert(nir_src_as_uint(instr->src[0]) == 0u);

      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      bool needs_padding =
         FRAG_RESULT_DATA0 <= io.location && io.location <= FRAG_RESULT_DATA7;
      if (needs_padding) {
         const char *type = tex_type_name(nir_intrinsic_dest_type(instr));
         uint32_t num_components =
            ctx->outputs_info[io.location].num_components;
         if (num_components == 1) {
            P(ctx, "%s4(as_type<%s>(", type, type);
         } else {
            P(ctx, "%s4(as_type<%s%d>(", type, type, num_components);
         }
      }

      uint64_t output_mask = 1 << (io.location);
      bool load_from_input = !(output_mask & ctx->shader->info.outputs_written);
      msl_output_name(ctx, io.location, 0, load_from_input);

      if (needs_padding) {
         P(ctx, ")");
         for (uint32_t i = ctx->outputs_info[io.location].num_components;
              i < 4u; ++i)
            P(ctx, ", %c", "0001"[i]);
         P(ctx, ")");
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_store_output: {
      uint32_t idx = nir_src_as_uint(instr->src[1]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t location = io.location + idx;
      uint32_t write_mask = nir_intrinsic_write_mask(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t dst_num_components = msl_output_num_components(ctx, location);
      uint32_t num_components = instr->num_components;

      msl_output_name(ctx, location, component, false);
      if (dst_num_components > 1u) {
         P(ctx, ".");
         for (unsigned i = 0; i < num_components; i++)
            if ((write_mask >> i) & 1)
               P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (num_components > 1u) {
         P(ctx, ".");
         for (unsigned i = 0; i < num_components; i++)
            if ((write_mask >> i) & 1)
               P(ctx, "%c", "xyzw"[i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_per_primitive_input: {
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t location = io.location + nir_src_as_uint(instr->src[0u]);

      msl_input_name(ctx, location, component);
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
      mesh_output_store_to_msl(ctx, instr);
      break;
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output:
      mesh_output_load_to_msl(ctx, instr);
      break;
   case nir_intrinsic_set_vertex_and_primitive_count:
      P_IND(ctx, "mesh_count[0] = ");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      P_IND(ctx, "mesh_count[1] = ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_mesh_epilogue_kk:
      mesh_epilogue_to_msl(ctx, instr);
      break;
   case nir_intrinsic_launch_mesh_workgroups:
      P_IND(ctx, "mesh_grid.set_threadgroups_per_grid(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_task_payload:
      P(ctx, "*(const object_data %s*)&payload[%u + ",
        msl_type_for_def(ctx->types, &instr->def), nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_store_task_payload:
      P_IND(ctx, "(*(object_data %s*)&payload[%u + ",
            msl_type_for_src(ctx->types, &instr->src[0]),
            nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "])");
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (instr->src[0].ssa->num_components > 1)
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_push_constant: {
      const char *ty = msl_type_for_def(ctx->types, &instr->def);
      assert(nir_intrinsic_base(instr) == 0);
      P(ctx, "*((constant %s*)&buf.push_consts[", ty);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "]);\n");
      break;
   }
   case nir_intrinsic_load_buffer_ptr_kk:
      P(ctx, "(ulong)&buf%d.contents[0];\n", nir_intrinsic_binding(instr));
      break;
   case nir_intrinsic_load_per_draw_ptr_kk:
      P(ctx, "(ulong)&per_draw.contents[0];\n");
      break;
   case nir_intrinsic_load_global: {
      enum gl_access_qualifier access = nir_intrinsic_access(instr);
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      const char *qualifier = global_access_qualifier(ctx, access);
      if (access & ACCESS_ATOMIC) {
         assert(instr->num_components == 1u &&
                "We can only do single component with atomics");
         P(ctx, "atomic_load_explicit((%s atomic_%s*)", qualifier, type);
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, ", memory_order_relaxed);\n");
      } else {
         src_to_packed_load(ctx, &instr->src[0], qualifier, type,
                            instr->def.num_components);
         P(ctx, ";\n");
      }
      break;
   }
   case nir_intrinsic_load_global_constant: {
      src_to_packed_load(ctx, &instr->src[0], "constant",
                         msl_type_for_def(ctx->types, &instr->def),
                         instr->def.num_components);
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_global_constant_bounded: {
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, " < ");
      src_to_msl(ctx, &instr->src[2]);
      P(ctx, " ? ");
      src_to_packed_load_offset(ctx, &instr->src[0], &instr->src[1], "constant",
                                msl_type_for_def(ctx->types, &instr->def),
                                instr->def.num_components);
      P(ctx, " : 0;\n");
      break;
   }
   case nir_intrinsic_load_global_constant_offset: {
      src_to_packed_load_offset(ctx, &instr->src[0], &instr->src[1], "constant",
                                msl_type_for_def(ctx->types, &instr->def),
                                instr->def.num_components);
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_global_atomic:
      atomic_to_msl(ctx, instr, "device", false);
      break;
   case nir_intrinsic_global_atomic_swap:
      atomic_swap_to_msl(ctx, instr, "device", false);
      break;
   case nir_intrinsic_shared_atomic:
      atomic_to_msl(ctx, instr, "threadgroup", true);
      break;
   case nir_intrinsic_shared_atomic_swap:
      atomic_swap_to_msl(ctx, instr, "threadgroup", true);
      break;
   case nir_intrinsic_store_global: {
      enum gl_access_qualifier access = nir_intrinsic_access(instr);
      const char *type = msl_type_for_src(ctx->types, &instr->src[0]);
      const char *qualifier = global_access_qualifier(ctx, access);
      if (access & ACCESS_ATOMIC) {
         assert(instr->num_components == 1u &&
                "We can only do single component with atomics");
         P_IND(ctx, "atomic_store_explicit((%s atomic_%s*)", qualifier, type);
         src_to_msl(ctx, &instr->src[1]);
         P(ctx, ", ")
         src_to_packed(ctx, &instr->src[0], type,
                       instr->src[0].ssa->num_components);
         P(ctx, ", memory_order_relaxed);\n");
      } else {
         src_to_packed_store(ctx, &instr->src[1], qualifier, type,
                             instr->src[0].ssa->num_components);
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
         P(ctx, " = ")
         src_to_packed(ctx, &instr->src[0], type,
                       instr->src[0].ssa->num_components);
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
         P(ctx, ";\n");
      }
      break;
   }
   case nir_intrinsic_barrier: {
      mesa_scope execution_scope = nir_intrinsic_execution_scope(instr);
      nir_variable_mode memory_modes = nir_intrinsic_memory_modes(instr);
      if (execution_scope == SCOPE_SUBGROUP ||
          execution_scope == SCOPE_WORKGROUP) {
         /* simdgroup_barrier and threadgroup_barrier only order memory among
          * the threads they synchronize. A device-scope fence that
          * nir_opt_combine_barriers merged into the barrier (MEMBAR.GL or
          * __threadfence before BAR.SYNC) still has to order device memory
          * against other threadgroups, so emit it explicitly around the
          * barrier: release before, acquire after.
          */
         nir_variable_mode device_modes =
            memory_modes &
            (nir_var_mem_global | nir_var_mem_ssbo | nir_var_image);
         nir_memory_semantics semantics =
            nir_intrinsic_memory_semantics(instr);
         bool device_fence =
            device_modes != 0u &&
            nir_intrinsic_memory_scope(instr) >= SCOPE_QUEUE_FAMILY;
         if (device_fence && (semantics & NIR_MEMORY_RELEASE)) {
            P_IND(ctx, "atomic_thread_fence(");
            memory_modes_to_msl(ctx, device_modes);
            P(ctx, ", memory_order_seq_cst, "
                   "thread_scope::thread_scope_device);\n");
         }
         P_IND(ctx, execution_scope == SCOPE_SUBGROUP ? "simdgroup_barrier("
                                                      : "threadgroup_barrier(");
         memory_modes_to_msl(ctx, memory_modes);
         P(ctx, ");\n");
         if (device_fence && (semantics & NIR_MEMORY_ACQUIRE)) {
            P_IND(ctx, "atomic_thread_fence(");
            memory_modes_to_msl(ctx, device_modes);
            P(ctx, ", memory_order_seq_cst, "
                   "thread_scope::thread_scope_device);\n");
         }
         break;
      } else if (execution_scope == SCOPE_NONE) {
         /* Empty barrier */
         if (memory_modes == 0u)
            break;

         P_IND(ctx, "atomic_thread_fence(");
         memory_modes_to_msl(ctx, memory_modes);
         P(ctx, ", memory_order_seq_cst, ");
         switch (nir_intrinsic_memory_scope(instr)) {
         case SCOPE_SUBGROUP:
            P(ctx, "thread_scope::thread_scope_simdgroup");
            break;
         case SCOPE_WORKGROUP:
            /* TODO_KOSMICKRISP This if case should not be needed but we fail
             * the following CTS tests otherwise:
             * dEQP-VK.memory_model.*.ext.u32.*coherent.*.atomicwrite.workgroup.payload_*local.*.guard_local.*.comp
             * The last two wild cards being either 'workgroup' or 'physbuffer'
             */
            if (memory_modes &
                (nir_var_mem_global | nir_var_mem_ssbo | nir_var_image)) {
               P(ctx, "thread_scope::thread_scope_device");
            } else {
               P(ctx, "thread_scope::thread_scope_threadgroup");
            }

            break;
         case SCOPE_QUEUE_FAMILY:
         case SCOPE_DEVICE:
            P(ctx, "thread_scope::thread_scope_device");
            break;
         default:
            P(ctx, "bad_scope");
            assert(!"bad scope");
            break;
         }
      } else {
         UNREACHABLE("bad_execution scope");
      }
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_demote:
      P_IND(ctx, "discard_fragment();\n");
      break;
   case nir_intrinsic_demote_if:
      P_IND(ctx, "if (")
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ")\n");
      ctx->indentlevel++;
      P_IND(ctx, "discard_fragment();\n");
      ctx->indentlevel--;
      break;
   case nir_intrinsic_terminate:
      P_IND(ctx, "discard_fragment();\n");
      P_IND(ctx, "return {};\n");
      break;
   case nir_intrinsic_terminate_if:
      P_IND(ctx, "if (")
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ") {\n");
      ctx->indentlevel++;
      P_IND(ctx, "discard_fragment();\n");
      P_IND(ctx, "return {};\n");
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
      break;
   /* This is only used by OpenCL shaders (because poly uses printf_abort even
    * if we don't expose printf, need to actually fix this or implement printf
    * in KK). Kinda hacked, but need to get things going. TODO_KOSMICKRISP */
   case nir_intrinsic_printf_abort:
      /* Vertex and fragment shaders return their outputs (only the AIR
       * differential harness puts it there, to cap loops) */
      if (ctx->shader->info.stage == MESA_SHADER_VERTEX ||
          ctx->shader->info.stage == MESA_SHADER_FRAGMENT)
         P_IND(ctx, "return out;\n")
      else
         P_IND(ctx, "return;\n");
      break;
   case nir_intrinsic_load_shared:
      P(ctx, "*(threadgroup %s*)&shared_data[%u + ",
        msl_type_for_def(ctx->types, &instr->def), nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_store_shared:
      P_IND(ctx, "(*(threadgroup %s*)&shared_data[%u + ",
            msl_type_for_src(ctx->types, &instr->src[0]),
            nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "])");
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (instr->src[0].ssa->num_components > 1)
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_constant:
      P(ctx, "*(constant %s*)((constant uchar *)constant_data + %u + ",
        msl_type_for_def(ctx->types, &instr->def), nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_scratch:
      P(ctx, "*(thread %s*)&scratch[",
        msl_type_for_def(ctx->types, &instr->def));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_store_scratch:
      P_IND(ctx, "(*(thread %s*)&scratch[",
            msl_type_for_src(ctx->types, &instr->src[0]));
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "])");
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (instr->src[0].ssa->num_components > 1)
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_depth_texture_kk:
      P(ctx, "*(constant ");
      msl_emit_texture_type(ctx, instr);
      P(ctx, "*)");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_sampler_handle_kk:
      P(ctx, "sampler_table.handles[");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_load_constant_agx: {
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      const char *no_component_type =
         msl_pipe_format_to_msl_type(nir_intrinsic_format(instr));
      if (instr->def.num_components == 1) {
         P(ctx, "(*(((constant %s*)", type);
      } else {
         P(ctx, "%s(*(constant packed_%s*)(((constant %s*)", type, type,
           no_component_type);
      }
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ") + ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "));\n");
      break;
   }
   case nir_intrinsic_bindless_image_levels:
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".get_num_mip_levels();\n");
      break;
   case nir_intrinsic_bindless_image_load:
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".read(");
      image_coord_swizzle(ctx, instr);
      if (nir_intrinsic_image_dim(instr) != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, &instr->src[3]);
      }
      /* read will always return vec4 and we may try to assign that to an uint
       * which is illegal. */
      P(ctx, ").");
      for (uint32_t i = 0u; i < instr->def.num_components; ++i) {
         P(ctx, "%c", "xyzw"[i]);
      }
      P(ctx, ";\n");
      break;
   case nir_intrinsic_bindless_image_store:
      P_INDENT(ctx);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".write(");
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, ", ");
      image_coord_swizzle(ctx, instr);
      if (nir_intrinsic_image_dim(instr) != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, &instr->src[4]);
      }
      P(ctx, ");\n");
      break;
   case nir_intrinsic_bindless_image_atomic:
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".%s(", atomic_op_to_msl(nir_intrinsic_atomic_op(instr)));
      image_coord_swizzle(ctx, instr);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, ").x;\n");
      break;
   case nir_intrinsic_bindless_image_atomic_swap: {
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      P_IND(ctx, "%s4 ta%d = ", type, instr->def.index);
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, "; ");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".%s(", atomic_op_to_msl(nir_intrinsic_atomic_op(instr)));
      image_coord_swizzle(ctx, instr);
      P(ctx, ", &ta%d, ", instr->def.index);
      src_to_msl(ctx, &instr->src[4]);
      P(ctx, "); %s t%d = ta%d.x;\n", type, instr->def.index, instr->def.index);
      break;
   }
   case nir_intrinsic_bindless_image_fence_kk: {
      P_INDENT(ctx);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".fence();\n");
      break;
   }
   case nir_intrinsic_ballot:
      P(ctx, "(ulong)simd_ballot(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_elect:
      P(ctx, "simd_is_first();\n");
      break;
   case nir_intrinsic_read_first_invocation:
      P(ctx, "simd_broadcast_first(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_read_invocation:
      P(ctx, "simd_broadcast(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_rotate:
      P(ctx, "simd_shuffle_rotate_down(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_hmma_f16_kk:
      P(ctx, "kk_hmma_%s_k%u(", nir_intrinsic_flags(instr) ? "hw" : "f16",
        nir_intrinsic_base(instr));
      for (unsigned i = 0; i < 4; i++) {
         src_to_msl(ctx, &instr->src[i]);
         P(ctx, ", ");
      }
      /* KK_WORKAROUND_10's known-true value, for the helper's selects */
      P(ctx, "(ulong)&buf0.contents[0]);\n");
      break;
   case nir_intrinsic_zz_hmma_a_kk:
   case nir_intrinsic_zz_hmma_b_kk:
   case nir_intrinsic_zz_hmma_d_kk:
      P(ctx, "kk_hmma_%c(",
        instr->intrinsic == nir_intrinsic_zz_hmma_a_kk   ? 'a'
        : instr->intrinsic == nir_intrinsic_zz_hmma_b_kk ? 'b'
                                                         : 'd');
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_zz_hmma_core_kk:
   case nir_intrinsic_zz_hmma_core2_kk:
      if (instr->intrinsic == nir_intrinsic_zz_hmma_core2_kk) {
         P(ctx, "kk_hmma_core2_k%u(", nir_intrinsic_base(instr));
      } else {
         P(ctx, "kk_hmma_core%s_k%u(", nir_intrinsic_flags(instr) ? "i" : "",
           8 * instr->num_components);
      }
      for (unsigned i = 0; i < 3; i++) {
         src_to_msl(ctx, &instr->src[i]);
         P(ctx, i < 2 ? ", " : ");\n");
      }
      break;
   case nir_intrinsic_shuffle:
      P(ctx, "simd_shuffle(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_xor:
      P(ctx, "simd_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_up:
      P(ctx, "simd_shuffle_up(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_down:
      P(ctx, "simd_shuffle_down(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;

   case nir_intrinsic_vote_all:
      P(ctx, "simd_all(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_vote_any:
      P(ctx, "simd_any(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_vote_all:
      P(ctx, "quad_all(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_vote_any:
      P(ctx, "quad_any(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_broadcast:
      P(ctx, "quad_broadcast(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_swap_horizontal:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 1);\n");
      break;
   case nir_intrinsic_quad_swap_vertical:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 2);\n");
      break;
   case nir_intrinsic_quad_swap_diagonal:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 3);\n");
      break;
   case nir_intrinsic_reduce:
      /* Metal's simd_* reductions always cover the whole simdgroup */
      assert(nir_intrinsic_cluster_size(instr) == 0 ||
             nir_intrinsic_cluster_size(instr) >= 32);
      switch (nir_intrinsic_reduction_op(instr)) {
      case nir_op_iadd:
      case nir_op_fadd:
         P(ctx, "simd_sum(");
         break;
      case nir_op_imul:
      case nir_op_fmul:
         P(ctx, "simd_product(");
         break;
      case nir_op_imin:
      case nir_op_umin:
      case nir_op_fmin:
         P(ctx, "simd_min(");
         break;
      case nir_op_imax:
      case nir_op_umax:
      case nir_op_fmax:
         P(ctx, "simd_max(");
         break;
      case nir_op_iand:
         P(ctx, "simd_and(");
         break;
      case nir_op_ior:
         P(ctx, "simd_or(");
         break;
      case nir_op_ixor:
         P(ctx, "simd_xor(");
         break;
      default:
         UNREACHABLE("Bad reduction op");
      }

      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_store_clip_distance_kk:
      P_IND(ctx, "out.gl_ClipDistance[%d] = ", nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_ro_sink_address_poly:
      /* Point to NULL, not really used currently */
      P(ctx, "0x0;\n");
      break;
   default:
      P_IND(ctx, "Unknown intrinsic %s\n", info->name);
   }
}

static nir_src *
nir_tex_get_src(struct nir_tex_instr *tex, nir_tex_src_type type)
{
   int idx = nir_tex_instr_src_index(tex, type);
   if (idx == -1)
      return NULL;
   return &tex->src[idx].src;
}

static void
tex_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_tex_instr *tex)
{
   texture_src_coord_swizzle(ctx, nir_tex_get_src(tex, nir_tex_src_coord),
                             tex->coord_components, false, tex->is_array);
}

static void
tex_to_msl(struct nir_to_msl_ctx *ctx, nir_tex_instr *tex)
{
   nir_src *texhandle = nir_tex_get_src(tex, nir_tex_src_texture_handle);
   nir_src *sampler = nir_tex_get_src(tex, nir_tex_src_sampler_handle);
   // Projectors have to be lowered away to regular arithmetic
   assert(!nir_tex_get_src(tex, nir_tex_src_projector));

   P_IND(ctx, "t%d = ", tex->def.index);

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd: {
      nir_src *bias = nir_tex_get_src(tex, nir_tex_src_bias);
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      nir_src *ddx = nir_tex_get_src(tex, nir_tex_src_ddx);
      nir_src *ddy = nir_tex_get_src(tex, nir_tex_src_ddy);
      nir_src *min_lod_clamp = nir_tex_get_src(tex, nir_tex_src_min_lod);
      nir_src *offset = nir_tex_get_src(tex, nir_tex_src_offset);
      nir_src *comparator = nir_tex_get_src(tex, nir_tex_src_comparator);
      src_to_msl(ctx, texhandle);
      if (comparator) {
         P(ctx, ".sample_compare(");
      } else {
         P(ctx, ".sample(");
      }
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      tex_coord_swizzle(ctx, tex);
      if (comparator) {
         P(ctx, ", ");
         src_to_msl(ctx, comparator);
      }
      if (bias) {
         P(ctx, ", bias(");
         src_to_msl(ctx, bias);
         P(ctx, ")");
      }
      if (lod) {
         P(ctx, ", level(");
         src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      if (ddx) {
         P(ctx, ", gradient%s(", texture_dim(tex->sampler_dim));
         src_to_msl(ctx, ddx);
         P(ctx, ", ");
         src_to_msl(ctx, ddy);
         P(ctx, ")");
      }
      if (min_lod_clamp) {
         P(ctx, ", min_lod_clamp(");
         src_to_msl(ctx, min_lod_clamp);
         P(ctx, ")");
      }
      if (offset) {
         P(ctx, ", ");
         src_to_msl(ctx, offset);
      }
      P(ctx, ");\n");
      break;
   }
   case nir_texop_txf: {
      src_to_msl(ctx, texhandle);
      P(ctx, ".read(");
      tex_coord_swizzle(ctx, tex);
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      if (lod) {
         P(ctx, ", ");
         src_to_msl(ctx, lod);
      }
      P(ctx, ");\n");
      break;
   }
   case nir_texop_txf_ms:
      src_to_msl(ctx, texhandle);
      P(ctx, ".read(");
      tex_coord_swizzle(ctx, tex);
      P(ctx, ", ");
      src_to_msl(ctx, nir_tex_get_src(tex, nir_tex_src_ms_index));
      P(ctx, ");\n");
      break;
   case nir_texop_txs: {
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      if (tex->def.num_components > 1u) {
         P(ctx, "%s%d(", tex_type_name(tex->dest_type),
           tex->def.num_components);
      } else {
         P(ctx, "%s(", tex_type_name(tex->dest_type));
      }
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_width(")
      if (lod && tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         src_to_msl(ctx, lod);
      P(ctx, ")");
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_height(");
         if (lod && tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
             tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
            src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_depth(");
         if (lod)
            src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      if (tex->is_array) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_array_size()");
      }
      P(ctx, ");\n")
      break;
   }
   case nir_texop_query_levels:
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_num_mip_levels();\n");
      break;
   case nir_texop_tg4: {
      nir_src *offset = nir_tex_get_src(tex, nir_tex_src_offset);
      nir_src *comparator = nir_tex_get_src(tex, nir_tex_src_comparator);
      src_to_msl(ctx, texhandle);
      if (comparator) {
         P(ctx, ".gather_compare(");
      } else {
         P(ctx, ".gather(");
      }
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      tex_coord_swizzle(ctx, tex);
      if (comparator) {
         P(ctx, ", ");
         src_to_msl(ctx, comparator);
      }

      /* SPIR-V does not allow offsets for cube samplers (neither does MSL).
       * nir_opt_constant_folding will remove offsets that are 0, so we need to
       * add them here. */
      if (offset) {
         P(ctx, ", ");
         src_to_msl(ctx, offset);
      } else if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE) {
         P(ctx, ", int2(0)");
      }

      /* Non-depth textures require component */
      if (!comparator) {
         P(ctx, ", component::%c", "xyzw"[tex->component]);
      }

      P(ctx, ");\n");
      break;
   }

   case nir_texop_texture_samples:
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_num_samples();\n");
      break;
   case nir_texop_lod: {
      nir_src *coord = nir_tex_get_src(tex, nir_tex_src_coord);
      nir_src *bias = nir_tex_get_src(tex, nir_tex_src_bias);
      nir_src *min = nir_tex_get_src(tex, nir_tex_src_min_lod);
      nir_src *max = nir_tex_get_src(tex, nir_tex_src_max_lod_kk);
      /* Delegate the mip layer clamping to Metal, then apply bias and clamp
       * again to ensure we are within expected LOD. */
      P(ctx, "float2(clamp(")
      src_to_msl(ctx, texhandle);
      P(ctx, ".calculate_clamped_lod(");
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      src_to_msl(ctx, coord);
      P(ctx, ")");
      if (bias) {
         P(ctx, " + ");
         src_to_msl(ctx, bias);
      }
      P(ctx, ", ");
      src_to_msl(ctx, min);
      P(ctx, ", ");
      src_to_msl(ctx, max);
      P(ctx, "), ");
      src_to_msl(ctx, texhandle);
      P(ctx, ".calculate_unclamped_lod(");
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      src_to_msl(ctx, coord);
      P(ctx, ")");
      P(ctx, ");\n");
      break;
   }
   default:
      assert(!"Unsupported texture op");
   }
}

static void
jump_instr_to_msl(struct nir_to_msl_ctx *ctx, nir_jump_instr *jump)
{
   switch (jump->type) {
   case nir_jump_halt:
   case nir_jump_abort:
      P_IND(ctx, "TODO: halt/abort\n");
      assert(!"Unimplemented");
      break;
   case nir_jump_break:
      /* KK_WORKAROUND_9 */
      if (!ctx->shader->info.maximally_reconverges ||
          (ctx->disabled_workarounds & BITFIELD64_BIT(9))) {
         P_IND(ctx, "break;\n");
      } else {
         P_IND(ctx, "if ((ulong)simd_active_threads_mask()) break;\n");
      }
      break;
   case nir_jump_continue:
      P_IND(ctx, "continue;\n");
      break;
   case nir_jump_return:
      assert(!"functions should have been inlined by now");
      break;
   case nir_jump_goto:
   case nir_jump_goto_if:
      assert(!"Unstructured control flow not supported");
      break;
   }
}

static const char *
alu_fp_math_mode_pragma(struct nir_to_msl_ctx *ctx, const nir_alu_instr *alu)
{
   unsigned fp_math_ctrl = alu->fp_math_ctrl;

   /* Metal attaches fast math flags to ?: even though it just moves bits. */
   if (alu->op == nir_op_bcsel)
      return "safe";

   /* KK_WORKAROUND_14 Since comparison operations must always preserve NANs,
    * this is always applied */
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(14))) {
      bool is_min_max_sz = (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
                           (fp_math_ctrl & nir_fp_preserve_signed_zero);
      if (is_min_max_sz || nir_alu_instr_is_comparison(alu))
         return "safe";
   }

   if (fp_math_ctrl & (nir_fp_no_contract | nir_fp_no_reassoc))
      return "safe";

   /* TODO_KOSMICKRISP nir_fp_preserve_signed_zero should be preserved even if
    * fast math, but we are just being overly cautious here, probably not
    * needed. */
   if (fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan |
                       nir_fp_preserve_signed_zero))
      return "relaxed";
   return NULL;
}

static void
instr_to_msl(struct nir_to_msl_ctx *ctx, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const char *math_mode = alu_fp_math_mode_pragma(ctx, alu);
      if (math_mode) {
         P_IND(ctx, "{\n");
         P_IND(ctx, "#pragma METAL fp math_mode(%s)\n", math_mode);
      }
      P_IND(ctx, "t%d = ", alu->def.index);
      alu_to_msl(ctx, alu);
      P(ctx, ";\n");
      if (math_mode)
         P_IND(ctx, "}\n");
      break;
   }
   case nir_instr_type_deref:
      assert(!"We should have lowered derefs by now");
      break;
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      assert(!"We should have inlined all functions by now");
      break;
   case nir_instr_type_tex:
      tex_to_msl(ctx, nir_instr_as_tex(instr));
      break;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      /* The bounds check is also a select: offset < size ? load : 0. */
      const bool bounded =
         intr->intrinsic == nir_intrinsic_load_global_constant_bounded;
      if (bounded)
         P_IND(ctx, "{\n#pragma METAL fp math_mode(safe)\n");
      intrinsic_to_msl(ctx, intr);
      if (bounded)
         P_IND(ctx, "}\n");
      break;
   }
   case nir_instr_type_load_const:
      // consts get inlined into their uses
      break;
   case nir_instr_type_jump:
      jump_instr_to_msl(ctx, nir_instr_as_jump(instr));
      break;
   case nir_instr_type_undef:
      // undefs get inlined into their uses (and we shouldn't see them hopefully)
      break;
   case nir_instr_type_phi:
      assert(!"NIR should be taken out of SSA");
      break;
   }
}

static void
cf_node_to_metal(struct nir_to_msl_ctx *ctx, nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         instr_to_msl(ctx, instr);
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *ifnode = nir_cf_node_as_if(node);
      P_IND(ctx, "if (");
      src_to_msl(ctx, &ifnode->condition);
      P(ctx, ") {\n");
      ctx->indentlevel++;
      foreach_list_typed(nir_cf_node, node, node, &ifnode->then_list) {
         cf_node_to_metal(ctx, node);
      }
      ctx->indentlevel--;
      if (!nir_cf_list_is_empty_block(&ifnode->else_list)) {
         P_IND(ctx, "} else {\n");
         ctx->indentlevel++;
         foreach_list_typed(nir_cf_node, node, node, &ifnode->else_list) {
            cf_node_to_metal(ctx, node);
         }
         ctx->indentlevel--;
      }
      P_IND(ctx, "}\n");
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      assert(!nir_loop_has_continue_construct(loop));
      /* KK_WORKAROUND_2 */
      if (ctx->disabled_workarounds & BITFIELD64_BIT(2)) {
         P_IND(ctx, "while (true) {\n");
      } else {
         P_IND(ctx,
               "for (uint64_t no_crash = 0u; no_crash < %" PRIu64
               "; ++no_crash) {\n",
               UINT64_MAX);
      }
      ctx->indentlevel++;
      foreach_list_typed(nir_cf_node, node, node, &loop->body) {
         cf_node_to_metal(ctx, node);
      }
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
      break;
   }
   case nir_cf_node_function:
      assert(!"All functions are supposed to be inlined");
   }
}

static void
emit_output_return(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (shader->info.stage == MESA_SHADER_VERTEX ||
       shader->info.stage == MESA_SHADER_FRAGMENT)
      P_IND(ctx, "return out;\n");
}

static void
rename_main_entrypoint(struct nir_shader *nir)
{
   /* Rename entrypoint to avoid MSL limitations after we've removed all others.
    * We don't really care what it's named as long as it's not "main"
    */
   const char *entrypoint_name = "main_entrypoint";
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
   struct nir_function *function = entrypoint->function;
   ralloc_free((void *)function->name);
   function->name = ralloc_strdup(function, entrypoint_name);
}

static bool
kk_scalarize_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   return true;
}

void
msl_preprocess_nir(struct nir_shader *nir)
{
   /* First, inline away all the functions */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);

   /* nir_lower_io_to_temporaries is required before nir_lower_blend since the
    * blending pass sinks writes to the end of the block where we may have a
    * jump, which is illegal.
    */
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_lower_continue_constructs);

   NIR_PASS(_, nir, nir_lower_frexp);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* SPIR-V passes a combined image/sampler to a function by value: it packs
    * the image and sampler derefs into a vec2 stored through a function_temp.
    * The common runtime folds this away after inlining, but the temp survives
    * into the driver (it never runs vars_to_ssa). The vars_to_ssa above then
    * promotes it and re-exposes deref_cast(mov(vec2(deref,deref).<comp>)),
    * where the cast no longer sits on a deref, so the descriptor-aware passes
    * (ycbcr, descriptors) can't recover the variable via nir_src_as_deref().
    * Refold the packing so the casts rest on the source derefs again. */
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);

   nir_move_options move_all = nir_move_const_undef | nir_move_load_ubo |
                               nir_move_load_input | nir_move_load_frag_coord |
                               nir_move_comparisons | nir_move_copies |
                               nir_move_load_ssbo | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_all);
   NIR_PASS(_, nir, nir_opt_move, move_all);

   /* lower_system_values needs to go before is_helper_invocation since it will
    * generate discards. */
   NIR_PASS(_, nir, nir_lower_system_values);

   /* nir_lower_vars_to_ssa may remove instructions due to undef values such as
    * store from an undef image sample. Fixes VVL test
    * PositiveShaderImageAccess.UndefImage */
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);

   /* Mesh shader outputs are arrays over the vertices or primitives, indexed
    * by the invocation, and stay arrays in threadgroup memory. Their outputs
    * are not copied through temporaries, so component writes like
    * gl_Position.y reach nir_lower_io, which needs them as masked stores. */
   if (nir->info.stage == MESA_SHADER_MESH) {
      NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
                  nir_lower_indirect_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store |
                  nir_lower_indirect_array_deref_of_vec_store);
   }
   nir_variable_mode out_modes =
      nir->info.stage == MESA_SHADER_MESH ? 0 : nir_var_shader_out;
   NIR_PASS(_, nir, nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_in | out_modes);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, kk_scalarize_filter, NULL);

   NIR_PASS(_, nir, nir_opt_large_constants, glsl_get_natural_size_align_bytes,
            32);

   /* If we do 256 here MSL compiler crashes with
    * dEQP-VK.graphicsfuzz.stable-binarysearch-tree-nested-if-and-conditional */
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 32,
            glsl_get_natural_size_align_bytes, glsl_get_word_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_in | out_modes, UINT32_MAX);

   msl_nir_lower_subgroups(nir);
}

void
msl_optimize_nir_ssa(struct nir_shader *nir)
{
   bool progress;
   NIR_PASS(_, nir, nir_lower_int64);
   do {
      progress = false;

      NIR_PASS(progress, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_lower_var_copies);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(progress, nir, nir_opt_combine_stores, nir_var_all);
      NIR_PASS(progress, nir, nir_remove_dead_variables, nir_var_function_temp,
               NULL);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, kk_scalarize_filter,
               NULL);
   } while (progress && !nir_stopped());
   /* nir_opt_shrink_stores needs to go after nir_opt_remove_phis since
    * writes may be dependent on phis. We could have a situation such that the
    * stored vector can be (valid,undef,undef,undef) or
    * (undef,undef,undef,undef). After nir_opt_remove_phis this gets optimized
    * to a single store for x, and nir_opt_shrink_stores will correctly reduce
    * the store. */
   NIR_PASS(_, nir, nir_opt_shrink_stores, false);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, msl_nir_lower_algebraic_late);
}

void
msl_finalize_nir(struct nir_shader *nir)
{
   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_trivialize_registers);
   NIR_PASS(_, nir, nir_opt_copy_prop);
}

bool
msl_optimize_nir(struct nir_shader *nir)
{
   msl_optimize_nir_ssa(nir);
   msl_finalize_nir(nir);
   return false;
}

static bool
lower_ballot(nir_builder *b, nir_intrinsic_instr *intrin, void *_unused)
{
   if (intrin->intrinsic != nir_intrinsic_ballot)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *invocation = nir_load_subgroup_invocation(b);
   nir_def *mask = nir_ishl(b, nir_b2i32(b, intrin->src[0].ssa), invocation);
   nir_def *reduce = nir_reduce(b, mask, .reduction_op = nir_op_ior);
   nir_def_rewrite_uses(&intrin->def, reduce);

   return true;
}

void
msl_preprocess_nir_workarounds(struct nir_shader *nir,
                               uint64_t disabled_workarounds)
{
   /* KK_WORKAROUND_3 */
   if (!(disabled_workarounds & BITFIELD64_BIT(3))) {
      const nir_lower_subgroups_options subgroups_options = {
         .subgroup_size = 32,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_vote = true,
         .lower_quad_vote = true,
      };
      NIR_PASS(_, nir, nir_lower_subgroups, &subgroups_options);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_ballot,
               nir_metadata_control_flow, NULL);
   }
}

static void
msl_gather_info(struct nir_to_msl_ctx *ctx, struct nir_to_msl_options *options)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(ctx->shader);
   ctx->types = msl_infer_types(ctx->shader);
   ctx->uses_per_draw_data = msl_gather_uses_per_draw_data(ctx->shader);

   /* TODO_KOSMICKRISP
    * Reindex blocks and ssa. This allows us to optimize things we don't at the
    * moment. */
   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_hmma_f16_kk)
            ctx->hmma_variants |=
               (nir_intrinsic_base(nir_instr_as_intrinsic(instr)) == 16 ? 2 : 1)
               << (nir_intrinsic_flags(nir_instr_as_intrinsic(instr)) ? 2 : 0);
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *piece = nir_instr_as_intrinsic(instr);
         switch (piece->intrinsic) {
         case nir_intrinsic_zz_hmma_a_kk:
         case nir_intrinsic_zz_hmma_b_kk:
         case nir_intrinsic_zz_hmma_d_kk:
            ctx->hmma_variants |= BITFIELD_BIT(4);
            break;
         case nir_intrinsic_zz_hmma_core_kk:
            ctx->hmma_variants |= BITFIELD_BIT(4) | (piece->num_components == 2 ? 2 : 1)
                                                       << (nir_intrinsic_flags(piece) ? 7 : 5);
            break;
         case nir_intrinsic_zz_hmma_core2_kk:
            ctx->hmma_variants |= BITFIELD_BIT(4) | (nir_intrinsic_base(piece) == 16 ? 2 : 1) << 9;
            break;
         default:
            break;
         }
      }
   }

   if (ctx->shader->info.stage == MESA_SHADER_MESH) {
      msl_gather_io_info(ctx, ctx->inputs_info, ctx->outputs_info);
      ctx->mesh_groups = _mesa_pointer_hash_table_create(NULL);
      msl_gather_mesh_groups(ctx, impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_task_payload)
               ctx->uses_task_payload = true;
         }
      }
   }

   if (ctx->shader->info.stage == MESA_SHADER_VERTEX ||
       ctx->shader->info.stage == MESA_SHADER_FRAGMENT) {
      msl_gather_io_info(ctx, ctx->inputs_info, ctx->outputs_info);

      if (ctx->shader->info.stage == MESA_SHADER_FRAGMENT) {
         /* Metal does not have a system value for sample position but an
          * entrypoint "get_sample_position" that take the sample index aka
          * sample id. Ensure we have the required system values present. */
         if (BITSET_TEST(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_POS)) {
            BITSET_CLEAR(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_POS);
            BITSET_SET(ctx->shader->info.system_values_read,
                       SYSTEM_VALUE_SAMPLE_ID);
         }

         /* In Metal this is a function call. */
         BITSET_CLEAR(ctx->shader->info.system_values_read,
                      SYSTEM_VALUE_HELPER_INVOCATION);

         /* Metal's sample mask has all the bits when we only care about the bit
          * the fragment was generated for. This is why we need to compute it
          * using sample id. */
         if (BITSET_TEST(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_MASK_IN))
            BITSET_SET(ctx->shader->info.system_values_read,
                       SYSTEM_VALUE_SAMPLE_ID);

         for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
            uint32_t location = i + FRAG_RESULT_DATA0;
            ctx->outputs_info[location].num_components =
               options->rts_component_count[i];
         }
      }
   }
}

static void
predeclare_ssa_values(struct nir_to_msl_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def;
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            def = &alu->def;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!instrinsic_needs_dest_type(intr))
               continue;
            def = &intr->def;
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            def = &tex->def;
            break;
         }
         default:
            continue;
         }
         if (msl_def_is_texture(ctx, def)) {
            P_INDENT(ctx);
            msl_emit_texture_type(ctx, nir_instr_as_intrinsic(instr));
            P(ctx, " t%u;\n", def->index);
         } else {
            const char *type = msl_type_for_def(ctx->types, def);
            if (!type)
               continue;
            P_IND(ctx, "%s t%u;\n", type, def->index);
         }
      }
   }
}

/* Emitted as uint words rather than individual bytes to keep the
 * generated source small.
 */
static void
msl_emit_constant_data(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (!shader->constant_data_size)
      return;

   const uint8_t *cdata = (const uint8_t *)shader->constant_data;
   const uint32_t size = shader->constant_data_size;

   P(ctx, "constant uint constant_data[%u] = {", DIV_ROUND_UP(size, 4u));
   for (uint32_t i = 0u; i < size; i += 4u) {
      uint32_t word = 0u;
      for (uint32_t b = 0u; b < 4u && i + b < size; ++b)
         word |= (uint32_t)cdata[i + b] << (b * 8u);
      P(ctx, "%s0x%xu", i ? "," : "", word);
   }
   P(ctx, "};\n");
}

/* MacGlantine's software HMMA.F16 helper (emit_spirv_tensor.cpp,
 * DefineSoftwareMatrixFunctions), of the version msl_nir_lower_hmma_calls
 * recognises. Lane L holds A as 4, B and C/D as 2 f16x2 registers of the warp's
 * m16n8kK fragments. Each step multiplies one f16x2 column pair of A with one
 * of B, accumulating in fp32 with fused multiply-adds; after every K=8 the
 * accumulators are rounded to f16 (ties to even, with an integer emulation the
 * compiler cannot drop). kt is a known-true runtime value (KK_WORKAROUND_10).
 * Every lane of the subgroup must call it: it shuffles.
 */
static const char msl_hmma_round_half[] =
   "static float kk_hmma_round_half(float value, ulong kt)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    uint bits = as_type<uint>(value);\n"
   "    uint magnitude = bits & 2147483647u;\n"
   "    uint tie = (magnitude >> 13u) & 1u;\n"
   "    uint rounded = ((magnitude + 4095u) + tie) & 4294959104u;\n"
   "    uint normal = kt && rounded >= 1199570944u ? 2139095040u : rounded;\n"
   "    float scaled = as_type<float>(magnitude) * 16777216.0f;\n"
   "    uint subnormal = as_type<uint>(rint(scaled) * 5.9604644775390625e-08f);\n"
   "    uint finite = kt && magnitude >= 947912704u ? normal : subnormal;\n"
   "    uint result = kt && magnitude >= 2139095040u ? magnitude : finite;\n"
   "    return as_type<float>(result | (bits & 2147483648u));\n"
   "}\n";

static const char msl_hmma_helper[] =
   "static uint2 %s%u(uint4 a, uint2 b, uint2 c, uint lane, ulong kt)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    float2 c0 = float2(as_type<half2>(c.x));\n"
   "    float2 c1 = float2(as_type<half2>(c.y));\n"
   "    float acc0 = c0.x, acc1 = c0.y, acc2 = c1.x, acc3 = c1.y;\n"
   "    uint warp_base = lane & 4294967264u;\n"
   "    uint row_base = lane & 28u;\n"
   "    uint col_base = (lane & 3u) << 3u;\n"
   "    for (uint pair = 0u; pair < %uu; pair++) {\n"
   "        bool upper = pair >= 4u;\n"
   "        uint component = pair & 3u;\n"
   "        uint a_lane = warp_base + (row_base + component);\n"
   "        uint b_lane = warp_base + (col_base + component);\n"
   "        uint bv = kt && upper ? b.y : b.x;\n"
   "        float2 b0 = float2(as_type<half2>(simd_shuffle(bv, b_lane)));\n"
   "        float2 b1 = float2(as_type<half2>(simd_shuffle(bv, b_lane + 4u)));\n"
   "        uint av0 = kt && upper ? a.z : a.x;\n"
   "        float2 a0 = float2(as_type<half2>(simd_shuffle(av0, a_lane)));\n"
   "        acc0 = precise::fma(a0.y, b0.y, precise::fma(a0.x, b0.x, acc0));\n"
   "        acc1 = precise::fma(a0.y, b1.y, precise::fma(a0.x, b1.x, acc1));\n"
   "        uint av1 = kt && upper ? a.w : a.y;\n"
   "        float2 a1 = float2(as_type<half2>(simd_shuffle(av1, a_lane)));\n"
   "        acc2 = precise::fma(a1.y, b0.y, precise::fma(a1.x, b0.x, acc2));\n"
   "        acc3 = precise::fma(a1.y, b1.y, precise::fma(a1.x, b1.x, acc3));\n"
   "        if (component == 3u) {\n"
   "            acc0 = kk_hmma_round_half(acc0, kt);\n"
   "            acc1 = kk_hmma_round_half(acc1, kt);\n"
   "            acc2 = kk_hmma_round_half(acc2, kt);\n"
   "            acc3 = kk_hmma_round_half(acc3, kt);\n"
   "        }\n"
   "    }\n"
   "    return uint2(as_type<uint>(half2(acc0, acc1)),\n"
   "                 as_type<uint>(half2(acc2, acc3)));\n"
   "}\n";

/* The same operation on Apple's simdgroup matrix hardware (the "direct"
 * mapping of experiments/hmma-probe): A, C and D move between the Nvidia
 * fragment layout and the simdgroup_matrix 8x8 thread_elements() layout with
 * one shuffle per register, B with two. A K=8 step is one
 * simdgroup_multiply_accumulate per 8x8 tile of D, rounded to f16 natively.
 * It equals the helper bit for bit where the thread_elements() layout is the
 * assumed one and the MMA sums in sequential fp32 FMA order, as on M5
 * (experiments/hmma-probe). Measured on M5; every other GPU is checked at
 * startup by the HMMA self-test (kk_hmma_probe.c, which runs these helpers
 * against the software form) and keeps the software form when it differs, as
 * MESA_KK_DEBUG=nohmmahw does. Where kk_shader.c sets FLAGS = 1. No threadgroup
 * memory: OoT's HMMA programs already use all 32 KB.
 */
static const char msl_hmma_hw_common[] =
   "static thread half2 &kk_hmma_elems(thread simdgroup_half8x8 &m)\n"
   "{\n"
   "    return reinterpret_cast<thread half2 &>(m.thread_elements());\n"
   "}\n"
   "static thread float2 &kk_hmma_elems(thread simdgroup_float8x8 &m)\n"
   "{\n"
   "    return reinterpret_cast<thread float2 &>(m.thread_elements());\n"
   "}\n"
   "static simdgroup_half8x8 kk_hmma_hmat(uint bits)\n"
   "{\n"
   "    simdgroup_half8x8 m;\n"
   "    kk_hmma_elems(m) = as_type<half2>(bits);\n"
   "    return m;\n"
   "}\n"
   "static void kk_hmma_round(thread simdgroup_float8x8 &d)\n"
   "{\n"
   "    kk_hmma_elems(d) = float2(half2(kk_hmma_elems(d)));\n"
   "}\n";

static const char msl_hmma_hw_head[] =
   "static uint2 %s%u(uint4 a, uint2 b, uint2 c, uint lane, ulong kt)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    uint row = ((lane >> 4u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + ((lane >> 1u) & 1u);\n"
   "    uint col = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;\n"
   "    ushort perm = ushort(4u * row + col / 2u);\n"
   "    ushort inv = ushort(((lane >> 4u) & 1u) * 16u + ((lane >> 1u) & 1u) * 8u +\n"
   "                        ((lane >> 3u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + (lane & 1u));\n"
   "    ushort b_src = ushort(4u * col + (row >> 1u));\n"
   "    uint b_shift = 16u * (row & 1u);\n"
   "    simdgroup_float8x8 d0, d1;\n"
   "    kk_hmma_elems(d0) = float2(as_type<half2>(simd_shuffle(c.x, perm)));\n"
   "    kk_hmma_elems(d1) = float2(as_type<half2>(simd_shuffle(c.y, perm)));\n"
   "    uint b0x = simd_shuffle(b.x, b_src), b0y = simd_shuffle(b.x, ushort(b_src + 4u));\n"
   "    simdgroup_half8x8 b0 = kk_hmma_hmat(((b0x >> b_shift) & 65535u) | (((b0y >> b_shift) & 65535u) << 16u));\n"
   "    simdgroup_multiply_accumulate(d0, kk_hmma_hmat(simd_shuffle(a.x, perm)), b0, d0);\n"
   "    simdgroup_multiply_accumulate(d1, kk_hmma_hmat(simd_shuffle(a.y, perm)), b0, d1);\n"
   "    kk_hmma_round(d0);\n"
   "    kk_hmma_round(d1);\n";

static const char msl_hmma_hw_k16[] =
   "    uint b1x = simd_shuffle(b.y, b_src), b1y = simd_shuffle(b.y, ushort(b_src + 4u));\n"
   "    simdgroup_half8x8 b1 = kk_hmma_hmat(((b1x >> b_shift) & 65535u) | (((b1y >> b_shift) & 65535u) << 16u));\n"
   "    simdgroup_multiply_accumulate(d0, kk_hmma_hmat(simd_shuffle(a.z, perm)), b1, d0);\n"
   "    simdgroup_multiply_accumulate(d1, kk_hmma_hmat(simd_shuffle(a.w, perm)), b1, d1);\n"
   "    kk_hmma_round(d0);\n"
   "    kk_hmma_round(d1);\n";

static const char msl_hmma_hw_tail[] =
   "    return uint2(simd_shuffle(as_type<uint>(half2(kk_hmma_elems(d0))), inv),\n"
   "                 simd_shuffle(as_type<uint>(half2(kk_hmma_elems(d1))), inv));\n"
   "}\n";

/* The pieces of msl_nir_forward_hmma: the head's layout conversions, one
 * register each, and one D tile of the head's and k16's MMAs (the tail's
 * conversion back is zz_hmma_d_kk) */
static const char msl_hmma_fwd_convs[] =
   "static inline __attribute__((always_inline)) uint kk_hmma_a(uint x, uint lane)\n"
   "{\n"
   "    uint row = ((lane >> 4u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + ((lane >> 1u) & 1u);\n"
   "    uint col = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;\n"
   "    return simd_shuffle(x, ushort(4u * row + col / 2u));\n"
   "}\n"
   "static inline __attribute__((always_inline)) uint kk_hmma_b(uint x, uint lane)\n"
   "{\n"
   "    uint row = ((lane >> 4u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + ((lane >> 1u) & 1u);\n"
   "    uint col = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;\n"
   "    ushort b_src = ushort(4u * col + (row >> 1u));\n"
   "    uint b_shift = 16u * (row & 1u);\n"
   "    uint lo = simd_shuffle(x, b_src), hi = simd_shuffle(x, ushort(b_src + 4u));\n"
   "    return ((lo >> b_shift) & 65535u) | (((hi >> b_shift) & 65535u) << 16u);\n"
   "}\n"
   "static inline __attribute__((always_inline)) uint kk_hmma_d(uint x, uint lane)\n"
   "{\n"
   "    ushort inv = ushort(((lane >> 4u) & 1u) * 16u + ((lane >> 1u) & 1u) * 8u +\n"
   "                        ((lane >> 3u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + (lane & 1u));\n"
   "    return simd_shuffle(x, inv);\n"
   "}\n";

static const char msl_hmma_fwd_core_k8[] =
   "static uint %s8(uint a, uint b, uint c)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    simdgroup_float8x8 d;\n"
   "    kk_hmma_elems(d) = float2(as_type<half2>(c));\n"
   "    simdgroup_multiply_accumulate(d, kk_hmma_hmat(a), kk_hmma_hmat(b), d);\n"
   "    kk_hmma_round(d);\n"
   "    return as_type<uint>(half2(kk_hmma_elems(d)));\n"
   "}\n";

static const char msl_hmma_fwd_core_k16[] =
   "static uint %s16(uint2 a, uint2 b, uint c)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    simdgroup_float8x8 d;\n"
   "    kk_hmma_elems(d) = float2(as_type<half2>(c));\n"
   "    simdgroup_multiply_accumulate(d, kk_hmma_hmat(a.x), kk_hmma_hmat(b.x), d);\n"
   "    kk_hmma_round(d);\n"
   "    simdgroup_multiply_accumulate(d, kk_hmma_hmat(a.y), kk_hmma_hmat(b.y), d);\n"
   "    kk_hmma_round(d);\n"
   "    return as_type<uint>(half2(kk_hmma_elems(d)));\n"
   "}\n";

/* Both tiles, as the head and k16 without the conversions (K = 8 ignores
 * the step-1 slots) */
static const char msl_hmma_fwd_core2[] =
   "__attribute__((noinline)) static uint2 kk_hmma_core2_k%u(uint4 a, uint2 b, uint2 c)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    simdgroup_float8x8 d0, d1;\n"
   "    kk_hmma_elems(d0) = float2(as_type<half2>(c.x));\n"
   "    kk_hmma_elems(d1) = float2(as_type<half2>(c.y));\n"
   "    simdgroup_half8x8 b0 = kk_hmma_hmat(b.x);\n"
   "    simdgroup_multiply_accumulate(d0, kk_hmma_hmat(a.x), b0, d0);\n"
   "    simdgroup_multiply_accumulate(d1, kk_hmma_hmat(a.y), b0, d1);\n"
   "    kk_hmma_round(d0);\n"
   "    kk_hmma_round(d1);\n";

static const char msl_hmma_fwd_core2_k16[] =
   "    simdgroup_half8x8 b1 = kk_hmma_hmat(b.y);\n"
   "    simdgroup_multiply_accumulate(d0, kk_hmma_hmat(a.z), b1, d0);\n"
   "    simdgroup_multiply_accumulate(d1, kk_hmma_hmat(a.w), b1, d1);\n"
   "    kk_hmma_round(d0);\n"
   "    kk_hmma_round(d1);\n";

static const char msl_hmma_fwd_core2_tail[] =
   "    return uint2(as_type<uint>(half2(kk_hmma_elems(d0))), as_type<uint>(half2(kk_hmma_elems(d1))));\n"
   "}\n";

static void
msl_emit_hmma_helpers(struct nir_to_msl_ctx *ctx)
{
   /* Bits 0/1: software K=8/16, bits 2/3: hardware K=8/16, bit 4: the
    * forwarded pieces, bits 5/6 (7/8): their noinline (inline) core K=8/16,
    * bits 9/10: their two-tile core K=8/16 */
   if (ctx->hmma_variants & 3)
      P(ctx, "%s", msl_hmma_round_half);
   if (ctx->hmma_variants & (12 | BITFIELD_BIT(4)))
      P(ctx, "%s", msl_hmma_hw_common);
   if (ctx->hmma_variants & BITFIELD_BIT(4))
      P(ctx, "%s", msl_hmma_fwd_convs);
   for (unsigned bit = 5; bit < 9; bit++) {
      if (!(ctx->hmma_variants & BITFIELD_BIT(bit)))
         continue;
      const bool inl = bit >= 7, k16 = (bit - 5) & 1;
      P(ctx, inl ? "inline __attribute__((always_inline)) " : "__attribute__((noinline)) ");
      P(ctx, k16 ? msl_hmma_fwd_core_k16 : msl_hmma_fwd_core_k8,
        inl ? "kk_hmma_corei_k" : "kk_hmma_core_k");
   }
   for (unsigned bit = 9; bit < 11; bit++) {
      if (!(ctx->hmma_variants & BITFIELD_BIT(bit)))
         continue;
      P(ctx, msl_hmma_fwd_core2, bit == 10 ? 16 : 8);
      if (bit == 10)
         P(ctx, "%s", msl_hmma_fwd_core2_k16);
      P(ctx, "%s", msl_hmma_fwd_core2_tail);
   }
   for (unsigned bit = 0; bit < 4; bit++) {
      if (!(ctx->hmma_variants & BITFIELD_BIT(bit)))
         continue;
      const unsigned k = bit & 1 ? 16 : 8;
      P(ctx, "__attribute__((noinline)) ");
      if (bit & 2) {
         P(ctx, msl_hmma_hw_head, "kk_hmma_hw_k", k);
         if (k == 16)
            P(ctx, "%s", msl_hmma_hw_k16);
         P(ctx, "%s", msl_hmma_hw_tail);
      } else {
         P(ctx, msl_hmma_helper, "kk_hmma_f16_k", k, k / 2);
      }
   }
}

/* The HMMA self-test kernel (kk_hmma_probe.c): the emitted helpers
 * themselves, on MSL_HMMA_PROBE_GROUPS simdgroups of fixed inputs. Lane L of
 * group g reads A, B, C at word (32 g + L) * MSL_HMMA_PROBE_IN and writes
 * MSL_HMMA_PROBE_OUT words at MSL_HMMA_PROBE_OUT_BASE + (32 g + L) *
 * MSL_HMMA_PROBE_OUT: the software reference (a K16 call and one fed by it
 * as A row pair 0 and as C), the same two on simdgroup matrices unsplit, the
 * same two split and forwarded as msl_nir_forward_hmma emits them, and a
 * one-tile core (row 0 of a third call, C rows swapped so it differs from
 * the first) with its reference. K16 only: K8 is its first half (same
 * conversions, same MMA), and every helper costs startup compile time. */
char *
msl_hmma_probe_source(void)
{
   char *s = ralloc_strdup(NULL, "#include <metal_compute>\n#include <metal_stdlib>\nusing namespace metal;\n");
   ralloc_strcat(&s, msl_hmma_round_half);
   ralloc_strcat(&s, msl_hmma_hw_common);
   ralloc_strcat(&s, msl_hmma_fwd_convs);
   ralloc_strcat(&s, "__attribute__((noinline)) ");
   ralloc_asprintf_append(&s, msl_hmma_helper, "kk_hmma_f16_k", 16u, 8u);
   ralloc_strcat(&s, "__attribute__((noinline)) ");
   ralloc_asprintf_append(&s, msl_hmma_hw_head, "kk_hmma_hw_k", 16u);
   ralloc_strcat(&s, msl_hmma_hw_k16);
   ralloc_strcat(&s, msl_hmma_hw_tail);
   ralloc_asprintf_append(&s, msl_hmma_fwd_core2, 16u);
   ralloc_strcat(&s, msl_hmma_fwd_core2_k16);
   ralloc_strcat(&s, msl_hmma_fwd_core2_tail);
   ralloc_strcat(&s, "__attribute__((noinline)) ");
   ralloc_asprintf_append(&s, msl_hmma_fwd_core_k16, "kk_hmma_core_k");
   ralloc_asprintf_append(
      &s,
      "kernel void main_entrypoint(device uint *mem [[buffer(0)]], uint g [[threadgroup_position_in_grid]],\n"
      "                            ushort l [[thread_index_in_simdgroup]])\n"
      "{\n"
      "    uint lane = l;\n"
      "    device uint *in = mem + (g * 32u + lane) * %uu;\n"
      "    device uint *o = mem + %uu + (g * 32u + lane) * %uu;\n"
      "    uint4 a = uint4(in[0], in[1], in[2], in[3]);\n"
      "    uint2 b = uint2(in[4], in[5]), c = uint2(in[6], in[7]);\n"
      "    ulong kt = (ulong)mem;\n"
      "    uint2 s1 = kk_hmma_f16_k16(a, b, c, lane, kt);\n"
      "    uint2 s2 = kk_hmma_f16_k16(uint4(s1.x, s1.y, a.z, a.w), b, s1, lane, kt);\n"
      "    uint2 h1 = kk_hmma_hw_k16(a, b, c, lane, kt);\n"
      "    uint2 h2 = kk_hmma_hw_k16(uint4(h1.x, h1.y, a.z, a.w), b, h1, lane, kt);\n"
      "    uint4 am = uint4(kk_hmma_a(a.x, lane), kk_hmma_a(a.y, lane), kk_hmma_a(a.z, lane), kk_hmma_a(a.w, lane));\n"
      "    uint2 bm = uint2(kk_hmma_b(b.x, lane), kk_hmma_b(b.y, lane));\n"
      "    uint2 cm = uint2(kk_hmma_a(c.x, lane), kk_hmma_a(c.y, lane));\n"
      "    uint2 m1 = kk_hmma_core2_k16(am, bm, cm);\n"
      "    uint2 m2 = kk_hmma_core2_k16(uint4(m1.x, m1.y, am.z, am.w), bm, m1);\n"
      "    uint s3 = kk_hmma_f16_k16(a, b, uint2(c.y, c.x), lane, kt).x;\n"
      "    uint m4 = kk_hmma_core_k16(uint2(am.x, am.z), bm, cm.y);\n"
      "    o[0] = s1.x; o[1] = s1.y; o[2] = s2.x; o[3] = s2.y;\n"
      "    o[4] = h1.x; o[5] = h1.y; o[6] = h2.x; o[7] = h2.y;\n"
      "    o[8] = kk_hmma_d(m1.x, lane); o[9] = kk_hmma_d(m1.y, lane);\n"
      "    o[10] = kk_hmma_d(m2.x, lane); o[11] = kk_hmma_d(m2.y, lane);\n"
      "    o[12] = kk_hmma_d(m4, lane); o[13] = s3;\n"
      "}\n",
      MSL_HMMA_PROBE_IN, MSL_HMMA_PROBE_OUT_BASE, MSL_HMMA_PROBE_OUT);
   return s;
}

char *
nir_to_msl(nir_shader *shader, struct nir_to_msl_options *options)
{
   /* Need to rename the entrypoint here since hardcoded shaders used by vk_meta
    * don't go through the preprocess step since we are the ones creating them.
    */
   rename_main_entrypoint(shader);

   struct nir_to_msl_ctx ctx = {
      .shader = shader,
      .text = _mesa_string_buffer_create(options->mem_ctx, 1024),
      .disabled_workarounds = options->disabled_workarounds,
      .flat_vertex = options->flat_vertex,
   };
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   msl_gather_info(&ctx, options);

   P(&ctx, "// Generated by Mesa compiler\n");
   if (shader->info.stage == MESA_SHADER_MESH) {
      P(&ctx, "// mesh outputs: vertices %s, primitives %s\n",
        ctx.mesh_fuse_vertices ? "streamed" : "staged",
        ctx.mesh_fuse_primitives ? "streamed" : "staged");
   }
   if (shader->info.stage == MESA_SHADER_COMPUTE ||
       shader->info.stage == MESA_SHADER_TESS_CTRL)
      P(&ctx, "#include <metal_compute>\n");
   P(&ctx, "#include <metal_stdlib>\n");
   P(&ctx, "using namespace metal;\n");

   msl_emit_constant_data(&ctx, shader);
   msl_emit_hmma_helpers(&ctx);

   msl_emit_io_blocks(&ctx, shader);
   if (shader->info.stage == MESA_SHADER_FRAGMENT &&
       shader->info.fs.early_fragment_tests)
      P(&ctx, "[[early_fragment_tests]]\n");
   P(&ctx, "%s %s %s(\n", get_stage_string(shader->info.stage),
     output_type(shader), get_entrypoint_name(shader));
   ctx.indentlevel++;
   emit_sysvals(&ctx, shader);
   emit_inputs(&ctx, shader);
   ctx.indentlevel--;
   P(&ctx, ")\n");
   P(&ctx, "{\n");
   ctx.indentlevel++;

   /* KK_WORKAROUND_19 */
   if (!(ctx.disabled_workarounds & BITFIELD64_BIT(19))) {
      P_IND(&ctx, "/* KK_WORKAROUND_19 */\n");
      P_IND(&ctx, "if (buf0.contents[0] == 0xFFFFFFFFFFFFFFFFul) {\n"
                  "    kk_wa19_tg[0] = 1u;\n"
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                  "    *(device uint *)(buf0.contents[0]) = kk_wa19_tg[1];\n"
                  "}\n");
   }

   msl_emit_output_var(&ctx, shader);
   emit_local_vars(&ctx, shader);
   predeclare_ssa_values(&ctx, impl);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      cf_node_to_metal(&ctx, node);
   }
   emit_output_return(&ctx, shader);
   ctx.indentlevel--;
   P(&ctx, "}\n");
   char *ret = ctx.text->buf;
   _mesa_hash_table_destroy(ctx.types, NULL);
   if (ctx.mesh_groups)
      ralloc_free(ctx.mesh_groups);
   ralloc_steal(options->mem_ctx, ctx.text->buf);
   ralloc_free(ctx.text);
   return ret;
}
