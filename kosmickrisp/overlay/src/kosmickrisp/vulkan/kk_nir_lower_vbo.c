/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_nir_lower_vbo.h"

#include "kk_cmd_buffer.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/bitset.h"
#include "util/u_math.h"
#include "shader_enums.h"

static bool
is_rgb10_a2(const struct util_format_description *desc)
{
   return desc->channel[0].shift == 0 && desc->channel[0].size == 10 &&
          desc->channel[1].shift == 10 && desc->channel[1].size == 10 &&
          desc->channel[2].shift == 20 && desc->channel[2].size == 10 &&
          desc->channel[3].shift == 30 && desc->channel[3].size == 2;
}

static bool
is_rg11_b10(const struct util_format_description *desc)
{
   return desc->channel[0].shift == 0 && desc->channel[0].size == 11 &&
          desc->channel[1].shift == 11 && desc->channel[1].size == 11 &&
          desc->channel[2].shift == 22 && desc->channel[2].size == 10;
}

static enum pipe_format
kk_vbo_internal_format(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   /* RGB10A2 and RG11B10 require loading as uint and then unpack */
   if (is_rgb10_a2(desc) || is_rg11_b10(desc))
      return PIPE_FORMAT_R32_UINT;

   /* R11G11B10F is native and special */
   if (format == PIPE_FORMAT_R11G11B10_FLOAT)
      return format;

   /* No other non-array formats handled */
   if (!desc->is_array)
      return PIPE_FORMAT_NONE;

   /* Otherwise look at one (any) channel */
   int idx = util_format_get_first_non_void_channel(format);
   if (idx < 0)
      return PIPE_FORMAT_NONE;

   /* We only handle RGB formats (we could do SRGB if we wanted though?) */
   if ((desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB) ||
       (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN))
      return PIPE_FORMAT_NONE;

   /* We have native 8-bit and 16-bit normalized formats */
   struct util_format_channel_description chan = desc->channel[idx];

   /* Otherwise map to the corresponding integer format */
   switch (chan.size) {
   case 32:
      return PIPE_FORMAT_R32_UINT;
   case 16:
      return PIPE_FORMAT_R16_UINT;
   case 8:
      return PIPE_FORMAT_R8_UINT;
   default:
      return PIPE_FORMAT_NONE;
   }
}

bool
kk_vbo_supports_format(enum pipe_format format)
{
   return kk_vbo_internal_format(format) != PIPE_FORMAT_NONE;
}

uint32_t
kk_vbo_fetch_word(enum pipe_format format, uint32_t stride, bool instanced)
{
   if (!kk_vbo_supports_format(format))
      return 0u;

   const struct util_format_description *desc = util_format_description(format);
   const int chan = util_format_get_first_non_void_channel(format);
   const struct util_format_channel_description *c = &desc->channel[chan];

   /* Strides beyond maxVertexInputBindingStride are invalid usage, keep them
    * from corrupting the other fields */
   assert(stride <= KK_VBO_FETCH_STRIDE_MASK);
   uint32_t word =
      KK_VBO_FETCH_VALID | MIN2(stride, KK_VBO_FETCH_STRIDE_MASK);
   if (instanced)
      word |= KK_VBO_FETCH_INSTANCED;

   enum kk_vbo_fetch_size size;
   unsigned comps;
   if (is_rgb10_a2(desc)) {
      size = KK_VBO_FETCH_SIZE_PACKED;
      comps = 4u;
   } else if (is_rg11_b10(desc)) {
      size = KK_VBO_FETCH_SIZE_PACKED;
      comps = 3u;
      word |= KK_VBO_FETCH_11_11_10;
   } else {
      size = c->size == 8    ? KK_VBO_FETCH_SIZE_8
             : c->size == 16 ? KK_VBO_FETCH_SIZE_16
                             : KK_VBO_FETCH_SIZE_32;
      comps = desc->nr_channels;
   }
   word |= size << KK_VBO_FETCH_SIZE_SHIFT;
   word |= (comps - 1u) << KK_VBO_FETCH_COMPS_SHIFT;

   if (c->type == UTIL_FORMAT_TYPE_SIGNED)
      word |= KK_VBO_FETCH_SIGNED;
   if (c->normalized)
      word |= KK_VBO_FETCH_NORMALIZED;
   if (c->type == UTIL_FORMAT_TYPE_FLOAT)
      word |= KK_VBO_FETCH_FLOAT;

   /* Vertex formats only come in RGBA and BGRA order, or alpha only */
   if (comps == 1u && desc->swizzle[3] == PIPE_SWIZZLE_X) {
      assert(desc->swizzle[0] == PIPE_SWIZZLE_0);
      return word | KK_VBO_FETCH_ALPHA;
   }
   if (desc->swizzle[0] == PIPE_SWIZZLE_Z)
      word |= KK_VBO_FETCH_SWAP_RB;
   assert(desc->swizzle[1] == PIPE_SWIZZLE_Y || comps < 2);
   assert(desc->swizzle[0] == ((word & KK_VBO_FETCH_SWAP_RB) ? PIPE_SWIZZLE_Z
                                                             : PIPE_SWIZZLE_X));
   return word;
}

static nir_def *
load_root(nir_builder *b, nir_def *argbuf, unsigned bit_size, size_t offset)
{
   return nir_load_global_constant(b, 1, bit_size,
                                   nir_iadd_imm(b, argbuf, offset));
}

static nir_def *
fetch_bit(nir_builder *b, nir_def *fetch, uint32_t bit)
{
   return nir_ine_imm(b, nir_iand_imm(b, fetch, bit), 0);
}

static nir_def *
load_comps(nir_builder *b, nir_def *addr, nir_def *step, nir_def *last_comp,
           unsigned bit_size)
{
   nir_def *comp[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *offs = nir_imul(b, step, nir_umin_imm(b, last_comp, i));
      nir_def *a = nir_iadd(b, addr, nir_u2u64(b, offs));
      nir_def *load = nir_load_global_constant(b, 1, bit_size, a,
                                               .align_mul = bit_size / 8);
      comp[i] = nir_u2u32(b, load);
   }
   return nir_vec(b, comp, 4);
}

/* Four raw components of the attribute, zero-extended to 32 bits. Component
 * i is read from min(i, count - 1), so no read leaves the attribute. A packed
 * word holds all components. */
static nir_def *
fetch_raw(nir_builder *b, nir_def *addr, nir_def *size, nir_def *last_comp)
{
   nir_if *if32 = nir_push_if(b, nir_uge_imm(b, size, KK_VBO_FETCH_SIZE_32));
   nir_def *step32 =
      nir_bcsel(b, nir_ieq_imm(b, size, KK_VBO_FETCH_SIZE_PACKED),
                nir_imm_int(b, 0), nir_imm_int(b, 4));
   nir_def *r32 = load_comps(b, addr, step32, last_comp, 32);
   nir_push_else(b, if32);
   nir_if *if16 = nir_push_if(b, nir_ieq_imm(b, size, KK_VBO_FETCH_SIZE_16));
   nir_def *r16 = load_comps(b, addr, nir_imm_int(b, 2), last_comp, 16);
   nir_push_else(b, if16);
   nir_def *r8 = load_comps(b, addr, nir_imm_int(b, 1), last_comp, 8);
   nir_pop_if(b, if16);
   nir_def *small = nir_if_phi(b, r16, r8);
   nir_pop_if(b, if32);
   return nir_if_phi(b, r32, small);
}

/* Decodes the attribute in slot as a vec4 of the shader interface type */
static nir_def *
build_generic_fetch(nir_builder *b, unsigned slot, bool is_int,
                    bool robustness2)
{
   nir_def *argbuf = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *fetch = load_root(
      b, argbuf, 32,
      offsetof(struct kk_root_descriptor_table, draw.attrib_fetch[slot]));

   nir_def *one = is_int ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *defaults = nir_vec4(b, zero, zero, zero, one);

   nir_if *valid_if = nir_push_if(b, fetch_bit(b, fetch, KK_VBO_FETCH_VALID));

   /* The element to fetch. A per-instance attribute with divisor zero reads
    * the same element for all instances. */
   nir_if *inst_if =
      nir_push_if(b, fetch_bit(b, fetch, KK_VBO_FETCH_INSTANCED));
   nir_def *divisor = load_root(
      b, argbuf, 32,
      offsetof(struct kk_root_descriptor_table, draw.attrib_divisor[slot]));
   nir_def *inst_el = nir_bcsel(
      b, nir_ieq_imm(b, divisor, 0), zero,
      nir_udiv(b, nir_load_instance_id(b), nir_umax_imm(b, divisor, 1)));
   inst_el = nir_iadd(b, inst_el, nir_load_base_instance(b));
   nir_push_else(b, inst_if);
   nir_def *vert_el = nir_load_vertex_id(b);
   nir_pop_if(b, inst_if);
   nir_def *el = nir_if_phi(b, inst_el, vert_el);

   nir_def *oob = NULL;
   if (robustness2) {
      nir_def *bounds = load_root(
         b, argbuf, 32,
         offsetof(struct kk_root_descriptor_table, draw.attrib_clamps[slot]));
      oob = nir_ult(b, bounds, el);
      /* Read an element in bounds, the result is replaced by zero */
      el = nir_umin(b, el, bounds);
   }

   nir_def *base = load_root(
      b, argbuf, 64,
      offsetof(struct kk_root_descriptor_table, draw.attrib_base[slot]));
   nir_def *stride = nir_iand_imm(b, fetch, KK_VBO_FETCH_STRIDE_MASK);
   /* In 64 bits: element * stride may exceed 4 GiB */
   nir_def *addr = nir_iadd(
      b, base, nir_imul(b, nir_u2u64(b, el), nir_u2u64(b, stride)));

   nir_def *size =
      nir_ubitfield_extract_imm(b, fetch, KK_VBO_FETCH_SIZE_SHIFT, 2);
   nir_def *last_comp =
      nir_ubitfield_extract_imm(b, fetch, KK_VBO_FETCH_COMPS_SHIFT, 2);
   nir_def *raw = fetch_raw(b, addr, size, last_comp);
   if (oob)
      raw = nir_bcsel(b, oob, nir_imm_zero(b, 4, 32), raw);

   /* Bit fields of the components: whole components, or 10_10_10_2 */
   nir_def *packed = nir_ieq_imm(b, size, KK_VBO_FETCH_SIZE_PACKED);
   nir_def *chan_bits = nir_ishl(b, nir_imm_int(b, 8), size);
   nir_def *offsets = nir_bcsel(b, packed, nir_imm_ivec4(b, 0, 10, 20, 30),
                                nir_imm_ivec4(b, 0, 0, 0, 0));
   nir_def *bits = nir_bcsel(b, packed, nir_imm_ivec4(b, 10, 10, 10, 2),
                             nir_vec4(b, chan_bits, chan_bits, chan_bits,
                                      chan_bits));
   nir_def *is_signed = fetch_bit(b, fetch, KK_VBO_FETCH_SIGNED);
   nir_def *ival =
      nir_bcsel(b, is_signed, nir_ibitfield_extract(b, raw, offsets, bits),
                nir_ubitfield_extract(b, raw, offsets, bits));

   nir_def *value;
   if (is_int) {
      value = ival;
   } else {
      nir_if *float_if =
         nir_push_if(b, fetch_bit(b, fetch, KK_VBO_FETCH_FLOAT));
      nir_def *f11 = nir_pad_vector_imm_int(
         b, nir_format_unpack_11f11f10f(b, nir_channel(b, raw, 0)), 0, 4);
      nir_def *f16 = nir_f2f32(b, nir_u2u16(b, raw));
      nir_def *f32 = raw;
      nir_def *fval = nir_bcsel(
         b, packed, f11,
         nir_bcsel(b, nir_ieq_imm(b, size, KK_VBO_FETCH_SIZE_16), f16, f32));
      nir_push_else(b, float_if);
      nir_def *conv =
         nir_bcsel(b, is_signed, nir_i2f32(b, ival), nir_u2f32(b, ival));
      /* (1 << (bits - signed)) - 1, only up to 16-bit normalized formats */
      nir_def *norm_bits = nir_isub(b, bits, nir_b2i32(b, is_signed));
      nir_def *factor = nir_u2f32(
         b, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), norm_bits), -1));
      nir_def *norm = nir_fdiv(b, conv, factor);
      norm = nir_bcsel(b, is_signed, nir_fmax(b, norm, nir_imm_float(b, -1.0f)),
                       norm);
      nir_def *ival_f = nir_bcsel(
         b, fetch_bit(b, fetch, KK_VBO_FETCH_NORMALIZED), norm, conv);
      nir_pop_if(b, float_if);
      value = nir_if_phi(b, fval, ival_f);
   }

   /* BGRA order, then (0, 0, 0, 1) for the components the format lacks */
   nir_def *swap = fetch_bit(b, fetch, KK_VBO_FETCH_SWAP_RB);
   nir_def *x = nir_channel(b, value, 0), *z = nir_channel(b, value, 2);
   nir_def *chans[4] = {nir_bcsel(b, swap, z, x), nir_channel(b, value, 1),
                        nir_bcsel(b, swap, x, z), nir_channel(b, value, 3)};
   for (unsigned i = 1; i < 4; i++) {
      chans[i] = nir_bcsel(b, nir_ult_imm(b, last_comp, i),
                           nir_channel(b, defaults, i), chans[i]);
   }
   /* An alpha-only format reads (0, 0, 0, A) */
   nir_def *alpha = fetch_bit(b, fetch, KK_VBO_FETCH_ALPHA);
   chans[3] = nir_bcsel(b, alpha, x, chans[3]);
   chans[0] = nir_bcsel(b, alpha, zero, chans[0]);
   nir_def *decoded = nir_vec(b, chans, 4);

   nir_pop_if(b, valid_if);
   return nir_if_phi(b, decoded, defaults);
}

static unsigned
input_slot(nir_intrinsic_instr *intr)
{
   nir_src *offset_src = nir_get_io_offset_src(intr);
   assert(nir_src_is_const(*offset_src) && "no attribute indirects");
   return nir_intrinsic_base(intr) + nir_src_as_uint(*offset_src);
}

static bool
input_is_int(nir_intrinsic_instr *intr)
{
   nir_alu_type base =
      nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));
   return base == nir_type_int || base == nir_type_uint;
}

bool
kk_nir_lower_vbo_generic(nir_shader *nir, bool robustness2)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   uint32_t read = 0u, is_int = 0u;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input)
            continue;
         unsigned slot = input_slot(intr);
         assert(slot < KK_MAX_ATTRIBS);
         if (!(read & BITFIELD_BIT(slot)) && input_is_int(intr))
            is_int |= BITFIELD_BIT(slot);
         read |= BITFIELD_BIT(slot);
      }
   }
   if (read == 0u)
      return nir_no_progress(impl);

   /* Each attribute is fetched once at the start, dominating all its reads */
   nir_def *decoded[KK_MAX_ATTRIBS] = {NULL};
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   u_foreach_bit(slot, read) {
      decoded[slot] = build_generic_fetch(&b, slot, is_int & BITFIELD_BIT(slot),
                                          robustness2);
   }

   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input)
            continue;

         b.cursor = nir_before_instr(instr);
         unsigned slot = input_slot(intr);
         const unsigned mask = BITFIELD_MASK(intr->num_components)
                               << nir_intrinsic_component(intr);
         nir_def *v = nir_channels(&b, decoded[slot], mask);
         if (intr->def.bit_size != 32) {
            v = input_is_int(intr) ? nir_u2uN(&b, v, intr->def.bit_size)
                                   : nir_f2fN(&b, v, intr->def.bit_size);
         }
         nir_def_replace(&intr->def, v);
      }
   }

   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_VERTEX_ID);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_BASE_INSTANCE);
   return nir_progress(true, impl, nir_metadata_none);
}
