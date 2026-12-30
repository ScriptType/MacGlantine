/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * kkair_replay: differential harness of the direct AIR path.
 *
 *    kkair_replay [-v] FILE.nir...
 *
 * Every FILE.nir is a MESA_KK_DUMP_NIR dump: the SSA NIR of one shader as
 * nir_to_air gets it, with the workarounds of its build. The harness makes
 * the shader safe to run on arbitrary memory, then builds it twice from the
 * very same NIR, through nir_to_msl + the MSL frontend and through
 * nir_to_air + newLibraryWithData, runs both on identical memory and
 * compares every byte they can write (one 8 MiB buffer, all writable
 * textures). Two input seeds: random bits (NaN/Inf/denormal heavy) and
 * finite floats. One line per shader on stdout.
 *
 * Made safe ("sanitized", identically for both builds):
 *  - every global address becomes root + (address & 8 MiB-16) (root is
 *    buffer(0), 8 MiB of input plus slack), bounded/offset loads get their
 *    offsets masked into the slack;
 *  - threadgroup, scratch and constant offsets are clamped into their
 *    arrays;
 *  - texture handles load from a table of real textures of the kind the
 *    shader declares (behind the slack, out of reach of stores), sampler
 *    indices are masked into 8 real samplers;
 *  - every loop runs at most 4096 iterations.
 * Writes racing between threads (atomics, overlapping stores) make two runs
 * of the same build differ: those bytes are excluded and counted.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kosmickrisp/compiler/nir_to_air.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_serialize.h"

#include "util/blob.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <string.h>

enum {
   MEM_MASK = (8u << 20) - 16,
   HALF = 4u << 20,
   HALF_MASK = (4u << 20) - 16,
   MEM_SIZE = (8u << 20) + (256u << 10),
   TEX_TABLE = (8u << 20) + (192u << 10),
   STAB_SIZE = 32768,
   MAX_KINDS = 64,
   LOOP_CAP = 4096,
   /* Buffer textures: a window of TEXBUF_WIN elements per invocation (at
    * most TEXBUF_INV of them: two workgroups of up to 1024 threads), so
    * buffer image atomics of two invocations never race and their returned
    * values compare. One element behind them takes every coordinate whose
    * bits are a float NaN: nir_to_msl prints a NaN constant as NAN (its
    * payload lost), nir_to_air keeps the guest's bits, so the builds
    * disagree on those values by construction. */
   TEXBUF_WIN = 8,
   TEXBUF_INV = 2048,
   TEXBUF_ELEMS = TEXBUF_WIN * TEXBUF_INV,
};

struct tex_kind {
   enum glsl_sampler_dim dim;
   bool array, depth;
   nir_alu_type type;
   unsigned access; /* MSL_ACCESS_* */
};

struct san {
   struct tex_kind kinds[MAX_KINDS];
   unsigned nkinds;
   const char *unsupported;
};

static unsigned
kind_index(struct san *s, const struct tex_kind *k)
{
   for (unsigned i = 0; i < s->nkinds; i++) {
      if (!memcmp(&s->kinds[i], k, sizeof(*k)))
         return i;
   }
   if (s->nkinds == MAX_KINDS) {
      s->unsupported = "too many texture kinds";
      return 0;
   }
   s->kinds[s->nkinds] = *k;
   return s->nkinds++;
}

static nir_def *
root_ptr(nir_builder *b)
{
   return nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
}

/* Constant-space reads (root table, descriptors: memory the compilers may
 * treat as immutable) stay below 4 MiB, device accesses go to [4, 8 MiB): a
 * store never changes what a constant load sees */
/* Device memory is split into one window per invocation (2 workgroups):
 * invocations never write what another one reads or writes, so nothing
 * races and the result does not depend on the schedule. */
static unsigned dev_window;
/* Graphics replays: the invocation is the pixel (fragment shaders, an
 * 8x8 target) or the vertex (vertex shaders, 64 points) */
enum { GFX_W = 8, GFX_H = 8, GFX_INV = GFX_W * GFX_H };

/* Bytes an access touches, rounded up to a power of two of at least 16:
 * the masked offset is a multiple of it and the access stays inside */
static unsigned
access_span(unsigned bytes)
{
   unsigned x = 16;
   while (x < bytes)
      x *= 2;
   return x;
}

static unsigned
access_bytes(nir_intrinsic_instr *in)
{
   if (nir_intrinsic_infos[in->intrinsic].has_dest)
      return in->def.num_components * MAX2(in->def.bit_size, 8) / 8;
   /* Stores: the value is src[0] */
   return in->src[0].ssa->num_components * MAX2(in->src[0].ssa->bit_size, 8) / 8;
}

/* The invocation of a replay: the pixel (fragment), the vertex, or the
 * thread of the two workgroups (compute) */
static nir_def *
replay_invocation(nir_builder *b)
{
   const unsigned threads = b->shader->info.workgroup_size[0] * b->shader->info.workgroup_size[1] *
                            b->shader->info.workgroup_size[2];
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      nir_def *fc = nir_load_frag_coord(b);
      nir_def *x = nir_umin(b, nir_f2u32(b, nir_channel(b, fc, 0)), nir_imm_int(b, GFX_W - 1));
      nir_def *y = nir_umin(b, nir_f2u32(b, nir_channel(b, fc, 1)), nir_imm_int(b, GFX_H - 1));
      return nir_iadd(b, nir_imul_imm(b, y, GFX_W), x);
   } else if (b->shader->info.stage == MESA_SHADER_VERTEX) {
      return nir_umin(b, nir_load_vertex_id(b), nir_imm_int(b, GFX_INV - 1));
   }
   return nir_iadd(b, nir_load_local_invocation_index(b),
                   nir_imul_imm(b, nir_channel(b, nir_load_workgroup_id(b), 0), threads));
}

static nir_def *
safe_addr(nir_builder *b, nir_def *addr, bool device, unsigned bytes)
{
   const unsigned span = access_span(bytes);
   if (!device) {
      /* Constant: [0, 2 MiB) plus offsets of at most 64 KiB, below 4 MiB */
      nir_def *off = nir_iand_imm(b, addr, HALF / 2 - span);
      return nir_iadd(b, root_ptr(b), off);
   }
   nir_def *inv = replay_invocation(b);
   nir_def *off = nir_iadd(b, nir_iand_imm(b, addr, dev_window - span),
                           nir_u2u64(b, nir_imul_imm(b, inv, dev_window)));
   return nir_iadd(b, root_ptr(b), nir_iadd_imm(b, off, HALF));
}

/* off with off + base + bytes <= size; the limit keeps the access's
 * alignment (align_mul, align_offset), so in-range offsets are unchanged
 * and clamped ones stay as aligned as the shader says */
static nir_def *
clamp_off(nir_builder *b, nir_intrinsic_instr *in, nir_def *off, unsigned size, unsigned base)
{
   const unsigned bytes = access_bytes(in);
   unsigned mul = 4, aoff = 0;
   if (nir_intrinsic_has_align_mul(in)) {
      mul = MAX2(nir_intrinsic_align_mul(in), 1);
      aoff = nir_intrinsic_align_offset(in);
   }
   unsigned lim = size > base + bytes ? size - base - bytes : 0;
   lim = lim >= aoff ? (lim - aoff) / mul * mul + aoff : 0;
   return nir_umin(b, off, nir_imm_intN_t(b, lim, off->bit_size));
}

/* Component 0 of a buffer texture coordinate into the invocation's window
 * of [0, TEXBUF_ELEMS), or TEXBUF_ELEMS (uncompared) when its bits are a
 * float NaN */
static nir_def *
mask_texbuf_coord(nir_builder *b, nir_def *coord)
{
   nir_def *x = nir_u2u32(b, nir_channel(b, coord, 0));
   nir_def *inv = nir_umin(b, replay_invocation(b), nir_imm_int(b, TEXBUF_INV - 1));
   nir_def *m = nir_iadd(b, nir_imul_imm(b, inv, TEXBUF_WIN), nir_iand_imm(b, x, TEXBUF_WIN - 1));
   nir_def *nan = nir_ugt_imm(b, nir_iand_imm(b, x, 0x7fffffff), 0x7f800000);
   m = nir_bcsel(b, nan, nir_imm_int(b, TEXBUF_ELEMS), m);
   x = nir_u2uN(b, m, coord->bit_size);
   return coord->num_components == 1 ? x : nir_vector_insert_imm(b, coord, x, 0);
}

/* Texel fetches from buffer textures: the coordinate as for buffer images */
static bool
sanitize_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;
   int i = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (i < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_src_rewrite(&tex->src[i].src, mask_texbuf_coord(b, tex->src[i].src.ssa));
   return true;
}

static bool
sanitize_intrin(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct san *s = data;
   b->cursor = nir_before_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      nir_src_rewrite(&in->src[0], safe_addr(b, in->src[0].ssa, true, access_bytes(in)));
      return true;
   case nir_intrinsic_load_global_constant:
      nir_src_rewrite(&in->src[0], safe_addr(b, in->src[0].ssa, false, access_bytes(in)));
      return true;
   case nir_intrinsic_store_global:
      nir_src_rewrite(&in->src[1], safe_addr(b, in->src[1].ssa, true, access_bytes(in)));
      return true;
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_constant_agx:
      nir_src_rewrite(&in->src[0], safe_addr(b, in->src[0].ssa, false, 16));
      nir_src_rewrite(&in->src[1], nir_iand_imm(b, in->src[1].ssa, 0xfff0 & ~(access_span(access_bytes(in)) - 1)));
      return true;
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      nir_src_rewrite(&in->src[0], clamp_off(b, in, in->src[0].ssa, b->shader->info.shared_size,
                                             nir_intrinsic_base(in)));
      return true;
   case nir_intrinsic_store_shared:
      nir_src_rewrite(&in->src[1], clamp_off(b, in, in->src[1].ssa, b->shader->info.shared_size,
                                             nir_intrinsic_base(in)));
      return true;
   case nir_intrinsic_load_scratch:
      nir_src_rewrite(&in->src[0], clamp_off(b, in, in->src[0].ssa, b->shader->scratch_size, 0));
      return true;
   case nir_intrinsic_store_scratch:
      nir_src_rewrite(&in->src[1], clamp_off(b, in, in->src[1].ssa, b->shader->scratch_size, 0));
      return true;
   case nir_intrinsic_load_constant:
      nir_src_rewrite(&in->src[0], clamp_off(b, in, in->src[0].ssa, b->shader->constant_data_size,
                                             nir_intrinsic_base(in)));
      return true;
   /* Reads of another lane: undefined when that lane is past the subgroup
    * or inactive. Every form becomes a shuffle from an active lane: the
    * one the op names when it is active, else the first active one. */
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal: {
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *arg = nir_intrinsic_infos[in->intrinsic].num_srcs > 1 ? nir_u2u32(b, in->src[1].ssa) : NULL;
      nir_def *t;
      switch (in->intrinsic) {
      case nir_intrinsic_shuffle:
      case nir_intrinsic_read_invocation: t = arg; break;
      case nir_intrinsic_quad_broadcast: t = nir_ior(b, nir_iand_imm(b, lane, ~3), nir_iand_imm(b, arg, 3)); break;
      case nir_intrinsic_shuffle_xor: t = nir_ixor(b, lane, arg); break;
      case nir_intrinsic_shuffle_up: t = nir_isub(b, lane, arg); break;
      case nir_intrinsic_shuffle_down: t = nir_iadd(b, lane, arg); break;
      case nir_intrinsic_rotate: {
         unsigned cs = nir_intrinsic_cluster_size(in) ? nir_intrinsic_cluster_size(in) : 32;
         t = nir_ior(b, nir_iand_imm(b, lane, ~(cs - 1)), nir_iand_imm(b, nir_iadd(b, lane, arg), cs - 1));
         break;
      }
      case nir_intrinsic_quad_swap_horizontal: t = nir_ixor(b, lane, nir_imm_int(b, 1)); break;
      case nir_intrinsic_quad_swap_vertical: t = nir_ixor(b, lane, nir_imm_int(b, 2)); break;
      default: t = nir_ixor(b, lane, nir_imm_int(b, 3)); break;
      }
      nir_def *active = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *ok = nir_iand(b, nir_ult_imm(b, t, 32),
                             nir_i2b(b, nir_iand_imm(b, nir_ushr(b, active, nir_iand_imm(b, t, 31)), 1)));
      /* First active lane: bits below the lowest set bit (no find_lsb:
       * the AIR emitter does not take it, game shaders never had it) */
      nir_def *first = nir_bit_count(b, nir_iadd_imm(b, nir_iand(b, active, nir_ineg(b, active)), -1));
      t = nir_bcsel(b, ok, t, first);
      nir_def_replace(&in->def, nir_shuffle(b, in->src[0].ssa, t));
      return true;
   }
   case nir_intrinsic_load_sampler_handle_kk:
      nir_src_rewrite(&in->src[0], nir_iand_imm(b, in->src[0].ssa, 7));
      return true;
   /* Buffer images: the coordinate into the buffer texture */
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      if (nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_BUF)
         return false;
      nir_src_rewrite(&in->src[1], mask_texbuf_coord(b, in->src[1].ssa));
      return true;
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_depth_texture_kk: {
      struct tex_kind k = {
         .dim = nir_intrinsic_image_dim(in),
         .array = nir_intrinsic_image_array(in),
         .depth = in->intrinsic == nir_intrinsic_load_depth_texture_kk,
      };
      if (!k.depth) {
         k.type = nir_intrinsic_dest_type(in);
         k.access = nir_intrinsic_flags(in);
      } else {
         k.type = nir_type_float32;
      }
      unsigned i = kind_index(s, &k);
      nir_src_rewrite(&in->src[0], nir_iadd_imm(b, root_ptr(b), TEX_TABLE + 8 * i));
      return true;
   }
   default:
      return false;
   }
}

/* Bit field offsets and widths in range (else undefined): offset < 32,
 * offset + bits <= 32 */
static bool
sanitize_alu(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned off_src, bits_src;
   switch (alu->op) {
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      off_src = 1, bits_src = 2;
      break;
   case nir_op_bitfield_insert:
      off_src = 2, bits_src = 3;
      break;
   default:
      return false;
   }
   if (alu->def.bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *off = nir_iand_imm(b, nir_ssa_for_alu_src(b, alu, off_src), 31);
   nir_def *bits = nir_umin(b, nir_ssa_for_alu_src(b, alu, bits_src), nir_isub_imm(b, 32, off));
   unsigned srcs[2] = {off_src, bits_src};
   nir_def *defs[2] = {off, bits};
   for (unsigned k = 0; k < 2; k++) {
      nir_src_rewrite(&alu->src[srcs[k]].src, defs[k]);
      for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; c++)
         alu->src[srcs[k]].swizzle[c] = c < defs[k]->num_components ? c : 0;
   }
   return true;
}

/* Undefined values become 0: nir_to_msl's out-of-SSA keeps whatever its
 * register held for an undef phi source, nir_to_air uses 0; both are fine for
 * an undefined value, but the outputs would differ */
static void
sanitize_undef(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_undef)
               continue;
            nir_undef_instr *u = nir_instr_as_undef(instr);
            b.cursor = nir_after_instr(instr);
            nir_def_replace(&u->def, nir_imm_zero(&b, u->def.num_components, u->def.bit_size));
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

/* Every loop: at most LOOP_CAP iterations, then the invocation returns
 * (printf_abort: "return" in both builds). No new control flow edge leaves
 * the loop, so the SSA form stays valid; both builds get the result. */
static void
cap_loops(nir_shader *nir)
{
   /* KKAIR_REPLAY_NOCAP=1: loops as they are (shaders whose loops are
    * bounded by construction; the cap's abort is no code nir_to_air
    * outlines, so the outlined form is only replayed without it) */
   if (getenv("KKAIR_REPLAY_NOCAP"))
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   /* Collect first: inserting changes the CF list */
   nir_loop *loops[1024];
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_cf_node *parent = block->cf_node.parent;
      if (parent->type == nir_cf_node_loop && block == nir_loop_first_block(nir_cf_node_as_loop(parent)) &&
          n < 1024)
         loops[n++] = nir_cf_node_as_loop(parent);
   }
   for (unsigned i = 0; i < n; i++) {
      nir_variable *v = nir_local_variable_create(impl, glsl_uint_type(), "kkair_cap");
      b.cursor = nir_before_cf_node(&loops[i]->cf_node);
      nir_store_var(&b, v, nir_imm_int(&b, 0), 1);
      b.cursor = nir_before_block(nir_loop_first_block(loops[i]));
      /* after the phis */
      b.cursor = nir_after_phis(nir_loop_first_block(loops[i]));
      nir_def *c = nir_load_var(&b, v);
      nir_push_if(&b, nir_uge_imm(&b, c, LOOP_CAP));
      nir_printf_abort(&b);
      nir_pop_if(&b, NULL);
      nir_store_var(&b, v, nir_iadd_imm(&b, c, 1), 1);
   }
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* Tracing adds memory ops to every block, which also changes what the
 * Metal compilers may do to the code (a difference can vanish with it on);
 * probe indices are those of the sanitized shader before instrumentation
 * (KKAIR_REPLAY_DUMP without KKAIR_REPLAY_TRACE prints them via airtest).
 *
 * KKAIR_REPLAY_TRACE=1: every block entry appends its index to a
 * per-invocation record in [TRACE, TEX_TABLE): word 0 the count, then up to
 * trace_n entries (later ones overwrite the last), then TRACE_PROBES probe
 * words. The record size follows from the invocations of a full dispatch
 * (two workgroups). */
enum { TRACE = 8u << 20, TRACE_BYTES = TEX_TABLE - TRACE, TRACE_PROBES = 8 };
static bool trace_on;
static unsigned trace_inv, trace_n, trace_ninv;

/* False when the workgroup is too large for a useful record */
static bool
trace_blocks(nir_shader *nir)
{
   const unsigned threads = MAX2(nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                                    nir->info.workgroup_size[2], 1);
   trace_ninv = 2 * threads;
   trace_inv = (TRACE_BYTES / trace_ninv) & ~3u;
   if (trace_inv < 4 * (1 + 16 + TRACE_PROBES))
      return false;
   trace_n = trace_inv / 4 - 1 - TRACE_PROBES;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);
   unsigned n = impl->num_blocks;
   nir_block **blocks = malloc(n * sizeof(*blocks));
   unsigned k = 0;
   nir_foreach_block(block, impl)
      blocks[k++] = block;
   nir_builder b = nir_builder_create(impl);
   /* KKAIR_REPLAY_PROBE=i,j,...: 32-bit defs (indices of the sanitized
    * shader) stored to the probe words of the invocation */
   const char *probe = getenv("KKAIR_REPLAY_PROBE");
   unsigned want[TRACE_PROBES], nwant = 0;
   for (const char *q = probe; q && *q && nwant < TRACE_PROBES; q = strchr(q, ',') ? strchr(q, ',') + 1 : "")
      want[nwant++] = atoi(q);
   nir_def *defs[TRACE_PROBES] = {0};
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *d = nir_instr_def(instr);
         for (unsigned w = 0; d && w < nwant; w++) {
            if (d->index == want[w] && d->bit_size == 32)
               defs[w] = d;
         }
      }
   }
   for (unsigned w = 0; w < nwant; w++) {
      if (!defs[w])
         continue;
      nir_instr *at = nir_def_instr(defs[w]);
      b.cursor = at->type == nir_instr_type_phi ? nir_after_phis(at->block) : nir_after_instr(at);
      nir_def *inv = nir_iadd(&b, nir_load_local_invocation_index(&b),
                              nir_imul_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), threads));
      nir_def *addr = nir_iadd(&b, root_ptr(&b), nir_u2u64(&b, nir_imul_imm(&b, inv, trace_inv)));
      nir_store_global(&b, nir_channel(&b, defs[w], 0),
                       nir_iadd_imm(&b, addr, TRACE + 4 * (1 + trace_n + w)), .align_mul = 4);
   }
   for (unsigned i = 0; i < k; i++) {
      b.cursor = nir_after_phis(blocks[i]);
      nir_def *inv = nir_iadd(&b, nir_load_local_invocation_index(&b),
                              nir_imul_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), threads));
      nir_def *base = nir_iadd(&b, root_ptr(&b), nir_u2u64(&b, nir_imul_imm(&b, inv, trace_inv)));
      base = nir_iadd_imm(&b, base, TRACE);
      if (i == 0)
         nir_store_global(&b, nir_imm_int(&b, 0), base, .align_mul = 4);
      nir_def *c = nir_load_global(&b, 1, 32, base, .align_mul = 4, .access = ACCESS_COHERENT);
      nir_store_global(&b, nir_iadd_imm(&b, c, 1), base, .align_mul = 4);
      nir_def *slot = nir_umin(&b, nir_iadd_imm(&b, c, 1), nir_imm_int(&b, trace_n));
      nir_store_global(&b, nir_imm_int(&b, blocks[i]->index),
                       nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, slot, 4))), .align_mul = 4);
   }
   free(blocks);
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

static void
trace_print(const uint8_t *pm, const uint8_t *pa, unsigned inv)
{
   if (inv >= trace_ninv)
      return;
   const uint32_t *tm = (const uint32_t *)(pm + TRACE + inv * trace_inv);
   const uint32_t *ta = (const uint32_t *)(pa + TRACE + inv * trace_inv);
   const unsigned nm = MIN2(tm[0], trace_n), na = MIN2(ta[0], trace_n);
   unsigned i = 1;
   while (i <= MIN2(nm, na) && tm[i] == ta[i])
      i++;
   const char *state = tm[0] == ta[0] && i > nm ? "equal" : "differ";
   printf("   trace inv %u: %s, msl count %u air count %u%s", inv, state, tm[0], ta[0],
          tm[0] > trace_n || ta[0] > trace_n ? " (truncated)" : "");
   if (i <= MAX2(nm, na)) {
      printf(", first difference at entry %u:", i);
      for (unsigned j = i > 6 ? i - 6 : 1; j <= MIN2(i + 5, MAX2(nm, na)); j++) {
         printf(" %s", j == i ? "*" : "");
         if (j <= nm)
            printf("%u", tm[j]);
         else
            printf("-");
         printf("/");
         if (j <= na)
            printf("%u", ta[j]);
         else
            printf("-");
      }
   }
   printf("\n   probes inv %u:", inv);
   for (unsigned j = 0; j < TRACE_PROBES; j++)
      printf(" %08x/%08x", tm[1 + trace_n + j], ta[1 + trace_n + j]);
   printf("\n");
}

/* --- Metal side --- */

static id<MTLDevice> dev;
static id<MTL4Compiler> comp;
static bool verbose;

static uint64_t rng;
static uint32_t
rnd(void)
{
   rng ^= rng << 13;
   rng ^= rng >> 7;
   rng ^= rng << 17;
   return (uint32_t)rng;
}
static uint32_t
rnd_word(int seed)
{
   if (seed == 0) {
      uint32_t u = rnd();
      /* KKAIR_REPLAY_FINITE=1: as floats, no NaN/Inf and magnitudes below
       * 2^63, so a sum or product of two stays finite (fast-math code may
       * compute anything from NaN/Inf); also changes integer words */
      static int finite = -1;
      if (finite < 0)
         finite = getenv("KKAIR_REPLAY_FINITE") != NULL;
      if (finite && ((u >> 23) & 0xff) >= 190)
         u &= ~0x40000000u;
      return u;
   }
   float f = ((float)(rnd() & 0xFFFFFF) / (float)0x1000000 - 0.5f) * 16.0f;
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

struct texset {
   id<MTLTexture> tex[MAX_KINDS];
   /* Buffer textures: the buffer they view (filled and read through it) */
   id<MTLBuffer> buf[MAX_KINDS];
   unsigned n;
};

static MTLPixelFormat
kind_format(const struct tex_kind *k)
{
   if (k->depth)
      return MTLPixelFormatDepth32Float;
   if (k->access == MSL_ACCESS_READ_WRITE)
      return k->type == nir_type_int32 ? MTLPixelFormatR32Sint : MTLPixelFormatR32Uint;
   switch (k->type) {
   case nir_type_uint32: return MTLPixelFormatRGBA32Uint;
   case nir_type_int32: return MTLPixelFormatRGBA32Sint;
   default: return MTLPixelFormatRGBA32Float;
   }
}

static const char *
make_textures(struct san *s, struct texset *ts, int seed)
{
   ts->n = s->nkinds;
   for (unsigned i = 0; i < s->nkinds; i++) {
      const struct tex_kind *k = &s->kinds[i];
      MTLTextureDescriptor *td = [MTLTextureDescriptor new];
      td.pixelFormat = kind_format(k);
      td.width = 16;
      td.height = 16;
      td.mipmapLevelCount = 2;
      td.storageMode = MTLStorageModeShared;
      td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      if (k->access == MSL_ACCESS_READ_WRITE)
         td.usage |= MTLTextureUsageShaderAtomic;
      if (k->dim == GLSL_SAMPLER_DIM_BUF) {
         if (k->array || k->depth)
            return "texture dim";
         /* A texture view of a shared buffer, rows aligned as Metal wants */
         const unsigned bpp = k->access == MSL_ACCESS_READ_WRITE ? 4 : 16;
         const size_t align = MAX2([dev minimumTextureBufferAlignmentForPixelFormat:td.pixelFormat], 1);
         const size_t row = ((size_t)(TEXBUF_ELEMS + 1) * bpp + align - 1) / align * align;
         if (!ts->buf[i]) {
            MTLTextureDescriptor *bd =
               [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:td.pixelFormat
                                                                      width:TEXBUF_ELEMS + 1
                                                            resourceOptions:MTLResourceStorageModeShared
                                                                      usage:td.usage];
            ts->buf[i] = [dev newBufferWithLength:row options:MTLResourceStorageModeShared];
            ts->tex[i] = [ts->buf[i] newTextureWithDescriptor:bd offset:0 bytesPerRow:row];
         }
         if (!ts->buf[i] || !ts->tex[i])
            return "texture creation";
         uint32_t *px = ts->buf[i].contents;
         for (size_t j = 0; j < (size_t)(TEXBUF_ELEMS + 1) * bpp / 4; j++)
            px[j] = k->type == nir_type_float32 ? rnd_word(1) : rnd_word(seed);
         continue;
      }
      switch (k->dim) {
      case GLSL_SAMPLER_DIM_2D:
         td.textureType = k->array ? MTLTextureType2DArray : MTLTextureType2D;
         td.arrayLength = k->array ? 4 : 1;
         break;
      case GLSL_SAMPLER_DIM_3D:
         td.textureType = MTLTextureType3D;
         td.depth = 8;
         break;
      case GLSL_SAMPLER_DIM_CUBE:
         td.textureType = k->array ? MTLTextureTypeCubeArray : MTLTextureTypeCube;
         td.arrayLength = k->array ? 2 : 1;
         break;
      case GLSL_SAMPLER_DIM_1D:
         td.textureType = k->array ? MTLTextureType1DArray : MTLTextureType1D;
         td.height = 1;
         td.arrayLength = k->array ? 4 : 1;
         break;
      default:
         return "texture dim";
      }
      if (k->depth)
         td.mipmapLevelCount = 1;
      /* The same textures for every run of a shader: resource IDs the
       * shader may copy around stay the same */
      if (!ts->tex[i])
         ts->tex[i] = [dev newTextureWithDescriptor:td];
      if (!ts->tex[i])
         return "texture creation";
      const unsigned slices = (unsigned)(td.arrayLength * (td.textureType == MTLTextureTypeCube ||
                                                          td.textureType == MTLTextureTypeCubeArray ? 6 : 1));
      for (unsigned l = 0; l < td.mipmapLevelCount; l++) {
         unsigned w = MAX2(16 >> l, 1), h = td.height == 1 ? 1 : MAX2(16 >> l, 1);
         unsigned d = td.textureType == MTLTextureType3D ? MAX2(8 >> l, 1) : 1;
         unsigned bpp = k->depth ? 4 : (k->access == MSL_ACCESS_READ_WRITE ? 4 : 16);
         size_t n = (size_t)w * h * d * bpp / 4;
         uint32_t *px = malloc(n * 4);
         for (unsigned sl = 0; sl < slices; sl++) {
            for (size_t j = 0; j < n; j++)
               px[j] = (k->depth || k->type == nir_type_float32) ? rnd_word(1) : rnd_word(seed);
            if (k->depth) {
               for (size_t j = 0; j < n; j++) {
                  float f = (float)(px[j] & 0xffff) / 65535.0f;
                  memcpy(&px[j], &f, 4);
               }
            }
            [ts->tex[i] replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, d) mipmapLevel:l slice:sl
                            withBytes:px bytesPerRow:w * bpp bytesPerImage:w * h * bpp];
         }
         free(px);
      }
   }
   return NULL;
}

/* All bytes a texture holds, appended */
static void
read_textures(struct texset *ts, struct san *s, NSMutableData *out)
{
   for (unsigned i = 0; i < ts->n; i++) {
      if (s->kinds[i].access != MSL_ACCESS_WRITE && s->kinds[i].access != MSL_ACCESS_READ_WRITE)
         continue;
      id<MTLTexture> t = ts->tex[i];
      unsigned bpp = s->kinds[i].access == MSL_ACCESS_READ_WRITE ? 4 : 16;
      if (s->kinds[i].dim == GLSL_SAMPLER_DIM_BUF) {
         [out appendBytes:ts->buf[i].contents length:(size_t)TEXBUF_ELEMS * bpp];
         continue;
      }
      const unsigned slices = (unsigned)(t.arrayLength * (t.textureType == MTLTextureTypeCube ||
                                                         t.textureType == MTLTextureTypeCubeArray ? 6 : 1));
      for (unsigned l = 0; l < t.mipmapLevelCount; l++) {
         unsigned w = MAX2((unsigned)t.width >> l, 1), h = MAX2((unsigned)t.height >> l, 1);
         unsigned d = t.textureType == MTLTextureType3D ? MAX2((unsigned)t.depth >> l, 1) : 1;
         size_t n = (size_t)w * h * d * bpp;
         for (unsigned sl = 0; sl < slices; sl++) {
            NSMutableData *px = [NSMutableData dataWithLength:n];
            [t getBytes:px.mutableBytes bytesPerRow:w * bpp bytesPerImage:w * h * bpp
                 fromRegion:MTLRegionMake3D(0, 0, 0, w, h, d) mipmapLevel:l slice:sl];
            [out appendData:px];
         }
      }
   }
}

static id<MTLComputePipelineState>
pso_of(id<MTLLibrary> lib, unsigned threads, NSString **err)
{
   NSError *e = nil;
   MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
   fd.library = lib;
   fd.name = @"main_entrypoint";
   MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
   pd.computeFunctionDescriptor = fd;
   pd.maxTotalThreadsPerThreadgroup = threads;
   id<MTLComputePipelineState> p = [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil
                                                                          error:&e];
   if (!p && err)
      *err = e.localizedDescription;
   return p;
}

/* One run: fresh memory of the seed, dispatch, all written bytes in out.
 * false on a GPU error or timeout. */
/* One buffer pair for every run: GPU addresses the shader may store stay
 * the same, so runs of one build are comparable byte for byte */
static id<MTLBuffer> g_mem, g_stab;

static bool
run_once(id<MTLComputePipelineState> pso, struct san *s, struct texset *tsp, int seed,
         unsigned threads, const unsigned wg[3], bool solo, NSMutableData *out, const char **why)
{
   NSError *e = nil;
   rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0x2545F4914F6CDD1Dull;
   if (!g_mem) {
      g_mem = [dev newBufferWithLength:MEM_SIZE options:MTLResourceStorageModeShared];
      g_stab = [dev newBufferWithLength:STAB_SIZE options:MTLResourceStorageModeShared];
   }
   id<MTLBuffer> mem = g_mem, stab = g_stab;
   uint32_t *w = mem.contents;
   for (size_t i = 0; i < MEM_SIZE / 4; i++)
      w[i] = rnd_word(seed);
   *why = make_textures(s, tsp, seed);
   if (*why)
      return false;
   struct texset ts = *tsp;
   for (unsigned i = 0; i < ts.n; i++) {
      MTLResourceID r = ts.tex[i].gpuResourceID;
      memcpy((uint8_t *)mem.contents + TEX_TABLE + 8 * i, &r, 8);
   }
   memset(stab.contents, 0, STAB_SIZE);
   static id<MTLSamplerState> smp[8];
   if (!smp[0]) {
      for (unsigned i = 0; i < 8; i++) {
         MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
         sd.minFilter = sd.magFilter = (i & 1) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
         sd.mipFilter = (i & 2) ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
         sd.sAddressMode = sd.tAddressMode = sd.rAddressMode =
            (i & 4) ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
         sd.compareFunction = MTLCompareFunctionLess;
         sd.supportArgumentBuffers = YES;
         smp[i] = [dev newSamplerStateWithDescriptor:sd];
      }
   }
   for (unsigned i = 0; i < 8; i++) {
      MTLResourceID r = smp[i].gpuResourceID;
      memcpy((uint8_t *)stab.contents + 8 * i, &r, 8);
   }

   id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
   MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
   atd.maxBufferBindCount = 2;
   id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&e];
   [at setAddress:mem.gpuAddress atIndex:0];
   [at setAddress:stab.gpuAddress atIndex:1];
   id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
   [rs addAllocation:mem];
   [rs addAllocation:stab];
   for (unsigned i = 0; i < ts.n; i++) {
      [rs addAllocation:ts.tex[i]];
      if (ts.buf[i])
         [rs addAllocation:ts.buf[i]];
   }
   [rs commit];
   [q addResidencySet:rs];
   id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
   id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
   [enc setComputePipelineState:pso];
   [enc setArgumentTable:at];
   /* solo: a single invocation, nothing can race */
   if (solo)
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
   else
      [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(wg[0], wg[1], wg[2])];
   [enc endEncoding];
   [cb endCommandBuffer];
   /* The feedback handler runs on another thread after the GPU work: wait
    * for it, it carries the error */
   __block _Atomic bool failed = false;
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   MTL4CommitOptions *co = [MTL4CommitOptions new];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      if (fb.error)
         failed = true;
      dispatch_semaphore_signal(fb_done);
   }];
   id<MTLSharedEvent> ev = [dev newSharedEvent];
   [q commit:&cb count:1 options:co];
   [q signalEvent:ev value:1];
   if (![ev waitUntilSignaledValue:1 timeoutMS:10000] ||
       dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
      *why = "timeout";
      return false;
   }
   if (failed) {
      *why = "command buffer error";
      return false;
   }
   [out appendBytes:mem.contents length:MEM_SIZE];
   read_textures(&ts, s, out);
   return true;
}

/* --- graphics replays --- */

/* A member of an MSL stage struct of nir_to_msl (VertexOut, FragmentIn,
 * FragmentOut) as the harness needs it */
struct gmem {
   char type[24], base[12], name[40];
   unsigned comps, bits;
   bool user, flt;
   int color; /* [[color(n)]], else -1 */
   char attr[32];
};

static bool
parse_type(struct gmem *m)
{
   static const struct {
      const char *n;
      unsigned bits;
      bool flt;
   } bases[] = {{"float", 32, true}, {"half", 16, true}, {"uint", 32, false}, {"int", 32, false},
                {"ushort", 16, false}, {"short", 16, false}};
   for (unsigned i = 0; i < ARRAY_SIZE(bases); i++) {
      size_t l = strlen(bases[i].n);
      if (strncmp(m->type, bases[i].n, l))
         continue;
      const char *r = m->type + l;
      if (*r && (r[0] < '2' || r[0] > '4' || r[1]))
         continue;
      snprintf(m->base, sizeof(m->base), "%s", bases[i].n);
      m->comps = *r ? (unsigned)(r[0] - '0') : 1;
      m->bits = bases[i].bits;
      m->flt = bases[i].flt;
      return true;
   }
   return false;
}

/* Members of "struct sname {...};" in msl; -1 when a member does not parse */
static int
parse_struct(const char *msl, const char *sname, struct gmem *out, unsigned max)
{
   char head[64];
   snprintf(head, sizeof(head), "struct %s {", sname);
   const char *p = strstr(msl, head);
   if (!p)
      return 0;
   p = strchr(p, '\n') + 1;
   unsigned n = 0;
   while (*p) {
      const char *eol = strchr(p, '\n');
      if (!eol)
         break;
      char line[256];
      size_t len = MIN2((size_t)(eol - p), sizeof(line) - 1);
      memcpy(line, p, len);
      line[len] = 0;
      p = eol + 1;
      char *l = line;
      while (*l == ' ')
         l++;
      if (!strncmp(l, "};", 2))
         break;
      if (n == max)
         return -1;
      struct gmem *m = &out[n];
      memset(m, 0, sizeof(*m));
      m->color = -1;
      char *rest;
      if (!strncmp(l, "interpolant<", 12) || !strncmp(l, "vertex_value<", 13)) {
         char *t = strchr(l, '<') + 1;
         size_t tl = strcspn(t, ",>");
         snprintf(m->type, sizeof(m->type), "%.*s", (int)tl, t);
         rest = strchr(l, '>') + 1;
      } else {
         size_t tl = strcspn(l, " ");
         snprintf(m->type, sizeof(m->type), "%.*s", (int)tl, l);
         rest = l + tl;
      }
      while (*rest == ' ')
         rest++;
      size_t nl = strcspn(rest, " ;[");
      snprintf(m->name, sizeof(m->name), "%.*s", (int)nl, rest);
      const char *a = strstr(rest, "[[");
      if (a)
         snprintf(m->attr, sizeof(m->attr), "%.*s", (int)strcspn(a + 2, "]),"), a + 2);
      m->user = a && !strncmp(a, "[[user(", 7);
      if (a && !strncmp(a, "[[color(", 8))
         m->color = atoi(a + 8);
      if (!parse_type(m))
         return -1;
      n++;
   }
   return n;
}

/* Words of one vertex's varyings in the harness vertex buffer */
enum { GFX_VWORDS = 160, GFX_VERTS = 12, GFX_CAP_WORDS = 160 };

/* Harness vertex shader feeding a fragment shader's inputs: a fan of 4
 * triangles over the target (two back-facing), every user varying a random
 * per-vertex value from buffer(0) */
static char *
gfx_vs_for(const struct gmem *in, unsigned n)
{
   size_t cap = 8192 + n * 256;
   char *s = malloc(cap);
   size_t o = 0;
   o += snprintf(s + o, cap - o, "#include <metal_stdlib>\nusing namespace metal;\nstruct VertexOut {\n"
                                 "    float4 kk_pos [[position]];\n");
   for (unsigned i = 0; i < n; i++) {
      if (in[i].user)
         o += snprintf(s + o, cap - o, "    %s %s [[user(%s)]];\n", in[i].type, in[i].name, in[i].name);
   }
   o += snprintf(s + o, cap - o,
                 "};\nvertex VertexOut hvs(uint vid [[vertex_id]], const device uint *w [[buffer(0)]],\n"
                 "                        const device float4 *pos [[buffer(1)]])\n{\n"
                 "    VertexOut out = {};\n    out.kk_pos = pos[vid];\n    uint b = vid * %uu;\n",
                 GFX_VWORDS);
   unsigned wo = 0;
   for (unsigned i = 0; i < n; i++) {
      if (!in[i].user)
         continue;
      const struct gmem *m = &in[i];
      const unsigned words = (m->comps * m->bits + 31) / 32;
      if (m->bits == 32) {
         if (m->comps == 1)
            o += snprintf(s + o, cap - o, "    out.%s = as_type<%s>(w[b + %uu]);\n", m->name, m->type, wo);
         else {
            o += snprintf(s + o, cap - o, "    out.%s = as_type<%s>(uint%u(", m->name, m->type, m->comps);
            for (unsigned c = 0; c < m->comps; c++)
               o += snprintf(s + o, cap - o, "%sw[b + %uu]", c ? ", " : "", wo + c);
            o += snprintf(s + o, cap - o, "));\n");
         }
      } else {
         /* 16-bit: half, half2 from one word; half3/4 from two */
         if (m->comps == 1)
            o += snprintf(s + o, cap - o, "    out.%s = as_type<%s>(ushort(w[b + %uu]));\n", m->name, m->type, wo);
         else if (m->comps == 2)
            o += snprintf(s + o, cap - o, "    out.%s = as_type<%s>(w[b + %uu]);\n", m->name, m->type, wo);
         else
            o += snprintf(s + o, cap - o, "    out.%s = as_type<%s>(uint2(w[b + %uu], w[b + %uu]));\n",
                          m->name, m->type, wo, wo + 1);
      }
      wo += words;
   }
   o += snprintf(s + o, cap - o, "    return out;\n}\n");
   if (wo > GFX_VWORDS) {
      free(s);
      return NULL;
   }
   return s;
}

/* Harness fragment shader capturing a vertex shader's user outputs: points,
 * every varying [[flat]], written as words to buffer(0) at the pixel */
static char *
gfx_fs_for(const struct gmem *out, unsigned n);

/* Mesh replays: overlapping primitives, so the capture goes to color targets
 * (written in primitive order, unlike device memory): up to 8 uint4 */
static char *
gfx_fs_rt_for(const struct gmem *out, unsigned n)
{
   size_t cap = 8192 + n * 512;
   char *s = malloc(cap);
   size_t o = 0;
   o += snprintf(s + o, cap - o, "#include <metal_stdlib>\nusing namespace metal;\nstruct FragmentIn {\n");
   unsigned users = 0;
   for (unsigned i = 0; i < n; i++) {
      if (out[i].user) {
         o += snprintf(s + o, cap - o, "    %s %s [[user(%s)]] [[flat]];\n", out[i].type, out[i].name, out[i].name);
         users++;
      }
   }
   if (!users)
      o += snprintf(s + o, cap - o, "    float kk_dummy [[user(kk_dummy)]] [[flat]];\n");
   o += snprintf(s + o, cap - o, "};\nstruct FragmentOut {\n");
   for (unsigned r = 0; r < 8; r++)
      o += snprintf(s + o, cap - o, "    uint4 c%u [[color(%u)]];\n", r, r);
   o += snprintf(s + o, cap - o, "};\nfragment FragmentOut hfs(FragmentIn in [[stage_in]])\n{\n    FragmentOut o = {};\n");
   unsigned wo = 0;
   for (unsigned i = 0; i < n; i++) {
      if (!out[i].user)
         continue;
      const struct gmem *m = &out[i];
      for (unsigned c = 0; c < m->comps; c++) {
         char comp[8] = "";
         if (m->comps > 1)
            snprintf(comp, sizeof(comp), ".%c", "xyzw"[c]);
         if (wo >= 32) {
            free(s);
            return NULL;
         }
         if (m->bits == 32)
            o += snprintf(s + o, cap - o, "    o.c%u.%c = as_type<uint>(in.%s%s);\n", wo / 4, "xyzw"[wo % 4], m->name, comp);
         else
            o += snprintf(s + o, cap - o, "    o.c%u.%c = uint(as_type<ushort>(in.%s%s));\n", wo / 4, "xyzw"[wo % 4], m->name, comp);
         wo++;
      }
   }
   o += snprintf(s + o, cap - o, "    return o;\n}\n");
   return s;
}

static char *
gfx_fs_for(const struct gmem *out, unsigned n)
{
   size_t cap = 8192 + n * 512;
   char *s = malloc(cap);
   size_t o = 0;
   o += snprintf(s + o, cap - o, "#include <metal_stdlib>\nusing namespace metal;\nstruct FragmentIn {\n");
   unsigned users = 0;
   for (unsigned i = 0; i < n; i++) {
      if (out[i].user) {
         o += snprintf(s + o, cap - o, "    %s %s [[user(%s)]] [[flat]];\n", out[i].type, out[i].name,
                       out[i].name);
         users++;
      }
   }
   if (!users)
      o += snprintf(s + o, cap - o, "    float kk_dummy [[user(kk_dummy)]] [[flat]];\n");
   o += snprintf(s + o, cap - o,
                 "};\nstruct FragmentOut {\n    uint c [[color(0)]];\n};\n"
                 "fragment FragmentOut hfs(float4 fc [[position]], FragmentIn in [[stage_in]],\n"
                 "                         device uint *cap [[buffer(0)]])\n{\n"
                 "    uint b = (uint(fc.y) * %uu + uint(fc.x)) * %uu;\n",
                 GFX_W, GFX_CAP_WORDS);
   unsigned wo = 0;
   for (unsigned i = 0; i < n; i++) {
      if (!out[i].user)
         continue;
      const struct gmem *m = &out[i];
      for (unsigned c = 0; c < m->comps; c++) {
         char comp[8] = "";
         if (m->comps > 1)
            snprintf(comp, sizeof(comp), ".%c", "xyzw"[c]);
         if (m->bits == 32)
            o += snprintf(s + o, cap - o, "    cap[b + %uu] = as_type<uint>(in.%s%s);\n", wo, m->name, comp);
         else
            o += snprintf(s + o, cap - o, "    cap[b + %uu] = uint(as_type<ushort>(in.%s%s));\n", wo, m->name, comp);
         wo++;
      }
   }
   o += snprintf(s + o, cap - o, "    return {1u};\n}\n");
   if (wo > GFX_CAP_WORDS) {
      free(s);
      return NULL;
   }
   return s;
}

/* Every position, point size, layer, viewport and clip distance output of a
 * vertex shader goes to a free user varying instead (captured like the
 * others); the position becomes the pixel of the vertex ID (64 points on
 * the 8x8 target, written first: loop caps return early), point size 1 */
static const char *
redirect_vs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_shader_gather_info(nir, impl);
   uint64_t used = nir->info.outputs_written;
   unsigned free_slots[8], nfree = 0;
   for (unsigned v = VARYING_SLOT_VAR0; v <= VARYING_SLOT_VAR31 && nfree < 8; v++) {
      if (!(used & BITFIELD64_BIT(v)))
         free_slots[nfree++] = v;
   }
   int map[VARYING_SLOT_MAX];
   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++)
      map[i] = -1;
   unsigned next = 0;
   const unsigned moved[] = {VARYING_SLOT_POS, VARYING_SLOT_PSIZ, VARYING_SLOT_LAYER, VARYING_SLOT_VIEWPORT};
   for (unsigned i = 0; i < ARRAY_SIZE(moved); i++) {
      if (used & BITFIELD64_BIT(moved[i])) {
         if (next == nfree)
            return "no free varyings";
         map[moved[i]] = free_slots[next++];
      }
   }
   int clip[2] = {-1, -1};
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_store_output) {
            nir_io_semantics io = nir_intrinsic_io_semantics(in);
            if (io.location < VARYING_SLOT_MAX && map[io.location] >= 0) {
               io.location = map[io.location];
               nir_intrinsic_set_io_semantics(in, io);
            }
         } else if (in->intrinsic == nir_intrinsic_store_clip_distance_kk) {
            const unsigned i = nir_intrinsic_base(in);
            if (i >= 8)
               return "clip distance index";
            if (clip[i / 4] < 0) {
               if (next == nfree)
                  return "no free varyings";
               clip[i / 4] = free_slots[next++];
            }
            b.cursor = nir_before_instr(instr);
            nir_store_output(&b, in->src[0].ssa, nir_imm_int(&b, 0), .component = i % 4,
                             .src_type = nir_type_float32, .io_semantics.location = clip[i / 4]);
            nir_instr_remove(instr);
         }
      }
   }
   nir->info.clip_distance_array_size = 0;
   b.cursor = nir_before_impl(impl);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, vid, GFX_W - 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, vid, 3), GFX_H - 1));
   nir_def *px = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_fadd_imm(&b, x, 0.5f), 2.0f / GFX_W), -1.0f);
   nir_def *py = nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fmul_imm(&b, nir_fadd_imm(&b, y, 0.5f), 2.0f / GFX_H));
   nir_store_output(&b, nir_vec4(&b, px, py, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_PSIZ);
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);
   return NULL;
}

static MTLPixelFormat
gmem_format(const struct gmem *m)
{
   /* A 3-component output needs a 3-channel target (KK's are such formats):
    * RG11B10Float for floats, the first two channels for integers */
   if (m->comps == 3)
      return m->flt ? MTLPixelFormatRG11B10Float
                    : m->bits == 32 ? (!strcmp(m->base, "int") ? MTLPixelFormatRG32Sint : MTLPixelFormatRG32Uint)
                                    : (!strcmp(m->base, "short") ? MTLPixelFormatRG16Sint : MTLPixelFormatRG16Uint);
   const unsigned c = m->comps;
   if (m->bits == 32) {
      if (m->flt)
         return c == 1 ? MTLPixelFormatR32Float : c == 2 ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA32Float;
      if (!strcmp(m->base, "int"))
         return c == 1 ? MTLPixelFormatR32Sint : c == 2 ? MTLPixelFormatRG32Sint : MTLPixelFormatRGBA32Sint;
      return c == 1 ? MTLPixelFormatR32Uint : c == 2 ? MTLPixelFormatRG32Uint : MTLPixelFormatRGBA32Uint;
   }
   if (m->flt)
      return c == 1 ? MTLPixelFormatR16Float : c == 2 ? MTLPixelFormatRG16Float : MTLPixelFormatRGBA16Float;
   if (!strcmp(m->base, "short"))
      return c == 1 ? MTLPixelFormatR16Sint : c == 2 ? MTLPixelFormatRG16Sint : MTLPixelFormatRGBA16Sint;
   return c == 1 ? MTLPixelFormatR16Uint : c == 2 ? MTLPixelFormatRG16Uint : MTLPixelFormatRGBA16Uint;
}

struct gfx_setup {
   bool fs; /* fragment replay, else vertex replay */
   bool pso_only; /* KKAIR_REPLAY_PSO: unsanitized, pipelines only */
   bool psize;    /* the vertex shader writes a point size */
   MTLPixelFormat rt[8];
   unsigned rt_bpp[8], rt_comps[8], rt_bits[8];
   bool depth, stencil;
   unsigned mesh_threads; /* mesh replay: one mesh threadgroup of this size */
};

static id<MTLRenderPipelineState>
gfx_pso(id<MTLLibrary> vl, NSString *vn, id<MTLLibrary> fl, NSString *fn, const struct gfx_setup *g,
        NSString **err)
{
   NSError *e = nil;
   MTL4LibraryFunctionDescriptor *vd = [MTL4LibraryFunctionDescriptor new];
   vd.library = vl;
   vd.name = vn;
   MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
   fd.library = fl;
   fd.name = fn;
   MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
   pd.vertexFunctionDescriptor = vd;
   pd.fragmentFunctionDescriptor = fd;
   for (unsigned i = 0; i < 8; i++)
      pd.colorAttachments[i].pixelFormat = g->rt[i];
   if (!g->fs)
      pd.inputPrimitiveTopology = g->pso_only && !g->psize ? MTLPrimitiveTopologyClassTriangle
                                                              : MTLPrimitiveTopologyClassPoint;
   id<MTLRenderPipelineState> p = [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
   if (!p && err)
      *err = e.localizedDescription;
   return p;
}

/* One draw: memory, textures and samplers as run_once; fragment replays
 * draw the fan over random-content targets, vertex replays 64 points;
 * appends memory, writable textures, targets (and the capture buffer) */
static bool
run_gfx(id<MTLRenderPipelineState> pso, struct san *s, struct texset *tsp, int seed,
        const struct gfx_setup *g, NSMutableData *out, const char **why)
{
   NSError *e = nil;
   rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0x2545F4914F6CDD1Dull;
   if (!g_mem) {
      g_mem = [dev newBufferWithLength:MEM_SIZE options:MTLResourceStorageModeShared];
      g_stab = [dev newBufferWithLength:STAB_SIZE options:MTLResourceStorageModeShared];
   }
   static id<MTLBuffer> vwords, vpos, capb;
   static id<MTLTexture> rts[8], ds;
   if (!vwords) {
      vwords = [dev newBufferWithLength:GFX_VERTS * GFX_VWORDS * 4 options:MTLResourceStorageModeShared];
      vpos = [dev newBufferWithLength:GFX_VERTS * 16 options:MTLResourceStorageModeShared];
      capb = [dev newBufferWithLength:GFX_INV * GFX_CAP_WORDS * 4 options:MTLResourceStorageModeShared];
      static const float corner[6][4] = {{0, 0, 0.5f, 1},  {-1, -1, 0.5f, 1}, {1, -1, 0.5f, 1},
                                         {1, 1, 0.5f, 1},  {-1, 1, 0.5f, 1},  {-1, -1, 0.25f, 1}};
      static const int fan[12] = {0, 1, 2, 0, 3, 2, 0, 3, 4, 0, 5, 4};
      for (unsigned i = 0; i < GFX_VERTS; i++)
         memcpy((float *)vpos.contents + 4 * i, corner[fan[i]], 16);
   }
   id<MTLBuffer> mem = g_mem, stab = g_stab;
   uint32_t *w = mem.contents;
   for (size_t i = 0; i < MEM_SIZE / 4; i++)
      w[i] = rnd_word(seed);
   uint32_t *vw = vwords.contents;
   for (size_t i = 0; i < GFX_VERTS * GFX_VWORDS; i++)
      vw[i] = rnd_word(seed);
   memset(capb.contents, 0, GFX_INV * GFX_CAP_WORDS * 4);
   *why = make_textures(s, tsp, seed);
   if (*why)
      return false;
   struct texset ts = *tsp;
   for (unsigned i = 0; i < ts.n; i++) {
      MTLResourceID r = ts.tex[i].gpuResourceID;
      memcpy((uint8_t *)mem.contents + TEX_TABLE + 8 * i, &r, 8);
   }
   memset(stab.contents, 0, STAB_SIZE);
   static id<MTLSamplerState> smp[8];
   if (!smp[0]) {
      for (unsigned i = 0; i < 8; i++) {
         MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
         sd.minFilter = sd.magFilter = (i & 1) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
         sd.mipFilter = (i & 2) ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
         sd.sAddressMode = sd.tAddressMode = sd.rAddressMode =
            (i & 4) ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
         sd.compareFunction = MTLCompareFunctionLess;
         sd.supportArgumentBuffers = YES;
         smp[i] = [dev newSamplerStateWithDescriptor:sd];
      }
   }
   for (unsigned i = 0; i < 8; i++) {
      MTLResourceID r = smp[i].gpuResourceID;
      memcpy((uint8_t *)stab.contents + 8 * i, &r, 8);
   }

   /* Targets with random content (framebuffer fetch reads it) */
   for (unsigned i = 0; i < 8; i++) {
      if (g->rt[i] == MTLPixelFormatInvalid)
         continue;
      if (!rts[i] || rts[i].pixelFormat != g->rt[i]) {
         MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:g->rt[i]
                                                                                       width:GFX_W
                                                                                      height:GFX_H
                                                                                   mipmapped:NO];
         td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
         td.storageMode = MTLStorageModeShared;
         rts[i] = [dev newTextureWithDescriptor:td];
      }
      const unsigned n = GFX_W * GFX_H * g->rt_bpp[i] / 4;
      uint32_t px[GFX_W * GFX_H * 4];
      for (unsigned j = 0; j < n; j++)
         px[j] = g->rt_bits[i] == 16 ? (rnd() & 0x3bff3bff) : rnd_word(g->rt_bits[i] == 32 ? seed : 1);
      [rts[i] replaceRegion:MTLRegionMake2D(0, 0, GFX_W, GFX_H) mipmapLevel:0 withBytes:px
                bytesPerRow:GFX_W * g->rt_bpp[i]];
   }
   if (g->depth || g->stencil) {
      if (!ds) {
         MTLTextureDescriptor *td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                               width:GFX_W
                                                              height:GFX_H
                                                           mipmapped:NO];
         td.usage = MTLTextureUsageRenderTarget;
         td.storageMode = MTLStorageModePrivate;
         ds = [dev newTextureWithDescriptor:td];
      }
   }

   id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
   MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
   atd.maxBufferBindCount = 3;
   id<MTL4ArgumentTable> kt = [dev newArgumentTableWithDescriptor:atd error:&e];
   id<MTL4ArgumentTable> ht = [dev newArgumentTableWithDescriptor:atd error:&e];
   /* The shader under test: root, samplers, per-draw data (sanitized loads
    * stay in memory anyway); the harness stage: its own buffers */
   [kt setAddress:mem.gpuAddress atIndex:0];
   [kt setAddress:stab.gpuAddress atIndex:1];
   [kt setAddress:mem.gpuAddress atIndex:2];
   if (g->fs) {
      [ht setAddress:vwords.gpuAddress atIndex:0];
      [ht setAddress:vpos.gpuAddress atIndex:1];
   } else {
      [ht setAddress:capb.gpuAddress atIndex:0];
   }
   id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
   [rs addAllocation:mem];
   [rs addAllocation:stab];
   [rs addAllocation:vwords];
   [rs addAllocation:vpos];
   [rs addAllocation:capb];
   for (unsigned i = 0; i < ts.n; i++) {
      [rs addAllocation:ts.tex[i]];
      if (ts.buf[i])
         [rs addAllocation:ts.buf[i]];
   }
   for (unsigned i = 0; i < 8; i++)
      if (g->rt[i] != MTLPixelFormatInvalid)
         [rs addAllocation:rts[i]];
   if (g->depth || g->stencil)
      [rs addAllocation:ds];
   [rs commit];
   [q addResidencySet:rs];
   MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
   for (unsigned i = 0; i < 8; i++) {
      if (g->rt[i] == MTLPixelFormatInvalid)
         continue;
      rp.colorAttachments[i].texture = rts[i];
      rp.colorAttachments[i].loadAction = MTLLoadActionLoad;
      rp.colorAttachments[i].storeAction = MTLStoreActionStore;
   }
   if (g->depth || g->stencil) {
      rp.depthAttachment.texture = ds;
      rp.depthAttachment.loadAction = MTLLoadActionClear;
      rp.depthAttachment.clearDepth = 0.5;
      rp.depthAttachment.storeAction = MTLStoreActionStore;
      rp.stencilAttachment.texture = ds;
      rp.stencilAttachment.loadAction = MTLLoadActionClear;
      rp.stencilAttachment.clearStencil = 0x5a;
      rp.stencilAttachment.storeAction = MTLStoreActionStore;
   }
   static id<MTLDepthStencilState> dss;
   if (!dss) {
      MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
      dd.depthCompareFunction = MTLCompareFunctionAlways;
      dd.depthWriteEnabled = YES;
      MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
      sd.stencilCompareFunction = MTLCompareFunctionAlways;
      sd.depthStencilPassOperation = MTLStencilOperationReplace;
      dd.frontFaceStencil = sd;
      dd.backFaceStencil = sd;
      dss = [dev newDepthStencilStateWithDescriptor:dd];
   }
   id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
   id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
   [enc setRenderPipelineState:pso];
   if (g->depth || g->stencil)
      [enc setDepthStencilState:dss];
   [enc setCullMode:MTLCullModeNone];
   if (g->mesh_threads) {
      [enc setArgumentTable:kt atStages:MTLRenderStageMesh];
      [enc setArgumentTable:ht atStages:MTLRenderStageFragment];
      [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(g->mesh_threads, 1, 1)];
   } else if (g->fs) {
      [enc setArgumentTable:ht atStages:MTLRenderStageVertex];
      [enc setArgumentTable:kt atStages:MTLRenderStageFragment];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:GFX_VERTS];
   } else {
      [enc setArgumentTable:kt atStages:MTLRenderStageVertex];
      [enc setArgumentTable:ht atStages:MTLRenderStageFragment];
      [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:GFX_INV];
   }
   [enc endEncoding];
   [cb endCommandBuffer];
   __block _Atomic bool failed = false;
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   MTL4CommitOptions *co = [MTL4CommitOptions new];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      if (fb.error)
         failed = true;
      dispatch_semaphore_signal(fb_done);
   }];
   id<MTLSharedEvent> ev = [dev newSharedEvent];
   [q commit:&cb count:1 options:co];
   [q signalEvent:ev value:1];
   if (![ev waitUntilSignaledValue:1 timeoutMS:10000] ||
       dispatch_semaphore_wait(fb_done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) {
      *why = "timeout";
      return false;
   }
   if (failed) {
      *why = "command buffer error";
      return false;
   }
   [out appendBytes:mem.contents length:MEM_SIZE];
   read_textures(&ts, s, out);
   if (g->fs) {
      for (unsigned i = 0; i < 8; i++) {
         if (g->rt[i] == MTLPixelFormatInvalid)
            continue;
         NSMutableData *px = [NSMutableData dataWithLength:GFX_W * GFX_H * g->rt_bpp[i]];
         [rts[i] getBytes:px.mutableBytes bytesPerRow:GFX_W * g->rt_bpp[i]
               fromRegion:MTLRegionMake2D(0, 0, GFX_W, GFX_H) mipmapLevel:0];
         /* 3-component outputs leave the target's 4th unspecified */
         if (g->rt_comps[i] == 3) {
            uint8_t *b = px.mutableBytes;
            const unsigned cb4 = g->rt_bpp[i] / 4;
            for (unsigned p = 0; p < GFX_W * GFX_H; p++)
               memset(b + p * g->rt_bpp[i] + 3 * cb4, 0, cb4);
         }
         [out appendData:px];
      }
      /* Depth and stencil are private: what the shader wrote reaches the
       * targets only through them, so compare them via a blit */
      if (g->depth || g->stencil) {
         id<MTLBuffer> db = [dev newBufferWithLength:GFX_W * GFX_H * 8 options:MTLResourceStorageModeShared];
         id<MTLCommandQueue> bq = [dev newCommandQueue];
         id<MTLCommandBuffer> bc = [bq commandBuffer];
         id<MTLBlitCommandEncoder> be = [bc blitCommandEncoder];
         [be copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(GFX_W, GFX_H, 1) toBuffer:db destinationOffset:0
           destinationBytesPerRow:GFX_W * 4 destinationBytesPerImage:GFX_W * GFX_H * 4
                         options:MTLBlitOptionDepthFromDepthStencil];
         [be copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(GFX_W, GFX_H, 1) toBuffer:db destinationOffset:GFX_W * GFX_H * 4
           destinationBytesPerRow:GFX_W destinationBytesPerImage:GFX_W * GFX_H
                         options:MTLBlitOptionStencilFromDepthStencil];
         [be endEncoding];
         [bc commit];
         [bc waitUntilCompleted];
         [out appendBytes:db.contents length:GFX_W * GFX_H * 5];
      }
   } else {
      [out appendBytes:capb.contents length:GFX_INV * GFX_CAP_WORDS * 4];
   }
   return true;
}

/* A vertex or fragment shader: sanitized like a kernel (device windows per
 * pixel or vertex), built through nir_to_msl and nir_to_air, rendered with a
 * harness stage (MSL) on the other side, every written byte compared */
/* KKNIR3: the shader got the fast math flags; both sides then build
 * as KK does (nir_to_air_options::fast_math, MSL relaxed without
 * preserveInvariance) */
static bool replay_fast_math;
/* KKAIR_REPLAY_OUTLINE (default 1, like MESA_KK_AIR_OUTLINE; 0 = off):
 * nir_to_air_options::outline for every emission */
static bool replay_outline;

/* Replays refused or artifacts not written: a failure */
static unsigned refused;

/* The shader runs HMMA on simdgroup matrices (unsplit or split): every lane
 * must take part, so the one-invocation (solo) run is outside the contract.
 * *split: it is already split (a dump written after msl_nir_forward_hmma). */
static bool replay_hmma_hw;

/* Writes a replay artifact; a failure counts as refused (nonzero exit), so a
 * stale file of an earlier run is never compared */
static void
write_artifact(const char *path, const void *data, size_t size)
{
   FILE *f = fopen(path, "wb");
   bool ok = f && fwrite(data, 1, size, f) == size;
   ok = (f && fclose(f) == 0) && ok;
   if (!ok) {
      fprintf(stderr, "kkair_replay: cannot write %s\n", path);
      refused++;
   }
}

static bool
replay_scan_hmma(nir_shader *nir, bool *split)
{
   bool hw = false;
   *split = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_hmma_f16_kk:
               hw |= nir_intrinsic_flags(in) != 0;
               break;
            case nir_intrinsic_zz_hmma_a_kk:
            case nir_intrinsic_zz_hmma_b_kk:
            case nir_intrinsic_zz_hmma_d_kk:
            case nir_intrinsic_zz_hmma_core_kk:
            case nir_intrinsic_zz_hmma_core2_kk:
               hw = *split = true;
               break;
            default:
               break;
            }
         }
      }
   }
   return hw;
}

/* KKAIR_REPLAY_FAST_MATH=1 on a KKNIR1/2 corpus (dumped before fast
 * math): kk_shader.c's kk_nir_fast_math and its choice
 * (compute shaders, fragment shaders without a depth write; not internal
 * shaders or shaders with the HMMA helper), applied here. A vertex shader
 * lowered to compute is a compute shader in the dump, so it is covered too
 * (KK keeps those exact). */
static bool
replay_sim_fast_math(nir_shader *nir)
{
   if (nir->info.internal ||
       !(nir->info.stage == MESA_SHADER_COMPUTE ||
         (nir->info.stage == MESA_SHADER_FRAGMENT &&
          !(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))))
      return false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_hmma_f16_kk)
               return false;
         }
      }
   }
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
               if (!nir_alu_instr_is_comparison(alu))
                  alu->fp_math_ctrl = nir_fp_fast_math;
               break;
            }
         }
      }
   }
   return true;
}

static void
replay_gfx(const char *base, nir_shader *nir, uint64_t wa, uint32_t flat_vertex, const uint8_t *rts,
           unsigned *stats, void *mem_ctx)
{
   const bool fs = nir->info.stage == MESA_SHADER_FRAGMENT;
   struct nir_to_air_options ao = {.disabled_workarounds = wa, .os_major = 27, .flat_vertex = flat_vertex,
                                   .fast_math = replay_fast_math, .outline = replay_outline};
   memcpy(ao.rts_component_count, rts, 8);
   if (@available(macOS 27.0, *)) {
   } else {
      ao.os_major = 26;
   }
   struct nir_to_air_result ar;
   nir_shader *plain = nir_shader_clone(mem_ctx, nir);
   if (!nir_to_air(plain, &ao, &ar)) {
      printf("%s status=declined reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
      stats[1]++;
      return;
   }
   /* KKAIR_REPLAY_PLAIN=<prefix>: the AIR of the shader as KK builds it
    * (<prefix>.metallib), as for compute */
   if (getenv("KKAIR_REPLAY_PLAIN")) {
      char p[1024];
      snprintf(p, sizeof(p), "%s.metallib", getenv("KKAIR_REPLAY_PLAIN"));
      write_artifact(p, ar.metallib, ar.size);
   }
   free(ar.metallib);

   struct san s = {0};
   dev_window = HALF / GFX_INV;
   /* KKAIR_REPLAY_PSO=1: the shader as KK has it (no sanitizing), both
    * builds only as far as their render pipelines */
   const bool pso_only = getenv("KKAIR_REPLAY_PSO") != NULL;
   if (pso_only) {
   } else if (!fs) {
      const char *r = redirect_vs(nir);
      if (r) {
         printf("%s status=harness-unsupported why=\"%s\"\n", base, r);
         stats[2]++;
         return;
      }
   }
   if (!pso_only) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, sanitize_intrin, nir_metadata_control_flow, &s);
      NIR_PASS(_, nir, nir_shader_tex_pass, sanitize_tex, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_alu_pass, sanitize_alu, nir_metadata_control_flow, NULL);
      cap_loops(nir);
      sanitize_undef(nir);
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (s.unsupported) {
      printf("%s status=harness-unsupported why=\"%s\"\n", base, s.unsupported);
      stats[2]++;
      return;
   }
   for (unsigned i = 0; i < s.nkinds; i++) {
      if (s.kinds[i].dim == GLSL_SAMPLER_DIM_MS ||
          s.kinds[i].dim == GLSL_SAMPLER_DIM_SUBPASS || s.kinds[i].dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
         printf("%s status=harness-unsupported why=\"texture dim %d\"\n", base, s.kinds[i].dim);
         stats[2]++;
         return;
      }
   }
   nir_shader *an = nir_shader_clone(mem_ctx, nir);
   if (!nir_to_air(an, &ao, &ar)) {
      printf("%s status=declined-after-sanitize reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
      stats[2]++;
      return;
   }
   if (getenv("KKAIR_REPLAY_NORUN")) {
      printf("%s status=emitted\n", base);
      free(ar.metallib);
      return;
   }
   nir_shader *mn = nir_shader_clone(mem_ctx, nir);
   msl_finalize_nir(mn);
   /* kk_shader.c's modify_nir_info */
   nir_shader_gather_info(mn, nir_shader_get_entrypoint(mn));
   if (!fs) {
      mn->info.inputs_read = 0;
   } else {
      if (mn->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         mn->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(mn->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
   struct nir_to_msl_options mo = {.disabled_workarounds = wa, .flat_vertex = flat_vertex};
   memcpy(mo.rts_component_count, rts, 8);
   char *msl = nir_to_msl(mn, &mo);

   /* The other stage, from the MSL interface of this one */
   struct gmem m[64], o[16];
   struct gfx_setup g = {.fs = fs, .pso_only = pso_only};
   for (unsigned i = 0; i < 8; i++)
      g.rt[i] = MTLPixelFormatInvalid;
   char *other;
   if (fs) {
      int ni = parse_struct(msl, "FragmentIn", m, 64);
      int no = parse_struct(msl, "FragmentOut", o, 16);
      if (ni < 0 || no < 0) {
         printf("%s status=harness-unsupported why=\"stage interface\"\n", base);
         stats[2]++;
         free(ar.metallib);
         return;
      }
      for (int i = 0; i < ni; i++) {
         if (!m[i].user && m[i].color < 0) {
            printf("%s status=harness-unsupported why=\"input %s\"\n", base, m[i].name);
            stats[2]++;
            free(ar.metallib);
            return;
         }
      }
      struct gmem *all[80];
      unsigned na = 0;
      for (int i = 0; i < no; i++)
         all[na++] = &o[i];
      for (int i = 0; i < ni; i++)
         if (m[i].color >= 0)
            all[na++] = &m[i];
      for (unsigned i = 0; i < na; i++) {
         struct gmem *x = all[i];
         if (x->color >= 0 && x->color < 8) {
            g.rt[x->color] = gmem_format(x);
            g.rt_comps[x->color] = x->comps;
            g.rt_bits[x->color] = x->bits;
            if (g.rt[x->color] == MTLPixelFormatRG11B10Float) {
               g.rt_bpp[x->color] = 4;
               g.rt_comps[x->color] = 1; /* one packed word */
               g.rt_bits[x->color] = 16; /* random content as for half targets */
            } else {
               g.rt_bpp[x->color] = (x->comps == 3 ? 2 : x->comps) * x->bits / 8;
               if (x->comps == 3)
                  g.rt_comps[x->color] = 2;
            }
         } else if (!strncmp(x->attr, "depth", 5)) {
            g.depth = true;
         } else if (!strcmp(x->attr, "stencil")) {
            g.stencil = true;
         }
      }
      other = gfx_vs_for(m, ni);
   } else {
      int no = parse_struct(msl, "VertexOut", m, 64);
      if (no < 0) {
         printf("%s status=harness-unsupported why=\"stage interface\"\n", base);
         stats[2]++;
         free(ar.metallib);
         return;
      }
      for (int i = 0; i < no; i++)
         g.psize |= !strcmp(m[i].attr, "point_size");
      other = gfx_fs_for(m, no);
      g.rt[0] = MTLPixelFormatR32Uint;
      g.rt_bpp[0] = 4;
      g.rt_comps[0] = 1;
      g.rt_bits[0] = 32;
   }
   if (!other) {
      printf("%s status=harness-unsupported why=\"too many varyings\"\n", base);
      stats[2]++;
      free(ar.metallib);
      return;
   }

   NSError *e = nil;
   MTLCompileOptions *opts = [MTLCompileOptions new];
   opts.languageVersion = ao.os_major >= 27 ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
   opts.mathMode = replay_fast_math ? MTLMathModeRelaxed : MTLMathModeFast;
   opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
   opts.preserveInvariance = !replay_fast_math;
   MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
   ld.source = [NSString stringWithUTF8String:msl];
   ld.options = opts;
   id<MTLLibrary> mlib = [comp newLibraryWithDescriptor:ld error:&e];
   MTL4LibraryDescriptor *hd = [MTL4LibraryDescriptor new];
   hd.source = [NSString stringWithUTF8String:other];
   hd.options = opts;
   id<MTLLibrary> hlib = [comp newLibraryWithDescriptor:hd error:&e];
   if (!mlib || !hlib) {
      printf("%s status=msl-fail err=\"%s\"\n", base, e.localizedDescription.UTF8String);
      if (verbose && !hlib)
         printf("%s\n", other);
      stats[3]++;
      free(other);
      free(ar.metallib);
      return;
   }
   free(other);
   /* KKAIR_REPLAY_SAVE=<prefix>: the sanitized shader's MSL and AIR
    * (<prefix>.msl, <prefix>.metallib); KKAIR_REPLAY_AIRFILE=<metallib>:
    * that library instead of the emitter's (experiments) */
   if (getenv("KKAIR_REPLAY_SAVE")) {
      char p[1024];
      snprintf(p, sizeof(p), "%s.msl", getenv("KKAIR_REPLAY_SAVE"));
      FILE *f = fopen(p, "w");
      if (f) {
         fputs(msl, f);
         fclose(f);
      }
      snprintf(p, sizeof(p), "%s.metallib", getenv("KKAIR_REPLAY_SAVE"));
      f = fopen(p, "wb");
      if (f) {
         fwrite(ar.metallib, 1, ar.size, f);
         fclose(f);
      }
   }
   if (getenv("KKAIR_REPLAY_AIRFILE")) {
      NSData *fd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:getenv("KKAIR_REPLAY_AIRFILE")]];
      free(ar.metallib);
      ar.size = fd.length;
      ar.metallib = malloc(ar.size);
      memcpy(ar.metallib, fd.bytes, ar.size);
   }
   dispatch_data_t dd = dispatch_data_create(ar.metallib, ar.size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
   id<MTLLibrary> alib = [dev newLibraryWithData:dd error:&e];
   if (!alib) {
      printf("%s status=AIR-LIB-FAIL err=\"%s\"\n", base, e.localizedDescription.UTF8String);
      stats[4]++;
      return;
   }
   NSString *perr = nil;
   id<MTLLibrary> vm = fs ? hlib : mlib, fm = fs ? mlib : hlib;
   NSString *vn = fs ? @"hvs" : @"main_entrypoint", *fn = fs ? @"main_entrypoint" : @"hfs";
   /* depth / stencil formats: gfx_pso takes them from the setup */
   id<MTLRenderPipelineState> pm = gfx_pso(vm, vn, fm, fn, &g, &perr);
   if (!pm) {
      printf("%s status=msl-fail err=\"%s\"\n", base, perr.UTF8String);
      stats[3]++;
      return;
   }
   id<MTLRenderPipelineState> pa = gfx_pso(fs ? hlib : alib, vn, fs ? alib : hlib, fn, &g, &perr);
   if (!pa) {
      printf("%s status=AIR-PSO-FAIL err=\"%s\"\n", base, perr.UTF8String);
      stats[4]++;
      return;
   }
   if (pso_only) {
      printf("%s status=match pso-only\n", base);
      stats[6]++;
      return;
   }

   size_t racy = 0, diff = 0, total = 0, first_diff = SIZE_MAX;
   struct texset texs = {0};
   for (int seed = 0; seed < 2; seed++) {
      NSMutableData *m1 = [NSMutableData data], *m2 = [NSMutableData data];
      NSMutableData *a1 = [NSMutableData data], *a2 = [NSMutableData data];
      const char *why = NULL;
      if (!run_gfx(pm, &s, &texs, seed, &g, m1, &why) || !run_gfx(pm, &s, &texs, seed, &g, m2, &why)) {
         printf("%s status=msl-run-fail why=\"%s\"\n", base, why);
         stats[3]++;
         return;
      }
      if (!run_gfx(pa, &s, &texs, seed, &g, a1, &why) || !run_gfx(pa, &s, &texs, seed, &g, a2, &why)) {
         printf("%s status=AIR-RUN-FAIL why=\"%s\"\n", base, why);
         stats[4]++;
         return;
      }
      const uint8_t *pm1 = m1.bytes, *pm2 = m2.bytes, *pa1 = a1.bytes, *pa2 = a2.bytes;
      size_t n = m1.length;
      total += n - (MEM_SIZE - TEX_TABLE);
      for (size_t i = 0; i < n; i++) {
         if (i >= TEX_TABLE && i < MEM_SIZE)
            continue;
         if (pm1[i] != pm2[i] || pa1[i] != pa2[i]) {
            racy++;
            continue;
         }
         if (pm1[i] != pa1[i]) {
            if (first_diff == SIZE_MAX)
               first_diff = i + ((size_t)seed << 40);
            if (verbose && diff < 24 && !(i & 3))
               printf("   diff seed %d @%zx msl %08x air %08x\n", seed, i, *(const uint32_t *)(pm1 + i),
                      *(const uint32_t *)(pa1 + i));
            diff++;
         }
      }
   }
   if (diff) {
      printf("%s status=MISMATCH diff=%zu racy=%zu first=%zx\n", base, diff, racy, first_diff);
      stats[5]++;
   } else if (racy) {
      printf("%s status=match-racy racy=%zu compared=%zu\n", base, racy, total);
      stats[7]++;
   } else {
      printf("%s status=match compared_bytes=%zu\n", base, total);
      stats[6]++;
   }
   fflush(stdout);
}


/* A mesh shader made safe to rasterize: vertex and primitive indices
 * clamped to the declared maximums, triangle indices clamped to the vertex
 * maximum; the position goes to a free user varying (captured) and becomes
 * a spread over the target picked by the vertex index */
/* An index nir_to_msl's mesh plan can stream with (invocation index plus a
 * constant, as mesh_index_offset) that stays below max for every
 * invocation: left alone, so the replay keeps the shader's plan */
static bool
mesh_index_in_range(nir_def *def, unsigned threads, unsigned max)
{
   if (def->num_components != 1)
      return false;
   nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   unsigned off = 0;
   if (nir_scalar_is_alu(sc) && nir_scalar_alu_op(sc) == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(sc, 0), b = nir_scalar_chase_alu_src(sc, 1);
      if (nir_scalar_is_const(a)) {
         off = nir_scalar_as_uint(a);
         sc = b;
      } else if (nir_scalar_is_const(b)) {
         off = nir_scalar_as_uint(b);
         sc = a;
      } else {
         return false;
      }
   }
   return nir_scalar_is_intrinsic(sc) &&
          nir_scalar_intrinsic_op(sc) == nir_intrinsic_load_local_invocation_index &&
          (uint64_t)threads - 1 + off < max;
}

static const char *
redirect_mesh(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_shader_gather_info(nir, impl);
   const unsigned maxv = nir->info.mesh.max_vertices_out, maxp = nir->info.mesh.max_primitives_out;
   int slot = -1;
   for (unsigned v = VARYING_SLOT_VAR0; v <= VARYING_SLOT_VAR31; v++) {
      if (!(nir->info.outputs_written & BITFIELD64_BIT(v))) {
         slot = v;
         break;
      }
   }
   if (slot < 0)
      return "no free varyings";
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         const bool st = in->intrinsic == nir_intrinsic_store_per_vertex_output ||
                         in->intrinsic == nir_intrinsic_store_per_primitive_output;
         const bool ld = in->intrinsic == nir_intrinsic_load_per_vertex_output ||
                         in->intrinsic == nir_intrinsic_load_per_primitive_output;
         if (!st && !ld)
            continue;
         const bool prim = in->intrinsic == nir_intrinsic_store_per_primitive_output ||
                           in->intrinsic == nir_intrinsic_load_per_primitive_output;
         nir_src *idx = &in->src[st ? 1 : 0];
         b.cursor = nir_before_instr(instr);
         const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                                  nir->info.workgroup_size[2];
         if (!mesh_index_in_range(idx->ssa, threads, prim ? maxp : maxv))
            nir_src_rewrite(idx, nir_umin(&b, idx->ssa, nir_imm_int(&b, (prim ? maxp : maxv) - 1)));
         if (!st)
            continue;
         nir_io_semantics io = nir_intrinsic_io_semantics(in);
         if (io.location == VARYING_SLOT_PRIMITIVE_INDICES) {
            nir_src_rewrite(&in->src[0], nir_umin(&b, in->src[0].ssa, nir_imm_intN_t(&b, maxv - 1, in->src[0].ssa->bit_size)));
         } else if (io.location == VARYING_SLOT_POS && in->src[0].ssa->num_components == 1) {
            const unsigned c = nir_intrinsic_component(in);
            nir_store_per_vertex_output(&b, in->src[0].ssa, in->src[1].ssa, in->src[2].ssa, .component = c,
                                        .src_type = nir_type_float32, .io_semantics.location = slot);
            nir_def *i = in->src[1].ssa;
            nir_def *v;
            if (c == 0)
               v = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, nir_umod_imm(&b, nir_imul_imm(&b, i, 5), 9)), 0.25f), -1.0f);
            else if (c == 1)
               v = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, nir_umod_imm(&b, nir_imul_imm(&b, i, 7), 9)), 0.25f), -1.0f);
            else
               v = nir_imm_float(&b, c == 2 ? 0.5f : 1.0f);
            nir_src_rewrite(&in->src[0], v);
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);
   return NULL;
}

/* Mesh shaders: emitted, and with KKAIR_REPLAY_PSO=1 both builds as far as
 * a mesh render pipeline with a harness fragment shader reading every user
 * varying (no object stage: payload readers are emission-only). Object
 * shaders: emission only. */
static void
replay_mesh(const char *base, nir_shader *nir, uint64_t wa, unsigned *stats, void *mem_ctx)
{
   struct nir_to_air_options ao = {.disabled_workarounds = wa, .os_major = 27,
                                   .fast_math = replay_fast_math, .outline = replay_outline};
   if (@available(macOS 27.0, *)) {
   } else {
      ao.os_major = 26;
   }
   struct nir_to_air_result ar;
   nir_shader *plain = nir_shader_clone(mem_ctx, nir);
   if (!nir_to_air(plain, &ao, &ar)) {
      printf("%s status=declined reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
      stats[1]++;
      return;
   }
   bool reads_payload = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         reads_payload |= instr->type == nir_instr_type_intrinsic &&
                          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_task_payload;
      }
   }
   const bool pso_only = getenv("KKAIR_REPLAY_PSO") != NULL;
   if (nir->info.stage != MESA_SHADER_MESH || reads_payload) {
      printf("%s status=emitted\n", base);
      stats[8]++;
      free(ar.metallib);
      return;
   }
   free(ar.metallib);
   const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   struct san s = {0};
   if (!pso_only) {
      const char *r = redirect_mesh(nir);
      if (r) {
         printf("%s status=harness-unsupported why=\"%s\"\n", base, r);
         stats[2]++;
         return;
      }
      dev_window = 1u << 20;
      while (dev_window * threads * 2 > HALF)
         dev_window >>= 1;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, sanitize_intrin, nir_metadata_control_flow, &s);
      NIR_PASS(_, nir, nir_shader_tex_pass, sanitize_tex, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_alu_pass, sanitize_alu, nir_metadata_control_flow, NULL);
      cap_loops(nir);
      sanitize_undef(nir);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (s.unsupported) {
         printf("%s status=harness-unsupported why=\"%s\"\n", base, s.unsupported);
         stats[2]++;
         return;
      }
      nir_shader *an = nir_shader_clone(mem_ctx, nir);
      if (!nir_to_air(an, &ao, &ar)) {
         printf("%s status=declined-after-sanitize reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
         stats[2]++;
         return;
      }
   } else {
      nir_shader *an = nir_shader_clone(mem_ctx, nir);
      nir_to_air(an, &ao, &ar);
   }
   nir_shader *mn = nir_shader_clone(mem_ctx, nir);
   msl_finalize_nir(mn);
   nir_shader_gather_info(mn, nir_shader_get_entrypoint(mn));
   struct nir_to_msl_options mo = {.disabled_workarounds = wa};
   char *msl = nir_to_msl(mn, &mo);
   struct gmem m[96];
   int nv = parse_struct(msl, "VertexOut", m, 64);
   int np = nv < 0 ? -1 : parse_struct(msl, "PrimitiveOut", m + nv, 32);
   if (nv < 0 || np < 0) {
      printf("%s status=harness-unsupported why=\"stage interface\"\n", base);
      stats[2]++;
      free(ar.metallib);
      return;
   }
   char *fs = pso_only ? gfx_fs_for(m, nv + np) : gfx_fs_rt_for(m, nv + np);
   if (!fs) {
      printf("%s status=harness-unsupported why=\"too many varyings\"\n", base);
      stats[2]++;
      return;
   }
   NSError *e = nil;
   MTLCompileOptions *opts = [MTLCompileOptions new];
   opts.languageVersion = ao.os_major >= 27 ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
   opts.mathMode = replay_fast_math ? MTLMathModeRelaxed : MTLMathModeFast;
   opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
   opts.preserveInvariance = !replay_fast_math;
   id<MTLLibrary> lib[3] = {nil};
   id<MTLRenderPipelineState> pso[2] = {nil};
   for (unsigned i = 0; i < 2; i++) {
      MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
      ld.source = [NSString stringWithUTF8String:i ? fs : msl];
      ld.options = opts;
      lib[i] = [comp newLibraryWithDescriptor:ld error:&e];
      if (!lib[i]) {
         printf("%s status=msl-fail err=\"%s\"\n", base, e.localizedDescription.UTF8String);
         stats[3]++;
         free(fs);
         free(ar.metallib);
         return;
      }
   }
   free(fs);
   dispatch_data_t dd = dispatch_data_create(ar.metallib, ar.size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
   lib[2] = [dev newLibraryWithData:dd error:&e];
   if (!lib[2]) {
      printf("%s status=AIR-LIB-FAIL err=\"%s\"\n", base, e.localizedDescription.UTF8String);
      stats[4]++;
      return;
   }
   for (unsigned k = 0; k < 2; k++) {
      MTL4LibraryFunctionDescriptor *md = [MTL4LibraryFunctionDescriptor new];
      md.library = k ? lib[2] : lib[0];
      md.name = @"main_entrypoint";
      MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
      fd.library = lib[1];
      fd.name = @"hfs";
      MTL4MeshRenderPipelineDescriptor *pd = [MTL4MeshRenderPipelineDescriptor new];
      pd.meshFunctionDescriptor = md;
      pd.fragmentFunctionDescriptor = fd;
      pd.maxTotalThreadsPerMeshThreadgroup =
         nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
      for (unsigned r = 0; r < (pso_only ? 1u : 8u); r++)
         pd.colorAttachments[r].pixelFormat = pso_only ? MTLPixelFormatR32Uint : MTLPixelFormatRGBA32Uint;
      id<MTLRenderPipelineState> p = [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil
                                                                          error:&e];
      if (!p) {
         printf("%s status=%s err=\"%s\"\n", base, k ? "AIR-PSO-FAIL" : "msl-fail",
                e.localizedDescription.UTF8String);
         stats[k ? 4 : 3]++;
         return;
      }
      pso[k] = p;
   }
   if (pso_only) {
      printf("%s status=match pso-only\n", base);
      stats[6]++;
      return;
   }
   struct gfx_setup g = {.fs = true, .mesh_threads = threads};
   for (unsigned i = 0; i < 8; i++) {
      g.rt[i] = MTLPixelFormatRGBA32Uint;
      g.rt_bpp[i] = 16;
      g.rt_comps[i] = 4;
      g.rt_bits[i] = 32;
   }
   size_t racy = 0, diff = 0, total = 0, first_diff = SIZE_MAX;
   struct texset texs = {0};
   for (int seed = 0; seed < 2; seed++) {
      NSMutableData *m1 = [NSMutableData data], *m2 = [NSMutableData data];
      NSMutableData *a1 = [NSMutableData data], *a2 = [NSMutableData data];
      const char *why = NULL;
      if (!run_gfx(pso[0], &s, &texs, seed, &g, m1, &why) || !run_gfx(pso[0], &s, &texs, seed, &g, m2, &why)) {
         printf("%s status=msl-run-fail why=\"%s\"\n", base, why);
         stats[3]++;
         return;
      }
      if (!run_gfx(pso[1], &s, &texs, seed, &g, a1, &why) || !run_gfx(pso[1], &s, &texs, seed, &g, a2, &why)) {
         printf("%s status=AIR-RUN-FAIL why=\"%s\"\n", base, why);
         stats[4]++;
         return;
      }
      const uint8_t *pm1 = m1.bytes, *pm2 = m2.bytes, *pa1 = a1.bytes, *pa2 = a2.bytes;
      total += m1.length - (MEM_SIZE - TEX_TABLE);
      for (size_t i = 0; i < m1.length; i++) {
         if (i >= TEX_TABLE && i < MEM_SIZE)
            continue;
         if (pm1[i] != pm2[i] || pa1[i] != pa2[i]) {
            racy++;
            continue;
         }
         if (pm1[i] != pa1[i]) {
            if (first_diff == SIZE_MAX)
               first_diff = i + ((size_t)seed << 40);
            diff++;
         }
      }
   }
   if (diff) {
      printf("%s status=MISMATCH diff=%zu racy=%zu first=%zx\n", base, diff, racy, first_diff);
      stats[5]++;
   } else if (racy) {
      printf("%s status=match-racy racy=%zu compared=%zu\n", base, racy, total);
      stats[7]++;
   } else {
      printf("%s status=match compared_bytes=%zu\n", base, total);
      stats[6]++;
   }
   fflush(stdout);
}

static uint64_t
time_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/* KKAIR_REPLAY_TIME=<reps>: cold build cost of the shader as KK has it
 * (unsanitized), compute and mesh shaders: per repetition a fresh nonce (new
 * bitcode, so no OS cache serves it), then the AIR emission, newLibraryWithData
 * and the pipeline state (mesh: with a harness fragment shader built once
 * from MSL). One line per repetition. */
static void
time_shader(const char *base, nir_shader *nir, uint64_t wa, void *mem_ctx)
{
   const unsigned reps = MAX2(atoi(getenv("KKAIR_REPLAY_TIME")), 1);
   const bool mesh = nir->info.stage == MESA_SHADER_MESH;
   if (nir->info.stage != MESA_SHADER_COMPUTE && !mesh) {
      printf("%s time=skip-stage\n", base);
      return;
   }
   const unsigned threads =
      MAX2(nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2], 1);
   id<MTLLibrary> fslib = nil;
   if (mesh) {
      nir_shader *mn = nir_shader_clone(mem_ctx, nir);
      msl_finalize_nir(mn);
      nir_shader_gather_info(mn, nir_shader_get_entrypoint(mn));
      struct nir_to_msl_options mo = {.disabled_workarounds = wa};
      char *msl = nir_to_msl(mn, &mo);
      struct gmem m[96];
      int nv = parse_struct(msl, "VertexOut", m, 64);
      int np = nv < 0 ? -1 : parse_struct(msl, "PrimitiveOut", m + nv, 32);
      char *fs = nv < 0 || np < 0 ? NULL : gfx_fs_for(m, nv + np);
      if (!fs) {
         printf("%s time=harness-unsupported\n", base);
         return;
      }
      MTLCompileOptions *opts = [MTLCompileOptions new];
      opts.languageVersion = MTLLanguageVersion4_1;
      MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
      ld.source = [NSString stringWithUTF8String:fs];
      ld.options = opts;
      NSError *e = nil;
      fslib = [comp newLibraryWithDescriptor:ld error:&e];
      free(fs);
      if (!fslib) {
         printf("%s time=fs-fail err=\"%s\"\n", base, e.localizedDescription.UTF8String);
         return;
      }
   }
   for (unsigned r = 0; r < reps; r++) {
      @autoreleasepool {
         char nonce[64];
         snprintf(nonce, sizeof(nonce), "kkairtime-%d-%u-%llu", getpid(), r, (unsigned long long)time_ns());
         struct nir_to_air_options ao = {.disabled_workarounds = wa, .os_major = 27,
                                         .nonce = nonce, .fast_math = replay_fast_math, .outline = replay_outline};
         if (@available(macOS 27.0, *)) {
         } else {
            ao.os_major = 26;
         }
         nir_shader *an = nir_shader_clone(mem_ctx, nir);
         struct nir_to_air_result ar;
         const uint64_t t0 = time_ns();
         const bool ok = nir_to_air(an, &ao, &ar);
         const uint64_t t1 = time_ns();
         if (!ok) {
            printf("%s time=declined reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
            return;
         }
         const size_t size = ar.size;
         NSError *e = nil;
         dispatch_data_t dd = dispatch_data_create(ar.metallib, ar.size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
         id<MTLLibrary> alib = [dev newLibraryWithData:dd error:&e];
         const uint64_t t2 = time_ns();
         if (!alib) {
            printf("%s time=AIR-LIB-FAIL err=\"%s\"\n", base, e.localizedDescription.UTF8String);
            return;
         }
         bool pok;
         if (mesh) {
            MTL4LibraryFunctionDescriptor *md = [MTL4LibraryFunctionDescriptor new];
            md.library = alib;
            md.name = @"main_entrypoint";
            MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = fslib;
            fd.name = @"hfs";
            MTL4MeshRenderPipelineDescriptor *pd = [MTL4MeshRenderPipelineDescriptor new];
            pd.meshFunctionDescriptor = md;
            pd.fragmentFunctionDescriptor = fd;
            pd.maxTotalThreadsPerMeshThreadgroup = threads;
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
            pok = [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e] != nil;
         } else {
            NSString *perr = nil;
            pok = pso_of(alib, threads, &perr) != nil;
         }
         const uint64_t t3 = time_ns();
         printf("%s time rep=%u emit_us=%llu lib_us=%llu pso_us=%llu total_us=%llu metallib=%zu%s\n", base, r,
                (unsigned long long)(t1 - t0) / 1000, (unsigned long long)(t2 - t1) / 1000,
                (unsigned long long)(t3 - t2) / 1000, (unsigned long long)(t3 - t0) / 1000, size,
                pok ? "" : " PSO-FAIL");
         fflush(stdout);
      }
   }
}

static NSData *
read_file(const char *path)
{
   return [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
}

/* KKAIR_REPLAY_VARY=1: per vertex or fragment shader one JSON line about flat
 * inputs (msl_nir_flat_vary.c, as the driver runs it on this very NIR), then
 * whether the pass left the NIR as it was and the MSL equals the dump's
 * FILE.msl. No Metal. */
static void
replay_vary(const char *path, const char *base, nir_shader *nir, uint64_t wa, uint32_t flat_vertex,
            const uint8_t *rts, unsigned *stats, void *mem_ctx)
{
   if (nir->info.stage != MESA_SHADER_VERTEX && nir->info.stage != MESA_SHADER_FRAGMENT)
      return;
   struct blob before, after;
   blob_init(&before);
   blob_init(&after);
   nir_serialize(&before, nir, false);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      struct msl_flat_vary v;
      msl_nir_gather_flat_vary(nir, &v);
      printf("{\"file\": \"%s\", \"stage\": \"vs\", \"known\": %s, \"unknown\": \"%s\", \"written\": %u, "
             "\"per_vertex\": %u, \"attribs\": {",
             base, v.known ? "true" : "false", v.unknown ? v.unknown : "", v.written, v.per_vertex);
      const char *sep = "";
      for (unsigned i = 0; i < 32; i++) {
         if (v.attribs[i]) {
            printf("%s\"%u\": %u", sep, i, v.attribs[i]);
            sep = ", ";
         }
      }
      printf("}");
   } else {
      uint32_t vars = 0;
      bool unknown = false;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               uint32_t var;
               unknown |= msl_nir_flat_input(nir_instr_as_intrinsic(instr), &var) == MSL_FLAT_INPUT_UNKNOWN;
               vars |= var;
            }
         }
      }
      printf("{\"file\": \"%s\", \"stage\": \"fs\", \"flat\": %u, \"unknown\": %s", base, vars,
             unknown ? "true" : "false");
   }
   nir_serialize(&after, nir, false);
   const bool same = before.size == after.size && !memcmp(before.data, after.data, before.size);
   blob_finish(&before);
   blob_finish(&after);

   /* As kk_msl_from_nir (kk_shader.c) */
   msl_finalize_nir(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir->info.inputs_read = 0;
   } else {
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
   struct nir_to_msl_options mo = {.mem_ctx = mem_ctx, .disabled_workarounds = wa, .flat_vertex = flat_vertex};
   memcpy(mo.rts_component_count, rts, sizeof(mo.rts_component_count));
   const char *msl = nir_to_msl(nir, &mo);
   const size_t len = strlen(msl);
   NSString *file = [[[NSString stringWithUTF8String:path] stringByDeletingPathExtension]
      stringByAppendingPathExtension:@"msl"];
   NSData *want = [NSData dataWithContentsOfFile:file];
   const char *w = want.bytes, *tag = "// kk fast math: library relaxed\n";
   size_t wn = want.length;
   if (w && wn > strlen(tag) && !memcmp(w, tag, strlen(tag))) {
      w += strlen(tag);
      wn -= strlen(tag);
   }
   /* The dump may end in a "// kknonce" line */
   const bool equal = w && wn >= len && !memcmp(w, msl, len) &&
                      (wn == len || !strncmp(w + len, "// kknonce ", MIN2(wn - len, 11)));
   printf(", \"nir_same\": %s, \"msl\": \"%s\"}\n", same ? "true" : "false",
          !w ? "none" : equal ? "same" : "differs");
   stats[same && (!w || equal) ? 6 : 5]++;
}

static void
replay(const char *path, unsigned *stats)
{
   @autoreleasepool {
      const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
      NSData *d = read_file(path);
      /* KKNIR1: workarounds; KKNIR2: + flat vertex, color component counts;
       * KKNIR3: + fast math */
      const bool v3 = d && d.length >= 32 && memcmp(d.bytes, "KKNIR3", 6) == 0;
      const bool v2 = v3 || (d && d.length >= 28 && memcmp(d.bytes, "KKNIR2", 6) == 0);
      if (!d || d.length < 16 || (!v2 && memcmp(d.bytes, "KKNIR1", 6) != 0)) {
         printf("%s status=bad-file\n", base);
         stats[0]++;
         return;
      }
      uint64_t wa;
      memcpy(&wa, (const uint8_t *)d.bytes + 8, 8);
      uint32_t flat_vertex = 0;
      uint8_t rts[8] = {4, 4, 4, 4, 4, 4, 4, 4};
      if (v2) {
         memcpy(&flat_vertex, (const uint8_t *)d.bytes + 16, 4);
         memcpy(rts, (const uint8_t *)d.bytes + 20, 8);
      }
      uint32_t fm = 0;
      if (v3)
         memcpy(&fm, (const uint8_t *)d.bytes + 28, 4);
      replay_fast_math = fm != 0;
      const size_t hdr = v3 ? 32 : v2 ? 28 : 16;
      struct blob_reader br;
      blob_reader_init(&br, (const uint8_t *)d.bytes + hdr, d.length - hdr);
      void *mem_ctx = ralloc_context(NULL);
      nir_shader *nir = nir_deserialize(mem_ctx, &kk_nir_options, &br);
      if (!nir || br.overrun) {
         printf("%s status=bad-nir\n", base);
         stats[0]++;
         ralloc_free(mem_ctx);
         return;
      }
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (!v3 && getenv("KKAIR_REPLAY_FAST_MATH") && atoi(getenv("KKAIR_REPLAY_FAST_MATH")) == 1)
         replay_fast_math = replay_sim_fast_math(nir);
      if (replay_fast_math)
         fprintf(stderr, "fast_math %s\n", base);
      /* HMMA layout forwarding as kk_shader.c runs it after the dump
       * (KKAIR_REPLAY_NOHMMAFWD=1: off, refused on NIR that is already
       * split, e.g. a KKAIR_REPLAY_DUMP of a forwarded replay;
       * KKAIR_REPLAY_HMMA_INLINE_MAX: the inline threshold) */
      /* KKAIR_REPLAY_PRINT=1: the NIR as loaded, on stderr */
      if (getenv("KKAIR_REPLAY_PRINT"))
         nir_print_shader(nir, stderr);
      if (getenv("KKAIR_REPLAY_VARY")) {
         replay_vary(path, base, nir, wa, flat_vertex, rts, stats, mem_ctx);
         ralloc_free(mem_ctx);
         return;
      }
      bool presplit;
      replay_hmma_hw = replay_scan_hmma(nir, &presplit);
      if (presplit && getenv("KKAIR_REPLAY_NOHMMAFWD")) {
         printf("%s status=harness-unsupported why=\"HMMA already split: no unsplit baseline\"\n", base);
         stats[2]++;
         refused++;
         ralloc_free(mem_ctx);
         return;
      }
      if (!getenv("KKAIR_REPLAY_NOHMMAFWD")) {
         struct msl_hmma_fwd_stats fs;
         const char *im = getenv("KKAIR_REPLAY_HMMA_INLINE_MAX");
         if (msl_nir_forward_hmma(nir, im ? (unsigned)atoi(im) : MSL_HMMA_INLINE_MAX, &fs))
            fprintf(stderr,
                    "kkair hmmafwd: %s sites=%u core=%s convA=%u convB=%u forwarded=%u reused=%u const=%u "
                    "left a=%u b=%u core=%u (two-tile calls %u) d=%u\n",
                    base, fs.sites, fs.inline_core ? "inline" : "outlined", fs.converted[0], fs.converted[1],
                    fs.forwarded, fs.reused, fs.consts, fs.left[0], fs.left[1], fs.left[2], fs.left[4], fs.left[3]);
      }
      if (getenv("KKAIR_REPLAY_TIME")) {
         time_shader(base, nir, wa, mem_ctx);
         ralloc_free(mem_ctx);
         return;
      }
      if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT) {
         replay_gfx(base, nir, wa, flat_vertex, rts, stats, mem_ctx);
         ralloc_free(mem_ctx);
         return;
      }
      if (nir->info.stage == MESA_SHADER_MESH || nir->info.stage == MESA_SHADER_TASK) {
         replay_mesh(base, nir, wa, stats, mem_ctx);
         ralloc_free(mem_ctx);
         return;
      }
      if (nir->info.stage != MESA_SHADER_COMPUTE) {
         printf("%s status=skip-stage\n", base);
         ralloc_free(mem_ctx);
         return;
      }

      /* Plain emission first: the shader as KK sees it */
      struct nir_to_air_options ao = {.disabled_workarounds = wa, .os_major = 27,
                                      .fast_math = replay_fast_math, .outline = replay_outline};
      if (@available(macOS 27.0, *)) {
      } else {
         ao.os_major = 26;
      }
      struct nir_to_air_result ar;
      nir_shader *plain = nir_shader_clone(mem_ctx, nir);
      if (!nir_to_air(plain, &ao, &ar)) {
         printf("%s status=declined reason=\"%s\" detail=\"%s\"\n", base, ar.reason, ar.detail);
         stats[1]++;
         ralloc_free(mem_ctx);
         return;
      }
      /* KKAIR_REPLAY_PLAIN=<prefix>: the shader as KK builds it (not
       * sanitized), <prefix>.msl and <prefix>.metallib, for offline replays */
      if (getenv("KKAIR_REPLAY_PLAIN")) {
         nir_shader *pm = nir_shader_clone(mem_ctx, nir);
         msl_finalize_nir(pm);
         nir_shader_gather_info(pm, nir_shader_get_entrypoint(pm));
         struct nir_to_msl_options pmo = {.disabled_workarounds = wa};
         char *pmsl = nir_to_msl(pm, &pmo);
         char p[1024];
         snprintf(p, sizeof(p), "%s.msl", getenv("KKAIR_REPLAY_PLAIN"));
         write_artifact(p, pmsl ? pmsl : "", pmsl ? strlen(pmsl) : 0);
         snprintf(p, sizeof(p), "%s.metallib", getenv("KKAIR_REPLAY_PLAIN"));
         write_artifact(p, ar.metallib, ar.size);
         ralloc_free(pmsl);
      }
      free(ar.metallib);

      struct san s = {0};
      {
         const unsigned threads = MAX2(nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                                          nir->info.workgroup_size[2], 1);
         dev_window = 1u << 20;
         while (dev_window * threads * 2 > HALF)
            dev_window >>= 1;
         if (dev_window < 256) {
            printf("%s status=harness-unsupported why=\"workgroup too large\"\n", base);
            stats[2]++;
            ralloc_free(mem_ctx);
            return;
         }
      }
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, sanitize_intrin, nir_metadata_control_flow, &s);
      NIR_PASS(_, nir, nir_shader_tex_pass, sanitize_tex, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_alu_pass, sanitize_alu, nir_metadata_control_flow, NULL);
      cap_loops(nir);
      /* After cap_loops: its vars-to-SSA can add undefs */
      sanitize_undef(nir);
      trace_on = getenv("KKAIR_REPLAY_TRACE") != NULL;
      if (trace_on && !trace_blocks(nir)) {
         printf("%s status=harness-unsupported why=\"workgroup too large to trace\"\n", base);
         stats[2]++;
         ralloc_free(mem_ctx);
         return;
      }
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (s.unsupported) {
         printf("%s status=harness-unsupported why=\"%s\"\n", base, s.unsupported);
         stats[2]++;
         ralloc_free(mem_ctx);
         return;
      }
      for (unsigned i = 0; i < s.nkinds; i++) {
         if (s.kinds[i].dim == GLSL_SAMPLER_DIM_MS ||
             s.kinds[i].dim == GLSL_SAMPLER_DIM_SUBPASS || s.kinds[i].dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
            printf("%s status=harness-unsupported why=\"texture dim %d\"\n", base, s.kinds[i].dim);
            stats[2]++;
            ralloc_free(mem_ctx);
            return;
         }
      }

      /* KKAIR_REPLAY_DUMP=<dir>: the sanitized NIR, in the dump format
       * (KKNIR3, so a rerun keeps the fast math choice; HMMA already split
       * unless KKAIR_REPLAY_NOHMMAFWD) */
      const char *dumpdir = getenv("KKAIR_REPLAY_DUMP");
      if (dumpdir) {
         static const uint8_t no_rts[8] = {4, 4, 4, 4, 4, 4, 4, 4};
         struct blob b;
         blob_init(&b);
         blob_write_bytes(&b, "KKNIR3\0\0", 8);
         blob_write_uint64(&b, wa);
         blob_write_uint32(&b, 0);
         blob_write_bytes(&b, no_rts, 8);
         blob_write_uint32(&b, replay_fast_math);
         nir_serialize(&b, nir, false);
         char p[1024];
         snprintf(p, sizeof(p), "%s/%s", dumpdir, base);
         FILE *f = fopen(p, "wb");
         if (f) {
            fwrite(b.data, 1, b.size, f);
            fclose(f);
         }
         blob_finish(&b);
      }
      nir_shader *an = nir_shader_clone(mem_ctx, nir);
      if (!nir_to_air(an, &ao, &ar)) {
         printf("%s status=declined-after-sanitize reason=\"%s\" detail=\"%s\"\n", base, ar.reason,
                ar.detail);
         stats[2]++;
         ralloc_free(mem_ctx);
         return;
      }
      /* KKAIR_REPLAY_NORUN=1: emission only (no Metal, no GPU) */
      if (getenv("KKAIR_REPLAY_NORUN")) {
         printf("%s status=emitted\n", base);
         free(ar.metallib);
         ralloc_free(mem_ctx);
         return;
      }
      nir_shader *mn = nir_shader_clone(mem_ctx, nir);
      msl_finalize_nir(mn);
      nir_shader_gather_info(mn, nir_shader_get_entrypoint(mn));
      struct nir_to_msl_options mo = {.disabled_workarounds = wa};
      char *msl = nir_to_msl(mn, &mo);

      unsigned wg[3] = {nir->info.workgroup_size[0], nir->info.workgroup_size[1],
                        nir->info.workgroup_size[2]};
      unsigned threads = wg[0] * wg[1] * wg[2];

      NSError *e = nil;
      MTLCompileOptions *opts = [MTLCompileOptions new];
      opts.languageVersion = ao.os_major >= 27 ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
      opts.mathMode = replay_fast_math ? MTLMathModeRelaxed : MTLMathModeFast;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
      opts.preserveInvariance = !replay_fast_math;
      MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
      ld.source = [NSString stringWithUTF8String:msl];
      ld.options = opts;
      id<MTLLibrary> mlib = [comp newLibraryWithDescriptor:ld error:&e];
      if (!mlib) {
         printf("%s status=msl-fail err=\"%s\"\n", base, e.localizedDescription.UTF8String);
         stats[3]++;
         free(ar.metallib);
         ralloc_free(mem_ctx);
         return;
      }
      /* KKAIR_REPLAY_SAVE / KKAIR_REPLAY_AIRFILE as for graphics (an old
       * build's AIR against this build's MSL) */
      if (getenv("KKAIR_REPLAY_SAVE")) {
         char p[1024];
         snprintf(p, sizeof(p), "%s.msl", getenv("KKAIR_REPLAY_SAVE"));
         write_artifact(p, msl, strlen(msl));
         snprintf(p, sizeof(p), "%s.metallib", getenv("KKAIR_REPLAY_SAVE"));
         write_artifact(p, ar.metallib, ar.size);
      }
      if (getenv("KKAIR_REPLAY_AIRFILE")) {
         NSData *fd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:getenv("KKAIR_REPLAY_AIRFILE")]];
         if (!fd) {
            printf("%s status=harness-unsupported why=\"cannot read KKAIR_REPLAY_AIRFILE\"\n", base);
            stats[2]++;
            refused++;
            free(ar.metallib);
            ralloc_free(mem_ctx);
            return;
         }
         free(ar.metallib);
         ar.size = fd.length;
         ar.metallib = malloc(ar.size);
         memcpy(ar.metallib, fd.bytes, ar.size);
      }
      dispatch_data_t dd = dispatch_data_create(ar.metallib, ar.size, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
      id<MTLLibrary> alib = [dev newLibraryWithData:dd error:&e];
      if (!alib) {
         printf("%s status=AIR-LIB-FAIL err=\"%s\"\n", base, e.localizedDescription.UTF8String);
         stats[4]++;
         ralloc_free(mem_ctx);
         return;
      }
      NSString *perr = nil;
      id<MTLComputePipelineState> pm = pso_of(mlib, threads, &perr);
      if (!pm) {
         printf("%s status=msl-fail err=\"%s\"\n", base, perr.UTF8String);
         stats[3]++;
         ralloc_free(mem_ctx);
         return;
      }
      id<MTLComputePipelineState> pa = pso_of(alib, threads, &perr);
      if (!pa) {
         printf("%s status=AIR-PSO-FAIL err=\"%s\"\n", base, perr.UTF8String);
         stats[4]++;
         ralloc_free(mem_ctx);
         return;
      }

      /* full: two whole workgroups (device memory per invocation, shared
       * memory and subgroups as written); solo: one invocation. Bytes two
       * runs of the same build disagree on (threadgroup-memory races,
       * uninitialized threadgroup memory) are left out and counted. Any
       * other difference is a mismatch. */
      size_t racy[2] = {0}, diff[2] = {0}, total[2] = {0}, first_diff = SIZE_MAX;
      struct texset texs = {0};
      /* HMMA on simdgroup matrices: no solo run (one lane is outside the
       * all-lanes contract; its shuffles read inactive lanes) */
      const int modes = replay_hmma_hw ? 1 : 2;
      for (int mode = 0; mode < modes; mode++) {
         for (int seed = 0; seed < 2; seed++) {
            NSMutableData *m1 = [NSMutableData data], *m2 = [NSMutableData data];
            NSMutableData *a1 = [NSMutableData data], *a2 = [NSMutableData data];
            const char *why = NULL;
            if (!run_once(pm, &s, &texs, seed, threads, wg, mode, m1, &why) ||
                !run_once(pm, &s, &texs, seed, threads, wg, mode, m2, &why)) {
               printf("%s status=msl-run-fail why=\"%s\"\n", base, why);
               stats[3]++;
               ralloc_free(mem_ctx);
               return;
            }
            if (!run_once(pa, &s, &texs, seed, threads, wg, mode, a1, &why) ||
                !run_once(pa, &s, &texs, seed, threads, wg, mode, a2, &why)) {
               printf("%s status=AIR-RUN-FAIL why=\"%s\"\n", base, why);
               stats[4]++;
               ralloc_free(mem_ctx);
               return;
            }
            const uint8_t *pm1 = m1.bytes, *pm2 = m2.bytes, *pa1 = a1.bytes, *pa2 = a2.bytes;
            size_t n = m1.length;
            const unsigned nwin = 2 * threads;
            unsigned *wdiff = calloc(nwin, sizeof(unsigned));
            total[mode] += n - (MEM_SIZE - TEX_TABLE);
            for (size_t i = 0; i < n; i++) {
               /* The texture table holds this run's resource IDs (out of
                * the shader's reach) */
               if (i >= TEX_TABLE && i < MEM_SIZE)
                  continue;
               if (pm1[i] != pm2[i] || pa1[i] != pa2[i]) {
                  racy[mode]++;
                  continue;
               }
               if (pm1[i] != pa1[i]) {
                  if (first_diff == SIZE_MAX)
                     first_diff = i + ((size_t)seed << 40) + ((size_t)mode << 44);
                  if (verbose && diff[mode] < 24 && !(i & 3))
                     printf("   diff mode %d seed %d @%zx msl %08x air %08x\n", mode, seed, i,
                            *(const uint32_t *)(pm1 + i), *(const uint32_t *)(pa1 + i));
                  diff[mode]++;
                  if (i >= HALF && i < 2 * HALF && (i - HALF) / dev_window < nwin)
                     wdiff[(i - HALF) / dev_window]++;
               }
            }
            if (verbose && trace_on && memcmp(pm1 + TRACE, pa1 + TRACE, trace_inv))
               trace_print(pm1, pa1, 0);
            if (verbose && trace_on) {
               unsigned shown = 0;
               for (unsigned w = 0; w < nwin && shown < 3; w++) {
                  if (wdiff[w]) {
                     trace_print(pm1, pa1, w);
                     shown++;
                  }
               }
            }
            if (verbose) {
               unsigned nw = 0;
               printf("   windows mode %d seed %d (window %u):", mode, seed, dev_window);
               for (unsigned w = 0; w < nwin; w++) {
                  if (wdiff[w] && nw++ < 48)
                     printf(" %u:%u", w, wdiff[w]);
               }
               printf(" (%u windows)\n", nw);
            }
         }
      }
      if (diff[1] || diff[0]) {
         printf("%s status=MISMATCH full_diff=%zu full_racy=%zu solo_diff=%zu solo_racy=%zu first=%zx\n",
                base, diff[0], racy[0], diff[1], racy[1], first_diff);
         stats[5]++;
      } else if (racy[0]) {
         printf("%s status=match-racy full_diff=%zu full_racy=%zu solo_compared=%zu\n", base, diff[0],
                racy[0], total[1]);
         stats[7]++;
      } else {
         printf("%s status=match compared_bytes=%zu%s\n", base, total[0] + total[1],
                replay_hmma_hw ? " solo=skipped-hmma" : "");
         stats[6]++;
      }
      fflush(stdout);
      ralloc_free(mem_ctx);
   }
}

int
main(int argc, char **argv)
{
   @autoreleasepool {
      dev = MTLCreateSystemDefaultDevice();
      NSError *e = nil;
      comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
      glsl_type_singleton_init_or_ref();
      replay_outline = !getenv("KKAIR_REPLAY_OUTLINE") || atoi(getenv("KKAIR_REPLAY_OUTLINE")) != 0;
      /* bad, declined, harness, msl, AIR fail, mismatch, match, match-racy,
       * emitted only */
      unsigned stats[9] = {0};
      unsigned inputs = 0;
      for (int i = 1; i < argc; i++) {
         if (!strcmp(argv[i], "-v")) {
            verbose = true;
            continue;
         }
         replay(argv[i], stats);
         inputs++;
      }
      printf("kkair_replay: inputs=%u match=%u match-racy=%u MISMATCH=%u declined=%u AIR-fail=%u msl-fail=%u "
             "harness=%u bad=%u emitted-only=%u\n",
             inputs, stats[6], stats[7], stats[5], stats[1], stats[4], stats[3], stats[2], stats[0], stats[8]);
      /* Success only when something ran and nothing failed to build or run
       * (or was refused: KKAIR_REPLAY_NOHMMAFWD on split NIR, an artifact
       * not written, an AIRFILE not read) */
      return !inputs || stats[0] || stats[3] || stats[4] || stats[5] || refused ? 1 : 0;
   }
}
