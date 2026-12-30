/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "nir.h"

#define MSL_MAX_SAMPLERS 4096

enum pipe_format;
struct vk_input_attachment_location_state;
struct vk_color_attachment_location_state;

/* Vertex of the primitive a fragment shader reads its flat user inputs from.
 * Anything but MSL_FLAT_VERTEX_FIRST reads them as per-vertex values
 * (vertex_value<T>, MSL 4 section 2.19) instead of [[flat]]. */
enum msl_flat_vertex {
   MSL_FLAT_VERTEX_FIRST = 0,
   MSL_FLAT_VERTEX_SECOND,
   MSL_FLAT_VERTEX_THIRD,
};

struct nir_to_msl_options {
   void *mem_ctx;
   uint64_t disabled_workarounds;
   enum msl_flat_vertex flat_vertex;

   /* Required to correctly declare fragment outputs. Shader may contain
    * shrinked writes which can lead to writting less components than the ones
    * the render target has. This leads to an incorrect calculation of the
    * component count for the render target formats. */
   uint8_t rts_component_count[MAX_DRAW_BUFFERS];
};

/* Assumes nir_shader_gather_info has been called beforehand. */
char *nir_to_msl(nir_shader *shader, struct nir_to_msl_options *options);

/* can_remove_var for nir_remove_dead_variables after IO lowering: keeps an
 * invariant position output, nir_to_msl declares it [[position, invariant]]
 * from the variable. */
bool msl_can_remove_io_var(nir_variable *var, void *data);

/* Call this after all API-specific lowerings. It will bring the NIR out of SSA
 * at the end */
bool msl_optimize_nir(struct nir_shader *nir);

/* msl_optimize_nir in two steps: every optimization and lowering, leaving the
 * shader in SSA (the input of nir_to_air), then the way out of SSA that
 * nir_to_msl needs */
void msl_optimize_nir_ssa(struct nir_shader *nir);
void msl_finalize_nir(struct nir_shader *nir);

/* Call this before all API-speicific lowerings, it will */
void msl_preprocess_nir(struct nir_shader *nir);

/* Call this before all API-specific lowerings. It will pre-process with
 * instruction workarounds based on the disabled workarounds bitmask. */
void msl_preprocess_nir_workarounds(struct nir_shader *nir,
                                    uint64_t disabled_workarounds);

enum msl_tex_access_flag {
   MSL_ACCESS_SAMPLE = 0,
   MSL_ACCESS_READ,
   MSL_ACCESS_WRITE,
   MSL_ACCESS_READ_WRITE,
};

static inline enum msl_tex_access_flag
msl_convert_access_flag(enum gl_access_qualifier qual)
{
   enum gl_access_qualifier readwrite =
      (ACCESS_NON_WRITEABLE | ACCESS_NON_READABLE);
   if ((qual & readwrite) == readwrite)
      return MSL_ACCESS_READ_WRITE;
   if (qual & ACCESS_NON_WRITEABLE)
      return MSL_ACCESS_READ;
   if (qual & ACCESS_NON_READABLE)
      return MSL_ACCESS_WRITE;
   return MSL_ACCESS_READ_WRITE;
}

bool msl_nir_fs_force_output_signedness(
   nir_shader *nir, enum pipe_format render_target_formats[MAX_DRAW_BUFFERS]);

bool msl_nir_vs_remove_point_size_write(nir_builder *b,
                                        nir_intrinsic_instr *intrin,
                                        void *data);

bool msl_nir_fs_remove_depth_write(nir_shader *s);

/* Needs to be called before msl_lower_texture since it will generate texture
 * loads for depth/stencil and multisample. */
void msl_nir_lower_input_attachments(
   nir_shader *nir, const struct vk_input_attachment_location_state *ial,
   const struct vk_color_attachment_location_state *cal);
bool msl_lower_textures(nir_shader *s, bool lower_lod_bias);

bool msl_lower_robustness2_images(nir_shader *s);

bool msl_lower_static_sample_mask(nir_shader *nir, uint32_t sample_mask);
bool msl_disable_triangle_merge(nir_shader *nir);
bool msl_ensure_depth_write(nir_shader *nir);
bool msl_ensure_vertex_position_output(nir_shader *nir);
bool msl_ensure_vertex_point_size_output(nir_shader *nir);
bool msl_nir_fs_io_types(nir_shader *nir);
bool msl_nir_vs_io_types(nir_shader *nir);
bool msl_nir_fake_guard_for_discards(struct nir_shader *nir);
bool msl_nir_lower_sample_shading(nir_shader *nir);
void msl_nir_lower_clip_cull_distance(nir_shader *nir,
                                      unsigned num_cull_distances);
bool msl_nir_lower_instance_id(nir_shader *nir);
bool msl_nir_lower_vs_disabled_depth_clamp_clip(nir_shader *nir);
bool msl_nir_lower_fs_combined_depth_clamp_clip(nir_shader *nir);
bool msl_nir_lower_multisample_alpha(nir_shader *s, bool alpha_to_coverage,
                                     bool alpha_to_one);

bool msl_gather_uses_per_draw_data(nir_shader *nir);

/* The root table's attribute fetch words and their "per instance" bit
 * (kk_cmd_buffer.h, kk_nir_lower_vbo.h; kk_shader.c asserts they agree) */
#define MSL_ROOT_ATTRIB_FETCH       520u
#define MSL_ATTRIB_FETCH_INSTANCED  (1u << 25)

/* What can make a vertex shader's user varyings (VARn: bit or index n) differ
 * between the vertices of one instance, see msl_nir_flat_vary.c */
struct msl_flat_vary {
   /* Attribute slots: VARn differs only if one of them steps per vertex */
   uint32_t attribs[32];
   /* VARn differs whatever the attributes do */
   uint32_t per_vertex;
   uint32_t written;
   /* False: nothing above counts, unknown says why */
   bool known;
   const char *unknown;
};
/* nir: a vertex shader after msl_optimize_nir_ssa. Only reads it. */
void msl_nir_gather_flat_vary(nir_shader *nir, struct msl_flat_vary *vary);

/* Whether intr of a fragment shader reads a flat input: none, the user
 * varying in *vars (a bit), or one that cannot be named */
enum msl_flat_input {
   MSL_FLAT_INPUT_NONE,
   MSL_FLAT_INPUT_VAR,
   MSL_FLAT_INPUT_UNKNOWN,
};
enum msl_flat_input msl_nir_flat_input(nir_intrinsic_instr *intr,
                                       uint32_t *vars);

bool msl_nir_lower_hmma_calls(nir_shader *nir);

/* msl_nir_forward_hmma: counts of one run. sites: calls split; converted:
 * A/C and B conversions made; forwarded: A/C taken from a D conversion's
 * matrix; reused: conversions shared; consts: constant operands; left:
 * a, b, core (D tiles) and d pieces after dead code elimination, and the
 * two-tile calls among the cores */
struct msl_hmma_fwd_stats {
   unsigned sites, converted[2], forwarded, reused, consts, left[5];
   bool inline_core;
};
/* Calls per shader up to which the core is inlined (kk_shader.c). 0: never.
 * OoT's 11 matrix shaders, cold AIR build (emit + library + PSO) over the
 * unsplit helper: shared function +552 ms in sum (+3 % .. +20 % each),
 * inline +1819 ms (up to +109 % on a 144-call shader); the NDSR upscaler
 * (176 calls) runs 0.490 ms shared vs 0.471 inline (1.283 unsplit). */
#define MSL_HMMA_INLINE_MAX 0
bool msl_nir_forward_hmma(nir_shader *nir, unsigned inline_max,
                          struct msl_hmma_fwd_stats *stats);

/* The HMMA self-test kernel "main_entrypoint" (ralloc'ed MSL), see
 * nir_to_msl.c; words per lane in and out, and where the outputs start */
#define MSL_HMMA_PROBE_GROUPS   32
#define MSL_HMMA_PROBE_IN       8
#define MSL_HMMA_PROBE_OUT      14
#define MSL_HMMA_PROBE_OUT_BASE (MSL_HMMA_PROBE_GROUPS * 32 * MSL_HMMA_PROBE_IN)
char *msl_hmma_probe_source(void);

bool msl_nir_lower_mesh(nir_shader *nir, bool clip_halfz);

static const nir_shader_compiler_options kk_nir_options = {
   .has_fsub = true,
   .has_isub = true,
   .float_mul_add16 = nir_float_muladd_support_has_ffma,
   .float_mul_add32 = nir_float_muladd_support_has_ffma,
   .lower_extract_word = true,
   .lower_extract_byte = true,
   .lower_insert_word = true,
   .lower_insert_byte = true,
   .lower_fmod = true,
   .discard_is_demote = true,
   .lower_device_index_to_zero = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_4x16 = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_split = true,
   .lower_unpack_half_2x16 = true,
   .has_cs_global_id = true,
   .lower_fquantize2f16 = true,
   .lower_scmp = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = true,
   .has_uclz = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   /* Metal does not support double. */
   .lower_doubles_options = (nir_lower_doubles_options)(~0),
   .lower_int64_options = nir_lower_ufind_msb64 | nir_lower_subgroup_shuffle64,
   .io_options = nir_io_mediump_is_32bit | nir_io_non_interpolated_as_uint,
};
