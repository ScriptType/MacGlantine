/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/string_buffer.h"
#include "nir.h"
#include "nir_to_msl.h"

struct io_slot_info {
   nir_alu_type type;
   uint32_t interpolation;
   unsigned num_components;
   bool centroid;
   bool sample;
   bool uses_interpolant;
   /* Fragment input a mesh shader writes per primitive */
   bool per_primitive;
};

/* Vertex or primitive a mesh shader writes in one block, see
 * msl_gather_mesh_groups() */
struct msl_mesh_group {
   unsigned number;
   bool per_primitive;
   bool has_indices;
   nir_def *index;
   nir_block *block;
   uint32_t offset;
   nir_intrinsic_instr *last;
};

struct nir_to_msl_ctx {
   FILE *output;
   struct hash_table *types;
   nir_shader *shader;
   struct _mesa_string_buffer *text;
   uint64_t disabled_workarounds;
   enum msl_flat_vertex flat_vertex;
   bool uses_per_draw_data;
   /* Mesh shader reads the task payload */
   bool uses_task_payload;
   /* nir_intrinsic_hmma_f16_kk variants used: bit 0 K=8, bit 1 K=16, of the
    * software form; bits 2 and 3 of the simdgroup matrix form; bit 4: the
    * zz_hmma pieces, bits 5/6 their noinline core K=8/16, 7/8 the inline one,
    * 9/10 the two-tile one */
   unsigned hmma_variants;
   /* Mesh shader writes its vertices / primitives straight to the Metal mesh
    * instead of staging them, see msl_gather_mesh_groups() */
   bool mesh_fuse_vertices;
   bool mesh_fuse_primitives;
   unsigned mesh_vertex_groups;
   unsigned mesh_primitive_groups;
   /* store_per_{vertex,primitive}_output -> struct msl_mesh_group */
   struct hash_table *mesh_groups;
   nir_src *mesh_clip_z;
   unsigned short indentlevel;
   struct io_slot_info inputs_info[NUM_TOTAL_VARYING_SLOTS];
   struct io_slot_info outputs_info[NUM_TOTAL_VARYING_SLOTS];
};

#define P_IND(ctx, ...)                                                        \
   do {                                                                        \
      for (unsigned i = 0; i < (ctx)->indentlevel; i++)                        \
         _mesa_string_buffer_append((ctx)->text, "    ");                      \
      _mesa_string_buffer_printf((ctx)->text, __VA_ARGS__);                    \
   } while (0);

#define P(ctx, ...) _mesa_string_buffer_printf((ctx)->text, __VA_ARGS__);

#define P_INDENT(ctx)                                                          \
   do {                                                                        \
      for (unsigned i = 0; i < (ctx)->indentlevel; i++)                        \
         _mesa_string_buffer_append((ctx)->text, "    ");                      \
   } while (0)

/* Perform type inference. The returned value is a
 * map from nir_def* to base type.*/

struct hash_table *msl_infer_types(nir_shader *shader);

const char *msl_type_for_def(struct hash_table *types, nir_def *def);

const char *msl_uint_type(uint8_t bit_size, uint8_t num_components);

const char *msl_type_for_src(struct hash_table *types, nir_src *src);

const char *msl_bitcast_for_src(struct hash_table *types, nir_src *src);

void msl_src_as_const(struct nir_to_msl_ctx *ctx, nir_src *src);

void msl_emit_io_blocks(struct nir_to_msl_ctx *ctx, nir_shader *shader);

void msl_emit_output_var(struct nir_to_msl_ctx *ctx, nir_shader *shader);

void msl_gather_io_info(struct nir_to_msl_ctx *ctx,
                        struct io_slot_info *info_array_input,
                        struct io_slot_info *info_array_output);

void msl_input_name(struct nir_to_msl_ctx *ctx, unsigned location,
                    unsigned component);

void msl_output_name(struct nir_to_msl_ctx *ctx, unsigned location,
                     unsigned component, bool from_input);

uint32_t msl_input_num_components(struct nir_to_msl_ctx *ctx,
                                  uint32_t location);

uint32_t msl_output_num_components(struct nir_to_msl_ctx *ctx,
                                   uint32_t location);

/* Whether a mesh shader output slot is a member of the Metal vertex or
 * primitive struct. Clip/cull distances are not, point size only in a mesh
 * of points (Metal rejects it for lines and triangles). */
bool msl_mesh_output_is_member(nir_shader *shader, unsigned location);

/* Indices per primitive of a mesh shader's output topology: 1 points, 2
 * lines, 3 triangles */
unsigned msl_mesh_prim_verts(const nir_shader *shader);

/* The Metal topology name of a mesh shader: point, line or triangle */
const char *msl_mesh_topology(const nir_shader *shader);

/* A mesh of points whose shader writes no point size: the vertices get 1.0 */
bool msl_mesh_default_point_size(const nir_shader *shader);

/* Name of a mesh shader output slot in the vertex or primitive struct */
void msl_mesh_output_name(struct nir_to_msl_ctx *ctx, unsigned location);

bool msl_src_is_float(struct nir_to_msl_ctx *ctx, nir_src *src);
/* Whether nir_to_msl writes src as a float (constants: as a float literal,
 * NaNs as NAN); nir_to_air mirrors it */
bool msl_types_src_is_float(struct hash_table *types, nir_src *src);
bool msl_def_is_texture(struct nir_to_msl_ctx *ctx, nir_def *def);

void msl_nir_lower_subgroups(nir_shader *nir);

bool msl_nir_lower_algebraic_late(nir_shader *shader);
