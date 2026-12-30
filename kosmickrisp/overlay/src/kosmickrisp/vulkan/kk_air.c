/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_air.h"
#include "kk_diag.h"

#include "kk_device.h"

#include "kk_physical_device.h"
#include "kk_shader.h"
#include "kk_stats.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_compiler.h"
#include "kosmickrisp/compiler/nir_to_air.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#include "kosmickrisp/clc/kk_precompiled_shader.h"
#include "libkk_shaders.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_serialize.h"

#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "c11/threads.h"
#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"

#include <errno.h>
#include <inttypes.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

/* --- fallback accounting --- */

static simple_mtx_t kk_air_log_lock = SIMPLE_MTX_INITIALIZER;
static struct hash_table *kk_air_reasons;

/* Logs the first shader of every reason; later ones are not logged */
static void
kk_air_log_once(const char *kind, const char *reason, const char *detail,
                uint64_t hash)
{
#ifdef KK_DIAG
   kk_diag_air(kind, reason, detail, hash);
#endif
   char key[160];
   snprintf(key, sizeof(key), "%s:%s:%s", kind, reason, detail ? detail : "");
   simple_mtx_lock(&kk_air_log_lock);
   if (kk_air_reasons == NULL)
      kk_air_reasons = _mesa_string_hash_table_create(NULL);
   if (_mesa_hash_table_search(kk_air_reasons, key) == NULL) {
      _mesa_hash_table_insert(kk_air_reasons, ralloc_strdup(kk_air_reasons, key), NULL);
      fprintf(stderr, "kkair: %s reason=\"%s\" detail=\"%s\" kkhash=%016" PRIx64
              " (first; later ones of this reason are not logged)\n",
              kind, reason, detail ? detail : "", hash);
   }
   simple_mtx_unlock(&kk_air_log_lock);
}

void
kk_air_note_reject(const char *what, uint64_t hash)
{
   struct kk_pipe_log *log = kk_pipe_log();
   if (log)
      log->air_fallbacks++;
   kk_air_log_once("rejected", what, "", hash);
}

void
kk_air_emit(struct kk_physical_device *pdev, nir_shader *nir,
            const struct nir_to_msl_options *mopts, bool fast_math,
            struct msl_compile_data *data, uint64_t hash)
{
   bool on;
   switch (nir->info.stage) {
   case MESA_SHADER_COMPUTE: on = pdev->air_compute; break;
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_FRAGMENT: on = pdev->air_graphics; break;
   case MESA_SHADER_TASK:
   case MESA_SHADER_MESH: on = pdev->air_mesh; break;
   default: on = false; break;
   }
   if (!on)
      return;

   struct nir_to_air_options opts = {
      .disabled_workarounds = mopts->disabled_workarounds,
      .os_major = pdev->air_os_major,
      .nonce = kk_nonce(),
      .flat_vertex = mopts->flat_vertex,
      .fast_math = fast_math,
      .outline = pdev->air_outline,
      .stub = pdev->pso_halves,
      .no_hmma = !pdev->hmma_air,
   };
   memcpy(opts.rts_component_count, mopts->rts_component_count,
          sizeof(opts.rts_component_count));
   struct nir_to_air_result res;
   /* Timed only for the pipeline log */
   struct kk_pipe_log *log = kk_pipe_log();
   const uint64_t t0 = log ? os_time_get_nano() : 0;
   const bool ok = nir_to_air(nir, &opts, &res);
   if (log)
      log->air_emit_us += (os_time_get_nano() - t0) / 1000;

   if (!ok) {
      if (log)
         log->air_fallbacks++;
      kk_air_log_once("declined", res.reason, res.detail, hash);
      return;
   }
   if (res.size > UINT32_MAX) {
      free(res.metallib);
      free(res.stub);
      return;
   }
   free(data->air);
   free(data->air_stub);
   data->air = res.metallib;
   data->air_size = res.size;
   data->air_stub = res.stub_size <= UINT32_MAX ? res.stub : NULL;
   data->air_stub_size = data->air_stub ? res.stub_size : 0;
   if (res.stub && !data->air_stub)
      free(res.stub);
}

void *
kk_air_precompiled(struct kk_device *dev, const void *nir_data, uint32_t nir_size,
                   uint32_t threads, unsigned index)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct blob_reader br;
   blob_reader_init(&br, nir_data, nir_size);
   nir_shader *nir = nir_deserialize(NULL, &kk_nir_options, &br);
   if (nir == NULL || br.overrun) {
      ralloc_free(nir);
      kk_air_log_once("declined", "libkk nir", "", index);
      return NULL;
   }
   struct nir_to_air_options opts = {
      /* As kk_clc's MSL: every workaround but 19 */
      .disabled_workarounds = BITFIELD64_BIT(19),
      .os_major = pdev->air_os_major,
      .nonce = kk_nonce(),
   };
   struct nir_to_air_result res;
   const bool ok = nir_to_air(nir, &opts, &res);
   ralloc_free(nir);
   if (!ok) {
      kk_air_log_once("declined", res.reason, res.detail, index);
      return NULL;
   }
   if (kk_device_air_is_rejected(dev, res.metallib, res.size)) {
      free(res.metallib);
      return NULL;
   }
   /* Keyed and stored like any AIR library, so pipeline state recipes can
    * name it */
   mtl_compile_interrupted_reset();
   mtl_library *library = kk_device_get_air_library(dev, res.metallib, res.size);
   if (library == NULL) {
      kk_device_air_mark_rejected(dev, res.metallib, res.size);
      free(res.metallib);
      kk_air_note_reject("libkk library", index);
      return NULL;
   }
   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, "main_entrypoint");
   mtl_compute_pipeline_state *pipeline =
      mtl_new_compute_pipeline_state(dev->mtl_compiler_handle, function, threads);
   mtl_release(function);
   mtl_release(library);
   if (pipeline == NULL) {
      if (!mtl_compile_interrupted() && !mtl_compile_timed_out())
         kk_device_air_mark_rejected(dev, res.metallib, res.size);
      kk_air_note_reject("libkk pipeline state", index);
   }
   free(res.metallib);
   return pipeline;
}

/* --- startup self-test --- */

/* One workgroup of 64 threads over 64 input floats: fp math in default and
 * precise forms, a data-dependent loop, a branch, threadgroup memory with a
 * barrier, a device atomic, a subgroup reduction and conversions. Writes
 * three output words per thread and one atomic counter. */
static nir_shader *
kk_air_self_test_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &kk_nir_options, "kk_air_self_test");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
   nir_def *base = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_u2u64(&b, nir_imul_imm(&b, idx, 4));
   nir_def *x = nir_load_global(&b, 1, 32, nir_iadd(&b, base, off), .align_mul = 4);

   nir_variable *fv = nir_local_variable_create(b.impl, glsl_float_type(), "f");
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, fv, nir_fadd_imm(&b, nir_fmul(&b, x, x), 1.5), 1);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_def *n = nir_iand_imm(&b, idx, 7);
   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, i, n));
      nir_def *f = nir_load_var(&b, fv);
      nir_def *s = nir_fsqrt(&b, nir_fabs(&b, f));
      nir_store_var(&b, fv, nir_ffma(&b, f, nir_imm_float(&b, 0.5f), s), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);
   nir_push_if(&b, nir_i2b(&b, nir_iand_imm(&b, idx, 1)));
   nir_store_var(&b, fv, nir_fneg(&b, nir_load_var(&b, fv)), 1);
   nir_pop_if(&b, NULL);
   nir_def *f = nir_load_var(&b, fv);

   nir_store_shared(&b, f, nir_imul_imm(&b, idx, 4), .align_mul = 4);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   nir_def *y = nir_load_shared(&b, 1, 32,
                                nir_imul_imm(&b, nir_iand_imm(&b, nir_iadd_imm(&b, idx, 1), 63), 4),
                                .align_mul = 4);
   nir_def *sum = nir_reduce(&b, idx, .reduction_op = nir_op_iadd);
   /* Shift counts past the width (Metal takes them modulo the width) */
   nir_def *o0 = nir_ixor(&b, nir_fadd(&b, f, y),
                          nir_ishl(&b, sum, nir_iadd_imm(&b, idx, 7)));
   nir_def *o1 = nir_f2i32(&b, nir_ffloor(&b, nir_fmul(&b, nir_i2f32(&b, idx), x)));
   nir_def *o2 = nir_bcsel(&b, nir_flt(&b, f, y), nir_fmin(&b, f, y), nir_fsin(&b, x));

   /* A bindless 2D texture (resource ID at root + 8) sampled at an explicit
    * lod through sampler 0 of the sampler table */
   nir_def *th = nir_load_texture_handle_kk(&b, 1, 64, nir_iadd_imm(&b, root, 8),
                                            .dest_type = nir_type_float32,
                                            .image_dim = GLSL_SAMPLER_DIM_2D,
                                            .image_array = false);
   /* Index 0, as a runtime value (a constant index has no MSL type) */
   nir_def *sh = nir_load_sampler_handle_kk(&b, nir_u2u16(&b, nir_ushr_imm(&b, idx, 31)));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_vec2(&b, nir_fmul_imm(&b, x, 0.07f), nir_fmul_imm(&b, f, 0.03f)));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, th);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sh);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *out = nir_iadd_imm(&b, base, 16384);
   nir_store_global(&b, &tex->def, nir_iadd(&b, nir_iadd_imm(&b, out, 8192), nir_u2u64(&b, nir_imul_imm(&b, idx, 16))),
                    .align_mul = 16);
   nir_store_global(&b, o0, nir_iadd(&b, out, off), .align_mul = 4);
   nir_store_global(&b, o1, nir_iadd(&b, nir_iadd_imm(&b, out, 1024), off), .align_mul = 4);
   nir_store_global(&b, o2, nir_iadd(&b, nir_iadd_imm(&b, out, 2048), off), .align_mul = 4);
   nir_global_atomic(&b, 32, nir_iadd_imm(&b, out, 4096), nir_imm_int(&b, 3),
                     .atomic_op = nir_atomic_op_iadd);
   return b.shader;
}

/* Bumped when the self-test (kernel or checks) changes: passes of an older
 * test are not reused */
#define KK_AIR_SELF_TEST_REV 2

/* The graphics self-test: a vertex + fragment pair with a vertex-pulled position, a
 * smooth vec4 and a flat uint varying, frag coord, coarse and fine
 * derivatives, a conditional discard and a helper-lane query */
static void
kk_air_self_test_gfx_nir(nir_shader **vs_out, nir_shader **fs_out)
{
   /* Vertex shader: position from the vertex buffer (root word 0 points
    * at it, 16 bytes per vertex), a smooth vec4 and a flat uint varying */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &kk_nir_options,
                                                  "kk_air_self_test_vs");
   b.shader->info.io_lowered = true;
   nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
   nir_def *base = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *p = nir_load_global(&b, 4, 32,
                                nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, vid, 16))),
                                .align_mul = 16);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, p, zero, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_def *v0 = nir_vec4(&b, nir_fmul_imm(&b, nir_channel(&b, p, 0), 3.0f),
                          nir_fadd_imm(&b, nir_channel(&b, p, 1), 1.0f),
                          nir_fsin(&b, nir_fmul_imm(&b, nir_channel(&b, p, 0), 5.0f)),
                          nir_u2f32(&b, vid));
   nir_store_output(&b, v0, zero, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, nir_imul_imm(&b, nir_iadd_imm(&b, vid, 3), 7), zero,
                    .src_type = nir_type_uint32, .io_semantics.location = VARYING_SLOT_VAR1);
   *vs_out = b.shader;

   /* Fragment shader: interpolated and flat input, frag coord,
    * derivatives, a conditional discard, a helper lane query */
   b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &kk_nir_options, "kk_air_self_test_fs");
   b.shader->info.io_lowered = true;
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *in0 = nir_load_interpolated_input(&b, 4, 32, bary, zero = nir_imm_int(&b, 0),
                                              .dest_type = nir_type_float32,
                                              .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *in1 = nir_load_input(&b, 1, 32, zero, .dest_type = nir_type_uint32,
                                 .io_semantics.location = VARYING_SLOT_VAR1);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, in0, 0), *y = nir_channel(&b, in0, 1);
   nir_def *d = nir_fadd(&b, nir_ddx(&b, x), nir_ddy_fine(&b, y));
   nir_demote_if(&b, nir_flt(&b, nir_fmul(&b, nir_channel(&b, fc, 0), nir_channel(&b, in0, 2)),
                             nir_imm_float(&b, -3.0f)));
   nir_def *h = nir_b2f32(&b, nir_is_helper_invocation(&b, 1));
   nir_def *col = nir_vec4(&b, nir_fadd(&b, x, d), nir_fadd(&b, y, h),
                           nir_fmul_imm(&b, nir_channel(&b, fc, 0), 0.125f),
                           nir_fadd(&b, nir_u2f32(&b, in1), nir_channel(&b, in0, 3)));
   nir_store_output(&b, col, zero, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   *fs_out = b.shader;
}

/* Bumped when the graphics self-test (shaders or checks) changes */
#define KK_AIR_GFX_SELF_TEST_REV 1

/* Object + mesh pair for the mesh self-test (kept identical to kk_air.c): the
 * object shader writes the payload and launches one mesh threadgroup; the
 * mesh shader (32 threads) emits a 4x4 vertex grid over the target as 18
 * triangles with the varyings the graphics self-test's fragment shader
 * reads (smooth vec4 VAR0, flat uint VAR1), a payload word mixed in, and a
 * per-primitive varying. Already lowered by msl_nir_lower_mesh. */
static void
kk_air_self_test_mesh_nir(nir_shader **ts_out, nir_shader **ms_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TASK, &kk_nir_options,
                                                  "kk_air_self_test_ts");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = 16;
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ult_imm(&b, lid, 4));
   nir_store_task_payload(&b, nir_iadd_imm(&b, nir_imul_imm(&b, lid, 3), 1), nir_imul_imm(&b, lid, 4),
                          .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_task_payload);
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1));
   msl_nir_lower_mesh(b.shader, false);
   *ts_out = b.shader;

   b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &kk_nir_options, "kk_air_self_test_ms");
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = 16;
   b.shader->info.mesh.max_vertices_out = 16;
   b.shader->info.mesh.max_primitives_out = 18;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   nir_def *z = nir_imm_int(&b, 0);
   lid = nir_load_local_invocation_index(&b);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 16), nir_imm_int(&b, 18), nir_undef(&b, 1, 32));
   nir_def *pw = nir_load_task_payload(&b, 1, 32, nir_imul_imm(&b, nir_iand_imm(&b, lid, 3), 4), .align_mul = 4);
   nir_push_if(&b, nir_ult_imm(&b, lid, 16));
   {
      nir_def *gx = nir_u2f32(&b, nir_iand_imm(&b, lid, 3)), *gy = nir_u2f32(&b, nir_ushr_imm(&b, lid, 2));
      nir_def *pos[4] = {nir_fadd_imm(&b, nir_fmul_imm(&b, gx, 2.0f / 3.0f), -1.0f),
                         nir_fadd_imm(&b, nir_fmul_imm(&b, gy, 2.0f / 3.0f), -1.0f), nir_imm_float(&b, 0.5f),
                         nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; c++)
         nir_store_per_vertex_output(&b, pos[c], lid, z, .component = c, .src_type = nir_type_float32,
                                     .io_semantics.location = VARYING_SLOT_POS);
      nir_def *v0[4] = {nir_fsin(&b, nir_fmul_imm(&b, gx, 1.3f)), nir_fmul(&b, gy, nir_u2f32(&b, pw)),
                        nir_fadd(&b, gx, gy), nir_imm_float(&b, 0.25f)};
      for (unsigned c = 0; c < 4; c++)
         nir_store_per_vertex_output(&b, v0[c], lid, z, .component = c, .src_type = nir_type_float32,
                                     .io_semantics.location = VARYING_SLOT_VAR0);
      nir_store_per_vertex_output(&b, nir_iadd(&b, nir_imul_imm(&b, lid, 7), pw), lid, z,
                                  .src_type = nir_type_uint32, .io_semantics.location = VARYING_SLOT_VAR1);
   }
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ult_imm(&b, lid, 18));
   {
      /* quad q = lid / 2 of the 3x3 quads, two triangles each */
      nir_def *q = nir_ushr_imm(&b, lid, 1), *odd = nir_iand_imm(&b, lid, 1);
      nir_def *base = nir_iadd(&b, nir_imul_imm(&b, nir_udiv_imm(&b, q, 3), 4), nir_umod_imm(&b, q, 3));
      nir_def *i0 = nir_iadd(&b, base, odd);
      nir_def *i1 = nir_iadd(&b, base, nir_bcsel(&b, nir_ieq_imm(&b, odd, 0), nir_imm_int(&b, 1), nir_imm_int(&b, 5)));
      nir_def *i2 = nir_iadd_imm(&b, base, 4);
      nir_def *ix[3] = {i0, i1, i2};
      for (unsigned c = 0; c < 3; c++)
         nir_store_per_primitive_output(&b, ix[c], lid, z, .component = c, .src_type = nir_type_uint32,
                                        .io_semantics.location = VARYING_SLOT_PRIMITIVE_INDICES);
      nir_store_per_primitive_output(&b, nir_imul_imm(&b, lid, 3), lid, z, .src_type = nir_type_uint32,
                                     .io_semantics.location = VARYING_SLOT_VAR2);
   }
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.per_primitive_outputs =
      BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_INDICES) | BITFIELD64_BIT(VARYING_SLOT_VAR2);
   msl_nir_lower_mesh(b.shader, false);
   *ms_out = b.shader;
}

/* Bumped when the mesh self-test (shaders or checks) changes */
#define KK_AIR_MESH_SELF_TEST_REV 1

/* kk_shader.c's modify_nir_info, for the self-test's MSL */
static void
kk_air_self_test_msl_info(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir->info.inputs_read = 0;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
   }
}

/* The graphics self-test: the pair as AIR and as MSL, rendered both ways.
 * Remembered like the compute test (marker), 0 when it passed. */
static int
kk_air_gfx_self_test(struct kk_physical_device *pdev, uint64_t wa, char *why,
                     size_t why_size)
{
   nir_shader *nir[2];
   kk_air_self_test_gfx_nir(&nir[0], &nir[1]);
   struct nir_to_air_result res[2] = {0};
   char *msl[2] = {NULL, NULL};
   int r = 0;
   for (unsigned i = 0; i < 2 && r == 0; i++) {
      msl_optimize_nir_ssa(nir[i]);
      nir_shader_gather_info(nir[i], nir_shader_get_entrypoint(nir[i]));
      struct nir_to_air_options opts = {
         .disabled_workarounds = wa,
         .os_major = pdev->air_os_major,
      };
      struct nir_to_msl_options mopts = {.disabled_workarounds = wa};
      for (unsigned c = 0; c < 8; c++)
         opts.rts_component_count[c] = mopts.rts_component_count[c] = 4;
      if (!nir_to_air(nir[i], &opts, &res[i])) {
         snprintf(why, why_size, "emitter: %s %s", res[i].reason, res[i].detail);
         r = -1;
         break;
      }
      msl_finalize_nir(nir[i]);
      kk_air_self_test_msl_info(nir[i]);
      msl[i] = nir_to_msl(nir[i], &mopts);
   }
   if (r == 0) {
      /* Consumes the metallibs */
      r = mtl_air_render_self_test(pdev->mtl_dev_handle, res[0].metallib, res[0].size, msl[0],
                                   res[1].metallib, res[1].size, msl[1],
                                   pdev->info.msl_version, why, why_size);
   } else {
      free(res[0].metallib);
      free(res[1].metallib);
   }
   for (unsigned i = 0; i < 2; i++) {
      ralloc_free(msl[i]);
      ralloc_free(nir[i]);
   }
   return r;
}

/* The mesh self-test: the object + mesh pair as AIR and as MSL, each with
 * the graphics self-test's fragment shader as MSL, drawn both ways; 0 when
 * it passed */
static int
kk_air_mesh_self_test(struct kk_physical_device *pdev, uint64_t wa, char *why,
                      size_t why_size)
{
   nir_shader *nir[3], *vs;
   kk_air_self_test_mesh_nir(&nir[0], &nir[1]);
   kk_air_self_test_gfx_nir(&vs, &nir[2]);
   ralloc_free(vs);
   struct nir_to_air_result res[2] = {0};
   char *msl[3] = {NULL, NULL, NULL};
   int r = 0;
   for (unsigned i = 0; i < 3 && r == 0; i++) {
      msl_optimize_nir_ssa(nir[i]);
      nir_shader_gather_info(nir[i], nir_shader_get_entrypoint(nir[i]));
      struct nir_to_air_options opts = {
         .disabled_workarounds = wa,
         .os_major = pdev->air_os_major,
      };
      struct nir_to_msl_options mopts = {.disabled_workarounds = wa};
      for (unsigned c = 0; c < 8; c++)
         opts.rts_component_count[c] = mopts.rts_component_count[c] = 4;
      if (i < 2 && !nir_to_air(nir[i], &opts, &res[i])) {
         snprintf(why, why_size, "emitter: %s %s", res[i].reason, res[i].detail);
         r = -1;
         break;
      }
      msl_finalize_nir(nir[i]);
      kk_air_self_test_msl_info(nir[i]);
      msl[i] = nir_to_msl(nir[i], &mopts);
   }
   if (r == 0) {
      /* Consumes the metallibs */
      r = mtl_air_mesh_self_test(pdev->mtl_dev_handle, res[0].metallib, res[0].size, msl[0],
                                 res[1].metallib, res[1].size, msl[1], msl[2],
                                 pdev->info.msl_version, why, why_size);
   } else {
      free(res[0].metallib);
      free(res[1].metallib);
   }
   for (unsigned i = 0; i < 3; i++) {
      ralloc_free(msl[i]);
      ralloc_free(nir[i]);
   }
   return r;
}

/* A regular file named name in this OS / Metal / GPU's kk_metal dir */
static bool
kk_air_marker_ok(struct kk_physical_device *pdev, const char *name, char **path)
{
   *path = kk_metal_cache_file(pdev->mtl_dev_handle, name);
   struct stat st;
   return *path && lstat(*path, &st) == 0 && S_ISREG(st.st_mode);
}

static void
kk_air_marker_write(const char *path)
{
   if (path) {
      int fd = open(path, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
      if (fd >= 0)
         close(fd);
   }
}

/* The compute self-test (or its marker): sets pdev->air_compute */
static void
kk_air_init_compute(struct kk_physical_device *pdev, const uint8_t *build_sha)
{

   /* The workarounds change the emitted code: the test runs with the ones
    * the shaders get */
   const uint64_t wa = pdev->settings.disabled_workarounds | BITFIELD64_BIT(19);

   /* A pass is remembered per OS build, Metal version and GPU (the
    * kk_metal dir), driver build, emitter version, test revision and
    * workarounds: later processes skip the test. An OS, Metal or driver
    * update tests again. The name starts with a dot, outside the PSO
    * namespace names of that dir, and only a regular file counts. */
   const uint8_t *sha = build_sha;
   char name[128];
   snprintf(name, sizeof(name),
            ".air-selftest-ok-%02x%02x%02x%02x%02x%02x%02x%02x-v%u-t%u-wa%016" PRIx64, sha[0],
            sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], NIR_TO_AIR_VERSION,
            KK_AIR_SELF_TEST_REV, wa);
   char *marker = kk_metal_cache_file(pdev->mtl_dev_handle, name);
   struct stat st;
   if (marker && lstat(marker, &st) == 0 && S_ISREG(st.st_mode)) {
      pdev->air_compute = true;
      ralloc_free(marker);
      return;
   }

   nir_shader *nir = kk_air_self_test_nir();
   msl_optimize_nir_ssa(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct nir_to_air_options opts = {
      .disabled_workarounds = wa,
      .os_major = pdev->air_os_major,
   };
   struct nir_to_air_result res;
   const bool ok = nir_to_air(nir, &opts, &res);

   char *msl = NULL;
   if (ok) {
      msl_finalize_nir(nir);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      struct nir_to_msl_options mopts = {
         .disabled_workarounds = opts.disabled_workarounds,
      };
      msl = nir_to_msl(nir, &mopts);
   }

   if (!ok) {
      fprintf(stderr, "kkair: self-test FAILED (emitter: %s %s), AIR off\n", res.reason,
              res.detail);
      snprintf(pdev->self_test_note, sizeof(pdev->self_test_note), "compute: %s", res.reason);
   } else {
      char why[256] = "";
      /* Consumes res.metallib */
      /* 64 threads; the atomic at output + 4096 (word 5120) adds 3 each */
      int r = mtl_air_self_test(pdev->mtl_dev_handle, res.metallib, res.size, msl,
                                pdev->info.msl_version, 64, (16384 + 4096) / 4, true, 64 * 3, why,
                                sizeof(why));
      /* KK's own libkk_write_u32 (root + 0: address, root + 8: value) */
      if (r == 0) {
         const uint8_t *bin = (const uint8_t *)libkk_AppleSilicon[LIBKK_WRITE_U32];
         const char *kmsl = (const char *)bin + sizeof(struct kk_precompiled_info);
         const uint8_t *p = (const uint8_t *)kmsl + strlen(kmsl) + 1;
         uint32_t n;
         memcpy(&n, p, 4);
         struct blob_reader br;
         blob_reader_init(&br, p + 4, n);
         nir_shader *k = nir_deserialize(NULL, &kk_nir_options, &br);
         struct nir_to_air_options kopts = {
            .disabled_workarounds = BITFIELD64_BIT(19),
            .os_major = pdev->air_os_major,
         };
         struct nir_to_air_result kres;
         if (k == NULL || !nir_to_air(k, &kopts, &kres)) {
            r = -1;
            snprintf(why, sizeof(why), "libkk_write_u32 not emitted");
         } else {
            /* Writes the value at root + 8 to word 0 */
            r = mtl_air_self_test(pdev->mtl_dev_handle, kres.metallib, kres.size, kmsl,
                                  pdev->info.msl_version, 1, 0, false, 0, why, sizeof(why));
         }
         ralloc_free(k);
      }
      if (r == 0) {
         pdev->air_compute = true;
         if (marker) {
            int fd = open(marker, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
            if (fd >= 0)
               close(fd);
         }
      } else {
         fprintf(stderr, "kkair: self-test FAILED (%s), AIR off\n", why);
         snprintf(pdev->self_test_note, sizeof(pdev->self_test_note), "compute: %s", why);
      }
   }
   ralloc_free(msl);
   ralloc_free(nir);
   ralloc_free(marker);
}

void
kk_air_init(struct kk_physical_device *pdev, const uint8_t *build_sha)
{
   pdev->air_compute = false;
   pdev->air_graphics = false;
   pdev->air_mesh = false;
   pdev->mesh_parent = debug_get_bool_option("MESA_KK_MESH_PARENT", false);
   pdev->air_os_major = pdev->info.msl_version >= MTL_LANGUAGE_VERSION_4_1 ? 27 : 26;
   pdev->air_outline = debug_get_bool_option("MESA_KK_AIR_OUTLINE", true);
   pdev->air_lazy_msl = debug_get_bool_option("MESA_KK_AIR_LAZY_MSL", true);
   pdev->air_force_reject = debug_get_bool_option("MESA_KK_AIR_FORCE_REJECT", false);
   /* The halves compile on the recorder's plain compiler */
   pdev->pso_halves = debug_get_bool_option("MESA_KK_PSO_HALVES", true) &&
                      debug_get_bool_option("MESA_KK_PSO_RECORDER", true);

   /* Every stage (compute, vertex, fragment, mesh, object) when this build
    * has the emitter, each group once its self-test passed */
   if (!nir_to_air_available())
      return;

   kk_air_init_compute(pdev, build_sha);
   if (!pdev->air_compute)
      return;

   /* Vertex and fragment shaders: their own test and marker */
   const uint64_t wa = pdev->settings.disabled_workarounds | BITFIELD64_BIT(19);
   const uint8_t *sha = build_sha;
   char name[128];
   snprintf(name, sizeof(name),
            ".air-gfx-selftest-ok-%02x%02x%02x%02x%02x%02x%02x%02x-v%u-t%u-wa%016" PRIx64,
            sha[0], sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], NIR_TO_AIR_VERSION,
            KK_AIR_GFX_SELF_TEST_REV, wa);
   char *marker = NULL;
   if (kk_air_marker_ok(pdev, name, &marker)) {
      pdev->air_graphics = true;
   } else {
      char why[256] = "";
      if (kk_air_gfx_self_test(pdev, wa, why, sizeof(why)) == 0) {
         pdev->air_graphics = true;
         kk_air_marker_write(marker);
      } else {
         fprintf(stderr, "kkair: graphics self-test FAILED (%s), vertex and fragment shaders "
                         "via MSL\n",
                 why);
         snprintf(pdev->self_test_note, sizeof(pdev->self_test_note), "graphics: %s", why);
      }
   }
   ralloc_free(marker);
   if (!pdev->air_graphics)
      return;

   /* Mesh and object shaders: their own test and marker */
   snprintf(name, sizeof(name),
            ".air-mesh-selftest-ok-%02x%02x%02x%02x%02x%02x%02x%02x-v%u-t%u-wa%016" PRIx64,
            sha[0], sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], NIR_TO_AIR_VERSION,
            KK_AIR_MESH_SELF_TEST_REV, wa);
   marker = NULL;
   if (kk_air_marker_ok(pdev, name, &marker)) {
      pdev->air_mesh = true;
   } else {
      char why[256] = "";
      if (kk_air_mesh_self_test(pdev, wa, why, sizeof(why)) == 0) {
         pdev->air_mesh = true;
         kk_air_marker_write(marker);
      } else {
         fprintf(stderr, "kkair: mesh self-test FAILED (%s), mesh and object shaders via MSL\n",
                 why);
         snprintf(pdev->self_test_note, sizeof(pdev->self_test_note), "mesh: %s", why);
      }
   }
   ralloc_free(marker);
}

/* --- MESA_KK_NONCE --- */

static char kk_nonce_text[17];

static void
kk_nonce_init(void)
{
   const char *env = getenv("MESA_KK_NONCE");
   if (!env || !*env)
      return;
   blake3_hash h;
   _mesa_blake3_compute(env, strlen(env), h);
   for (unsigned i = 0; i < 8; i++)
      snprintf(kk_nonce_text + 2 * i, 3, "%02x", h[i]);
}

const char *
kk_nonce(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, kk_nonce_init);
   return kk_nonce_text[0] ? kk_nonce_text : NULL;
}

/* --- MESA_KK_DUMP_NIR --- */

struct kk_air_dump {
   struct blob blob;
};

static const char *kk_air_dump_path;

static void
kk_air_dump_init(void)
{
   const char *dir = debug_get_option("MESA_KK_DUMP_NIR", NULL);
   if (dir && *dir) {
      mkdir(dir, 0755);
      kk_air_dump_path = dir;
   }
}

static const char *
kk_air_dump_dir(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, kk_air_dump_init);
   return kk_air_dump_path;
}

void *
kk_air_dump_begin(nir_shader *nir, const struct nir_to_msl_options *mopts,
                  bool fast_math)
{
   /* Stage 1 corpus: compute shaders (MESA_KK_DUMP_NIR_ALL=1: every stage) */
   if (!kk_air_dump_dir() ||
       (nir->info.stage != MESA_SHADER_COMPUTE &&
        !debug_get_bool_option("MESA_KK_DUMP_NIR_ALL", false)))
      return NULL;
   struct kk_air_dump *d = calloc(1, sizeof(*d));
   if (!d)
      return NULL;
   blob_init(&d->blob);
   /* Header: "KKNIR3", the workarounds the emitters used, the flat vertex,
    * the color output component counts (graphics stages) and whether the
    * shader got fast math (library relaxed, no invariance) */
   blob_write_bytes(&d->blob, "KKNIR3\0\0", 8);
   blob_write_uint64(&d->blob, mopts->disabled_workarounds);
   blob_write_uint32(&d->blob, mopts->flat_vertex);
   blob_write_bytes(&d->blob, mopts->rts_component_count, 8);
   blob_write_uint32(&d->blob, fast_math);
   nir_serialize(&d->blob, nir, false);
   return d;
}

static bool
kk_air_write_file(const char *path, const void *data, size_t size)
{
   char tmp[PATH_MAX];
   snprintf(tmp, sizeof(tmp), "%s.tmp%d", path, getpid());
   int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
   if (fd < 0)
      return false;
   bool ok = write(fd, data, size) == (ssize_t)size;
   ok = close(fd) == 0 && ok;
   ok = ok && rename(tmp, path) == 0;
   if (!ok)
      unlink(tmp);
   return ok;
}

void
kk_air_dump_end(void *dump, const char *msl, uint64_t hash, const char *stage)
{
   struct kk_air_dump *d = dump;
   if (!d)
      return;
   const char *dir = kk_air_dump_dir();
   if (!d->blob.out_of_memory && dir) {
      /* Shaders without a cache key (hash 0) are told apart by a counter */
      static uint32_t seq;
      char path[PATH_MAX];
      const uint32_t n = p_atomic_inc_return(&seq);
      snprintf(path, sizeof(path), "%s/%016" PRIx64 "-%s-%u.nir", dir, hash, stage, n);
      kk_air_write_file(path, d->blob.data, d->blob.size);
      snprintf(path, sizeof(path), "%s/%016" PRIx64 "-%s-%u.msl", dir, hash, stage, n);
      kk_air_write_file(path, msl, strlen(msl));
   }
   blob_finish(&d->blob);
   free(d);
}
