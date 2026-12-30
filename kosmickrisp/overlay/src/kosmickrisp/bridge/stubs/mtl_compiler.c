/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_compiler.h"

#include "mtl_format.h"

#include "util/mesa-blake3.h"

#include <stdlib.h>
#include <string.h>

/* Compiler */
mtl_compiler *
mtl_new_compiler(mtl_device *device, mtl_pso_cache *cache)
{
   return NULL;
}

/* Library */
mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns)
{
   return NULL;
}

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point)
{
   return NULL;
}

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   return NULL;
}

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor(void)
{
   return NULL;
}

void
mtl_render_pipeline_descriptor_set_vertex_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(
   mtl_render_pipeline_descriptor *descriptor,
   enum mtl_primitive_topology_class topology_class)
{
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   enum mtl_pixel_format format)
{
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count)
{
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(
   mtl_render_pipeline_descriptor *descriptor, bool enabled)
{
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t count)
{
}

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler,
                        mtl_render_pass_descriptor *descriptor)
{
   return NULL;
}

void
mtl_render_pipeline_descriptor_set_color_attachment_unspecialized(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index)
{
}

mtl_render_pipeline_state *
mtl_new_mesh_render_pipeline_specialized(
   mtl_compiler *compiler, mtl_render_pipeline_state *parent,
   const enum mtl_pixel_format *formats, const uint8_t *write_masks,
   uint32_t count, uint32_t sample_count)
{
   return NULL;
}

/* Library binaries */
void
mtl_get_library_binary_id(mtl_device *device, char *buffer, size_t size)
{
   if (size)
      buffer[0] = '\0';
}

void *
mtl_library_serialize(mtl_library *library, size_t *size)
{
   return NULL;
}

void
mtl_library_key(const char *src, enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns,
                uint8_t key[32])
{
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, src, strlen(src));
   _mesa_blake3_update(&ctx, &msl_version, sizeof(msl_version));
   _mesa_blake3_update(&ctx, &math_mode, sizeof(math_mode));
   _mesa_blake3_update(&ctx, &math_fp_fns, sizeof(math_fp_fns));
   const bool preserve_invariance = true;
   _mesa_blake3_update(&ctx, &preserve_invariance,
                       sizeof(preserve_invariance));
   _mesa_blake3_final(&ctx, key);
}

void
mtl_library_set_key(mtl_library *library, const uint8_t key[32],
                    bool binary_cached)
{
}

void
mtl_pso_cache_compact(const struct mtl_pso_compact_info *info, bool exiting)
{
}

PUBLIC void
kk_stop_compaction(void)
{
}

void
mtl_library_binary_queued(mtl_library *library, mtl_pso_cache *cache)
{
}

void
mtl_pso_cache_set_binary_check(mtl_library_binary_check check, void *ctx)
{
}

mtl_library *
mtl_new_library_with_data(mtl_device *device, void *data, size_t size)
{
   free(data);
   return NULL;
}

mtl_pso_cache *
mtl_pso_cache_acquire(mtl_device *device, const char *dir, unsigned interval_s)
{
   return NULL;
}

mtl_pso_cache *
mtl_pso_cache_ref(mtl_pso_cache *cache)
{
   return cache;
}

bool
mtl_pso_cache_in_dir(mtl_pso_cache *cache, const char *dir)
{
   return false;
}

void
mtl_pso_cache_flush(mtl_pso_cache *cache)
{
}

void
mtl_pso_cache_release(mtl_pso_cache *cache)
{
}

void
mtl_pso_cache_set_warm_up(bool warm_up)
{
}

void
mtl_remove_stale_cache_files(const char *dir)
{
}

bool
mtl_compile_interrupted(void)
{
   return false;
}

void
mtl_compile_interrupted_reset(void)
{
}

bool
mtl_compile_timed_out(void)
{
   return false;
}

void
mtl_compile_note(bool interrupted, bool timed_out)
{
}

void
mtl_compile_set_stop_mark(const uint64_t *mark)
{
}

const uint64_t *
mtl_compile_stop_mark(void)
{
   return NULL;
}
