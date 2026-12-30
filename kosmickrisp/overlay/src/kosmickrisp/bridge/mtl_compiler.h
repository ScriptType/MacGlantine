/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_COMPILER_H
#define MTL_COMPILER_H 1

#include "mtl_types.h"

#include "util/macros.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>

/* Bridge enums */
enum mtl_pixel_format;

/* Process-wide cache of pipeline state binaries for one archive directory
 * (mtl_pso_cache_acquire) */
typedef struct mtl_pso_cache mtl_pso_cache;

/* Compiler; it records into cache (NULL: none) */
mtl_compiler *mtl_new_compiler(mtl_device *device, mtl_pso_cache *cache);

/* Library. Library compiles and pipeline state compiles (not archive hits)
 * share a process-wide compile admission limit, MESA_KK_COMPILE_SLOTS
 * (default from memory size and core count, 0: no limit). */
mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns);
mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point);

/* BLAKE3 of the MSL and the compile options of mtl_new_library: names a
 * library in pipeline state recipes and keys the library binary cache */
void mtl_library_key(const char *src, enum mtl_language_version msl_version,
                     enum mtl_math_mode math_mode,
                     enum mtl_math_floating_point_functions math_fp_fns,
                     uint8_t key[32]);
/* Names a library (one loaded from a binary needs it) for recipes;
 * binary_cached: the library binary cache has it, so recipes need not keep
 * its MSL */
void mtl_library_set_key(mtl_library *library, const uint8_t key[32],
                         bool binary_cached);

/* The library binary cache queued the library's binary for an
 * asynchronous write: it keeps its MSL until the binary is confirmed
 * through the mtl_pso_cache_set_binary_check callback, else the MSL is
 * stored for recipes */
void mtl_library_binary_queued(mtl_library *library, mtl_pso_cache *cache);

/* Whether the binary of key is on disk (cheap: called per library) */
typedef bool (*mtl_library_binary_check)(void *ctx, const uint8_t *key);
/* Registers check (NULL: unregisters ctx's, waiting for a call in
 * progress, after a last confirmation: the caller lets its queued binary
 * writes finish first) */
void mtl_pso_cache_set_binary_check(mtl_library_binary_check check, void *ctx);

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup);

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *mtl_new_render_pipeline_descriptor(void);

void mtl_render_pipeline_descriptor_set_vertex_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader);

void mtl_render_pipeline_descriptor_set_fragment_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader);

/* MESA_KK_PSO_HALVES: stubs of the descriptor's vertex and fragment
 * functions (the same signatures, no code), or NULL for none. With them
 * and a pipeline state cache that has a plain compiler
 * (MESA_KK_PSO_RECORDER), mtl_new_render_pipeline compiles (vertex,
 * fragment stub) and (vertex stub, fragment) at the same time while at most
 * a quarter of the compile slots are in use, then the pipeline state
 * itself, which finds both stages compiled: it waits for the slower stage
 * instead of their sum. */
void mtl_render_pipeline_descriptor_set_stage_stubs(
   mtl_render_pipeline_descriptor *descriptor,
   mtl_function_descriptor *vertex_stub, mtl_function_descriptor *fragment_stub);

void mtl_render_pipeline_descriptor_set_input_primitive_topology(
   mtl_render_pipeline_descriptor *descriptor,
   enum mtl_primitive_topology_class topology_class);

void mtl_render_pipeline_descriptor_set_color_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   enum mtl_pixel_format format);

void mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count);

void mtl_render_pipeline_descriptor_set_rasterization_enabled(
   mtl_render_pipeline_descriptor *descriptor, bool enabled);

void mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t count);

/* Mesh render pipeline descriptor. Shares the color attachment, sample count
 * and render pipeline creation entry points of the render pipeline descriptor
 * through the setters below. */
mtl_render_pipeline_descriptor *mtl_new_mesh_render_pipeline_descriptor(void);

void mtl_mesh_render_pipeline_descriptor_set_shaders(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *object,
   mtl_function_descriptor *mesh, mtl_function_descriptor *fragment);

void mtl_mesh_render_pipeline_descriptor_set_threads(
   mtl_render_pipeline_descriptor *descriptor, uint32_t object_threads,
   uint32_t mesh_threads, uint32_t payload_length);

/* MESA_KK_MESH_PARENT: color attachment index of an unspecialized parent:
 * pixel format and write mask unspecialized, blending disabled. Children
 * (mtl_new_mesh_render_pipeline_specialized) fill both in. */
void mtl_render_pipeline_descriptor_set_color_attachment_unspecialized(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index);

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler,
                        mtl_render_pass_descriptor *descriptor);

/* Whether a library or pipeline state compile of this thread through the
 * bridge failed, since mtl_compile_interrupted_reset(), because
 * MTLCompilerService was lost under it (each is retried twice first): not
 * the shader's fault, so not to be remembered as a rejection */
bool mtl_compile_interrupted(void);
/* Whether a compile of this thread was given up at
 * MESA_KK_COMPILE_DEADLINE_S since mtl_compile_interrupted_reset() (which
 * resets this too): no fallback compile of the same pipeline should follow */
bool mtl_compile_timed_out(void);
void mtl_compile_interrupted_reset(void);
/* The stop mark of the pipelines this thread creates (kk_pipeline_stop_info),
 * NULL: they have none. Once it is set no compile of them starts, a running
 * one gets MTL_STOP_GRACE_S from then; both report mtl_compile_timed_out, so
 * nothing is remembered as rejected. */
void mtl_compile_set_stop_mark(const uint64_t *mark);
const uint64_t *mtl_compile_stop_mark(void);
/* Takes over what another thread's compile for this one ran into */
void mtl_compile_note(bool interrupted, bool timed_out);

/* A mesh render pipeline state specialized from an unspecialized parent
 * (newRenderPipelineStateBySpecialization, macOS 26): the color attachment
 * pixel formats (MTL_PIXEL_FORMAT_INVALID: no attachment) and Vulkan color
 * write masks (VK_COLOR_COMPONENT_*_BIT) of all MAX_DRAW_BUFFERS slots. No
 * compile and no archive: children are made again from the parent. NULL on
 * failure. */
mtl_render_pipeline_state *mtl_new_mesh_render_pipeline_specialized(
   mtl_compiler *compiler, mtl_render_pipeline_state *parent,
   const enum mtl_pixel_format *formats, const uint8_t *write_masks,
   uint32_t count, uint32_t sample_count);

/* Compiled library binaries, for a cache that skips the MSL frontend */

/* "<OS build>_<Metal.framework version>_<GPU architecture>": what a library
 * binary depends on besides the driver build. Empty when unknown. */
void mtl_get_library_binary_id(mtl_device *device, char *buffer, size_t size);

/* The library's binary (a metallib) in a malloc'ed buffer, or NULL when the
 * library cannot be serialized */
void *mtl_library_serialize(mtl_library *library, size_t *size);

/* Library from a metallib in a malloc'ed buffer, which this frees */
mtl_library *mtl_new_library_with_data(mtl_device *device, void *data,
                                       size_t size);

/* Direct AIR startup self-test: builds the kernel "main_entrypoint" from
 * an AIR metallib (malloc'ed, freed here) and from MSL, runs both with
 * `threads` threads in one threadgroup on identical memory (buffer(0) = a
 * root table whose first word is the address of a 64 KiB buffer of
 * deterministic floats) and compares the whole buffer afterwards. Each run
 * must complete without a GPU error and leave buffer word check_word at
 * its seed + add (check_add) or else changed. 0 when both builds work and
 * agree, -1 otherwise with why filled in. Metal 4 only, own compiler and
 * queue. */
int mtl_air_self_test(mtl_device *device, void *air, size_t air_size, const char *msl,
                      enum mtl_language_version msl_version, uint32_t threads,
                      uint32_t check_word, bool check_add, uint32_t add, char *why,
                      size_t why_size);

/* HMMA self-test (kk_hmma_probe.c): builds the kernel "main_entrypoint" from
 * MSL (air == NULL; buffer(0) = the data) or from an AIR metallib
 * (malloc'ed, freed here; buffer(0) = a root table whose first word is the
 * data's address), runs `groups` threadgroups of 32 threads on a copy of
 * `words`, which receives the data afterwards. 0 when it ran without a GPU
 * error, -1 otherwise with why filled in. Metal 4, own compiler and queue. */
int mtl_hmma_probe_run(mtl_device *device, const char *msl, void *air, size_t air_size,
                       enum mtl_language_version msl_version, uint32_t groups, uint32_t *words,
                       size_t nwords, char *why, size_t why_size);

/* Direct AIR graphics self-test: renders a vertex + fragment pair (both
 * functions "main_entrypoint") built from AIR metallibs (malloc'ed, freed
 * here) and from MSL into 16x16 RGBA32Float targets (buffer(0) = a root
 * table whose first word is the address of 12 float4 vertex positions, 4
 * triangles over the target). Both renders must complete without a GPU
 * error, cover some values and not all, and leave identical targets. 0 when
 * they do, -1 otherwise with why filled in. Metal 4, own compiler and
 * queue. */
int mtl_air_render_self_test(mtl_device *device, void *vs_air, size_t vs_air_size,
                             const char *vs_msl, void *fs_air, size_t fs_air_size,
                             const char *fs_msl, enum mtl_language_version msl_version,
                             char *why, size_t why_size);

/* Direct AIR mesh self-test: an object + mesh pair from AIR metallibs
 * (malloc'ed, freed here) and from MSL, each with the same MSL fragment
 * shader, drawn as one object threadgroup launching one mesh threadgroup (32
 * threads each, 16 bytes of payload) into 16x16 RGBA32Float targets. Both
 * draws must complete without a GPU error, cover something and leave
 * identical targets. 0 when they do, -1 otherwise with why filled in. */
int mtl_air_mesh_self_test(mtl_device *device, void *ts_air, size_t ts_air_size,
                           const char *ts_msl, void *ms_air, size_t ms_air_size,
                           const char *ms_msl, const char *fs_msl,
                           enum mtl_language_version msl_version, char *why, size_t why_size);

/* Removes stale temporary files of killed processes from dir */
void mtl_remove_stale_cache_files(const char *dir);

/* Process-wide cache of pipeline state binaries, one per dir (devices of
 * the same dir share it): on its first acquire every pso-*.mtl4archive in
 * dir is loaded, and compilers created with it record the pipeline states
 * they compile, written to a new archive in dir
 * every interval_s seconds, on mtl_pso_cache_flush and at exit, only while
 * no pipeline state compiles (flushes wait up to 5 s for that). With
 * MESA_KK_PSO_RECORDER (default on) pipeline states compile on a compiler
 * without serializer instead and are created a second time on the recording
 * one afterwards, in the background: no write then holds a compile off.
 * Pipeline
 * state creation looks in the loaded archives first and compiles a miss
 * with them as lookupArchives, which reuses the binaries of the stages
 * they hold. */
mtl_pso_cache *mtl_pso_cache_acquire(mtl_device *device, const char *dir,
                                     unsigned interval_s);
/* Another reference to cache (released with mtl_pso_cache_release) */
mtl_pso_cache *mtl_pso_cache_ref(mtl_pso_cache *cache);
/* Whether cache is the one of dir */
bool mtl_pso_cache_in_dir(mtl_pso_cache *cache, const char *dir);
void mtl_pso_cache_flush(mtl_pso_cache *cache);
/* Pipeline states this thread compiles while warm_up is set are not
 * recorded for the archive (MESA_KK_PSO_RECORDER; without it the recording
 * compiler records everything): an application that builds pipelines only
 * so the disk caches hold them (a shader precache) would otherwise have
 * the next archive write serialize thousands of states it may never use.
 * A later normal create of the same pipeline compiles and records it. */
void mtl_pso_cache_set_warm_up(bool warm_up);
/* Flushes and destroys the cache with the last reference */
void mtl_pso_cache_release(mtl_pso_cache *cache);

/* Library of a key from the library binary cache (a reference the caller
 * releases), NULL when it has none */
typedef mtl_library *(*mtl_library_resolver)(void *ctx, const uint8_t key[32]);

struct mtl_pso_compact_info {
   mtl_pso_cache *cache;
   mtl_device *device;
   /* The compiler recording into the cache */
   mtl_compiler *compiler;
   /* KK_WORKAROUND_11: no other compiler may be created */
   bool shared_compiler;
   mtl_library_resolver resolve;
   /* Passed to resolve; must stay valid until mtl_pso_cache_compact with
    * exiting returned */
   void *ctx;
};

/* Compaction of the archives into one generation, replayed from their
 * recipes, verified and committed before the archives it covers are
 * deleted. Without exiting (after the cache was acquired): allows one piece
 * on a background thread in a quiet period, when there are more than 8 small
 * or, some minutes after the start, 12 large archives; never with the
 * shared compiler. With exiting (before ctx goes away): stops a running one
 * of ctx, or lets it finish when it writes its archive. MESA_KK_COMPACT=0: never,
 * force: always (in the background right away), force-shared: always, and
 * through the shared compiler as on macOS 26, exit: only with exiting
 * (nothing while the application runs). */
void mtl_pso_cache_compact(const struct mtl_pso_compact_info *info,
                           bool exiting);

/* The application begins to quit (exported, called through dlsym): no
 * compaction starts any more, one that does not write yet stops */
PUBLIC void kk_stop_compaction(void);

#endif /* MTL_COMPILER_H */
