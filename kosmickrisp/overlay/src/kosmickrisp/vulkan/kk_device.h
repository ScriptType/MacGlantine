/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_DEVICE_H
#define KK_DEVICE_H 1

#include "kk_private.h"

#include "kk_query_table.h"
#include "kk_queue.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"
#include "libkk_shaders.h"

#include "util/u_dynarray.h"

#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct kk_bo;
struct kk_physical_device;
struct vk_pipeline_cache;

struct kk_residency_set {
   simple_mtx_t mutex;
   mtl_residency_set *handle;
   /* Allocations were added or removed since the last commit */
   bool dirty;

   /* Host-pointer imports (VK_EXT_external_memory_host). Making a NoCopy
    * buffer resident wires its whole range. requestResidency keeps that
    * wiring after the buffer is freed, a set only attached to the queue
    * releases it with the buffer. So imports get their own set, attached
    * to the queue like handle but never passed to requestResidency, and a
    * removal is committed at once, under mutex, so the buffer can go. */
   mtl_residency_set *host_imports;
   /* Imports were added since the last commit of host_imports */
   bool host_imports_dirty;
};

/* MTL4CommandAllocators are reset only once every command buffer recorded
 * from them has completed (see kk_cmd_allocator_retire). */
struct kk_cmd_allocators {
   mtx_t mutex;
   cnd_t cond;
   /* Commits whose completion handler has not run yet */
   uint32_t pending;
   /* struct kk_cmd_allocator *, reset and ready for a new command buffer */
   struct util_dynarray free;
};

struct mtl_sampler_packed {
   enum mtl_sampler_address_mode mode_u;
   enum mtl_sampler_address_mode mode_v;
   enum mtl_sampler_address_mode mode_w;
   enum mtl_sampler_border_color border_color;

   enum mtl_sampler_min_mag_filter min_filter;
   enum mtl_sampler_min_mag_filter mag_filter;
   enum mtl_sampler_mip_filter mip_filter;
   enum mtl_sampler_reduction_mode reduction_mode;

   enum mtl_compare_function compare_func;
   float lod_bias;
   float min_lod;
   float max_lod;
   uint32_t max_anisotropy;
   bool normalized_coordinates;
};

struct kk_rc_sampler {
   struct mtl_sampler_packed key;

   mtl_sampler *handle;

   /* Reference count for this hardware sampler, protected by the heap mutex */
   uint16_t refcount;

   /* Index of this hardware sampler in the hardware sampler heap */
   uint16_t index;
};

struct kk_sampler_heap {
   simple_mtx_t lock;

   struct kk_query_table table;

   /* Map of mtl_sampler_packed to kk_rc_sampler */
   struct hash_table *ht;
};

struct kk_precompiled_cache {
   struct kk_precompiled_shader shaders[LIBKK_NUM_PROGRAMS];
};

struct kk_library_cache {
   mtx_t lock;
   /* Broadcast when an in-flight compile finished, successfully or not */
   cnd_t compiled;

   /* Map of BLAKE3(MSL source, compile options) to kk_cached_library */
   struct hash_table *ht;

   /* Persistent library binaries (MESA_KK_BINCACHE=0 disables): libraries
    * compiled from MSL are stored as metallibs keyed on the library key and
    * binary_id, in disk_cache (owned, independent of the driver build,
    * when enabled) or otherwise as files in binary_dir. Empty binary_id:
    * disabled. */
   char binary_id[192];
   struct disk_cache *disk_cache;
   char *binary_dir;

   /* Direct AIR: keys of AIR libraries Metal rejected (library or pipeline
    * state), loaded from and appended to air_reject_path (in the kk_metal
    * dir of this OS, Metal and GPU), so later boots go straight to MSL */
   struct set *air_rejected;
   char *air_reject_path;
};

/* Upper bound of Metal compilers a device uses for pipeline compilation */
#define KK_MAX_COMPILERS 4

/* When a program that can fold gets its folded pipeline */
enum kk_fold_mode {
   KK_FOLD_MODE_COUNT = 0, /* in the background, by kk_fold_note_cut */
   KK_FOLD_MODE_NOW,       /* at its first draw, which waits */
   KK_FOLD_MODE_NEVER,
};

struct kk_device {
   struct vk_device vk;

   mtl_device *mtl_handle;
   mtl_compiler *mtl_compiler_handle;

   /* Compilers handed out round-robin by kk_device_get_compiler(). The first
    * one is always mtl_compiler_handle. Only with KK_WORKAROUND_11 disabled do
    * we create more than one, so that concurrent pipeline compiles do not
    * serialize on a single MTL4Compiler. */
   mtl_compiler *mtl_compilers[KK_MAX_COMPILERS];
   uint32_t mtl_compiler_count;
   uint32_t mtl_compiler_next;

   /* A reference to the pipeline state archive cache of its archive
    * directory (mtl_pso_cache_acquire), which its compilers record into */
   struct mtl_pso_cache *pso_cache;

   /* Dispatch table exposed to the user. Required since we need to record all
    * commands due to Metal limitations */
   struct vk_device_dispatch_table exposed_dispatch_table;

   struct kk_sampler_heap samplers;

   /* Null texture select: the zero dummy textures (kk_null_tex_index),
    * placed in null_tex_bo after their resource IDs, whose GPU address is
    * null_tex_ids */
   struct kk_bo *null_tex_bo;
   mtl_texture *null_tex[KK_NULL_TEX_COUNT];
   /* Nearest, clamp-to-edge, LOD 0 sampler for them; holding it keeps its
    * sampler table slot */
   struct kk_rc_sampler *null_sampler;
   uint64_t null_tex_ids;
   /* GPU address of KK_NULL_BUFFER_SIZE zero bytes after the null textures:
    * the base of null buffer descriptors (kk_buffer_addr_range) */
   uint64_t null_buffer_addr;
#ifdef KK_DIAG
   /* MESA_KK_DIAG_FLAT_CHECK counters, behind the null buffer */
   uint64_t diag_flat_counters;
#endif
   struct kk_query_table occlusion_queries;

   /* Track all heaps the user allocated so we can set them all as resident when
    * recording as required by Metal. */
   struct kk_residency_set residency_set;

   struct kk_cmd_allocators cmd_allocators;

   struct kk_precompiled_cache precompiled_cache;

   /* Metal libraries compiled from MSL, shared by all pipelines whose stages
    * produce identical MSL. */
   struct kk_library_cache library_cache;

   bool has_queue;
   struct kk_queue queue;

   /* Set (and never cleared) when the first sparse image is created: the
    * first encoder of every command buffer then waits for sparse texture
    * mapping updates (MTLStageResourceState) made on the queue; atomic. */
   bool sparse_image_barriers;

   struct vk_meta_device meta;

   /* Geomtry heap */
   struct kk_bo *heap;
   util_once_flag heap_init_once;
   VkResult heap_init_result;

   bool gpu_capture_active;

   /* Presents so far (kk_fold_note_cut); atomic */
   uint32_t pictures;
   /* No folded pipeline is built while this is pictures + 1
    * (kk_fold_builds_held); atomic */
   uint32_t fold_held;

   /* Not counting: only while kk_fold_probe_init has the device, and in
    * diagnosis builds (MESA_KK_DIAG_FOLD_NOW) */
   enum kk_fold_mode fold_mode;
   /* A draw folded in KK_FOLD_MODE_NOW */
   bool fold_probe_folded;
};

VK_DEFINE_HANDLE_CASTS(kk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct kk_physical_device *
kk_device_physical(const struct kk_device *dev)
{
   return (struct kk_physical_device *)dev->vk.physical;
}

VkResult kk_device_init_meta(struct kk_device *dev);
void kk_device_finish_meta(struct kk_device *dev);
VkResult kk_device_init_lib(struct kk_device *dev);
void kk_device_finish_lib(struct kk_device *dev);
void kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap);
void kk_device_remove_heap_from_residency_set(struct kk_device *dev,
                                              mtl_heap *heap);
void kk_device_add_buffer_to_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer);
void kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                                mtl_buffer *buffer);
void kk_device_add_host_import_to_residency_set(struct kk_device *dev,
                                                mtl_buffer *buffer);
void kk_device_remove_host_import_from_residency_set(struct kk_device *dev,
                                                     mtl_buffer *buffer);
void kk_device_add_texture_to_residency_set(struct kk_device *dev,
                                            mtl_texture *texture);
void kk_device_remove_texture_from_residency_set(struct kk_device *dev,
                                                 mtl_texture *texture);
void kk_device_make_resources_resident(struct kk_device *dev);
void kk_device_make_resources_resident_locked(struct kk_device *dev);

enum mtl_stages kk_enabled_stages(struct kk_device *dev);

/* Required to create a sampler */
mtl_sampler *kk_sampler_create(struct kk_device *dev,
                               const struct mtl_sampler_packed *packed);
VkResult kk_sampler_heap_add(struct kk_device *dev,
                             struct mtl_sampler_packed desc,
                             struct kk_rc_sampler **out);
void kk_sampler_heap_remove(struct kk_device *dev, struct kk_rc_sampler *rc);

mtl_compiler *kk_device_get_compiler(struct kk_device *dev);

/* Returns a library the caller must mtl_release(), or NULL on failure */
mtl_library *
kk_device_get_library(struct kk_device *dev, mtl_compiler *compiler,
                      const char *msl, enum mtl_math_mode math_mode,
                      enum mtl_math_floating_point_functions math_fp_fns);

/* Direct AIR: the library of an emitted AIR metallib (data is not taken),
 * keyed on its bytes in the library cache and stored in the library binary
 * cache, so pipeline state recipes can name it. A reference the caller
 * mtl_release()s, NULL when Metal rejects it. */
mtl_library *kk_device_get_air_library(struct kk_device *dev, const void *data,
                                       size_t size);
/* <shader cache dir>/kk_metal/<binary id of this OS, Metal, GPU>_abiN/<name>
 * (ralloc'ed, NULL when there is none) */
char *kk_metal_cache_file(mtl_device *mtl, const char *name);

/* kk_fold_probe.c: the self-test of MESA_KK_GS_FOLD, at the end of the
 * device's creation; turns it off when the test does not pass */
void kk_fold_probe_init(struct kk_device *dev);

/* Whether Metal rejected this AIR before (this or an earlier process) */
bool kk_device_air_is_rejected(struct kk_device *dev, const void *data,
                               size_t size);
/* Records that Metal rejected this AIR, persistently */
void kk_device_air_mark_rejected(struct kk_device *dev, const void *data,
                                 size_t size);

#endif // KK_DEVICE_H
