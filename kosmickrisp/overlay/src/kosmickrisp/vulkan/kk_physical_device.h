/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PHYSICAL_DEVICE_H
#define KK_PHYSICAL_DEVICE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_binary.h"

#include "wsi_common.h"

#include <sys/types.h>

struct kk_instance;
struct kk_physical_device;

struct kk_queue_family {
   VkQueueFlags queue_flags;
   uint32_t queue_count;
};

struct kk_memory_heap {
   uint64_t size;
   VkMemoryHeapFlags flags;
   uint64_t (*budget)(struct kk_physical_device *pdev);
   uint64_t (*used)(struct kk_physical_device *pdev);
};

struct kk_device_info {
   uint32_t max_workgroup_count[3];
   uint32_t max_workgroup_invocations;
   uint32_t max_compute_shared_memory_size;
   uint32_t gpu_apple_family;
   enum mtl_language_version msl_version;
   uint64_t max_buffer_size;
   uint32_t max_sampler_count;
   uint32_t rendering_tile_width;
   uint32_t rendering_tile_height;
   VkSampleCountFlags supported_sample_counts;
   bool supports_bc_texture_compression;
   bool supports_32_bit_float_filtering;
   /* Placement-sparse textures passed the probe: sparseResidencyImage2D */
   bool sparse_image;
   /* Non-resident reads give 0 and writes are dropped (probed) */
   bool sparse_strict;
   /* One heap tile may back several tiles of sparse images
    * (sparseResidencyAliased, VK_IMAGE_CREATE_SPARSE_ALIASED_BIT). */
   bool sparse_aliased;
   /* The unflushed tier 2 unmap probe read zero and dropped writes. */
   bool tier2_unmaps;
};

struct kk_env_settings {
   bool experimental_enabled;
   bool gpu_capture_enabled;
   bool gpu_capture_immediately;
   const char *gpu_capture_dir;
   uint64_t disabled_workarounds;
   /* MESA_KK_LEGACY_SYNC=1 (default off): the synchronisation of the fork
    * before upstream's barrier rework (!46247) on top of it: an ALL->ALL
    * producer barrier at the end of every encoder, an intra-encoder
    * DISPATCH|BLIT barrier on every application barrier with a compute
    * encoder open, and dispatch barriers before and after every precompiled
    * dispatch. A bisect tool and fallback, not part of the cache keys. */
   bool legacy_sync;
   /* MESA_KK_PUSH_VERIFY=1: every push descriptor update compares the bytes
    * of the push set past its upload before and after the update
    * (push_verify_mismatches in MESA_KK_STATS, stderr on the first). */
   bool push_verify;
   /* MESA_KK_UBO_BOUNDS=clamp|check (default clamp): KK_UBO_BOUNDS_*
    * bounds checks of uniform buffer loads (kk_shader.h); part of the cache
    * keys */
   uint8_t ubo_bounds;
   /* MESA_KK_DEP_FENCES=off|safe|full (default full; enum kk_dep_mode):
    * dependency mode for command buffers whose recorder names the data
    * dependencies of its commands (kk_dep_begin, kk_dep_op, kk_dep_add;
    * MacGlantine's EDEN_NX2_DEP_EDGES). Encoders then wait with MTLFences only
    * on the encoders of their producers instead of on the queue's stages
    * (full); safe keeps every encoder behind all earlier compute and blit
    * work. Every command buffer ends drained and occlusion queries are
    * available from their reset on. See struct kk_dep_state. */
   uint8_t dep_fences;
   /* MESA_KK_GS_FOLD=1 (default off): draws with a geometry shader whose
    * output has a fixed shape run it in the hardware vertex stage
    * (kk_nir_fold_gs.h) instead of in compute work that ends the render
    * pass; part of the key of pipelines with such a shader
    * (kk_hash_graphics_state) */
   bool gs_fold;
};

struct kk_physical_device {
   struct vk_physical_device vk;
   mtl_device *mtl_dev_handle;
   struct kk_device_info info;
   struct kk_env_settings settings;
   /* Direct AIR for compute shaders: the build has the emitter and the
    * startup self-test passed (kk_air.h); part of the cache keys */
   bool air_compute;
   /* Vertex and fragment shaders as well, once the graphics self-test
    * passed */
   bool air_graphics;
   /* Mesh and object (task) shaders as well, once the mesh self-test
    * passed */
   bool air_mesh;
   /* MESA_KK_MESH_PARENT: mesh pipelines with native float color formats,
    * no blending and no logic op compile as one unspecialized parent per
    * shader set (color formats and write masks open); draws bind children
    * specialized from it (kk_mesh_child). Default off. */
   bool mesh_parent;
   /* macOS major the AIR is written for (26 or 27) */
   unsigned air_os_major;
   /* MESA_KK_PSO_HALVES (default on, 0 = off): vertex and fragment shaders
    * also get a stub AIR (nir_to_air_options::stub), with which a render
    * pipeline's two stages compile in parallel (mtl_compiler.h) */
   bool pso_halves;
   /* MESA_KK_AIR_OUTLINE (default on, 0 = off): repeated code becomes one noinline
    * function per shader (nir_to_air_options::outline); part of the cache
    * keys */
   bool air_outline;
   /* MESA_KK_AIR_LAZY_MSL (default on): compute shaders with AIR emit their
    * MSL text only when Metal rejects the AIR */
   bool air_lazy_msl;
   /* MESA_KK_AIR_FORCE_REJECT=1 (test of the MSL fallback): every compute
    * pipeline state made from AIR counts as rejected; such rejections stay in
    * the process (not written to the reject list of later ones) */
   bool air_force_reject;
   /* HMMA on simdgroup matrices (not MESA_KK_DEBUG=nohmmahw, self-test
    * passed) and its layout forwarding (not nohmmafwd, self-test passed);
    * kk_hmma_probe_init, part of the cache keys */
   bool hmma_hw;
   bool hmma_fwd;
   /* ... and on direct AIR (else the AIR emitter declines HMMA shaders and
    * MSL builds them: the self-test found only the AIR form wrong) */
   bool hmma_air;
   /* The start-up self-test that failed last and why, for driverInfo; empty
    * when all passed */
   char self_test_note[96];

   struct wsi_device wsi_device;

   uint8_t device_uuid[VK_UUID_SIZE];

   // TODO: add mapable VRAM heap if possible
   struct kk_memory_heap mem_heaps[3];
   VkMemoryType mem_types[3];
   uint8_t mem_heap_count;
   uint8_t mem_type_count;

   // Emulated binary sync type
   struct vk_sync_binary_type sync_binary_type;
   const struct vk_sync_type *sync_types[3];

   struct kk_queue_family queue_families[3];
   uint8_t queue_family_count;
};

static inline uint32_t
kk_min_cbuf_alignment()
{
   /* Size of vec4 */
   return 16;
}

VK_DEFINE_HANDLE_CASTS(kk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct kk_instance *
kk_physical_device_instance(struct kk_physical_device *pdev)
{
   return (struct kk_instance *)pdev->vk.instance;
}

VkResult kk_enumerate_physical_devices(struct vk_instance *_instance);
void kk_physical_device_destroy(struct vk_physical_device *vk_device);

static inline bool
kk_gpu_supports_depth_bounds(const struct kk_device_info *info)
{
   return info->gpu_apple_family >= 10;
}

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) ||                                    \
   defined(VK_USE_PLATFORM_XCB_KHR) || defined(VK_USE_PLATFORM_XLIB_KHR) ||    \
   defined(VK_USE_PLATFORM_DISPLAY_KHR) || defined(VK_USE_PLATFORM_METAL_EXT)
#define KK_USE_WSI_PLATFORM
#endif

#endif // KK_PHYSICAL_DEVICE_H
