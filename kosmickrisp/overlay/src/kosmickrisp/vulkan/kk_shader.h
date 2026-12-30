/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SHADER_H
#define KK_SHADER_H 1

#include "kk_device_memory.h"
#include "kk_nir_fold_gs.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_format.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "poly/nir/poly_nir.h"

#include "vk_pipeline_cache.h"

#include "vk_shader.h"

struct kk_cmd_buffer;

/* KK-private VkComputePipelineCreateInfo / VkGraphicsPipelineCreateInfo
 * pNext (a VkBaseInStructure with this sType, ignored by other drivers): the
 * application creates the pipeline only so the disk caches hold it. It is
 * compiled and cached as usual but not recorded into the pipeline archive
 * (mtl_pso_cache_set_warm_up). The value lies outside the range of
 * registered extensions.
 *
 * One create info carrying it makes the whole call a warm-up: batch warm-ups
 * and ordinary creates separately. The later ordinary create is recorded
 * only if it compiles: it must not find the warm-up's shaders in memory, so
 * the warm-up pipeline is destroyed first and both go through no
 * VkPipelineCache (the device's default cache holds weak references; an
 * application cache would keep the warm-up's pipeline states). Without
 * MESA_KK_PSO_RECORDER every pipeline is recorded, warm-ups too. */
#define KK_STRUCTURE_TYPE_PIPELINE_WARM_UP_INFO ((VkStructureType)0x4B4B5701)

/* pNext of a pipeline create info: a mark the application sets once, to the
 * time (CLOCK_MONOTONIC_RAW, ns) at which it stops needing the pipeline. A
 * create still running then ends at the next border between two steps
 * (kk_stop_look), a Metal compile after a short grace, with VK_ERROR_UNKNOWN;
 * nothing half made is cached. The mark must live until the create returns.
 * Pipelines without one, the driver's own among them, are always built. */
#define KK_STRUCTURE_TYPE_PIPELINE_STOP_INFO ((VkStructureType)0x4B4B5702)
struct kk_pipeline_stop_info {
   VkStructureType sType;
   const void *pNext;
   const uint64_t *stopped_ns;
};

struct kk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct kk_tess_info) == 4, "packed");

static struct kk_tess_info
kk_tess_info_merge(struct kk_tess_info a, struct kk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct kk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

/* How a render pipeline handles flat inputs with the last vertex provoking.
 * Metal's [[flat]] takes the first vertex, so without a per-vertex fragment
 * shader such draws are reordered or unrolled. */
enum kk_flat_last {
   KK_FLAT_LAST_NONE = 0,
   /* Provoking vertex is statically last, the only pipeline reads flat inputs
    * from the last vertex */
   KK_FLAT_LAST_ONLY,
   /* Provoking vertex is dynamic, pipeline.gfx.render_flat_last reads flat
    * inputs from the last vertex and render from the first */
   KK_FLAT_LAST_VARIANT,
};

/* Whether the flat inputs of a pipeline's fragment shader can differ between
 * the vertices of a primitive (msl_nir_flat_vary.c). If not, the first vertex
 * is as good as the last. */
enum kk_flat_vary {
   /* Not proven (the zero state): they may */
   KK_FLAT_VARY_UNKNOWN = 0,
   /* They may in any draw */
   KK_FLAT_VARY_VERTEX,
   /* Only if an attribute of vs.flat_attribs steps per vertex */
   KK_FLAT_VARY_ATTRIBS,
};

struct kk_shader_info {
   mesa_shader_stage stage;
   bool uses_per_draw_data;
   /* It stores to buffers, images or global memory */
   bool writes_memory;

   /* Required for fragment shader cull distance discards. */
   uint8_t num_cull_distances;

   /* Outputs a VS, or a TES followed by a GS, writes for the next stage */
   uint64_t outputs_written;

   /* Of the VS holding a pipeline with a GS */
   struct kk_fold_info fold;

   /* Task and mesh shaders. The shader holding a mesh pipeline has those of
    * the whole pipeline. */
   struct {
      /* Threadgroup sizes, the task shader's 0 without one */
      uint16_t object_size[3];
      uint16_t mesh_size[3];
      uint32_t payload_size;
      /* The mesh shader's output primitive (enum mesa_prim: points, lines or
       * triangles) */
      uint8_t prim;
      /* MESA_KK_MESH_PARENT: the pipeline is an unspecialized parent, draws
       * bind kk_mesh_child() */
      bool parent;
   } mesh;

   union {
      /* Vertex shader is the pipeline, store all relevant data here. A task
       * shader, or a mesh shader without one, holds a mesh pipeline the
       * same way, see kk_shader_holds_pipeline(). */
      struct {
         /* Required to know which extra states does the pipeline contain for
          * serialization. */
         uint32_t additional_stages_bits;

         uint32_t tess_local_thread_size;

         /* Data needed to start render pass and bind pipeline. */
         uint32_t attribs_read;
         uint32_t sample_count;

         /* Data needed for serialization. */
         enum mtl_primitive_topology_class topology;
         enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS];
         enum mtl_pixel_format d_format;
         enum mtl_pixel_format s_format;
         uint32_t view_mask;
         VkCompareOp depth_compare_op;
         struct {
            uint8_t depth_fail;
            uint8_t fail;
            uint8_t pass;
            uint8_t compare;
            uint8_t compare_mask;
            uint8_t write_mask;
         } stencil_front, stencil_back;
         uint8_t color_attachment_count;
         bool has_ms;
         bool has_depth_write;
         bool has_stencil_test;
         uint8_t flat_last; /* enum kk_flat_last */
         uint8_t flat_vary; /* enum kk_flat_vary */
         /* KK_FLAT_VARY_ATTRIBS: the attribute slots (kk_root_descriptor_table
          * draw.attrib_fetch) */
         uint32_t flat_attribs;
      } vs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct kk_tess_info info;
      } tess;

      struct poly_gs_info gs;

      struct {
         bool uses_flat_varyings;
         /* It reads a flat varying flat_vars (bit n: VARn) cannot name */
         bool flat_unknown;
         uint32_t flat_vars;
         uint8_t flat_last; /* enum kk_flat_last */
      } fs;

      struct {
         struct mtl_size local_size;
      } cs;
   };
};

/* Whether a shader holds the pipeline it was compiled with, and info.vs
 * describes it: the vertex shader, or the first stage of a mesh pipeline. A
 * mesh shader after a task shader holds nothing, info.vs is zero there. */
static inline bool
kk_shader_holds_pipeline(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_VERTEX ||
          info->stage == MESA_SHADER_TASK ||
          (info->stage == MESA_SHADER_MESH &&
           info->vs.additional_stages_bits != 0);
}

struct kk_device;
struct kk_shader;

/* The pipeline state to bind for a mesh parent (info.mesh.parent) with these
 * color attachment pixel formats (MTL_PIXEL_FORMAT_INVALID: none) and Vulkan
 * write masks, MAX_DRAW_BUFFERS of each: a child specialized from the parent
 * on first use (no compile), kept for the shader's life. NULL when Metal
 * refused the specialization (remembered, not tried again; *error
 * VK_ERROR_UNKNOWN) or the table could not grow (not remembered; *error
 * VK_ERROR_OUT_OF_HOST_MEMORY): the caller records *error on the command
 * buffer and must not draw with the parent, whose write masks would act as
 * all enabled. */
mtl_render_pipeline_state *kk_mesh_child(struct kk_device *dev,
                                         struct kk_shader *shader,
                                         const enum mtl_pixel_format *formats,
                                         const uint8_t *write_masks,
                                         VkResult *error);

/* Threadgroup size the VS, TES and GS compute passes are compiled for and
 * dispatched with */
#define KK_POLY_WG_SIZE 64u

/* Metal handles for binding. */
struct kk_pipeline_handles {
   union {
      struct {
         mtl_render_pipeline_state *render;
         /* Bound instead of render when the last vertex provokes, for
          * KK_FLAT_LAST_VARIANT */
         mtl_render_pipeline_state *render_flat_last;
         /* The VS and GS as one hardware vertex shader (kk_nir_fold_gs.h),
          * bound for the draws that allow it; NULL until kk_fold_note_cut had
          * it built. Atomic */
         mtl_render_pipeline_state *render_fold;
         /* VS, TCS, TES and the GS compute pass at most run before the render
          * pipeline. */
         mtl_compute_pipeline_state *pre_render[4];
         uint32_t pre_render_count;
         /* Children of an unspecialized mesh parent (render), see
          * kk_mesh_child(); NULL otherwise */
         struct kk_mesh_children *children;
      } gfx;
      mtl_compute_pipeline_state *cs;
   };
};

struct msl_compile_data {
   char *code;
   char *entrypoint_name;
   /* Direct AIR: the shader as an AIR metallib (malloc'ed), made from its
    * NIR next to the MSL; NULL when the emitter declined it or AIR is off
    * for its stage. Dropped (and so not serialized)
    * when Metal rejects it, the MSL is then used. */
   void *air;
   uint32_t air_size;
   /* MESA_KK_PSO_HALVES: the stub of a vertex or fragment shader's AIR
    * (nir_to_air_result::stub, malloc'ed), NULL without. Only for the
    * process that compiled the shader: not serialized. */
   void *air_stub;
   uint32_t air_stub_size;
   /* MESA_KK_AIR_LAZY_MSL: a compute shader with AIR gets no MSL text at
    * compile time. Its NIR waits here (kk_msl_lazy, malloc'ed) until the
    * pipeline state is made: Metal takes the AIR and it is freed, or the AIR
    * is rejected and the MSL is emitted from it then. code is NULL until
    * then, and stays NULL for a shader that came from a cache with AIR only. */
   struct kk_msl_lazy *lazy;
#ifdef KK_DIAG
   /* KK_DIAG: the shader's cache-key hash and stage + 1 (0: unknown, e.g.
    * deserialized), set before compilation, for AIR rejection lines */
   uint64_t diag_hash;
   uint32_t diag_stage;
#endif
};

/* Draws that ended the render pass for their GS, in one picture, before the
 * shader's folded pipeline is built: below that it saves less than Metal's
 * compile costs. */
#define KK_FOLD_MIN_CUTS 64u
/* Builds of it, when the compiler service is lost or too slow */
#define KK_FOLD_TRIES 3u

struct kk_fold_job;

struct kk_shader {
   struct vk_shader vk;

   struct kk_pipeline_handles pipeline;
   struct kk_shader_info info;
   struct msl_compile_data msl_data[MESA_SHADER_MESH_STAGES];
   /* Compute pass of a GS. Its rasterization VS is in
    * msl_data[MESA_SHADER_GEOMETRY]. */
   struct msl_compile_data gs_main;
   /* Fragment shader of render_flat_last, for KK_FLAT_LAST_VARIANT. Lives in
    * the FS until the VS holding the pipeline copies it. */
   struct msl_compile_data fs_flat_last;
   /* Vertex shader of render_fold. It and the FS stay for the build */
   struct msl_compile_data fold_vs;
   /* kk_fold_note_cut: the cuts of a picture (approximate), whether a build
    * was started and how many were, and the last one. Atomic */
   struct {
      uint32_t picture, cuts;
      uint32_t started, tries;
      struct kk_fold_job *job;
   } fold_build;
   /* Of a VS, from its compilation until the pipeline is linked */
   struct msl_flat_vary flat_vary;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_shader, vk.base, VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT);

extern const struct vk_device_shader_ops kk_device_shader_ops;

/* A draw that could fold ended the render pass, as shader (its VS) has no
 * folded pipeline: starts the background build once that happens often. */
void kk_fold_note_cut(struct kk_device *dev, struct kk_shader *shader);

/* MESA_KK_UBO_BOUNDS: bounds checks of robust uniform buffer loads
 * clamp (default): no check and no scalarisation; the offset is clamped
 *    into the descriptor's range (kk_shader.c kk_nir_clamp_ubo_offset), so
 *    a load never leaves the binding. Approximate: a read past the range
 *    returns the binding's last bytes instead of zero (null descriptors:
 *    zeros, kk_device::null_buffer_addr).
 * check: every load checked (offset < range ? load : 0), as upstream.
 * Storage buffers keep their checks in both modes. */
enum kk_ubo_bounds_mode {
   KK_UBO_BOUNDS_CLAMP = 0,
   KK_UBO_BOUNDS_CHECK = 1,
};
extern uint8_t kk_ubo_bounds_mode;

/* ubo: the address format of uniform buffers (else storage buffers) */
static inline nir_address_format
kk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness,
                      bool ubo)
{
   if (ubo && kk_ubo_bounds_mode == KK_UBO_BOUNDS_CLAMP)
      return nir_address_format_64bit_global_32bit_offset;
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED:
      return nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2:
      return nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

bool
kk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts);

/* KK_WORKAROUND_18 */
bool kk_nir_add_device_barrier_workaround(nir_shader *nir);

bool kk_nir_lower_poly(struct nir_shader *nir);
/* Null texture select: zero 2x2 (2x2x2 in 3D) textures, one per Metal
 * texture type (2D, 2D array, 3D, cube, cube array) and sampled type (float,
 * int, uint), that reads of null sampled and storage image descriptors go to
 * instead of a branch, sampled with a dummy nearest clamp-to-edge sampler.
 * kk_root_descriptor_table::null_tex points to their resource IDs, in
 * kk_null_tex_index order (KK_NULL_TEX_COUNT in kk_private.h), followed by
 * the dummy sampler's sampler table index (KK_NULL_TEX_SAMPLER). */
static inline int
kk_null_tex_kind(enum glsl_sampler_dim dim, bool array)
{
   /* 1D textures are 2D by now (msl_lower_textures, lower_1d) */
   switch (dim) {
   case GLSL_SAMPLER_DIM_2D:
      return array ? 1 : 0;
   case GLSL_SAMPLER_DIM_3D:
      return array ? -1 : 2;
   case GLSL_SAMPLER_DIM_CUBE:
      return array ? 4 : 3;
   default:
      return -1;
   }
}

/* The dummy of a texture handle's type, -1 for none (multisampled, buffer
 * and 64-bit textures) */
static inline int
kk_null_tex_index(enum glsl_sampler_dim dim, bool array, nir_alu_type type)
{
   int kind = kk_null_tex_kind(dim, array);
   if (kind < 0 || nir_alu_type_get_type_size(type) == 64)
      return -1;
   switch (nir_alu_type_get_base_type(type)) {
   case nir_type_float:
      return kind * KK_NULL_TEX_TYPES;
   case nir_type_int:
      return kind * KK_NULL_TEX_TYPES + 1;
   case nir_type_uint:
      return kind * KK_NULL_TEX_TYPES + 2;
   default:
      return -1;
   }
}

/* kk_nir_lower_null_images: the texture reads it turned into dummy reads,
 * and the instructions it put in a branch */
struct kk_null_images_stats {
   unsigned selects, branches;
};

bool kk_nir_lower_null_images(nir_shader *nir,
                              struct kk_null_images_stats *stats);

bool kk_nir_lower_textures(nir_shader *nir);

bool kk_nir_lower_vs_multiview(nir_shader *nir, uint32_t view_mask);
bool kk_nir_lower_fs_multiview(nir_shader *nir, uint32_t view_mask);

/* Indicates that the sampler should be overridden to clamp to 0 instead of 1 */
#define KK_TEXTURE_FLAG_CLAMP_TO_0 (1 << 0)

bool kk_nir_lower_custom_border(nir_shader *nir);
bool kk_nir_lower_image_view_min_lod(nir_shader *nir);

VkResult kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                               const VkAllocationCallbacks *alloc,
                               struct kk_shader **shader_out);

void kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd,
                                struct kk_shader *shader);

#endif /* KK_SHADER_H */
