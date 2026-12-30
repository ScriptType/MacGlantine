/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_BUFFER_H
#define KK_CMD_BUFFER_H 1

#include "kk_private.h"

#include "kk_descriptor_set.h"
#include "kk_image.h"
#include "kk_nir_lower_vbo.h"
#include "kk_shader.h"
#include "kk_stats.h"

#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "util/u_dynarray.h"

#include "vk_command_buffer.h"

#include <stdio.h>

struct kk_query_pool;

struct kk_root_descriptor_table {
   uint64_t addr;

   union {
      struct {
         /* Vertex input state. reserved: the binding strides of the baked
          * vertex fetch, unused (the fetch words carry the stride); kept so
          * the layout of the root table stays as it was */
         uint32_t reserved[KK_MAX_VBUFS];
         uint64_t attrib_base[KK_MAX_ATTRIBS];
         uint32_t attrib_clamps[KK_MAX_ATTRIBS];
         /* Generic vertex fetch only: kk_vbo_fetch_word and the instance
          * divisor of each attribute */
         uint32_t attrib_fetch[KK_MAX_ATTRIBS];
         uint32_t attrib_divisor[KK_MAX_ATTRIBS];

         float blend_constant[4];
         float clip_z_coeff;

         float viewport_z_range[KK_MAX_VIEWPORTS * 2];
         bool emulate_depth_clamp;
         bool emulate_viewport_z;
      } draw;
      struct {
         uint32_t base_group[3];
      } cs;
   };

   /* Client push constants */
   uint8_t push[KK_MAX_PUSH_SIZE];

   /* Descriptor set base addresses */
   uint64_t sets[KK_MAX_SETS];

   /* Dynamic buffer bindings */
   struct kk_buffer_address dynamic_buffers[KK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[KK_MAX_SETS];

   /* Null texture select: address of the KK_NULL_TEX_COUNT dummy texture
    * resource IDs (kk_device::null_tex_ids) */
   uint64_t null_tex;

#ifdef KK_DIAG
   /* MESA_KK_DIAG_FLAT_CHECK: counters of the fragment shader's check while
    * the draw's flat values are declared the same at all vertices, else 0.
    * Last, so nothing else moves. */
   uint64_t diag_flat_check;
#endif
};

struct kk_descriptor_state {
   bool root_dirty;
   struct kk_root_descriptor_table root;

   uint32_t set_sizes[KK_MAX_SETS];
   struct kk_descriptor_set *sets[KK_MAX_SETS];

   uint32_t push_dirty;
   /* Sets whose current binding is the push set (push[] objects outlive it) */
   uint32_t push_active;
   struct kk_push_descriptor_set *push[KK_MAX_SETS];
};

struct kk_per_draw_data {
   uint32_t draw_id;
   uint32_t index_size;
   /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
   uint64_t vertex_outputs;

   /* Address of vertex param buffer if geom/tess is used, else 0 */
   uint64_t vertex_params;

   /* Address of tessellation param buffer if tessellation used, else 0 */
   uint64_t tess_params;

   uint64_t base_vertex_addr;
   uint64_t base_instance_addr;

   /* Address of geometry param buffer if a GS is used, else 0 */
   uint64_t geometry_params;

   /* Whether the last vertex of a primitive is its provoking vertex */
   uint32_t provoking_last;
};

struct kk_attachment {
   VkRenderingAttachmentFlagsKHR flags;
   VkFormat vk_format;
   struct kk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct kk_image_view *resolve_iview;

   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
};

struct kk_rendering_state {
   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t samples;

   uint32_t color_att_count;
   struct kk_attachment color_att[KK_MAX_RTS];
   uint8_t color_map[KK_MAX_RTS];
   struct kk_attachment depth_att;
   struct kk_attachment stencil_att;
   struct kk_attachment fsr_att;

   bool ms_bresenham_lines;
   /* Barrier tracking to understand if we need to split render passes. */
   bool write_available;
   bool ds_write_available;
   bool storage_write_available;
   bool sample_locations_enable;
   uint32_t sample_locations_count;
   VkSampleLocationEXT sample_locations[KK_MAX_SAMPLES];
   bool force_attachment_store;
   bool rendering_to_whole_framebuffer;
   /* A render encoder was started for this render pass instance */
   bool encoder_started;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum kk_dirty {
   KK_DIRTY_VB = BITFIELD_BIT(0),
   KK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
};

struct kk_graphics_state {
   struct kk_rendering_state render;
   struct kk_descriptor_state descriptors;
   struct kk_per_draw_data per_draw_data;

   mtl_depth_stencil_state *depth_stencil_state;
   mtl_render_pass_descriptor *render_pass_descriptor;
   /* The bound mesh parent has no child for the attachment state (Metal
    * refused it): mesh draws are skipped */
   bool mesh_child_missing;
   bool is_depth_stencil_dynamic;
   bool is_cull_front_and_back;
   bool need_to_start_render_pass;

   enum kk_dirty dirty;
   uint32_t pipeline_sample_count;

   struct {
      enum mtl_visibility_result_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware constraint).
       */
      uint16_t index;
   } occlusion;

   /* Index buffer */
   struct {
      struct kk_addr_range gpu;
      uint8_t bytes_per_index;
      uint64_t null_addr;
   } index;

   /* u32 index buffers kk_rotate_flat_draw built in this command buffer:
    * [0] for triangle lists, [1] for triangle strips, [2] for triangle strips
    * drawn with a last-vertex pipeline. */
   struct {
      uint64_t addr;
      uint32_t count;
   } flat_rotate[3];

   /* Vertex buffers */
   struct {
      struct kk_addr_range addr_range[KK_MAX_VBUFS];
      /* Zeroed memory attributes outside their buffer read from, 0 until
       * first needed (kk_vb_sink) */
      uint64_t sink;
   } vb;

   /* Tessellation state */
   struct {
      /* Grid buffer for when the draw is indirect */
      struct kk_ptr indirect_ptr;
      uint64_t out_draws_addr;
      struct kk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Rasterization draw of the GS output */
   struct {
      struct kk_addr_range index;
      uint32_t index_count;
      uint32_t instance_count;
   } gs;

   /* The render encoder has the bound pipeline's render_fold set, not its
    * render */
   bool fold_bound;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct kk_compute_state {
   struct kk_descriptor_state descriptors;
};

struct kk_conditional_rendering_state {
   uint64_t address;
   bool inverted;
   bool enabled;
};

struct kk_encoder;

struct kk_uploader {
   /** List of kk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   struct kk_bo *bo;
   uint32_t offset;
};

/* A pending resolve of one timestamp counter-heap entry into a query pool BO.
 * Recorded by vkCmdWriteTimestamp2 and flushed on the GPU timeline at cs_end. */
struct kk_ts_resolve {
   mtl_counter_heap *heap;
   uint32_t index;
   uint64_t dst_addr;
};

struct kk_ts_stage_entry {
   mtl_counter_heap *heap;
   enum mtl_render_stages stage;
   uint32_t index;
};

/* Last value of each filtered setter on the open encoders, so that a set to
 * the value the encoder already has is skipped. Reset when an encoder opens.
 * A bit in `valid` means the field holds the encoder's current value. */
enum kk_enc_state_bit {
   KK_ENC_DS = BITFIELD_BIT(0),
   KK_ENC_CULL = BITFIELD_BIT(1),
   KK_ENC_DEPTH_BIAS = BITFIELD_BIT(2),
   KK_ENC_DEPTH_CLIP = BITFIELD_BIT(3),
   KK_ENC_DEPTH_BOUNDS = BITFIELD_BIT(4),
   KK_ENC_STENCIL_REF = BITFIELD_BIT(5),
   KK_ENC_VISIBILITY = BITFIELD_BIT(6),
   KK_ENC_AMPLIFICATION = BITFIELD_BIT(7),
   KK_ENC_VIEWPORTS = BITFIELD_BIT(8),
   KK_ENC_SCISSORS = BITFIELD_BIT(9),
};

struct kk_enc_state {
   uint32_t valid;
   mtl_depth_stencil_state *ds;
   enum mtl_cull_mode cull;
   float depth_bias[3];
   enum mtl_depth_clip_mode depth_clip;
   float depth_bounds[2];
   uint32_t stencil_ref[2];
   enum mtl_visibility_result_mode visibility_mode;
   size_t visibility_offset;
   uint32_t amplification_count;
   uint32_t amplification_ids[KK_MAX_MULTIVIEW_VIEW_COUNT];
   uint32_t viewport_count;
   struct mtl_viewport viewports[KK_MAX_VIEWPORTS];
   uint32_t scissor_count;
   struct mtl_scissor_rect scissors[KK_MAX_VIEWPORTS];

   /* Compute encoder; NULL when unknown */
   mtl_compute_pipeline_state *compute_pipeline;
};

/* MESA_KK_DEP_FENCES (kk_physical_device.h): the most producers one command
 * names, beyond that it waits for all earlier work */
#define KK_DEP_MAX_PRODUCERS 64u

enum kk_dep_mode {
   KK_DEP_OFF = 0,
   KK_DEP_SAFE = 1,
   KK_DEP_FULL = 2,
};

/* Kinds of the commands that take (consume) the kk_dep_op naming them */
enum kk_dep_kind {
   KK_DEP_KIND_PASS = 1,     /* vkCmdBeginRendering (from vkCmdBeginRenderPass) */
   KK_DEP_KIND_DISPATCH = 3, /* vkCmdDispatch* */
   KK_DEP_KIND_COPY = 4,     /* vkCmdCopy{Buffer,Image,BufferToImage,ImageToBuffer} */
   KK_DEP_KIND_FILL = 5,     /* vkCmdFillBuffer */
   KK_DEP_KIND_CLEAR = 6,    /* vkCmdClear{Color,DepthStencil}Image */
   KK_DEP_KIND_BLIT = 7,     /* vkCmdBlitImage */
   KK_DEP_KIND_RESOLVE = 8,  /* vkCmdResolveImage */
   KK_DEP_KIND_QUERY = 9,    /* vkCmdResetQueryPool, vkCmdCopyQueryPoolResults */
};

/* kk_dep_op / kk_dep_add flags */
/* The operation's accesses are not all known: it waits for all earlier work
 * and all later work waits for it */
#define KK_DEP_FLAG_FULL 0x1u
/* What it reads has producers that are not exactly known: it waits for all
 * earlier work (only this consumer) */
#define KK_DEP_FLAG_WAIT_ALL 0x2u

/* Open addressing u64 -> u32, key 0 is empty */
struct kk_dep_map {
   uint64_t *keys;
   uint32_t *vals;
   uint32_t cap;
   uint32_t used;
};

/* MESA_KK_DEP_FENCES=safe|full dependency mode of one command buffer (Metal
 * command buffer). The recorder (kk_dep_begin right after
 * vkBeginCommandBuffer) names, before each command of the kinds above, the
 * command's operation tag and the tags of the earlier operations of this
 * command buffer it depends on (kk_dep_op; the command's KK entry point
 * takes it, kk_dep_take), and before a draw the further producers of the
 * open pass (kk_dep_add). The Vulkan barriers of the command buffer then
 * only order work inside one encoder; between encoders:
 * - Encoder n (from 1) updates fence n of the command buffer at its end
 *   (safe: render encoders only). Fences are waited on by whole encoders
 *   (Metal: before the encoder's stages), only by later encoders of the
 *   same command buffer.
 * - An encoder waits on the fences of the last encoders holding work of the
 *   producers of the commands recorded into it, of the previous encoder of
 *   its own operation (a pass split or restarted, a draw's compute prepass),
 *   of the last encoder that held unknown work, and of the last encoders
 *   that used its attachment subresources and occlusion query slots (KK
 *   tracks those itself, kk_dep_use).
 * - safe: every encoder also starts with a consumer barrier after all
 *   earlier compute and blit work of the queue; waits on compute encoders
 *   are covered by it. Index, indirect and count data computed on the GPU is
 *   then complete whatever the recorder knows.
 * - A command without its kk_dep_op, with KK_DEP_FLAG_FULL, or doing work KK
 *   cannot attribute (geometry unroll, tessellation and geometry shader
 *   emulation with the device heap, events, queued post-render writes) is
 *   unknown work: its encoder waits for all earlier work (consumer barrier,
 *   also mid-encoder) and every later encoder waits on its fence. If the
 *   command records no work, the next encoder work is recorded into takes
 *   that role. A timestamp write makes every later encoder of the command
 *   buffer wait for all earlier work.
 *   KK_DEP_FLAG_WAIT_ALL, a producer without an encoder and encoders past
 *   KK_DEP_FENCES wait for all earlier work only.
 * - Every command buffer starts drained (with the setting also outside
 *   dependency mode, kk_dep_open): its first encoder begins with a consumer
 *   barrier ALL -> ALL, which holds it and all later work of the queue back
 *   until all earlier work is complete, so dependencies never cross command
 *   buffers. */
struct kk_dep_state {
   /* enum kk_dep_mode; KK_DEP_OFF: not in dependency mode */
   uint8_t mode;
   /* Past KK_DEP_FENCES encoders or out of memory: full barriers for the rest */
   bool poisoned;
   /* Inside a KK command implemented with other entry points (vk_meta,
    * image clears): those belong to the outer command and take nothing */
   uint32_t nest;
   /* Encoders opened so far; the open one's number */
   uint32_t seq;
   /* The kk_dep_op waiting to be taken */
   uint32_t pend_gen, take_gen;
   uint32_t pend_kind, pend_tag, pend_flags, pend_count;
   uint32_t pend_prod[KK_DEP_MAX_PRODUCERS];
   /* The operation of the commands recorded now (0: unknown) */
   uint32_t cur_tag;
   bool cur_unknown;
   /* An unknown command whose work has not been recorded into an encoder yet
    * (it may have none): the next encoder any work is recorded into holds
    * unknown work, so later encoders wait for it whatever became of the
    * command */
   bool unknown_pending;
   /* Producers the current command's work still has to wait for, or all
    * earlier work */
   uint32_t want_count;
   bool want_full;
   uint32_t want[KK_DEP_MAX_PRODUCERS];
   /* Operation tags from tag_base on: last encoder holding work of it */
   uint32_t tag_base;
   bool have_base;
   struct util_dynarray op_enc; /* uint16_t per tag - tag_base */
   /* The operation and encoder kk_dep_note last recorded */
   uint32_t noted_tag, noted_seq;
   /* Last encoder that held unknown work (it waited for all before it) */
   uint32_t sync_seq;
   /* The open encoder: is one open; a render encoder; waited for all earlier
    * work; holds unknown work; fences it waited on */
   bool enc_open;
   bool enc_render;
   bool enc_full;
   bool enc_unknown;
   /* Has a draw whose shaders write memory; such a render encoder ended and no
    * kk_dep_drain came after it yet */
   bool enc_wrote;
   bool alias_due;
   /* A bound graphics shader writes memory (kk_flush_gfx_state) */
   bool shaders_write;
   uint64_t waited[KK_DEP_FENCES / 64u];
   /* Encoder n was a render encoder */
   uint64_t is_render[KK_DEP_FENCES / 64u];
   /* The occlusion query slot of vkCmdBeginQuery (kk_dep_use key, 0: none) */
   uint64_t query_key;
};

struct kk_cmd_buffer {
   struct vk_command_buffer vk;

   struct {
      struct kk_cmd_allocator *allocator;
      mtl_command_buffer *cmd_buf;
      mtl_render_encoder *render;
      mtl_compute_encoder *compute;
      /* Filtered setter state of render and compute (see kk_enc_set_*) */
      struct kk_enc_state enc_state;
      /* MESA_KK_STATS: visibility results were enabled in the render encoder */
      bool render_visibility;
   } metal;
   /* Pending timestamp resolves (struct kk_ts_resolve), flushed at cs_end. */
   struct util_dynarray ts_resolves;
   /* Timestamps already sampled by the current render encoder. (struct
    * kk_ts_stage_entry). */
   struct util_dynarray ts_stage_map;
   /* Writes deferred while a render encoder is open (struct libkk_imm_write).
    * They land as one dispatch in the next compute encoder, see
    * cs_get_compute, or at end of recording. */
   struct util_dynarray post_render_writes;
   /* Highest address in post_render_writes; only valid while it is not
    * empty. */
   uint64_t post_render_write_max;
   /* MESA_KK_STATS counters bumped per command, summed here and added to
    * kk_stats once at the end of recording: an atomic per push upload cost
    * the recording thread ~0.25 ms per MKW frame */
   struct {
      uint64_t push_desc_uploads;
      uint64_t push_desc_bytes;
      uint64_t post_render_write_scans;
      uint64_t sparse_barriers;
   } local_stats;
   /* Small buffer copy regions (struct kk_pending_copy) recorded into the
    * open compute encoder, waiting for the next non-copy command, see
    * kk_cmd_flush_copies. */
   struct util_dynarray pending_copies;

   void *drawable;
   mtl_argument_table *argument_table;

   struct {
      struct kk_graphics_state gfx;
      struct kk_compute_state cs;
      struct kk_conditional_rendering_state cond_render;
      struct kk_shader *shaders[MESA_SHADER_MESH_STAGES];
      /* Address of the binding 0 for when compute dispatches modify it.
       * We are trying to be nice to ourselves. */
      uint64_t root_addr;
      /* Only tracks graphics shaders since compute is always bound for now. */
      uint32_t dirty_shaders;
   } state;

   struct kk_uploader uploader;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   /* Set at vkBeginCommandBuffer. One-time-submit buffers skip command
    * enqueueing in the trampolines since they can never be replayed. */
   bool one_time_submit;
   /* Metal command buffers are single-shot: a resubmission must re-record
    * by replaying the enqueued commands (see rerecord_cmd_buffer). */
   bool submitted;

   struct {
      struct {
         enum mtl_stages before;
         enum mtl_stages after;
      } pending;
      enum mtl_stages needs_consumer_barrier[10];
      enum mtl_stages chained_stages[10];
   } barrier;

   /* MESA_KK_CENSUS: an encoder was opened since vkBeginCommandBuffer */
   bool census_encoded;

   /* MESA_KK_DEP_FENCES */
   struct kk_dep_state dep;
   /* ... kept across recordings: the command buffer's fences (KK_DEP_FENCES
    * slots, created when first updated; a command buffer is only recorded
    * again after its last execution completed) and the last encoder that
    * used an attachment subresource or query slot (cleared per recording) */
   mtl_fence **dep_fences;
   struct kk_dep_map dep_map;

   /* Consecutive application dispatches in one compute encoder
    * (MESA_KK_STATS or MESA_KK_CENSUS only): what lies between them */
   struct {
      bool have_prev;
      /* Application barriers recorded in the compute encoder since the last
       * application dispatch, and the MESA_KK_CENSUS site of the last one */
      uint32_t barriers;
      uint32_t barrier_site;
      /* cs_get_compute calls, and their count at the last dispatch */
      uint64_t ops, ops_mark;
   } cs_pairs;

   /* MESA_KK_STATS origin of the next kk_dispatch_precomp, consumed by it */
   enum kk_stat_origin precomp_origin;
   /* MESA_KK_STATS origin of a vk_meta operation being recorded, or OTHER */
   enum kk_stat_origin meta_origin;

   /* MESA_KK_STATS=2 GPU time of this recording's encoders */
   struct {
      /* NULL when the recording is not sampled */
      struct kk_gputime *batch;
      /* 1 + batch slot of the open encoder, 0 when it is not timed */
      uint32_t open;
      /* Draws (render) or compute requests (compute) in the open encoder */
      uint32_t ops;
      /* The subset of ops that are mesh draws */
      uint32_t mesh;
      /* Origins of the compute requests, bitmask of enum kk_stat_origin */
      uint32_t origins;
      enum kk_stat_origin origin;
      VkExtent2D extent;
      /* Pipelines of the dispatches and mesh draws in the open encoder; ops
       * of pipelines beyond KK_GPUTIME_PIPES count in pipe_more */
      struct kk_gputime_pipe pipes[KK_GPUTIME_PIPES];
      uint32_t pipe_count;
      uint32_t pipe_more;
      /* Shape of the open render encoder */
      struct kk_gputime_pass pass;
      /* kkgpuwide detail of the open render encoder */
      struct kk_gputime_wide wide;
      /* enum kk_gputime_end of the last render encoder ended, and of the open
       * one when it ends now */
      uint8_t render_end;
      uint8_t end_reason;
   } gputime;
};

VK_DEFINE_HANDLE_CASTS(kk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops kk_cmd_buffer_ops;

static inline struct kk_device *
kk_cmd_buffer_device(struct kk_cmd_buffer *cmd)
{
   return (struct kk_device *)cmd->vk.base.device;
}

static inline struct kk_cmd_pool *
kk_cmd_buffer_pool(struct kk_cmd_buffer *cmd)
{
   return (struct kk_cmd_pool *)cmd->vk.pool;
}

static inline struct kk_descriptor_state *
kk_get_descriptors_state(struct kk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void kk_release_allocator(struct kk_cmd_buffer *cmd);
void cs_start_render(struct kk_cmd_buffer *cmd);
mtl_render_encoder *cs_get_render(struct kk_cmd_buffer *cmd);

/* Encoder state setters that skip values the encoder already has */
void kk_enc_set_depth_stencil_state(struct kk_cmd_buffer *cmd,
                                    mtl_depth_stencil_state *state);
void kk_enc_forget_depth_stencil_state(struct kk_cmd_buffer *cmd);
void kk_enc_set_cull_mode(struct kk_cmd_buffer *cmd, enum mtl_cull_mode mode);
void kk_enc_set_depth_bias(struct kk_cmd_buffer *cmd, float bias,
                           float slope_scale, float clamp);
void kk_enc_set_depth_clip_mode(struct kk_cmd_buffer *cmd,
                                enum mtl_depth_clip_mode mode);
void kk_enc_set_depth_test_bounds(struct kk_cmd_buffer *cmd, float min,
                                  float max);
void kk_enc_set_stencil_references(struct kk_cmd_buffer *cmd, uint32_t front,
                                   uint32_t back);
void kk_enc_set_visibility_result_mode(struct kk_cmd_buffer *cmd,
                                       enum mtl_visibility_result_mode mode,
                                       size_t offset);
void kk_enc_set_vertex_amplification_count(struct kk_cmd_buffer *cmd,
                                           uint32_t *layer_ids,
                                           uint32_t count);
void kk_enc_set_viewports(struct kk_cmd_buffer *cmd,
                          struct mtl_viewport *viewports, uint32_t count);
void kk_enc_set_scissor_rects(struct kk_cmd_buffer *cmd,
                              struct mtl_scissor_rect *rects, uint32_t count);
void kk_enc_set_compute_pipeline_state(struct kk_cmd_buffer *cmd,
                                       mtl_compute_encoder *encoder,
                                       mtl_compute_pipeline_state *pipeline);
mtl_compute_encoder *cs_get_compute(struct kk_cmd_buffer *cmd,
                                    enum kk_stat_origin origin);
void cs_end(struct kk_cmd_buffer *cmd);
void kk_cmd_flush_post_render_writes(struct kk_cmd_buffer *cmd);
void kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd,
                                        uint64_t addr);

/**
 * Emits a simple pipeline barrier with Metal stage flags
 * It takes care of Metal barrier types and works both with or without an active
 * compute encoder. It must not be called with an active render encoder (inside
 * a render pass). It also does not follow the rules for Vulkan execution
 * dependency chains.
 */
void kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
                    enum mtl_stages before_stages);

/**
 * Turns a single MTLStage into an index.
 */
static inline uint
mtl_stage_to_index(enum mtl_stages stage)
{
   assert(__builtin_popcount(stage) == 1u);
   uint index = ffs(stage) - 1u;
   /* The MTLStage bit mask has a large gap. MTL_STAGE_RESOURCE_STATE is bit 27
    * and there are no entries for bits 5-26. So subtract those 21 bits. */
   if (index >= 26u)
      index -= 21;
   return index;
}

/**
 * There has been work for the given Metal stage.
 * Clear the mask of stages we'd otherwise have to wait for in the next barrier.
 */
static inline void
kk_cmd_barrier_chain_clear_stage(struct kk_cmd_buffer *cmd,
                                 enum mtl_stages stage)
{
   /* We have seen work for the given stage.
    * Clear the mask of stages which we'd have to wait for otherwise. */
   uint index = mtl_stage_to_index(stage);
   cmd->barrier.chained_stages[index] = 0u;
}

/**
 * Add `after_stages` to the mask of stages a future barrier, that waits for
 * `before_stages` will also need to wait for.
 * Also returns the mask of additional stages the current barrier
 * (`after_stages` -> `before_stages`) also needs to wait for.
 */
enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages);

static void
kk_cmd_buffer_dirty_all_gfx(struct kk_cmd_buffer *cmd)
{
   /* Ensure we flush all graphics state */
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   cmd->state.dirty_shaders = ~0u;
   cmd->state.gfx.dirty = ~0u;
   cmd->state.gfx.descriptors.root_dirty = true;

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
}

void kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd);

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil);

void kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

struct kk_ptr kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment);

struct kk_ptr kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data,
                             uint32_t size, uint32_t alignment);

uint64_t kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                          struct kk_descriptor_state *desc);

void kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store);

bool kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                         bool rendering_to_whole_framebuffer,
                                         VkImageAspectFlags aspect);

enum kk_grid_mode {
   KK_GRID_DIRECT = 0u,
   KK_GRID_INDIRECT,
   /* Thread counts, then threadgroup size, like poly's grids */
   KK_GRID_INDIRECT_LOCAL,
};
struct kk_grid {
   enum kk_grid_mode mode;
   union {
      struct mtl_size size;
      uint64_t addr;
   };
};

static struct kk_grid
kk_grid_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct kk_grid){
      .mode = KK_GRID_DIRECT,
      .size = {x, y, z},
   };
}

static struct kk_grid
kk_grid_2d(uint32_t x, uint32_t y)
{
   return kk_grid_3d(x, y, 1u);
}

static struct kk_grid
kk_grid_1d(uint32_t x)
{
   return kk_grid_3d(x, 1u, 1u);
}

static struct kk_grid
kk_grid_indirect(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT,
      .addr = addr,
   };
}

static struct kk_grid
kk_grid_indirect_local(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT_LOCAL,
      .addr = addr,
   };
}

static bool
kk_grid_is_indirect(struct kk_grid grid)
{
   return grid.mode != KK_GRID_DIRECT;
}

void kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                         bool pre_gfx, enum libkk_program idx, void *data,
                         size_t data_size);

#define MESA_DISPATCH_PRECOMP kk_dispatch_precomp

/* Tags the next libkk_* precompiled dispatch for MESA_KK_STATS. Untagged
 * dispatches count as KK_ORIGIN_OTHER. */
static inline void
kk_precomp_origin(struct kk_cmd_buffer *cmd, enum kk_stat_origin origin)
{
   cmd->precomp_origin = origin;
}

void kk_gputime_note_pipe(struct kk_cmd_buffer *cmd,
                          enum kk_gputime_stage stage, uint64_t hash,
                          const uint32_t *groups, struct mtl_size local);

/* MESA_KK_STATS=2: a dispatch or mesh draw in the open encoder, groups NULL
 * when it is indirect. Only timed encoders record it. */
static inline void
kk_gputime_pipe(struct kk_cmd_buffer *cmd, enum kk_gputime_stage stage,
                uint64_t hash, const uint32_t *groups, struct mtl_size local)
{
   if (unlikely(cmd->gputime.open))
      kk_gputime_note_pipe(cmd, stage, hash, groups, local);
}

/* kk_gputime_pipe hash of an application shader */
static inline uint64_t
kk_gputime_shader_hash(const struct kk_shader *shader)
{
   uint64_t hash;
   memcpy(&hash, shader->vk.pipeline.cache_key, sizeof(hash));
   return hash;
}

void kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write,
                  enum kk_stat_origin origin);

/* A buffer copy region queued by vkCmdCopyBuffer2 */
struct kk_pending_copy {
   mtl_buffer *src;
   mtl_buffer *dst;
   uint64_t src_offset_B;
   uint64_t dst_offset_B;
   uint64_t src_addr;
   uint64_t dst_addr;
   uint32_t size_B;
};

void kk_cmd_flush_pending_copies(struct kk_cmd_buffer *cmd);

/* Records the queued buffer copies. Called before anything but a copy is
 * recorded: barriers, other compute work (cs_get_compute) and encoder ends
 * (cs_end), so they stay within their barrier interval and encoder. */
static inline void
kk_cmd_flush_copies(struct kk_cmd_buffer *cmd)
{
   if (unlikely(cmd->pending_copies.size))
      kk_cmd_flush_pending_copies(cmd);
}

void kk_cmd_buffer_set_label(struct kk_cmd_buffer *cb, const char *label);

/* MESA_KK_DEP_FENCES (struct kk_dep_state): exported for the recorder.
 * kk_dep_begin returns the command buffer's enum kk_dep_mode. */
PUBLIC uint32_t kk_dep_begin(VkCommandBuffer commandBuffer);
/* kk_dep_probe.c: the self-test of the drain passed (run or looked up at the
 * first call); false: no command buffer enters dependency mode in this
 * process (the setting itself stays as it is) */
bool kk_dep_probe_ok(struct kk_device *dev);
PUBLIC void kk_dep_op(VkCommandBuffer commandBuffer, uint32_t kind,
                      uint32_t tag, const uint32_t *producers, uint32_t count,
                      uint32_t flags);
PUBLIC void kk_dep_add(VkCommandBuffer commandBuffer,
                       const uint32_t *producers, uint32_t count,
                       uint32_t flags);
void kk_dep_take_slow(struct kk_cmd_buffer *cmd, enum kk_dep_kind kind);
void kk_dep_apply_slow(struct kk_cmd_buffer *cmd);
void kk_dep_note_slow(struct kk_cmd_buffer *cmd);
void kk_dep_use(struct kk_cmd_buffer *cmd, uint64_t key);
void kk_dep_unknown_work(struct kk_cmd_buffer *cmd);

/* At the entry point of a command of `kind`: takes the kk_dep_op naming it */
static inline void
kk_dep_take(struct kk_cmd_buffer *cmd, enum kk_dep_kind kind)
{
   if (unlikely(cmd->dep.mode) && cmd->dep.nest == 0u)
      kk_dep_take_slow(cmd, kind);
}

/* At the entry point of a command no kk_dep_op kind names, or whose work KK
 * cannot attribute: unknown work */
static inline void
kk_dep_untagged(struct kk_cmd_buffer *cmd)
{
   if (unlikely(cmd->dep.mode)) {
      if (cmd->dep.nest == 0u)
         cmd->dep.cur_tag = 0u;
      cmd->dep.cur_unknown = true;
      cmd->dep.unknown_pending = true;
      cmd->dep.want_full = true;
   }
}

/* The current command does work KK cannot attribute (it stays part of its
 * operation): unknown work */
static inline void
kk_dep_mark_unknown(struct kk_cmd_buffer *cmd)
{
   if (unlikely(cmd->dep.mode)) {
      cmd->dep.cur_unknown = true;
      cmd->dep.unknown_pending = true;
      cmd->dep.want_full = true;
   }
}

/* kk_dep_use key of an occlusion query slot */
static inline uint64_t
kk_dep_query_key(const void *pool, uint32_t query)
{
   return (((uint64_t)(uintptr_t)pool * 0x9E3779B97F4A7C15ull) ^
           (((uint64_t)query + 1u) * 0x165667B19E3779F9ull)) | 1u;
}

/* Work of the current command is about to be recorded into the open
 * encoder: its waits, and the encoder holds work of its operation */
static inline void
kk_dep_land(struct kk_cmd_buffer *cmd)
{
   struct kk_dep_state *d = &cmd->dep;
   if (likely(!d->mode))
      return;
   if (d->want_count || d->want_full || d->poisoned)
      kk_dep_apply_slow(cmd);
   if (d->noted_seq != d->seq || d->noted_tag != d->cur_tag ||
       d->cur_unknown || d->unknown_pending)
      kk_dep_note_slow(cmd);
}

/* A queue barrier (this encoder after earlier work of the queue, or later
 * work after this encoder); left out in dependency mode, where every encoder
 * waits by itself on what it needs */
static inline void
kk_cmd_queue_barrier(struct kk_cmd_buffer *cmd, void *encoder,
                     enum mtl_stages after_queue_stages,
                     enum mtl_stages before_stages)
{
   if (unlikely(cmd->dep.mode))
      return;
   mtl_barrier_after_queue_stages(encoder, after_queue_stages, before_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static inline void
kk_cmd_producer_barrier(struct kk_cmd_buffer *cmd, void *encoder,
                        enum mtl_stages after_stages,
                        enum mtl_stages before_stages)
{
   if (unlikely(cmd->dep.mode))
      return;
   mtl_barrier_after_stages(encoder, after_stages, before_stages,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

#endif
