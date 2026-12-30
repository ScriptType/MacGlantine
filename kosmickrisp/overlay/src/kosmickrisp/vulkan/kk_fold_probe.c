/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * MESA_KK_GS_FOLD self-test. Whether a geometry program folded into the
 * vertex stage (kk_nir_fold_gs.h) gives the picture and the memory of the
 * compute path depends on the GPU and on Metal's compiler, and not every chip
 * could be tried. So the first device of a driver build on a Mac draws one
 * small case both ways: triangles in perspective with a -1..1 depth range,
 * whose geometry program doubles each and writes its vertices to memory.
 * Its arithmetic is exact, as the games' is, for Metal rounds otherwise
 * differently in a kernel and in a vertex function. So colour, depth and
 * memory must be the same to the byte. If they are not, or the test cannot
 * run, nothing folds in this process.
 *
 * Only a pass is remembered. MESA_KK_DEBUG=gsfoldprobe tests again whatever
 * is remembered, =gsfoldprobefail corrupts one result (tests the way back).
 */

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "nir_builder.h"

#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "vk_internal_exts.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Bump when the test changes */
#define KK_FOLD_PROBE_REV 1u

#define KK_FOLD_PROBE_WIDTH 32u
#define KK_FOLD_PROBE_PRIMS 8u
#define KK_FOLD_PROBE_IMAGE (KK_FOLD_PROBE_WIDTH * KK_FOLD_PROBE_WIDTH * 4u)
/* Six vertices of 16 bytes per primitive */
#define KK_FOLD_PROBE_WRITES (KK_FOLD_PROBE_PRIMS * 6u * 16u)
/* Colour, depth, writes */
#define KK_FOLD_PROBE_SIZE (2u * KK_FOLD_PROBE_IMAGE + KK_FOLD_PROBE_WRITES)

static nir_variable *
probe_var(nir_builder *b, nir_variable_mode mode, const struct glsl_type *type,
          unsigned location, const char *name)
{
   nir_variable *var = nir_variable_create(b->shader, mode, type, name);
   var->data.location = location;
   return var;
}

static nir_def *
probe_mad(nir_builder *b, nir_def *x, double mul, double add)
{
   return nir_fadd_imm(b, nir_fmul_imm(b, x, mul), add);
}

/* Triangles spread over the picture and over a -1..1 depth range, w from 1
 * to 1.5 */
static nir_shader *
probe_vs(void)
{
   nir_builder build = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, NULL,
                                                      "kk-fold-probe-vs");
   nir_builder *b = &build;
   b->fp_math_ctrl = nir_fp_exact;
   nir_variable *pos = probe_var(b, nir_var_shader_out, glsl_vec4_type(),
                                 VARYING_SLOT_POS, "gl_Position");
   nir_variable *color = probe_var(b, nir_var_shader_out, glsl_vec4_type(),
                                   VARYING_SLOT_VAR0, "color");

   nir_def *id = nir_load_vertex_id(b);
   nir_def *prim = nir_u2f32(b, nir_udiv_imm(b, id, 3));
   nir_def *corner = nir_umod_imm(b, id, 3);
   nir_def *right = nir_b2f32(b, nir_ieq_imm(b, corner, 1));
   nir_def *up = nir_b2f32(b, nir_ieq_imm(b, corner, 2));

   nir_def *w = probe_mad(b, right, 0.5, 1.0);
   nir_def *x = nir_fadd(b, probe_mad(b, prim, 0.17, -0.9),
                         nir_fmul_imm(b, right, 0.8));
   nir_def *y = nir_fadd(b, probe_mad(b, prim, -0.11, 0.1),
                         nir_fmul_imm(b, up, 0.7));
   nir_def *z = nir_fadd(b, probe_mad(b, prim, -0.2, 0.7),
                         nir_fmul_imm(b, up, 0.25));
   nir_store_var(b, pos,
                 nir_vec4(b, nir_fmul(b, x, w), nir_fmul(b, y, w),
                          nir_fmul(b, z, w), w), 0xf);
   nir_store_var(b, color,
                 nir_vec4(b, right, up, probe_mad(b, prim, 0.125, 0.1),
                          nir_imm_float(b, 1.0)), 0xf);
   return b->shader;
}

/* Each triangle as it is and once more smaller, moved and turned; the
 * vertices go to the memory at the push constant's address too */
static nir_shader *
probe_gs(void)
{
   nir_builder build = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, NULL,
                                                      "kk-fold-probe-gs");
   nir_builder *b = &build;
   b->fp_math_ctrl = nir_fp_exact;
   const struct glsl_type *in = glsl_array_type(glsl_vec4_type(), 3, 0);
   nir_variable *pos_in =
      probe_var(b, nir_var_shader_in, in, VARYING_SLOT_POS, "pos_in");
   nir_variable *color_in =
      probe_var(b, nir_var_shader_in, in, VARYING_SLOT_VAR0, "color_in");
   nir_variable *pos = probe_var(b, nir_var_shader_out, glsl_vec4_type(),
                                 VARYING_SLOT_POS, "gl_Position");
   nir_variable *color = probe_var(b, nir_var_shader_out, glsl_vec4_type(),
                                   VARYING_SLOT_VAR0, "color");

   nir_def *base = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                          .base = 0, .range = 8);
   nir_def *prim = nir_load_primitive_id(b);
   for (unsigned v = 0; v < 6; v++) {
      const unsigned from = v < 3 ? v : (v + 1) % 3;
      nir_def *p = nir_load_deref(
         b, nir_build_deref_array_imm(b, nir_build_deref_var(b, pos_in), from));
      nir_def *c = nir_load_deref(
         b, nir_build_deref_array_imm(b, nir_build_deref_var(b, color_in), from));
      if (v >= 3) {
         p = nir_fmul(b, p, nir_imm_vec4(b, 0.6, -0.6, 0.9, 1.0));
         c = nir_fmul(b, c, nir_imm_vec4(b, 0.5, 1.0, 0.7, 1.0));
      }
      nir_def *at = nir_iadd_imm(b, nir_imul_imm(b, prim, 6 * 16), v * 16);
      nir_store_global(b, p, nir_iadd(b, base, nir_u2u64(b, at)),
                       .align_mul = 4);
      nir_store_var(b, pos, p, 0xf);
      nir_store_var(b, color, c, 0xf);
      nir_emit_vertex(b);
      if (v % 3 == 2)
         nir_end_primitive(b);
   }

   struct shader_info *info = &b->shader->info;
   info->gs.input_primitive = MESA_PRIM_TRIANGLES;
   info->gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   info->gs.vertices_in = 3;
   info->gs.vertices_out = 6;
   info->gs.invocations = 1;
   info->gs.active_stream_mask = 1;
   return b->shader;
}

static nir_shader *
probe_fs(void)
{
   nir_builder build = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                      "kk-fold-probe-fs");
   nir_builder *b = &build;
   nir_variable *color = probe_var(b, nir_var_shader_in, glsl_vec4_type(),
                                   VARYING_SLOT_VAR0, "color");
   nir_variable *out = probe_var(b, nir_var_shader_out, glsl_vec4_type(),
                                 FRAG_RESULT_DATA0, "out");
   nir_store_var(b, out, nir_load_var(b, color), 0xf);
   return b->shader;
}

struct probe {
   struct kk_device *dev;
   const struct vk_device_dispatch_table *vk;
   VkDevice device;
   VkQueue queue;

   VkBuffer buffer;
   VkDeviceMemory buffer_memory;
   uint8_t *map;
   VkDeviceAddress address;
   VkImage image[2]; /* colour, depth */
   VkDeviceMemory image_memory[2];
   VkImageView view[2];
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkCommandPool pool;
   VkFence fence;
};

static const VkFormat probe_formats[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                                          VK_FORMAT_D32_SFLOAT};
static const VkImageAspectFlags probe_aspects[2] = {VK_IMAGE_ASPECT_COLOR_BIT,
                                                    VK_IMAGE_ASPECT_DEPTH_BIT};

static VkResult
probe_memory(struct probe *p, uint32_t type_bits, VkDeviceSize size,
             VkMemoryPropertyFlags flags, VkDeviceMemory *memory)
{
   const struct kk_physical_device *pdev = kk_device_physical(p->dev);
   for (uint32_t i = 0; i < pdev->mem_type_count; i++) {
      if (!(type_bits & BITFIELD_BIT(i)) ||
          (pdev->mem_types[i].propertyFlags & flags) != flags)
         continue;
      const VkMemoryAllocateFlagsInfo address = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      const VkMemoryAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &address,
         .allocationSize = size,
         .memoryTypeIndex = i,
      };
      return p->vk->AllocateMemory(p->device, &info, NULL, memory);
   }
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

#define PROBE_TRY(call)                                                        \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS)                                                    \
         return r_;                                                            \
   } while (0)

static VkResult
probe_create_resources(struct probe *p)
{
   const VkBufferCreateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = KK_FOLD_PROBE_SIZE,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   PROBE_TRY(p->vk->CreateBuffer(p->device, &buffer, NULL, &p->buffer));
   VkMemoryRequirements req;
   p->vk->GetBufferMemoryRequirements(p->device, p->buffer, &req);
   PROBE_TRY(probe_memory(p, req.memoryTypeBits, req.size,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &p->buffer_memory));
   PROBE_TRY(p->vk->BindBufferMemory(p->device, p->buffer, p->buffer_memory, 0));
   PROBE_TRY(p->vk->MapMemory(p->device, p->buffer_memory, 0, VK_WHOLE_SIZE, 0,
                              (void **)&p->map));
   p->address = p->vk->GetBufferDeviceAddress(
      p->device, &(VkBufferDeviceAddressInfo){
                    .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                    .buffer = p->buffer});

   for (unsigned i = 0; i < 2; i++) {
      const VkImageCreateInfo image = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = probe_formats[i],
         .extent = {KK_FOLD_PROBE_WIDTH, KK_FOLD_PROBE_WIDTH, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  (i ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                     : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
      };
      PROBE_TRY(p->vk->CreateImage(p->device, &image, NULL, &p->image[i]));
      p->vk->GetImageMemoryRequirements(p->device, p->image[i], &req);
      PROBE_TRY(probe_memory(p, req.memoryTypeBits, req.size,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                             &p->image_memory[i]));
      PROBE_TRY(p->vk->BindImageMemory(p->device, p->image[i],
                                       p->image_memory[i], 0));
      const VkImageViewCreateInfo view = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = p->image[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = probe_formats[i],
         .subresourceRange = {probe_aspects[i], 0, 1, 0, 1},
      };
      PROBE_TRY(p->vk->CreateImageView(p->device, &view, NULL, &p->view[i]));
   }

   const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   PROBE_TRY(p->vk->CreateCommandPool(p->device, &pool, NULL, &p->pool));
   const VkFenceCreateInfo fence = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   return p->vk->CreateFence(p->device, &fence, NULL, &p->fence);
}

static VkResult
probe_create_pipeline(struct probe *p)
{
   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT,
      .size = sizeof(VkDeviceAddress),
   };
   const VkPipelineLayoutCreateInfo layout = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   PROBE_TRY(p->vk->CreatePipelineLayout(p->device, &layout, NULL, &p->layout));

   nir_shader *nir[3] = {probe_vs(), probe_gs(), probe_fs()};
   static const VkShaderStageFlagBits stage_bits[3] = {
      VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT};
   VkPipelineShaderStageNirCreateInfoMESA nir_infos[3];
   VkPipelineShaderStageCreateInfo stages[3];
   for (unsigned i = 0; i < 3; i++) {
      nir_infos[i] = (VkPipelineShaderStageNirCreateInfoMESA){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = nir[i],
      };
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[i],
         .stage = stage_bits[i],
         .pName = "main",
      };
   }

   const VkViewport viewport = {0, 0, KK_FOLD_PROBE_WIDTH, KK_FOLD_PROBE_WIDTH,
                                0, 1};
   const VkRect2D scissor = {{0, 0}, {KK_FOLD_PROBE_WIDTH, KK_FOLD_PROBE_WIDTH}};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &probe_formats[0],
      .depthAttachmentFormat = probe_formats[1],
   };
   const VkPipelineViewportDepthClipControlCreateInfoEXT clip_control = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
      .negativeOneToOne = true,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 3,
      .pStages = stages,
      .pVertexInputState =
         &(VkPipelineVertexInputStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState =
         &(VkPipelineInputAssemblyStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState =
         &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .pNext = &clip_control,
            .viewportCount = 1,
            .pViewports = &viewport,
            .scissorCount = 1,
            .pScissors = &scissor},
      .pRasterizationState =
         &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .lineWidth = 1.0f},
      .pMultisampleState =
         &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pDepthStencilState =
         &(VkPipelineDepthStencilStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = true,
            .depthWriteEnable = true,
            .depthCompareOp = VK_COMPARE_OP_LESS},
      .pColorBlendState =
         &(VkPipelineColorBlendStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &blend},
      .layout = p->layout,
   };
   VkResult result = p->vk->CreateGraphicsPipelines(
      p->device, VK_NULL_HANDLE, 1, &info, NULL, &p->pipeline);
   for (unsigned i = 0; i < 3; i++)
      ralloc_free(nir[i]);
   return result;
}

static void
probe_barrier(struct probe *p, VkCommandBuffer cmd, bool first)
{
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT,
   };
   VkImageMemoryBarrier2 images[2];
   for (unsigned i = 0; i < 2; i++) {
      images[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = p->image[i],
         .subresourceRange = {probe_aspects[i], 0, 1, 0, 1},
      };
   }
   const VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
      .imageMemoryBarrierCount = first ? 2 : 0,
      .pImageMemoryBarriers = images,
   };
   p->vk->CmdPipelineBarrier2(cmd, &dependency);
}

/* Draws the case into the buffer and copies it to out */
static VkResult
probe_draw(struct probe *p, uint8_t *out)
{
   memset(p->map, 0, KK_FOLD_PROBE_SIZE);

   const VkCommandBufferAllocateInfo allocate = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = p->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   PROBE_TRY(p->vk->AllocateCommandBuffers(p->device, &allocate, &cmd));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   PROBE_TRY(p->vk->BeginCommandBuffer(cmd, &begin));
   probe_barrier(p, cmd, true);

   VkRenderingAttachmentInfo attachments[2];
   for (unsigned i = 0; i < 2; i++) {
      attachments[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = p->view[i],
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   attachments[1].clearValue.depthStencil.depth = 1.0f;
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {KK_FOLD_PROBE_WIDTH, KK_FOLD_PROBE_WIDTH}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &attachments[0],
      .pDepthAttachment = &attachments[1],
   };
   p->vk->CmdBeginRendering(cmd, &rendering);
   p->vk->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
   const VkDeviceAddress writes = p->address + 2 * KK_FOLD_PROBE_IMAGE;
   p->vk->CmdPushConstants(cmd, p->layout, VK_SHADER_STAGE_GEOMETRY_BIT, 0,
                           sizeof(writes), &writes);
   p->vk->CmdDraw(cmd, KK_FOLD_PROBE_PRIMS * 3, 1, 0, 0);
   p->vk->CmdEndRendering(cmd);
   probe_barrier(p, cmd, false);

   for (unsigned i = 0; i < 2; i++) {
      const VkBufferImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = i * KK_FOLD_PROBE_IMAGE,
         .imageSubresource = {probe_aspects[i], 0, 0, 1},
         .imageExtent = {KK_FOLD_PROBE_WIDTH, KK_FOLD_PROBE_WIDTH, 1},
      };
      const VkCopyImageToBufferInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = p->image[i],
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstBuffer = p->buffer,
         .regionCount = 1,
         .pRegions = &region,
      };
      p->vk->CmdCopyImageToBuffer2(cmd, &copy);
   }
   probe_barrier(p, cmd, false);
   PROBE_TRY(p->vk->EndCommandBuffer(cmd));

   const VkCommandBufferSubmitInfo submit_cmd = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
   };
   const VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &submit_cmd,
   };
   PROBE_TRY(p->vk->ResetFences(p->device, 1, &p->fence));
   PROBE_TRY(p->vk->QueueSubmit2(p->queue, 1, &submit, p->fence));
   PROBE_TRY(p->vk->WaitForFences(p->device, 1, &p->fence, true, 5000000000ull));
   memcpy(out, p->map, KK_FOLD_PROBE_SIZE);
   return VK_SUCCESS;
}

static void
probe_finish(struct probe *p)
{
   p->vk->DestroyPipeline(p->device, p->pipeline, NULL);
   p->vk->DestroyPipelineLayout(p->device, p->layout, NULL);
   p->vk->DestroyFence(p->device, p->fence, NULL);
   p->vk->DestroyCommandPool(p->device, p->pool, NULL);
   for (unsigned i = 0; i < 2; i++) {
      p->vk->DestroyImageView(p->device, p->view[i], NULL);
      p->vk->DestroyImage(p->device, p->image[i], NULL);
      p->vk->FreeMemory(p->device, p->image_memory[i], NULL);
   }
   p->vk->DestroyBuffer(p->device, p->buffer, NULL);
   p->vk->FreeMemory(p->device, p->buffer_memory, NULL);
}

/* Bytes that differ in [at, at + size) */
static uint32_t
probe_differ(const uint8_t *a, const uint8_t *b, uint32_t at, uint32_t size)
{
   uint32_t count = 0;
   for (uint32_t i = at; i < at + size; i++)
      count += a[i] != b[i];
   return count;
}

static bool
probe_run(struct kk_device *dev, char *why, size_t why_size)
{
   struct probe p = {
      .dev = dev,
      .vk = &dev->exposed_dispatch_table,
      .device = kk_device_to_handle(dev),
      .queue = vk_queue_to_handle(&dev->queue.vk),
   };
   uint8_t *out[2] = {malloc(KK_FOLD_PROBE_SIZE), malloc(KK_FOLD_PROBE_SIZE)};
   bool pass = false;

   VkResult result = out[0] && out[1] ? probe_create_resources(&p)
                                      : VK_ERROR_OUT_OF_HOST_MEMORY;
   if (result == VK_SUCCESS)
      result = probe_create_pipeline(&p);
   dev->fold_probe_folded = false;
   if (result == VK_SUCCESS) {
      dev->fold_mode = KK_FOLD_MODE_NEVER;
      result = probe_draw(&p, out[0]);
   }
   if (result == VK_SUCCESS) {
      dev->fold_mode = KK_FOLD_MODE_NOW;
      result = probe_draw(&p, out[1]);
   }
   dev->fold_mode = KK_FOLD_MODE_COUNT;

   if (result != VK_SUCCESS) {
      snprintf(why, why_size, "did not run (VkResult %d)", result);
      goto done;
   }
   if (!dev->fold_probe_folded) {
      snprintf(why, why_size, "the case did not fold");
      goto done;
   }

   uint32_t lit = 0, written = 0;
   for (uint32_t i = 0; i < KK_FOLD_PROBE_IMAGE; i++)
      lit += out[0][i] != 0;
   for (uint32_t i = 0; i < KK_FOLD_PROBE_WRITES; i++)
      written += out[0][2 * KK_FOLD_PROBE_IMAGE + i] != 0;
   if (KK_DEBUG(GS_FOLD_PROBE_FAIL))
      out[1][KK_FOLD_PROBE_IMAGE] ^= 1;
   const uint32_t color = probe_differ(out[0], out[1], 0, KK_FOLD_PROBE_IMAGE);
   const uint32_t depth =
      probe_differ(out[0], out[1], KK_FOLD_PROBE_IMAGE, KK_FOLD_PROBE_IMAGE);
   const uint32_t writes = probe_differ(
      out[0], out[1], 2 * KK_FOLD_PROBE_IMAGE, KK_FOLD_PROBE_WRITES);
   if (lit < KK_FOLD_PROBE_IMAGE / 8 || written < KK_FOLD_PROBE_WRITES / 2)
      snprintf(why, why_size, "the case drew nothing");
   else if (color || depth || writes)
      snprintf(why, why_size, "%u colour, %u depth and %u memory bytes differ",
               color, depth, writes);
   else
      pass = true;

done:
   /* After a timeout the GPU may still use them */
   if (result != VK_TIMEOUT)
      probe_finish(&p);
   free(out[0]);
   free(out[1]);
   return pass;
}

static simple_mtx_t kk_fold_probe_mtx = SIMPLE_MTX_INITIALIZER;
/* The process's result: 0 not known, 1 pass, 2 failed */
static int kk_fold_probe_state;

void
kk_fold_probe_init(struct kk_device *dev)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (!pdev->settings.gs_fold || !dev->has_queue)
      return;

   simple_mtx_lock(&kk_fold_probe_mtx);
   const int64_t t0 = os_time_get_nano();
   const char *how = "process";
   char why[128] = "";
   if (!kk_fold_probe_state) {
      /* Per GPU, OS build and Metal version (the folder) and driver build */
      const uint8_t *id = pdev->vk.properties.shaderBinaryUUID;
      char name[96];
      snprintf(name, sizeof(name),
               ".gsfold-probe-ok-%02x%02x%02x%02x%02x%02x%02x%02x-r%u", id[0],
               id[1], id[2], id[3], id[4], id[5], id[6], id[7],
               KK_FOLD_PROBE_REV);
      const bool again =
         KK_DEBUG(GS_FOLD_PROBE) || KK_DEBUG(GS_FOLD_PROBE_FAIL);
      char *marker = kk_metal_cache_file(pdev->mtl_dev_handle, name);
      struct stat st;
      if (!again && marker && lstat(marker, &st) == 0 && S_ISREG(st.st_mode)) {
         how = "remembered";
         kk_fold_probe_state = 1;
      } else {
         how = "ran";
         kk_fold_probe_state = probe_run(dev, why, sizeof(why)) ? 1 : 2;
         if (kk_fold_probe_state == 1 && marker) {
            int fd =
               open(marker, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
            if (fd >= 0)
               close(fd);
         }
      }
      ralloc_free(marker);
   }
   const bool pass = kk_fold_probe_state == 1;
   fprintf(stderr, "kk: geometry fold self-test: %s (%s, %.1f ms)%s%s\n",
           pass ? "pass" : "FAILED, geometry programs keep the compute path",
           how, (os_time_get_nano() - t0) / 1e6, why[0] ? ": " : "", why);
   simple_mtx_unlock(&kk_fold_probe_mtx);

   /* Before the application has the device, so before its first pipeline */
   if (!pass)
      pdev->settings.gs_fold = false;
}
