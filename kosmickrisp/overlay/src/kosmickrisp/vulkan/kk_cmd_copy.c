/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/libkk/kk_copy.h"
#include "util/u_debug.h"

#include "util/format/u_format.h"
#include "util/simple_mtx.h"

#include <inttypes.h>
#include <stdio.h>

/* Each Metal buffer copy costs the GPU a fixed ~1.8 us however small it is.
 * Buffer copy regions of at most KK_COPY_SCATTER_MAX_B (of non-sparse
 * buffers) therefore wait in cmd->pending_copies, across copy commands and
 * buffer pairs, until anything but a copy is recorded (kk_cmd_flush_copies).
 * Commands not separated by a barrier may run in any order, so that is legal.
 * At least KK_COPY_SCATTER_MIN_REGIONS of them are copied by
 * libkk_copy_scatter dispatches of up to KK_COPY_SCATTER_CHUNK regions (a
 * table that fits one upload BO), fewer by Metal buffer copies. */
#define KK_COPY_SCATTER_MIN_REGIONS 4u
#define KK_COPY_SCATTER_MAX_B       4096u
#define KK_COPY_SCATTER_CHUNK       4096u
static_assert(KK_COPY_SCATTER_CHUNK * sizeof(struct libkk_copy_region) <=
                 KK_CMD_BO_SIZE,
              "a scatter table must fit an upload BO");

static void
kk_copy_blit(mtl_compute_encoder *encoder, const struct kk_pending_copy *copy)
{
   mtl_copy_from_buffer_to_buffer(encoder, copy->src, copy->src_offset_B,
                                  copy->dst, copy->dst_offset_B,
                                  copy->size_B);
}

/* MESA_KK_COPY_SCATTER_MIN: fewest queued regions copied by a dispatch */
static uint32_t
kk_copy_scatter_min_regions(void)
{
   static int min = -1;
   if (unlikely(min < 0))
      min = MAX2(debug_get_num_option("MESA_KK_COPY_SCATTER_MIN",
                                      KK_COPY_SCATTER_MIN_REGIONS),
                 1);
   return min;
}

void
kk_cmd_flush_pending_copies(struct kk_cmd_buffer *cmd)
{
   const uint32_t count = util_dynarray_num_elements(&cmd->pending_copies,
                                                     struct kk_pending_copy);
   const struct kk_pending_copy *copies = cmd->pending_copies.data;
   /* Empty the queue first: the dispatches re-enter cs_get_compute. The
    * data stays valid, nothing is queued while flushing. */
   util_dynarray_clear(&cmd->pending_copies);

   /* Copies are only queued with a compute encoder open, and it is flushed
    * before that one ends. */
   assert(cmd->metal.compute != NULL);
   if (count < kk_copy_scatter_min_regions()) {
      mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);
      for (uint32_t i = 0; i < count; i++)
         kk_copy_blit(encoder, &copies[i]);
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);
      kk_stat_add(KK_STAT_COPY_BLIT_REGIONS, count);
      return;
   }

   for (uint32_t first = 0; first < count;) {
      const uint32_t n = MIN2(count - first, KK_COPY_SCATTER_CHUNK);
      struct kk_ptr table =
         kk_pool_alloc(cmd, n * sizeof(struct libkk_copy_region), 8u);
      /* The command buffer is in the error state now */
      if (unlikely(!table.cpu))
         return;

      struct libkk_copy_region *regions = table.cpu;
      for (uint32_t i = 0; i < n; i++) {
         const struct kk_pending_copy *copy = &copies[first + i];
         regions[i] = (struct libkk_copy_region){
            .src = copy->src_addr,
            .dst = copy->dst_addr,
            .size_B = copy->size_B,
         };
      }

      /* Ordered against other transfers like a blit: barriers the copies
       * need cover MTL_STAGE_DISPATCH as well. */
      kk_precomp_origin(cmd, KK_ORIGIN_COPY);
      libkk_copy_scatter(cmd, kk_grid_1d(n * 32u), false, table.gpu);
      kk_stat_inc(KK_STAT_COPY_SCATTER_DISPATCHES);
      kk_stat_add(KK_STAT_COPY_SCATTER_REGIONS, n);
      first += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, pCopyBufferInfo->dstBuffer);
   kk_dep_take(cmd, KK_DEP_KIND_COPY);

   /* Unmapped sparse pages are fine for a blit, not for shader access */
   const bool queue = !src->sparse && !dst->sparse;
   mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);
   uint32_t blits = 0;
   uint64_t bytes = 0;
   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *region = &pCopyBufferInfo->pRegions[i];
      bytes += region->size;
      const struct kk_pending_copy copy = {
         .src = src->metal.handle,
         .dst = dst->metal.handle,
         .src_offset_B = kk_buffer_mtl_offset(src, region->srcOffset),
         .dst_offset_B = kk_buffer_mtl_offset(dst, region->dstOffset),
         .src_addr = vk_buffer_address(&src->vk, region->srcOffset),
         .dst_addr = vk_buffer_address(&dst->vk, region->dstOffset),
         .size_B = region->size,
      };
      if (queue && region->size <= KK_COPY_SCATTER_MAX_B) {
         util_dynarray_append(&cmd->pending_copies, copy);
      } else {
         kk_copy_blit(encoder, &copy);
         blits++;
      }
   }
   kk_stat_add(KK_STAT_COPY_BLIT_REGIONS, blits);
   /* Queued regions clear the chain of the stage they run at when they are
    * flushed (libkk_copy_scatter dispatches through kk_dispatch_precomp) */
   if (blits)
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);
   kk_census_cmd(bytes);

   /* Bounds the queue */
   if (util_dynarray_num_elements(&cmd->pending_copies,
                                  struct kk_pending_copy) >=
       KK_COPY_SCATTER_CHUNK)
      kk_cmd_flush_pending_copies(cmd);
}

struct kk_buffer_image_copy_info {
   struct mtl_buffer_image_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_buffer_image_copy_info
vk_buffer_image_copy_to_mtl_buffer_image_copy(
   const VkBufferImageCopy2 *region, const struct kk_image_plane *plane)
{
   struct kk_buffer_image_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
      p_format = util_format_get_depth_only(p_format);
   } else if (region->imageSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
      p_format = PIPE_FORMAT_S8_UINT;
   } else
      copy.mtl_data.options = MTL_BLIT_OPTION_NONE;

   const uint32_t buffer_width = region->bufferRowLength
                                    ? region->bufferRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->bufferImageHeight
                                     ? region->bufferImageHeight
                                     : region->imageExtent.height;

   const uint32_t buffer_stride_B =
      util_format_get_stride(p_format, buffer_width);
   const uint64_t buffer_size_2d_B =
      util_format_get_2d_size(p_format, buffer_stride_B, buffer_height);

   /* Metal requires this value to be 0 for 2D images, otherwise the number of
    * bytes between each 2D image of a 3D texture */
   copy.mtl_data.buffer_2d_image_size_B =
      plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   copy.mtl_data.buffer_stride_B = buffer_stride_B;
   copy.mtl_data.image_size = vk_extent_3d_to_mtl_size(&region->imageExtent);
   copy.mtl_data.image_origin =
      vk_offset_3d_to_mtl_origin(&region->imageOffset);
   copy.mtl_data.image_level = region->imageSubresource.mipLevel;
   copy.buffer_slice_size_B = buffer_size_2d_B;

   return copy;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyBufferToImageInfo->dstImage);
   kk_dep_take(cmd, KK_DEP_KIND_COPY);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);
   uint64_t bytes = 0;
   for (int r = 0; r < pCopyBufferToImageInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
         bytes += info.buffer_slice_size_B;
      }
   }
   kk_census_cmd(bytes);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyImageToBufferInfo->dstBuffer);
   kk_dep_take(cmd, KK_DEP_KIND_COPY);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);
   uint64_t bytes = 0;
   for (unsigned r = 0; r < pCopyImageToBufferInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
         bytes += info.buffer_slice_size_B;
      }
   }
   kk_census_cmd(bytes);
}

/* Metal wants the buffer offset of a copy to be a multiple of the texel or block
 * size (MTL4ComputeCommandEncoder.h, copyFromTexture:toBuffer:), at most 16 */
#define KK_COPY_BUFFER_ALIGN_B 16u

/* Copies images by doing a texture->buffer->texture transfer. Returns the new
 * buffer offset for subsequent copies. */
static size_t
copy_through_buffer(struct kk_cmd_buffer *cmd, struct kk_image *src,
                    uint32_t src_index, struct kk_image *dst,
                    uint32_t dst_index, mtl_buffer *buffer,
                    size_t buffer_offset, const VkImageCopy2 *region)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* Handle depth/stencil for copies to/from compatible color formats */
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum mtl_blit_options src_options = MTL_BLIT_OPTION_NONE;
   if (region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      src_format = util_format_get_depth_only(src_format);
      src_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->srcSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      src_format = PIPE_FORMAT_S8_UINT;
      src_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   enum pipe_format dst_format = dst_plane->layout.format.pipe;
   enum mtl_blit_options dst_options = MTL_BLIT_OPTION_NONE;
   if (region->dstSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      dst_format = util_format_get_depth_only(dst_format);
      dst_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->dstSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      dst_format = PIPE_FORMAT_S8_UINT;
      dst_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   bool is_src_compressed = util_format_is_compressed(src_format);
   bool is_dst_compressed = util_format_is_compressed(dst_format);

   mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);

   const uint32_t buffer_stride_B =
      util_format_get_stride(src_format, region->extent.width);
   const uint64_t buffer_size_2d_B = util_format_get_2d_size(
      src_format, buffer_stride_B, region->extent.height);

   struct kk_buffer_image_copy_info info;

   /* Metal requires this value to be 0 for 2D images, otherwise the number
    * of bytes between each 2D image of a 3D texture */
   info.mtl_data.buffer_2d_image_size_B =
      src_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   info.mtl_data.buffer_stride_B = buffer_stride_B;
   info.mtl_data.buffer = buffer;
   info.buffer_slice_size_B = buffer_size_2d_B;

   struct mtl_size src_size = vk_extent_3d_to_mtl_size(&region->extent);
   struct mtl_size dst_size = vk_extent_3d_to_mtl_size(&region->extent);
   /* Need to adjust size to block dimensions */
   if (is_src_compressed) {
      dst_size.x = util_format_get_nblocksx(src_format, dst_size.x);
      dst_size.y = util_format_get_nblocksy(src_format, dst_size.y);
      dst_size.z = util_format_get_nblocksz(src_format, dst_size.z);
   }
   if (is_dst_compressed) {
      dst_size.x *= util_format_get_blockwidth(dst_format);
      dst_size.y *= util_format_get_blockheight(dst_format);
      dst_size.z *= util_format_get_blockdepth(dst_format);

      /* Whole blocks can reach over the edge of a small or odd-sized level;
       * Metal wants the size clamped to it (copyFromBuffer:sourceSize:) */
      const uint32_t level = region->dstSubresource.mipLevel;
      dst_size.x = MIN2(dst_size.x, u_minify(dst_plane->layout.width_px, level) -
                                       region->dstOffset.x);
      dst_size.y = MIN2(dst_size.y, u_minify(dst_plane->layout.height_px, level) -
                                       region->dstOffset.y);
   }

   /* After adjusting for compression, sanitize destination extents for 1D/2D */
   if (dst_plane->layout.height_px == 1)
      dst_size.y = 1;
   if (dst_plane->layout.depth_px == 1)
      dst_size.z = 1;

   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   /* Texture->Buffer->Texture */
   /* TODO_KOSMICKRISP:
    *
    * 1. We don't handle 3D to 2D array nor vice-versa in this path. Unsure if
    * it's even needed, can compressed textures be 3D?
    *
    * 2. Split into texture to buffer then buffers to texture to reduce
    * dependencies.
    */
   for (uint32_t slice_idx = 0;
        slice_idx <
        vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
        ++slice_idx) {
      info.mtl_data.image = src_plane->mtl_handle;
      info.mtl_data.image_size = src_size;
      info.mtl_data.image_origin = src_origin;
      info.mtl_data.image_slice =
         region->srcSubresource.baseArrayLayer + slice_idx;
      info.mtl_data.image_level = region->srcSubresource.mipLevel;
      info.mtl_data.buffer_offset_B = buffer_offset;
      info.mtl_data.options = src_options;
      mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);

      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      info.mtl_data.image = dst_plane->mtl_handle;
      info.mtl_data.image_size = dst_size;
      info.mtl_data.image_origin = dst_origin;
      info.mtl_data.image_slice =
         region->dstSubresource.baseArrayLayer + slice_idx;
      info.mtl_data.image_level = region->dstSubresource.mipLevel;
      info.mtl_data.options = dst_options;
      mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);

      buffer_offset += info.buffer_slice_size_B * region->extent.depth;
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   return align64(buffer_offset, KK_COPY_BUFFER_ALIGN_B);
}

static bool
can_do_image_to_image_copy(struct kk_image *src, uint32_t src_index,
                           struct kk_image *dst, uint32_t dst_index)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum pipe_format dst_format = dst_plane->layout.format.pipe;

   /* Metal validation fails for image-to-image copies if the dimension is
    * relevant to the image type and not a multiple of the block dimension.
    * Since 1D textures are emulated as 2D, this causes problems with
    * compressed 1D textures.
    *
    * However, Metal documentation also states:
    *
    *    If the block extends outside the bounds of the texture, clamp
    *    sourceSize to the edge of the texture.
    *
    * So this may be a bug in the validation layer. Routing to the buffer copy
    * path avoids it.
    */
   if (src->vk.image_type == VK_IMAGE_TYPE_1D &&
       util_format_is_compressed(src_format))
      return false;

   return src_format == dst_format && src_plane->layout.sample_count_sa ==
                                         dst_plane->layout.sample_count_sa;
}

/* Copies images through Metal's texture->texture copy mechanism */
static void
copy_image(struct kk_cmd_buffer *cmd, struct kk_image *src, uint32_t src_index,
           struct kk_image *dst, uint32_t dst_index, const VkImageCopy2 *region)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd, KK_ORIGIN_COPY);
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* From the Vulkan 1.3.217 spec:
    *
    *    "When copying between compressed and uncompressed formats the
    *    extent members represent the texel dimensions of the source image
    *    and not the destination."
    */
   const VkExtent3D extent_px =
      vk_image_sanitize_extent(&src->vk, region->extent);

   size_t src_slice = region->srcSubresource.baseArrayLayer;
   size_t src_level = region->srcSubresource.mipLevel;
   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_size size = {.x = extent_px.width,
                           .y = extent_px.height,
                           .z = extent_px.depth};
   size_t dst_slice = region->dstSubresource.baseArrayLayer;
   size_t dst_level = region->dstSubresource.mipLevel;
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   /* When copying 3D to 2D layered or vice-versa, we need to change the 3D
    * size to 2D and iterate on the layer count of the 2D image (which is the
    * same as the depth of the 3D) and adjust origin and slice accordingly */
   uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layer_count =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   size_t *src_increase = &src_slice;
   size_t *dst_increase = &dst_slice;

   if (layer_count < dst_layer_count) { /* 3D to 2D layered */
      layer_count = dst_layer_count;
      src_increase = &src_origin.z;
      size.z = 1u;
   } else if (dst_layer_count < layer_count) { /* 2D layered to 3D */
      dst_increase = &dst_origin.z;
      size.z = 1u;
   }
   for (uint32_t l = 0; l < layer_count;
        ++l, ++(*src_increase), ++(*dst_increase)) {
      mtl_copy_from_texture_to_texture(
         encoder, src_plane->mtl_handle, src_slice, src_level, src_origin, size,
         dst_plane->mtl_handle, dst_slice, dst_level, dst_origin);
   }
}

enum kk_copy_path {
   KK_COPY_PATH_SAME,
   KK_COPY_PATH_BUFFER,
};

/* MESA_KK_STATS: counts an image copy region and prints one kkcopy line per
 * kind of region the first time it is copied */
static void
kk_copy_image_stat(const struct kk_image *src, const struct kk_image_plane *sp,
                   const struct kk_image *dst, const struct kk_image_plane *dp,
                   const VkImageCopy2 *region, enum kk_copy_path path)
{
   static const enum kk_stat stats[] = {
      [KK_COPY_PATH_SAME] = KK_STAT_COPY_IMAGE_REGIONS,
      [KK_COPY_PATH_BUFFER] = KK_STAT_COPY_IMAGE_BUFFER_REGIONS,
   };
   static const char *const names[] = {"same", "buffer"};
   static simple_mtx_t mtx = SIMPLE_MTX_INITIALIZER;
   static uint64_t seen[256];
   static unsigned seen_count;

   const enum pipe_format sf = sp->layout.format.pipe;
   const enum pipe_format df = dp->layout.format.pipe;
   const uint32_t layers =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t bytes =
      util_format_get_2d_size(sf,
                              util_format_get_stride(sf, region->extent.width),
                              region->extent.height) *
      region->extent.depth * layers;

   kk_stat_inc(stats[path]);
   kk_stat_add(KK_STAT_COPY_IMAGE_BYTES, bytes);
   if (path == KK_COPY_PATH_BUFFER)
      kk_stat_add(KK_STAT_COPY_IMAGE_BUFFER_BYTES, bytes);

   const bool src_pfv = sp->layout.usage & MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW;
   const bool dst_pfv = dp->layout.usage & MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW;
   uint64_t key = (uint64_t)sf | (uint64_t)df << 16 |
                  (uint64_t)region->extent.width << 32 |
                  (uint64_t)region->extent.height << 48;
   key ^= ((uint64_t)path << 4 | src_pfv << 2 | dst_pfv << 3 |
           sp->layout.sample_count_sa << 8 | (uint64_t)layers << 16)
          * 0x9e3779b97f4a7c15ull;

   simple_mtx_lock(&mtx);
   bool found = false;
   for (unsigned i = 0; i < seen_count && !found; i++)
      found = seen[i] == key;
   if (!found && seen_count < ARRAY_SIZE(seen)) {
      seen[seen_count++] = key;
      fprintf(stderr,
              "kkcopy path=%s src=%s dst=%s extent=%ux%ux%u layers=%u "
              "samples=%u/%u bytes=%u src_pfv=%d dst_pfv=%d src_type=%d "
              "dst_type=%d src_linear=%d dst_linear=%d src_usage=0x%x "
              "dst_usage=0x%x\n",
              names[path], util_format_short_name(sf),
              util_format_short_name(df), region->extent.width,
              region->extent.height, region->extent.depth, layers,
              sp->layout.sample_count_sa, dp->layout.sample_count_sa, bytes,
              src_pfv, dst_pfv, src->vk.image_type, dst->vk.image_type,
              sp->layout.linear, dp->layout.linear, sp->layout.usage,
              dp->layout.usage);
   }
   simple_mtx_unlock(&mtx);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(kk_image, dst, pCopyImageInfo->dstImage);
   kk_dep_take(cmd, KK_DEP_KIND_COPY);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   size_t buffer_size = 0u;
   uint64_t bytes = 0u;

   /* Copy as much as we can through Metal's image to image copy that only
    * supports same format and sample count while getting the required buffer
    * size for image->buffer->image copy. */
   for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      uint8_t dst_index =
         kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);
      struct kk_image_plane *src_plane = &src->planes[src_index];
      struct kk_image_plane *dst_plane = &dst->planes[dst_index];
      enum kk_copy_path path;

      if (can_do_image_to_image_copy(src, src_index, dst, dst_index)) {
         copy_image(cmd, src, src_index, dst, dst_index, region);
         path = KK_COPY_PATH_SAME;
      } else {
         enum pipe_format src_format = src_plane->layout.format.pipe;
         const uint32_t buffer_stride_B =
            util_format_get_stride(src_format, region->extent.width);
         const uint64_t buffer_size_2d_B = util_format_get_2d_size(
            src_format, buffer_stride_B, region->extent.height);
         const uint32_t layer_count =
            vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
         /* Keep the same aligned layout as copy_through_buffer. A single
          * region fits an image, but the list may repeat the same region. */
         const uint64_t region_B =
            buffer_size_2d_B * region->extent.depth * layer_count;
         if (unlikely(region_B > UINT64_MAX - (KK_COPY_BUFFER_ALIGN_B - 1) ||
                      __builtin_add_overflow(buffer_size,
                                             align64(region_B, KK_COPY_BUFFER_ALIGN_B),
                                             &buffer_size))) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         path = KK_COPY_PATH_BUFFER;
      }
      if (unlikely(kk_stats_enabled))
         kk_copy_image_stat(src, src_plane, dst, dst_plane, region, path);
      if (unlikely(kk_census_enabled)) {
         const enum pipe_format sf = src_plane->layout.format.pipe;
         bytes += (uint64_t)util_format_get_2d_size(
                     sf, util_format_get_stride(sf, region->extent.width),
                     region->extent.height) *
                  region->extent.depth *
                  vk_image_subresource_layer_count(&src->vk,
                                                   &region->srcSubresource);
      }
   }
   kk_census_cmd(bytes);

   /* Copy source image to buffer then to the destination image for those
    * regions that image to image was not possible. */
   if (buffer_size) {
      struct kk_ptr buf =
         kk_pool_alloc(cmd, buffer_size, KK_COPY_BUFFER_ALIGN_B);
      if (unlikely(!buf.gpu))
         return;

      size_t buffer_offset = buf.offset;
      for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
         const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
         uint8_t src_index =
            kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
         uint8_t dst_index =
            kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);
         if (!can_do_image_to_image_copy(src, src_index, dst, dst_index))
            buffer_offset =
               copy_through_buffer(cmd, src, src_index, dst, dst_index,
                                   buf.buffer, buffer_offset, region);
      }
   }
}
