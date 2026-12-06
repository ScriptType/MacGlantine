/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#include "mtl_sparse.h"

/* TODO_KOSMICKRISP Remove */
#include "kk_image_layout.h"
#include "kk_private.h"

#include <Metal/MTL4CommandQueue.h>
#include <Metal/Metal.h>

#include <stdio.h>
#include <string.h>

#define PAGE MTLSparsePageSize16

struct mtl_size
mtl_sparse_texture_tile_size(mtl_device *device, enum mtl_texture_type type,
                             enum mtl_pixel_format format)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLSize s = [dev sparseTileSizeWithTextureType:(MTLTextureType)type
                                         pixelFormat:(MTLPixelFormat)format
                                         sampleCount:1
                                      sparsePageSize:PAGE];
      return (struct mtl_size){s.width, s.height, s.depth};
   }
}

static MTLTextureDescriptor *
sparse_descriptor(const struct kk_image_layout *layout)
{
   MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
   d.textureType = (MTLTextureType)layout->type;
   d.pixelFormat = layout->format.mtl;
   d.width = layout->width_px;
   d.height = layout->height_px;
   d.depth = layout->depth_px;
   d.mipmapLevelCount = layout->levels;
   d.sampleCount = layout->sample_count_sa;
   d.arrayLength = layout->layers;
   d.usage = (MTLTextureUsage)layout->usage;
   d.storageMode = MTLStorageModePrivate;
   d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
   d.allowGPUOptimizedContents = NO;
   d.placementSparsePageSize = PAGE;
   return d;
}

mtl_texture *
mtl_new_texture_placement_sparse(mtl_device *device,
                                 const struct kk_image_layout *layout)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      return [dev newTextureWithDescriptor:sparse_descriptor(layout)];
   }
}

static void
texture_info(id<MTLTexture> t, struct mtl_sparse_texture_info *info)
{
   /* firstMipmapInTail and tailSizeInBytes are @optional */
   info->first_mip_in_tail =
      [t respondsToSelector:@selector(firstMipmapInTail)]
         ? (uint32_t)t.firstMipmapInTail
         : (uint32_t)t.mipmapLevelCount;
   info->tail_B = [t respondsToSelector:@selector(tailSizeInBytes)]
                     ? t.tailSizeInBytes
                     : 0u;
   info->tier = (uint32_t)t.sparseTextureTier;
}

void
mtl_sparse_texture_get_info(mtl_device *device, mtl_texture *texture,
                            struct mtl_sparse_texture_info *info)
{
   @autoreleasepool {
      id<MTLTexture> t = (id<MTLTexture>)texture;
      texture_info(t, info);
      info->tile_px = mtl_sparse_texture_tile_size(
         device, (enum mtl_texture_type)t.textureType,
         (enum mtl_pixel_format)t.pixelFormat);
   }
}

mtl_texture *
mtl_new_sparse_flush_texture(mtl_device *device)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
      d.textureType = MTLTextureType2D;
      d.pixelFormat = MTLPixelFormatR8Unorm;
      d.width = d.height = 128;
      /* ShaderWrite: tier 1, like the textures whose unmaps are lazy, so its
       * map is of the kind that applies them. Tier-2 unmaps apply at once. */
      d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      d.storageMode = MTLStorageModePrivate;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      d.allowGPUOptimizedContents = NO;
      d.placementSparsePageSize = PAGE;
      return [dev newTextureWithDescriptor:d];
   }
}

void
mtl_command_queue_update_texture_mappings(
   mtl_command_queue *queue, mtl_texture *texture, mtl_heap *heap,
   const struct mtl_update_sparse_texture_mapping_operation *ops,
   uint32_t count)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      /* Bounded batches on the stack: no allocation that could fail */
      MTL4UpdateSparseTextureMappingOperation mops[64];
      for (uint32_t i = 0; i < count; i++) {
         mops[i % 64] = (MTL4UpdateSparseTextureMappingOperation){
            .mode = (MTLSparseTextureMappingMode)ops[i].mode,
            .textureRegion = MTLRegionMake3D(ops[i].origin.x, ops[i].origin.y,
                                             ops[i].origin.z, ops[i].size.x,
                                             ops[i].size.y, ops[i].size.z),
            .textureLevel = ops[i].level,
            .textureSlice = ops[i].slice,
            .heapOffset = ops[i].heap_offset,
         };
         if (i % 64 == 63 || i + 1 == count) {
            [q updateTextureMappings:(id<MTLTexture>)texture
                                heap:(id<MTLHeap>)heap
                          operations:mops
                               count:i % 64 + 1];
         }
      }
   }
}

/* Probe */

#define PROBE_FAIL(...)                                                        \
   do {                                                                        \
      snprintf(reason, reason_size, __VA_ARGS__);                              \
      goto out;                                                                \
   } while (0)

bool
mtl_device_probe_sparse_textures(mtl_device *device, bool *strict,
                                 char *reason, size_t reason_size)
{
   bool ok = false;
   *strict = false;
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      id<MTLHeap> heap = nil;
      id<MTLBuffer> heap_buf = nil, rb = nil, sb = nil, fb = nil;
      id<MTLTexture> tex = nil;
      id<MTLResidencySet> rs = nil;
      id<MTL4CommandQueue> q = nil;
      id<MTL4CommandAllocator> alloc = nil;
      id<MTL4CommandBuffer> cb = nil;
      id<MTLSharedEvent> ev = nil;
      /* GPU work may still use the objects: Metal 4 command buffers do not
       * retain resources, so they must not be released then. */
      bool in_flight = false;
      @try {
      snprintf(reason, reason_size, "ok");

      if (![dev supportsFamily:MTLGPUFamilyApple7])
         PROBE_FAIL("not Apple7");
      if (@available(macOS 26.4, *)) {
         if ([dev respondsToSelector:@selector(supportsPlacementSparse)] &&
             !dev.supportsPlacementSparse)
            PROBE_FAIL("supportsPlacementSparse = NO");
      }
      if ([dev sparseTileSizeInBytesForSparsePageSize:PAGE] !=
          MTL_SPARSE_TEXTURE_TILE_B)
         PROBE_FAIL("tile bytes %lu",
                    (unsigned long)[dev sparseTileSizeInBytesForSparsePageSize:PAGE]);

      /* R8 2D array, 2 slices, worst-case usage (ShaderWrite gives tier 1) */
      MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
      d.textureType = MTLTextureType2DArray;
      d.pixelFormat = MTLPixelFormatR8Unorm;
      d.width = d.height = 256;
      d.arrayLength = 2;
      d.mipmapLevelCount = 9;
      d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
      d.storageMode = MTLStorageModePrivate;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      d.allowGPUOptimizedContents = NO;
      d.placementSparsePageSize = PAGE;
      tex = [dev newTextureWithDescriptor:d];
      if (!tex)
         PROBE_FAIL("texture creation failed");
      struct mtl_sparse_texture_info info;
      texture_info(tex, &info);
      MTLSize tile = [dev sparseTileSizeWithTextureType:MTLTextureType2DArray
                                            pixelFormat:MTLPixelFormatR8Unorm
                                            sampleCount:1
                                         sparsePageSize:PAGE];
      if (info.tier < 1)
         PROBE_FAIL("tier %u", info.tier);
      if (tile.width != 128 || tile.height != 128)
         PROBE_FAIL("R8 tile %lux%lu", (unsigned long)tile.width,
                    (unsigned long)tile.height);
      if (info.first_mip_in_tail < 1 || info.first_mip_in_tail >= 9 ||
          info.tail_B == 0 || info.tail_B > 4 * MTL_SPARSE_TEXTURE_TILE_B)
         PROBE_FAIL("tail: first level %u, %llu B", info.first_mip_in_tail,
                    (unsigned long long)info.tail_B);

      /* KK-style heap (as mtl_new_heap) with a buffer over all of it */
      const uint64_t tile_B = MTL_SPARSE_TEXTURE_TILE_B;
      MTLHeapDescriptor *hd = [[MTLHeapDescriptor new] autorelease];
      hd.type = MTLHeapTypePlacement;
      hd.resourceOptions = (MTLResourceOptions)KK_MTL_RESOURCE_OPTIONS;
      hd.size = 4 * tile_B;
      hd.sparsePageSize = PAGE;
      hd.maxCompatiblePlacementSparsePageSize = PAGE;
      heap = [dev newHeapWithDescriptor:hd];
      if (!heap)
         PROBE_FAIL("heap creation failed");
      heap_buf = [heap newBufferWithLength:4 * tile_B
                                   options:(MTLResourceOptions)KK_MTL_RESOURCE_OPTIONS
                                    offset:0];
      rb = [dev newBufferWithLength:4 * tile_B
                            options:MTLResourceStorageModeShared];
      if (!heap_buf || !rb)
         PROBE_FAIL("buffer creation failed");
      uint8_t *hp = heap_buf.contents, *rp = rb.contents;
      memset(hp, 0xA5, tile_B);
      memset(hp + tile_B, 0, tile_B);
      memset(rp, 0xEE, 2 * tile_B);
      memset(rp + 2 * tile_B, 0x3C, 2 * tile_B);

      MTLResidencySetDescriptor *rd =
         [[MTLResidencySetDescriptor new] autorelease];
      rs = [dev newResidencySetWithDescriptor:rd error:nil];
      q = [dev newMTL4CommandQueue];
      alloc = [dev newCommandAllocator];
      cb = [dev newCommandBuffer];
      ev = [dev newSharedEvent];
      if (!rs || !q || !alloc || !cb || !ev)
         PROBE_FAIL("queue objects");
      [rs addAllocation:heap];
      [rs addAllocation:tex];
      [rs addAllocation:rb];
      [rs commit];
      [q addResidencySet:rs];

      /* slice 1: level-0 tile (1,0) -> heap tile 0, tail -> heap tile 1 */
      MTL4UpdateSparseTextureMappingOperation ops[2] = {
         {.mode = MTLSparseTextureMappingModeMap,
          .textureRegion = MTLRegionMake3D(1, 0, 0, 1, 1, 1),
          .textureLevel = 0,
          .textureSlice = 1,
          .heapOffset = 0},
         {.mode = MTLSparseTextureMappingModeMap,
          .textureRegion = MTLRegionMake3D(0, 0, 0, 1, 1, 1),
          .textureLevel = info.first_mip_in_tail,
          .textureSlice = 1,
          .heapOffset = 1},
      };
      in_flight = true;
      [q updateTextureMappings:tex heap:heap operations:ops count:2];
      [q signalEvent:ev value:1];
      if (![ev waitUntilSignaledValue:1 timeoutMS:1000])
         PROBE_FAIL("mapping signal timed out");
      in_flight = false;

      [cb beginCommandBufferWithAllocator:alloc];
      id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e barrierAfterQueueStages:MTLStageResourceState
                    beforeStages:MTLStageAll
               visibilityOptions:MTL4VisibilityOptionResourceAlias];
      /* mapped tile, a never-mapped tile of slice 1, and slice 0 */
      [e copyFromTexture:tex sourceSlice:1 sourceLevel:0
                    sourceOrigin:MTLOriginMake(128, 0, 0)
                      sourceSize:MTLSizeMake(128, 128, 1)
                        toBuffer:rb
               destinationOffset:0
          destinationBytesPerRow:128
        destinationBytesPerImage:tile_B];
      [e copyFromTexture:tex sourceSlice:1 sourceLevel:0
                    sourceOrigin:MTLOriginMake(5, 5, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb
               destinationOffset:tile_B
          destinationBytesPerRow:1
        destinationBytesPerImage:1];
      [e copyFromTexture:tex sourceSlice:0 sourceLevel:0
                    sourceOrigin:MTLOriginMake(200, 7, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb
               destinationOffset:tile_B + 1
          destinationBytesPerRow:1
        destinationBytesPerImage:1];
      [e barrierAfterEncoderStages:MTLStageBlit
               beforeEncoderStages:MTLStageBlit
                 visibilityOptions:MTL4VisibilityOptionDevice];
      /* blit-fill the mapped tile and the first tail level */
      [e copyFromBuffer:rb sourceOffset:2 * tile_B
           sourceBytesPerRow:128
         sourceBytesPerImage:tile_B
                  sourceSize:MTLSizeMake(128, 128, 1)
                   toTexture:tex
            destinationSlice:1
            destinationLevel:0
           destinationOrigin:MTLOriginMake(128, 0, 0)];
      uint32_t tw = 256u >> info.first_mip_in_tail;
      [e copyFromBuffer:rb sourceOffset:2 * tile_B
           sourceBytesPerRow:tw
         sourceBytesPerImage:tw * tw
                  sourceSize:MTLSizeMake(tw, tw, 1)
                   toTexture:tex
            destinationSlice:1
            destinationLevel:info.first_mip_in_tail
           destinationOrigin:MTLOriginMake(0, 0, 0)];
      [e endEncoding];
      [cb endCommandBuffer];
      in_flight = true;
      [q commit:&cb count:1];
      [q signalEvent:ev value:2];
      if (![ev waitUntilSignaledValue:2 timeoutMS:1000])
         PROBE_FAIL("GPU work timed out");
      in_flight = false;

      for (uint64_t i = 0; i < tile_B; i++)
         if (rp[i] != 0xA5)
            PROBE_FAIL("mapped tile read %02x at %llu", rp[i],
                       (unsigned long long)i);
      if (rp[tile_B] != 0 || rp[tile_B + 1] != 0)
         PROBE_FAIL("unmapped reads %02x %02x", rp[tile_B], rp[tile_B + 1]);
      for (uint64_t i = 0; i < tile_B; i++)
         if (hp[i] != 0x3C)
            PROBE_FAIL("blit into tile missing in heap at %llu",
                       (unsigned long long)i);
      bool tail_hit = false;
      for (uint64_t i = 0; i < tile_B; i++)
         tail_hit |= hp[tile_B + i] == 0x3C;
      if (!tail_hit)
         PROBE_FAIL("blit into tail missing in heap");
      ok = true;

      /* Strictness after unmaps: unmap the level-0 tile of slice 1 and a
       * buffer page mapped from heap tile 3, then flush both as kk_queue does
       * (map + unmap of another tile / another buffer's page); reads must give
       * 0 and a write into the texture tile must not reach heap tile 0. */
      sb = [dev newBufferWithLength:tile_B
                            options:MTLResourceStorageModePrivate
            placementSparsePageSize:PAGE];
      fb = [dev newBufferWithLength:tile_B
                            options:MTLResourceStorageModePrivate
            placementSparsePageSize:PAGE];
      if (!sb || !fb) {
         snprintf(reason, reason_size, "strict: buffer creation failed");
         goto out;
      }
      [rs addAllocation:sb];
      [rs addAllocation:fb];
      [rs commit];
      memset(hp + 3 * tile_B, 0x5B, tile_B);
      memset(rp + tile_B, 0xEE, 16);
      rp[tile_B + 8] = 0x99;
      MTL4UpdateSparseBufferMappingOperation bop = {
         .mode = MTLSparseTextureMappingModeMap,
         .bufferRange = NSMakeRange(0, 1),
         .heapOffset = 3};
      in_flight = true;
      [q updateBufferMappings:sb heap:heap operations:&bop count:1];
      /* use the mapping on the GPU first: unused mappings unmap at once */
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      e = [cb computeCommandEncoder];
      [e barrierAfterQueueStages:MTLStageResourceState
                    beforeStages:MTLStageAll
               visibilityOptions:MTL4VisibilityOptionResourceAlias];
      [e copyFromBuffer:sb sourceOffset:64 toBuffer:rb
              destinationOffset:tile_B + 12 size:4];
      [e endEncoding];
      [cb endCommandBuffer];
      [q commit:&cb count:1];
      [q signalEvent:ev value:3];
      if (![ev waitUntilSignaledValue:3 timeoutMS:1000])
         PROBE_FAIL("strict: GPU work timed out");
      if (rp[tile_B + 12] != 0x5B)
         PROBE_FAIL("mapped buffer page read %02x", rp[tile_B + 12]);
      bop.mode = MTLSparseTextureMappingModeUnmap;
      [q updateBufferMappings:sb heap:nil operations:&bop count:1];
      bop.mode = MTLSparseTextureMappingModeMap;
      [q updateBufferMappings:fb heap:heap operations:&bop count:1];
      bop.mode = MTLSparseTextureMappingModeUnmap;
      [q updateBufferMappings:fb heap:nil operations:&bop count:1];
      ops[0].mode = MTLSparseTextureMappingModeUnmap;
      [q updateTextureMappings:tex heap:nil operations:ops count:1];
      MTL4UpdateSparseTextureMappingOperation fop = {
         .mode = MTLSparseTextureMappingModeMap,
         .textureRegion = MTLRegionMake3D(0, 0, 0, 1, 1, 1),
         .textureLevel = 0,
         .textureSlice = 0,
         .heapOffset = 2};
      [q updateTextureMappings:tex heap:heap operations:&fop count:1];
      fop.mode = MTLSparseTextureMappingModeUnmap;
      [q updateTextureMappings:tex heap:nil operations:&fop count:1];
      [q signalEvent:ev value:4];
      if (![ev waitUntilSignaledValue:4 timeoutMS:1000])
         PROBE_FAIL("strict: mapping signal timed out");
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      e = [cb computeCommandEncoder];
      [e barrierAfterQueueStages:MTLStageResourceState
                    beforeStages:MTLStageAll
               visibilityOptions:MTL4VisibilityOptionResourceAlias];
      [e copyFromTexture:tex sourceSlice:1 sourceLevel:0
                    sourceOrigin:MTLOriginMake(130, 2, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb
               destinationOffset:tile_B
          destinationBytesPerRow:1
        destinationBytesPerImage:1];
      [e copyFromBuffer:sb sourceOffset:64 toBuffer:rb
              destinationOffset:tile_B + 4 size:4];
      [e barrierAfterEncoderStages:MTLStageBlit
               beforeEncoderStages:MTLStageBlit
                 visibilityOptions:MTL4VisibilityOptionDevice];
      [e copyFromBuffer:rb sourceOffset:tile_B + 8
           sourceBytesPerRow:1
         sourceBytesPerImage:1
                  sourceSize:MTLSizeMake(1, 1, 1)
                   toTexture:tex
            destinationSlice:1
            destinationLevel:0
           destinationOrigin:MTLOriginMake(130, 2, 0)];
      [e endEncoding];
      [cb endCommandBuffer];
      [q commit:&cb count:1];
      [q signalEvent:ev value:5];
      if (![ev waitUntilSignaledValue:5 timeoutMS:1000])
         PROBE_FAIL("strict: GPU work timed out");
      in_flight = false;

      bool tile_dropped = true;
      for (uint64_t i = 0; i < tile_B; i++)
         tile_dropped &= hp[i] == 0x3C;
      const uint32_t bw = rp[tile_B + 4] | rp[tile_B + 5] << 8 |
                          rp[tile_B + 6] << 16 | (uint32_t)rp[tile_B + 7] << 24;
      *strict = rp[tile_B] == 0 && bw == 0 && tile_dropped;
      if (!*strict)
         snprintf(reason, reason_size,
                  "not strict: unmapped tile %02x, buffer page %08x, write %s",
                  rp[tile_B], bw, tile_dropped ? "dropped" : "reached memory");

   out:
      if (in_flight) {
         ok = false;
         /* Leaked, once per enumeration that times out */
         strlcat(reason, " (probe objects leaked)", reason_size);
      } else {
         if (q && rs)
            [q removeResidencySet:rs];
         [ev release];
         [cb release];
         [alloc release];
         [q release];
         [rs release];
         [rb release];
         [sb release];
         [fb release];
         [heap_buf release];
         [heap release];
         [tex release];
      }
      } @catch (NSException *ex) {
         /* Objects are leaked: the GPU may still use them */
         ok = false;
         snprintf(reason, reason_size, "exception: %s",
                  ex.reason ? ex.reason.UTF8String : "?");
      }
   }
   return ok;
}
