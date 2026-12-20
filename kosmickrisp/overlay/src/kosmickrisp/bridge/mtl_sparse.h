/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * Metal 4 placement-sparse textures (16 KiB pages) backing Vulkan sparse
 * images.
 */

#ifndef MTL_SPARSE_H
#define MTL_SPARSE_H 1

#include "mtl_format.h"
#include "mtl_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct kk_image_layout;

/* Bytes one sparse texture tile maps: the 16 KiB placement-sparse page */
#define MTL_SPARSE_TEXTURE_TILE_B 16384u

struct mtl_sparse_texture_info {
   /* Tile size in pixels */
   struct mtl_size tile_px;
   /* First level that lives in the mip tail; >= levels if there is none */
   uint32_t first_mip_in_tail;
   /* Mip tail size of one slice in bytes */
   uint64_t tail_B;
   uint32_t tier;
};

struct mtl_update_sparse_texture_mapping_operation {
   enum mtl_sparse_texture_mapping_mode mode;
   /* Region in tiles. For the tail (level == first_mip_in_tail) y = 0 and
    * height = 1, x/width count tail tiles. */
   struct mtl_origin origin;
   struct mtl_size size;
   uint32_t level;
   uint32_t slice;
   /* In tiles */
   uint64_t heap_offset;
};

/* Runtime check that placement-sparse textures work: queries plus a short
 * map/blit/readback on the GPU. On failure, `reason` says what failed.
 * *strict says whether non-resident reads return 0 and writes are dropped,
 * also after an unmap (made effective by a flush mapping as kk_queue does),
 * for textures and buffers.
 * *aliased says whether one heap tile mapped at two tiles of a texture (two
 * slices) reads the same through both, a write through one included; when
 * not, `alias_reason` names the first step of that check that failed.
 * *tier2_unmaps says the tier 2 texture passed without the flush mapping. */
bool mtl_device_probe_sparse_textures(mtl_device *device, bool *strict,
                                      bool *aliased, bool *tier2_unmaps,
                                      char *reason, size_t reason_size,
                                      char *alias_reason, size_t alias_reason_size);

struct mtl_size mtl_sparse_texture_tile_size(mtl_device *device,
                                             enum mtl_texture_type type,
                                             enum mtl_pixel_format format);

mtl_texture *
mtl_new_texture_placement_sparse(mtl_device *device,
                                 const struct kk_image_layout *layout);

void mtl_sparse_texture_get_info(mtl_device *device, mtl_texture *texture,
                                 struct mtl_sparse_texture_info *info);

/* A small placement-sparse texture whose mapping updates make earlier
 * unmaps take effect (tier 1 applies an unmap only with a later map). */
mtl_texture *mtl_new_sparse_flush_texture(mtl_device *device);

void mtl_command_queue_update_texture_mappings(
   mtl_command_queue *queue, mtl_texture *texture, mtl_heap *heap,
   const struct mtl_update_sparse_texture_mapping_operation *ops,
   uint32_t count);

#endif /* MTL_SPARSE_H */
