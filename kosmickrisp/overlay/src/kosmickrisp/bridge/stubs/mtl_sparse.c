/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

#include "mtl_sparse.h"

#include <stdio.h>

bool
mtl_device_probe_sparse_textures(mtl_device *device, bool *strict,
                                 bool *aliased, bool *tier2_unmaps,
                                 char *reason, size_t reason_size,
                                 char *alias_reason, size_t alias_reason_size)
{
   *strict = false;
   *aliased = false;
   *tier2_unmaps = false;
   snprintf(reason, reason_size, "no Metal");
   snprintf(alias_reason, alias_reason_size, "no Metal");
   return false;
}

struct mtl_size
mtl_sparse_texture_tile_size(mtl_device *device, enum mtl_texture_type type,
                             enum mtl_pixel_format format)
{
   return (struct mtl_size){1u, 1u, 1u};
}

mtl_texture *
mtl_new_texture_placement_sparse(mtl_device *device,
                                 const struct kk_image_layout *layout)
{
   return NULL;
}

void
mtl_sparse_texture_get_info(mtl_device *device, mtl_texture *texture,
                            struct mtl_sparse_texture_info *info)
{
}

mtl_texture *
mtl_new_sparse_flush_texture(mtl_device *device)
{
   return NULL;
}

void
mtl_command_queue_update_texture_mappings(
   mtl_command_queue *queue, mtl_texture *texture, mtl_heap *heap,
   const struct mtl_update_sparse_texture_mapping_operation *ops,
   uint32_t count)
{
}
