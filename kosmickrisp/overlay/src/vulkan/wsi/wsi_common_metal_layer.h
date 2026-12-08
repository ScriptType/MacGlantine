/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef WSI_COMMON_METAL_LAYER_H
#define WSI_COMMON_METAL_LAYER_H

#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_metal.h>

#include <stdint.h>
#include <stdbool.h>

typedef void CAMetalDrawable;

void
wsi_metal_layer_size(const CAMetalLayer *metal_layer,
   uint32_t *width, uint32_t *height);

void
wsi_metal_layer_set_immediate(const CAMetalLayer *metal_layer,
                              bool enable_immediate);

VkResult
wsi_metal_layer_configure(const CAMetalLayer *metal_layer,
   uint32_t width, uint32_t height, uint32_t image_count,
   VkFormat format, VkColorSpaceKHR color_space,
   bool enable_opaque, bool enable_immediate, bool framebuffer_only);

void
wsi_metal_layer_set_hdr_metadata(const CAMetalLayer *metal_layer,
                                 const VkHdrMetadataEXT *metadata, bool float_format);

CAMetalDrawable *
wsi_metal_layer_acquire_drawable(const CAMetalLayer *metal_layer);

void
wsi_metal_release_drawable(CAMetalDrawable *drawable_ptr);

/* presented_ns is the drawable's presentedTime (CACurrentMediaTime /
 * mach_absolute_time domain) in nanoseconds, 0 if the drawable was dropped. */
typedef void (*wsi_metal_presented_handler)(void *data, uint64_t present_id,
                                            uint64_t timing_serial,
                                            uint32_t image_index,
                                            uint64_t presented_ns);

void
wsi_metal_layer_add_presented_handler(CAMetalDrawable *drawable_ptr,
                                      wsi_metal_presented_handler handler,
                                      void *data, uint64_t present_id,
                                      uint64_t timing_serial,
                                      uint32_t image_index);

/* Shortest refresh interval of the screen the layer is shown on, in ns. */
uint64_t
wsi_metal_layer_refresh_duration_ns(const CAMetalLayer *metal_layer);

struct wsi_metal_layer_blit_context;

struct wsi_metal_layer_blit_context *
wsi_create_metal_layer_blit_context();

void
wsi_destroy_metal_layer_blit_context(struct wsi_metal_layer_blit_context *context);

void
wsi_metal_layer_blit_and_present(struct wsi_metal_layer_blit_context *context,
   CAMetalDrawable **drawable_ptr, void *buffer,
   uint32_t width, uint32_t height, uint32_t row_pitch,
   uint64_t present_time_ns);

/* present_time_ns != 0 presents at that CACurrentMediaTime (in ns) or later. */
void
wsi_metal_layer_present(CAMetalDrawable **drawable_ptr, uint64_t present_time_ns);

void
wsi_metal_layer_make_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue);

void
wsi_metal_layer_remove_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue);

#endif // WSI_COMMON_METAL_LAYER_H
