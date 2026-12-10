/*
 * Copyright © 2017 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef VK_SHADER_MODULE_H
#define VK_SHADER_MODULE_H

#include <stdbool.h>
#include <stddef.h>
#include <vulkan/vulkan_core.h>

#include "util/mesa-blake3.h"
#include "compiler/shader_enums.h"
#include "vk_object.h"

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;
struct spirv_to_nir_options;

struct vk_shader_module {
   struct vk_object_base base;
   struct nir_shader *nir;
   blake3_hash hash;     /* of the uncompressed SPIR-V */
   uint32_t size;        /* SPIR-V bytes (uncompressed) */
   uint32_t stored_size; /* bytes in data: size, or the LZ4 stream when compressed */
   uint32_t compressed;  /* data is LZ4 (raw): read it with vk_shader_module_spirv. A
                          * uint32_t: data stays 4-byte aligned for the SPIR-V words. */
   char data[0];
};

#ifdef __cplusplus
static_assert(offsetof(struct vk_shader_module, data) % 4 == 0,
              "uncompressed SPIR-V is read as uint32_t words");
#else
_Static_assert(offsetof(struct vk_shader_module, data) % 4 == 0,
               "uncompressed SPIR-V is read as uint32_t words");
#endif

extern const uint8_t vk_shaderModuleIdentifierAlgorithmUUID[VK_UUID_SIZE];

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_shader_module, base, VkShaderModule,
                               VK_OBJECT_TYPE_SHADER_MODULE)

void vk_shader_module_init(struct vk_device *device,
                           struct vk_shader_module *module,
                           const VkShaderModuleCreateInfo *create_info);

void vk_shader_module_hash(const VkShaderModuleCreateInfo *create_info,
                           blake3_hash hash);

uint32_t vk_shader_module_spirv_version(const struct vk_shader_module *mod);

/* The module's SPIR-V (mod->size bytes): data itself, or, for a compressed
 * module, an inflated copy the caller frees (*to_free, else NULL). NULL when
 * it cannot be inflated. */
const uint32_t *vk_shader_module_spirv(const struct vk_shader_module *mod, void **to_free);

/* this should only be used for stack-allocated, temporary objects */
#define vk_shader_module_handle_from_nir(_nir) \
   ((VkShaderModule)(uintptr_t)&(struct vk_shader_module) { \
      .base.type = VK_OBJECT_TYPE_SHADER_MODULE, \
      .nir = _nir, \
   })
#define vk_shader_module_from_nir(_nir) \
   (struct vk_shader_module) { \
      .base.type = VK_OBJECT_TYPE_SHADER_MODULE, \
      .nir = _nir, \
   }

#ifdef __cplusplus
}
#endif

#endif /* VK_SHADER_MODULE_H */
