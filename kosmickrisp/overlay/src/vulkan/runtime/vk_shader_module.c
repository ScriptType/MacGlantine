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

#include "vk_shader_module.h"

#include <stdlib.h>

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_nir.h"
#include "vk_pipeline.h"
#include "vk_util.h"

#ifdef __APPLE__
#include <compression.h>
#endif

void vk_shader_module_init(struct vk_device *device,
                           struct vk_shader_module *module,
                           const VkShaderModuleCreateInfo *create_info)
{
   vk_object_base_init(device, &module->base, VK_OBJECT_TYPE_SHADER_MODULE);

   module->nir = NULL;

   module->size = create_info->codeSize;
   module->stored_size = module->size;
   module->compressed = 0;
   memcpy(module->data, create_info->pCode, module->size);

   vk_shader_module_hash(create_info, module->hash);
}

void vk_shader_module_hash(const VkShaderModuleCreateInfo *create_info,
                           blake3_hash hash)
{
   _mesa_blake3_compute(create_info->pCode, create_info->codeSize, hash);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_CreateShaderModule(VkDevice _device,
                             const VkShaderModuleCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkShaderModule *pShaderModule)
{
    VK_FROM_HANDLE(vk_device, device, _device);
    struct vk_shader_module *module;

    assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    assert(pCreateInfo->flags == 0);

#ifdef __APPLE__
    /* The SPIR-V is kept LZ4-compressed (libcompression, already linked):
     * an application keeps modules for later pipelines (MacGlantine: 248 MiB
     * of SPIR-V in an MKW session) and it is read only when a pipeline
     * compile needs NIR. The hash stays that of the uncompressed words. */
    if (pCreateInfo->codeSize >= 1024 && pCreateInfo->codeSize <= UINT32_MAX) {
       const size_t bound = pCreateInfo->codeSize + pCreateInfo->codeSize / 255 + 64;
       uint8_t *packed = malloc(bound);
       const size_t packed_size =
          packed ? compression_encode_buffer(packed, bound, (const uint8_t *)pCreateInfo->pCode,
                                             pCreateInfo->codeSize, NULL, COMPRESSION_LZ4_RAW)
                 : 0;
       /* Worth it only when it saves at least an eighth */
       if (packed_size != 0 && packed_size <= pCreateInfo->codeSize - pCreateInfo->codeSize / 8) {
          module = vk_alloc2(&device->alloc, pAllocator, sizeof(*module) + packed_size, 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
          if (module == NULL) {
             free(packed);
             return VK_ERROR_OUT_OF_HOST_MEMORY;
          }
          vk_object_base_init(device, &module->base, VK_OBJECT_TYPE_SHADER_MODULE);
          module->nir = NULL;
          module->size = pCreateInfo->codeSize;
          module->stored_size = packed_size;
          module->compressed = 1;
          memcpy(module->data, packed, packed_size);
          vk_shader_module_hash(pCreateInfo, module->hash);
          free(packed);
          *pShaderModule = vk_shader_module_to_handle(module);
          return VK_SUCCESS;
       }
       free(packed);
    }
#endif

    module = vk_alloc2(&device->alloc, pAllocator,
                       sizeof(*module) + pCreateInfo->codeSize, 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
    if (module == NULL)
       return VK_ERROR_OUT_OF_HOST_MEMORY;

    vk_shader_module_init(device, module, pCreateInfo);

    *pShaderModule = vk_shader_module_to_handle(module);

    return VK_SUCCESS;
}

const uint8_t vk_shaderModuleIdentifierAlgorithmUUID[VK_UUID_SIZE] = "MESA-BLAKE3";

VKAPI_ATTR void VKAPI_CALL
vk_common_GetShaderModuleIdentifierEXT(VkDevice _device,
                                       VkShaderModule _module,
                                       VkShaderModuleIdentifierEXT *pIdentifier)
{
   VK_FROM_HANDLE(vk_shader_module, module, _module);
   memcpy(pIdentifier->identifier, module->hash, sizeof(module->hash));
   pIdentifier->identifierSize = sizeof(module->hash);
}

VKAPI_ATTR void VKAPI_CALL
vk_common_GetShaderModuleCreateInfoIdentifierEXT(VkDevice _device,
                                                 const VkShaderModuleCreateInfo *pCreateInfo,
                                                 VkShaderModuleIdentifierEXT *pIdentifier)
{
   _mesa_blake3_compute(pCreateInfo->pCode, pCreateInfo->codeSize,
                        pIdentifier->identifier);
   pIdentifier->identifierSize = sizeof(blake3_hash);
}

VKAPI_ATTR void VKAPI_CALL
vk_common_DestroyShaderModule(VkDevice _device,
                              VkShaderModule _module,
                              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   VK_FROM_HANDLE(vk_shader_module, module, _module);

   if (!module)
      return;

   /* NIR modules (which are only created internally by the driver) are not
    * dynamically allocated so we should never call this for them.
    * Instead the driver is responsible for freeing the NIR code when it is
    * no longer needed.
    */
   assert(module->nir == NULL);

   vk_object_free(device, pAllocator, module);
}

#define SPIR_V_MAGIC_NUMBER 0x07230203

uint32_t
vk_shader_module_spirv_version(const struct vk_shader_module *mod)
{
   if (mod->nir != NULL)
      return 0;

   void *to_free = NULL;
   const uint32_t *spirv = vk_shader_module_spirv(mod, &to_free);
   const uint32_t version = spirv ? vk_spirv_version(spirv, mod->size) : 0;
   free(to_free);
   return version;
}

const uint32_t *
vk_shader_module_spirv(const struct vk_shader_module *mod, void **to_free)
{
   *to_free = NULL;
   if (!mod->compressed)
      return (const uint32_t *)mod->data;
#ifdef __APPLE__
   uint32_t *spirv = malloc(mod->size);
   if (spirv == NULL)
      return NULL;
   if (compression_decode_buffer((uint8_t *)spirv, mod->size, (const uint8_t *)mod->data,
                                 mod->stored_size, NULL, COMPRESSION_LZ4_RAW) != mod->size) {
      free(spirv);
      return NULL;
   }
   *to_free = spirv;
   return spirv;
#else
   return NULL;
#endif
}
