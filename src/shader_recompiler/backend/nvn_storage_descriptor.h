// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "shader_recompiler/shader_info.h"

namespace Shader::Backend {

// nvn_buffer_used is indexed by the guest slot, not the position in the compact descriptor list.
[[nodiscard]] inline bool UsesNvnStorageDescriptor(const Info& info,
                                                    const StorageBufferDescriptor& descriptor) {
    constexpr u32 descriptor_size = 0x10;
    // (a word that names a constant buffer by a descriptor holds no pointer)
    if (descriptor.cbuf_index != 0 || descriptor.cbuf_offset < info.nvn_buffer_base ||
        descriptor.indirect_offset == INDIRECT_CBUF_DESCRIPTOR) {
        return false;
    }
    const u32 offset = descriptor.cbuf_offset - info.nvn_buffer_base;
    if (offset % descriptor_size != 0) {
        return false;
    }
    const u32 slot = offset / descriptor_size;
    return slot < info.nvn_buffer_used.size() && info.nvn_buffer_used.test(slot);
}

/// Storage buffers the backend's global fallback can route an untracked global access to: every
/// candidate for native runtime bounds, otherwise the NVN slots it sizes from their size word.
/// With none, an untracked load reads 0 and an untracked store or atomic is dropped.
[[nodiscard]] inline size_t RoutableStorageBuffers(const Info& info) {
    size_t count = 0;
    for (const StorageBufferDescriptor& descriptor : info.storage_buffers_descriptors) {
        count += info.native_global_bounds || descriptor.paired_range ||
                         UsesNvnStorageDescriptor(info, descriptor)
                     ? 1
                     : 0;
    }
    return count;
}

} // namespace Shader::Backend
