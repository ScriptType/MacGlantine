// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// EDEN_NX2_WRITE_BOUND_CHECK=1 (read once): a soundness check of the bytes the buffer cache marks
// GPU-written for a compute storage binding (StorageBufferDescriptor::written_size and
// written_bound). Compute programs are built with Info::write_bound_check: each storage write and
// atomic takes the atomic maximum of its end offset into its binding's word of a small buffer
// bound after every other descriptor. The variant changes the SPIR-V: use a separate pipeline
// cache. Once a dispatch's command buffer completed (never waiting), a binding marked short of its
// size whose writes reach past the marked bytes logs the shader, binding, marked and observed
// bytes (nx2diag write_bound_overshoot; write_bound_checked counts the bindings checked). Unset,
// nothing changes.

#include <span>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"

namespace Vulkan {

class BufferCacheRuntime;
class Scheduler;

namespace WriteBoundCheck {

/// Whether the write-bound buffer is bound.
bool Enabled();
/// Shader cache key: 0 without instrumentation, 1 with the compute write-bound check.
u32 Variant();

/// The dispatch being configured: binds its check buffer (the next descriptor) and remembers the
/// bytes marked and the size of each written storage binding (0: not written).
void Bind(BufferCacheRuntime& runtime, GuestDescriptorQueue& queue, Scheduler& scheduler,
          u64 shader_hash, std::span<const u32> marked, std::span<const u32> sizes);

/// Right after the configured dispatch is recorded.
void OnDispatch(Scheduler& scheduler);

} // namespace WriteBoundCheck
} // namespace Vulkan
