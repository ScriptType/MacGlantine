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
//
// EDEN_NX2_COH_WITNESS=1 (read once; only with EDEN_NX2_COH_CENSUS and EDEN_NX2_COH_DIR=shadow;
// design-witness.md): the same buffer in the witness layout (shader_recompiler/coh_witness.h).
// Compute programs also mark, per storage binding, which candidate intervals their loads,
// stores and atomics met. The candidates of a dispatch are written into its row when its
// accesses are fed to the directory; the completed row goes to the census's worker, which
// resolves the cells it left unchecked. Functional runs only; a pipeline cache of its own.

#include <span>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"

namespace Vulkan {

class BufferCacheRuntime;
class Scheduler;

namespace WriteBoundCheck {

/// The check buffer is bound (either switch).
bool Enabled();
/// 0: no check buffer; 1: the write bound check's; 2: the witness layout in compute programs;
/// 3: ... and the witness row in graphics programs (for cache keys).
u32 Variant();

/// The dispatch being configured: binds its check buffer (the next descriptor) and remembers the
/// bytes marked and the size of each written storage binding (0: not written).
void Bind(BufferCacheRuntime& runtime, GuestDescriptorQueue& queue, Scheduler& scheduler,
          u64 shader_hash, std::span<const u32> marked, std::span<const u32> sizes);

/// Right after the configured dispatch is recorded.
void OnDispatch(Scheduler& scheduler);

} // namespace WriteBoundCheck
} // namespace Vulkan
