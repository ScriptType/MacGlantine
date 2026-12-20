// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// EDEN_NX2_COH_WITNESS, graphics stages (design-witness.md section 11): a draw's witness row is a
// storage buffer in a descriptor set of its own (set 1, binding 0), shared by the pipeline's
// stages (shader_recompiler/coh_witness.h). Every graphics pipeline layout gets the second set
// while the witness runs, and every configured draw binds it: the row its capture took (only a
// capture with a candidate or control interval takes one), else a dummy row, so a stage built
// with the witness always has a valid buffer. Off unless the boot self-test of a pushed set 0
// beside an ordinary set 1 passed. Functional runs only.

#include <memory>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan.h"

namespace VideoCommon::DepCensus {
struct Capture;
}

namespace Vulkan {

class BufferCacheRuntime;
class Device;
class MemoryAllocator;
class Scheduler;

namespace WitnessGfx {

struct State;
struct Shutdown {
    void operator()(State* state) const noexcept;
};
using Owner = std::unique_ptr<State, Shutdown>;

/// Once, at the rasterizer's start and before any graphics program is built. With the witness
/// switch on: the set layout, the pool, the dummy row and the self-test (one small draw whose
/// fragment shader reads a pushed set 0 and marks a row in set 1; read back). Passed: graphics
/// programs are built with the witness from here on.
[[nodiscard]] Owner Init(const Device& device, Scheduler& scheduler, MemoryAllocator& allocator,
                         BufferCacheRuntime& runtime);

/// The second set layout of a graphics pipeline layout (null: the graphics witness is off).
[[nodiscard]] VkDescriptorSetLayout SetLayout() noexcept;

/// A draw's capture (CohDir's witness hook, through WriteBoundCheck): with a candidate or a
/// control it takes a row; the candidates go into it and the capture is given its id.
void TakeRow(VideoCommon::DepCensus::Capture& capture) noexcept;

/// Right after a draw's configure command was recorded, for a pipeline whose layout has the
/// second set: binds it (the row TakeRow took for this draw, else the dummy row).
void BindRow(Scheduler& scheduler, VkPipelineLayout layout) noexcept;

} // namespace WitnessGfx
} // namespace Vulkan
