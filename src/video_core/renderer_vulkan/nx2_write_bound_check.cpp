// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <string_view>

#include <fmt/format.h>

#include "common/logging.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan::WriteBoundCheck {
namespace {
namespace Nx2Diag = VideoCommon::Nx2Diag;

constexpr u32 BINDINGS = Shader::Info::MAX_SSBOS;
constexpr u32 CHECK_BYTES = BINDINGS * sizeof(u32);
/// Slots in flight at most; a dispatch past that binds the dummy and is not checked.
constexpr size_t MAX_SLOTS = 4096;

struct Slot {
    StagingBufferRef ref;
    bool dummy;
    u64 hash;
    u64 tick;
    std::array<u32, BINDINGS> marked;
    std::array<u32, BINDINGS> sizes;
};

struct State {
    BufferCacheRuntime* runtime{};
    std::optional<StagingBufferRef> dummy;
    std::optional<Slot> configured; ///< bound, its dispatch not recorded yet
    std::deque<Slot> pending;
};

State& GetState() {
    static State state;
    return state;
}

void Free(State& state, Slot& slot) {
    if (!slot.dummy) {
        state.runtime->FreeDeferredStagingBuffer(slot.ref);
    }
}

void Check(const Slot& slot) {
    std::array<u32, BINDINGS> observed;
    std::memcpy(observed.data(), slot.ref.mapped_span.data(), CHECK_BYTES);
    for (u32 index = 0; index < BINDINGS; ++index) {
        const u32 size = slot.sizes[index];
        const u32 marked = slot.marked[index];
        if (size == 0 || marked >= size) {
            continue; // not written, or marked whole
        }
        Nx2Diag::Note(Nx2Diag::Counter::WriteBoundChecked, [&] {
            return fmt::format("compute shader {:016x} binding {}: marked {:#x} of {:#x}, "
                               "observed {:#x}",
                               slot.hash, index, marked, size, observed[index]);
        });
        // Writes past the binding are dropped: they write nothing there.
        if ((std::min)(observed[index], size) > marked) {
            Nx2Diag::Note(Nx2Diag::Counter::WriteBoundOvershoot, [&] {
                return fmt::format("compute shader {:016x} binding {}: marked {:#x} of {:#x}, "
                                   "observed {:#x}",
                                   slot.hash, index, marked, size, observed[index]);
            });
        }
    }
}

/// Checks the completed slots in order and frees them; never waits.
void Poll(State& state, Scheduler& scheduler) {
    while (!state.pending.empty()) {
        Slot& slot = state.pending.front();
        // Noted at bind, before the dispatch is recorded (Scheduler::RecordedTick).
        if (!scheduler.IsFreeRecorded(slot.tick)) {
            return;
        }
        if (!slot.dummy) {
            Check(slot);
        }
        Free(state, slot);
        state.pending.pop_front();
    }
}

} // Anonymous namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_WRITE_BOUND_CHECK");
        const bool on = value != nullptr && std::string_view{value} == "1";
        if (on) {
            LOG_INFO(Render_Vulkan, "EDEN_NX2_WRITE_BOUND_CHECK: checking compute write bounds");
        }
        return on;
    }();
    return enabled;
}

u32 Variant() {
    return Enabled() ? 1U : 0U;
}

void Bind(BufferCacheRuntime& runtime, GuestDescriptorQueue& queue, Scheduler& scheduler,
          u64 shader_hash, std::span<const u32> marked, std::span<const u32> sizes) {
    State& state = GetState();
    state.runtime = &runtime;
    Poll(state, scheduler);
    if (state.configured) {
        // Its dispatch was not recorded.
        Free(state, *state.configured);
        state.configured.reset();
    }
    constexpr u32 bytes = CHECK_BYTES;
    if (!state.dummy) {
        state.dummy = runtime.DownloadStagingBuffer(bytes, true);
    }
    const bool dummy = state.pending.size() >= MAX_SLOTS;
    const StagingBufferRef ref = dummy ? *state.dummy : runtime.DownloadStagingBuffer(bytes, true);
    // Deferred buffers are handed out free: the host write is visible to the submission.
    std::memset(ref.mapped_span.data(), 0, bytes);
    Slot slot{.ref = ref,
              .dummy = dummy,
              .hash = shader_hash,
              .tick = 0,
              .marked{},
              .sizes{}};
    std::copy_n(marked.begin(), (std::min<size_t>)(marked.size(), BINDINGS), slot.marked.begin());
    std::copy_n(sizes.begin(), (std::min<size_t>)(sizes.size(), BINDINGS), slot.sizes.begin());
    state.configured = slot;
    scheduler.NoteDispatchBuffer(ref.buffer, ref.offset, bytes, true);
    queue.AddBuffer(ref.buffer, ref.device_address, ref.offset, bytes);
}

void OnDispatch(Scheduler& scheduler) {
    State& state = GetState();
    if (!state.configured) {
        return;
    }
    scheduler.RecordNoAccess([](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier HOST_READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               HOST_READ_BARRIER);
    });
    Slot slot = *state.configured;
    state.configured.reset();
    slot.tick = scheduler.CurrentTick();
    state.pending.push_back(slot);
    Poll(state, scheduler);
}

} // namespace Vulkan::WriteBoundCheck
