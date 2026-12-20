// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "shader_recompiler/coh_witness.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_dep_census.h"
#include "video_core/renderer_vulkan/nx2_coh_witness_gfx.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan::WriteBoundCheck {
namespace {
namespace Nx2Diag = VideoCommon::Nx2Diag;
namespace Witness = Shader::CohWitness;

static_assert(Witness::K == VideoCommon::DepCensus::WitnessK);

constexpr u32 BINDINGS = Shader::Info::MAX_SSBOS;
/// The write bound check's words; the witness layout has more behind them.
constexpr u32 CHECK_BYTES = BINDINGS * sizeof(u32);
constexpr u32 WITNESS_BYTES = Witness::WORDS * sizeof(u32);
/// Slots in flight at most; a dispatch past that binds the dummy and is not checked.
constexpr size_t MAX_SLOTS = 4096;

struct Slot {
    StagingBufferRef ref;
    bool dummy;
    u64 hash;
    u64 tick;
    std::array<u32, BINDINGS> marked;
    std::array<u32, BINDINGS> sizes;
    u32 witness_id; ///< the witness: the row was filled for a capture that carries this id
};

struct State {
    BufferCacheRuntime* runtime{};
    std::optional<StagingBufferRef> dummy;
    std::optional<Slot> configured; ///< bound, its dispatch not recorded yet
    std::deque<Slot> pending;
    u32 witness_ids = 0;
};

State& GetState() {
    static State state;
    return state;
}

void FillRow(VideoCommon::DepCensus::Capture& capture) noexcept;

/// EDEN_NX2_COH_WITNESS, read once (out of line: Enabled() keeps its shape). The first call
/// comes before any program is built (the pipeline cache asks Enabled() first): it sets the
/// recompiler's flag and the directory's hook.
[[gnu::noinline]] bool WitnessSwitch() noexcept {
    static const bool witness = [] {
        const char* const value = std::getenv("EDEN_NX2_COH_WITNESS");
        if (value == nullptr || std::string_view{value} != "1") {
            return false;
        }
        if (!VideoCommon::CohCensus::on || !VideoCommon::CohDir::on) {
            LOG_WARNING(Render_Vulkan, "EDEN_NX2_COH_WITNESS ignored: it needs "
                                       "EDEN_NX2_COH_CENSUS and EDEN_NX2_COH_DIR=shadow");
            return false;
        }
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_WITNESS: compute programs mark {} candidate intervals per "
                 "storage binding ({} bytes per dispatch)",
                 Witness::K, WITNESS_BYTES);
        Shader::CohWitness::row.store(true, std::memory_order_relaxed);
        VideoCommon::CohDir::SetWitnessHook(&FillRow);
        return true;
    }();
    return witness;
}

/// EDEN_NX2_WRITE_BOUND_CHECK itself (the check of the marked bytes runs only with it).
bool CheckSwitch() {
    static const bool check = [] {
        const char* const value = std::getenv("EDEN_NX2_WRITE_BOUND_CHECK");
        return value != nullptr && std::string_view{value} == "1";
    }();
    return check;
}

u32 RowBytes() {
    return WitnessSwitch() ? WITNESS_BYTES : CHECK_BYTES;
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

/// The completed row of a dispatch, to the census's worker (in command order, as its captures).
void Deliver(const Slot& slot, Scheduler& scheduler) {
    std::vector<u32> words(Witness::WORDS);
    std::memcpy(words.data(), slot.ref.mapped_span.data(), WITNESS_BYTES);
    scheduler.RecordNoAccess([id = slot.witness_id, words = std::move(words)](vk::CommandBuffer) {
        VideoCommon::CohCensus::WorkerWitnessRow(id, words.data(), words.size());
    });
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
            if (CheckSwitch()) {
                Check(slot);
            }
            if (slot.witness_id != 0) {
                Deliver(slot, scheduler);
            }
        }
        Free(state, slot);
        state.pending.pop_front();
    }
}

/// CohDir's witness hook, at the end of FeedAccesses: the capture of the dispatch that was just
/// configured takes its row. The candidates of each guessed storage access go into the row's
/// slots of that access's binding; the capture is given the row's id.
void FillRow(VideoCommon::DepCensus::Capture& capture) noexcept {
    namespace Census = VideoCommon::CohCensus;
    const Census::SiteTable* const sites = capture.sites;
    if (sites != nullptr && sites->shader[5] == 0) {
        WitnessGfx::TakeRow(capture); // (a draw's capture: its row is a set of its own)
        return;
    }
    State& state = GetState();
    if (!state.configured || state.configured->dummy || state.configured->witness_id != 0) {
        return;
    }
    Slot& slot = *state.configured;
    if (sites == nullptr || sites->shader[5] != slot.hash) {
        return; // (another dispatch's capture: not this row's operation)
    }
    u8* const row = slot.ref.mapped_span.data();
    const auto put = [row](u32 word, u64 value) {
        const u32 clamped = static_cast<u32>((std::min<u64>)(value, 0xffffffffULL));
        std::memcpy(row + size_t{word} * sizeof(u32), &clamped, sizeof(u32));
    };
    for (const VideoCommon::DepCensus::WitnessCandidates& candidates : capture.witness) {
        const u16 ordinal = candidates.access < capture.ordinals.size()
                                ? capture.ordinals[candidates.access]
                                : u16{0};
        if (ordinal == 0 || ordinal > sites->sites.size()) {
            continue;
        }
        const u16 code = sites->sites[ordinal - 1];
        const u32 binding = code & 0xff;
        if ((code >> 11) != Census::KindSsbo || ((code >> 8) & 7) != 5 || binding >= BINDINGS) {
            continue;
        }
        const VideoCommon::DepCensus::WitnessSlots slots = VideoCommon::DepCensus::SlotsOf(candidates);
        for (u32 i = 0; i < Witness::K; ++i) {
            put(Witness::Base(binding) + i, slots.at[i].first);
            put(Witness::Base(binding) + Witness::SLOTS + i, slots.at[i].second);
        }
        put(Witness::Base(binding) + Witness::K, candidates.control.first);
        put(Witness::Base(binding) + Witness::SLOTS + Witness::K, candidates.control.second);
    }
    slot.witness_id = ++state.witness_ids;
    capture.witness_id = slot.witness_id;
}
} // Anonymous namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_WRITE_BOUND_CHECK");
        const bool on = value != nullptr && std::string_view{value} == "1";
        if (on) {
            LOG_INFO(Render_Vulkan, "EDEN_NX2_WRITE_BOUND_CHECK: checking compute write bounds");
        }
        // (the witness binds the same buffer; a bitwise or after the test above, so the
        // function's shape stays the profile's)
        return on | WitnessSwitch();
    }();
    return enabled;
}

u32 Variant() {
    // (3: graphics programs carry the witness too; asked for cache keys after the renderer's
    // start, where the graphics self-test decides that)
    return !Enabled()         ? 0U
           : !WitnessSwitch() ? 1U
           : Shader::CohWitness::graphics.load(std::memory_order_relaxed) ? 3U
                                                                           : 2U;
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
    const u32 bytes = RowBytes();
    if (!state.dummy) {
        state.dummy = runtime.DownloadStagingBuffer(bytes, true);
    }
    const bool dummy = state.pending.size() >= MAX_SLOTS;
    const StagingBufferRef ref = dummy ? *state.dummy : runtime.DownloadStagingBuffer(bytes, true);
    // Deferred buffers are handed out free: the host write is visible to the submission.
    // (the witness: no candidates until the dispatch's capture brings them)
    std::memset(ref.mapped_span.data(), 0, bytes);
    Slot slot{.ref = ref,
              .dummy = dummy,
              .hash = shader_hash,
              .tick = 0,
              .marked{},
              .sizes{},
              .witness_id = 0};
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
