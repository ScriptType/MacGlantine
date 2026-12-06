// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <string>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "common/logging.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_prov.h"
#include "video_core/renderer_vulkan/nx2_prov_mesh.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan::ProvMesh {
namespace {
namespace Prov = VideoCommon::Prov;

/// Slots in flight at most (64 KiB each); a draw past that binds the dummy ("slot":0).
constexpr size_t MAX_SLOTS = 1024;
/// Histogram buckets: 0, 1, 2-3, 4-7, ..., 128 and more.
constexpr size_t HIST_BUCKETS = 9;

/// Workgroup records per mt record at most (EDEN_NX2_PROV_MESH_WG, default 1024, at most the
/// slot's MESH_TRACE_RECORDS): ~30 bytes each, against the window budget.
u32 WorkgroupRecordCap() {
    static const u32 cap = [] {
        const char* const value = std::getenv("EDEN_NX2_PROV_MESH_WG");
        const u64 parsed = value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10)
                                                                 : 1024;
        return static_cast<u32>((std::min<u64>)(parsed, Shader::MESH_TRACE_RECORDS));
    }();
    return cap;
}

struct Gate {
    bool all{};
    std::vector<u64> hashes;
};

const Gate& GetGate() {
    static const Gate gate = [] {
        Gate result;
        const char* const value = std::getenv("EDEN_NX2_PROV_MESH");
        if (value == nullptr || !Prov::Enabled() || std::string_view{value} == "0") {
            return result;
        }
        if (std::string_view{value} == "1") {
            result.all = true;
        } else {
            for (const char* it = value; *it;) {
                char* end = nullptr;
                const u64 hash = std::strtoull(it, &end, 16);
                if (end == it) {
                    break;
                }
                result.hashes.push_back(hash);
                it = *end ? end + 1 : end;
            }
        }
        LOG_INFO(Render_Vulkan, "EDEN_NX2_PROV_MESH: tracing {} task/mesh programs",
                 result.all ? "all" : fmt::format("{}", result.hashes.size()));
        return result;
    }();
    return gate;
}

bool GateOn() {
    const Gate& gate = GetGate();
    return gate.all || !gate.hashes.empty();
}

struct Slot {
    StagingBufferRef ref;
    std::array<u64, 6> hashes;
    bool dummy;   ///< over MAX_SLOTS: bound the dummy, nothing to read back
    u64 draw_seq; ///< Prov::CurrentDrawSeq() of the draw
    u64 mtd_seq;
    u64 window;
    u64 ordinal; ///< mesh draw in the window
    std::string groups; ///< task workgroups (JSON: null where the draw's count is unknown)
    u64 tick; ///< command buffer of the barrier that made its writes host-visible
};

struct State {
    std::mutex mutex;
    BufferCacheRuntime* runtime{};
    Scheduler* scheduler{};
    std::optional<StagingBufferRef> dummy;
    std::optional<Slot> configured; ///< acquired, its draw not recorded yet
    std::vector<Slot> drawn;        ///< recorded, waiting for the end of their render pass
    std::deque<Slot> pending;       ///< barrier recorded at their tick
    u64 ordinal{};
    bool listening{};
};

State& GetState() {
    static State state;
    return state;
}

void ClearHeader(const StagingBufferRef& ref, u32 capacity) {
    std::memset(ref.mapped_span.data(), 0, Shader::MESH_TRACE_HEADER_WORDS * sizeof(u32));
    std::memcpy(ref.mapped_span.data() + Shader::MeshTraceCapacity * sizeof(u32), &capacity,
                sizeof(capacity));
}

void Free(State& state, Slot& slot) {
    if (!slot.dummy) {
        state.runtime->FreeDeferredStagingBuffer(slot.ref);
    }
}

void Report(const Slot& slot) {
    std::array<u32, Shader::MESH_TRACE_HEADER_WORDS> header;
    std::memcpy(header.data(), slot.ref.mapped_span.data(), sizeof(header));
    const u32 num_records =
        (std::min)({header[Shader::MeshTraceCursor], header[Shader::MeshTraceCapacity],
                    Shader::MESH_TRACE_RECORDS});
    std::array<u32, HIST_BUCKETS> task_hist{};
    std::array<u32, HIST_BUCKETS> mesh_hist{};
    const auto bucket = [](u32 value) {
        return (std::min)(static_cast<size_t>(std::bit_width(value)), HIST_BUCKETS - 1);
    };
    const u8* const records =
        slot.ref.mapped_span.data() + Shader::MESH_TRACE_HEADER_WORDS * sizeof(u32);
    // The workgroup records in slot order (atomic cursor order, not workgroup order):
    // [0 task, workgroup x, emitted mesh workgroups, payload word 2, payload hash] or
    // [1 mesh, workgroup x, raw primitive count, clamped count, payload hash].
    const u32 cap = WorkgroupRecordCap();
    std::string wgr = "[";
    for (u32 index = 0; index < num_records; ++index) {
        std::array<u32, 4> record;
        std::memcpy(record.data(), records + index * sizeof(record), sizeof(record));
        const bool mesh = (record[0] & 0x80000000U) != 0;
        if (!mesh) {
            ++task_hist[bucket(record[1])];
        } else {
            ++mesh_hist[bucket(record[2] & 0xffffU)];
        }
        if (index < cap) {
            fmt::format_to(std::back_inserter(wgr), "{}[{},{},{},{},{}]", index != 0 ? "," : "",
                           mesh ? 1 : 0, record[0] & 0x7fffffffU, record[1],
                           mesh ? record[2] & 0xffffU : record[2], record[3]);
        }
    }
    wgr += ']';
    Prov::Write(
        "mt",
        fmt::format(R"("ref":{},"drw":{},"o":{},"g":{},"task":{{"wg":{},"emit_sum":{},)"
                    R"("emit_zero":{},"hist":[{}]}},"mesh":{{"wg":{},"prim_sum":{},)"
                    R"("prim_zero":{},"prim_over":{},"hist":[{}]}},"rec":{},"dropped":{},)"
                    R"("wgr":{},"wgr_cut":{})",
                    slot.mtd_seq, slot.draw_seq, slot.ordinal, slot.groups,
                    header[Shader::MeshTraceTaskGroups], header[Shader::MeshTraceTaskEmitSum],
                    header[Shader::MeshTraceTaskEmitZero], fmt::join(task_hist, ","),
                    header[Shader::MeshTraceMeshGroups], header[Shader::MeshTraceMeshPrimSum],
                    header[Shader::MeshTraceMeshPrimZero], header[Shader::MeshTraceMeshPrimOver],
                    fmt::join(mesh_hist, ","), num_records, header[Shader::MeshTraceDropped], wgr,
                    num_records > cap ? num_records - cap : 0));
}

/// Reports the completed slots in order and frees them; never waits. Slots of a window whose
/// file is closed are freed unread.
void Poll(State& state, bool refresh) {
    if (state.scheduler == nullptr) {
        return;
    }
    Scheduler& scheduler = *state.scheduler;
    while (!state.pending.empty()) {
        Slot& slot = state.pending.front();
        const bool readable = Prov::Recording() && Prov::Window() == slot.window;
        if (readable && !scheduler.IsFree(slot.tick)) {
            // An unsubmitted command buffer cannot have completed.
            if (!refresh || slot.tick >= scheduler.CurrentTick()) {
                return;
            }
            scheduler.GetMasterSemaphore().Refresh();
            refresh = false;
            if (!scheduler.IsFree(slot.tick)) {
                return;
            }
        }
        if (readable) {
            Report(slot);
        }
        Free(state, slot);
        state.pending.pop_front();
    }
}

void Listen(State& state) {
    if (state.listening) {
        return;
    }
    state.listening = true;
    Prov::AddWindowListener([](bool begin) {
        if (begin) {
            State& s = GetState();
            std::scoped_lock lock{s.mutex};
            s.ordinal = 0;
        }
    });
    // Also in the drain after the window: the window's last slots arrive there.
    Prov::AddPresentListener([](u64) {
        State& s = GetState();
        std::scoped_lock lock{s.mutex};
        Poll(s, true);
    });
    // The window's slots still unread when its file closes are freed unread by the next Poll.
    Prov::AddCloseListener([] {
        State& s = GetState();
        std::scoped_lock lock{s.mutex};
        Poll(s, true);
        const u64 window = Prov::Window();
        const auto count = [window](const auto& slots) {
            return std::ranges::count_if(slots, [window](const Slot& slot) {
                return slot.window == window;
            });
        };
        // Written for every window with mesh tracing, 0s included.
        Prov::Write("mtlost", fmt::format(R"("drawn":{},"pending":{})", count(s.drawn),
                                          count(s.pending)));
    });
}
} // Anonymous namespace

bool TraceShader(u64 hash) {
    const Gate& gate = GetGate();
    return gate.all || std::ranges::find(gate.hashes, hash) != gate.hashes.end();
}

StagingBufferRef Acquire(BufferCacheRuntime& runtime, const std::array<u64, 6>& hashes) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    state.runtime = &runtime;
    Listen(state);
    Poll(state, false);
    if (state.configured) {
        // Its draw was not recorded (the configure failed or the draw was dropped).
        Free(state, *state.configured);
        state.configured.reset();
    }
    if (!state.dummy) {
        // Shared by every draw outside a window: capacity 0, only the counters change.
        state.dummy = runtime.DownloadStagingBuffer(Shader::MESH_TRACE_BYTES, true);
        ClearHeader(*state.dummy, 0);
    }
    if (!Prov::On()) {
        return *state.dummy;
    }
    const bool dummy = state.drawn.size() + state.pending.size() >= MAX_SLOTS;
    const StagingBufferRef ref =
        dummy ? *state.dummy : runtime.DownloadStagingBuffer(Shader::MESH_TRACE_BYTES, true);
    if (!dummy) {
        // Not in use by the GPU (deferred buffers are handed out free); the host write is
        // visible to the draw's submission.
        ClearHeader(ref, Shader::MESH_TRACE_RECORDS);
    }
    state.configured = Slot{
        .ref = ref,
        .hashes = hashes,
        .dummy = dummy,
        .draw_seq = Prov::CurrentDrawSeq(),
        .mtd_seq = 0,
        .window = Prov::Window(),
        .ordinal = 0,
        .groups = {},
        .tick = 0,
    };
    return ref;
}

void OnDraw(const std::array<u64, 6>& hashes, std::optional<u32> groups) {
    if (!GateOn()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (!state.configured) {
        return;
    }
    Slot slot = *state.configured;
    state.configured.reset();
    if (slot.hashes != hashes) {
        // A different pipeline: the configured one never drew.
        Free(state, slot);
        return;
    }
    slot.groups = groups ? fmt::format("{}", *groups) : std::string{"null"};
    slot.ordinal = state.ordinal++;
    slot.mtd_seq = Prov::Rec("mtd", R"("drw":{},"o":{},"g":{},"h1":"{:x}","h2":"{:x}",)"
                                    R"("h3":"{:x}","slot":{})",
                             slot.draw_seq, slot.ordinal, slot.groups, hashes[1], hashes[2],
                             hashes[3], slot.dummy ? 0 : 1);
    if (slot.dummy) {
        return;
    }
    state.drawn.push_back(slot);
}

void OnRenderPassEnd(Scheduler& scheduler) {
    if (!GateOn()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    state.scheduler = &scheduler;
    if (state.drawn.empty()) {
        return;
    }
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier HOST_READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               HOST_READ_BARRIER);
    });
    const u64 tick = scheduler.CurrentTick();
    for (Slot& slot : state.drawn) {
        slot.tick = tick;
        state.pending.push_back(slot);
    }
    state.drawn.clear();
}

} // namespace Vulkan::ProvMesh
