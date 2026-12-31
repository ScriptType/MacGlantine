// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <condition_variable>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <queue>

#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/scratch_buffer.h"
#include "video_core/engines/engine_interface.h"
#include "video_core/engines/puller.h"

namespace Core {
class System;
}

namespace VideoCommon {
class PrepChannel;
}

namespace VideoCore {
struct NativeIndirectBuffer;
}

namespace Tegra {

namespace Control {
struct ChannelState;
}

class GPU;
class MemoryManager;

enum class SubmissionMode : u32 {
    IncreasingOld = 0,
    Increasing = 1,
    NonIncreasingOld = 2,
    NonIncreasing = 3,
    Inline = 4,
    IncreaseOnce = 5
};

// Note that, traditionally, methods are treated as 4-byte addressable locations, and hence
// their numbers are written down multiplied by 4 in Docs. Here we are not multiply by 4.
// So the values you see in docs might be multiplied by 4.
// Register documentation:
// https://github.com/NVIDIA/open-gpu-doc/blob/ab27fc22db5de0d02a4cabe08e555663b62db4d4/classes/host/cla26f.h
//
// Register Description (approx):
// https://github.com/NVIDIA/open-gpu-doc/blob/ab27fc22db5de0d02a4cabe08e555663b62db4d4/manuals/volta/gv100/dev_pbdma.ref.txt
enum class BufferMethods : u32 {
    BindObject = 0x0,
    Illegal = 0x1,
    Nop = 0x2,
    SemaphoreAddressHigh = 0x4,
    SemaphoreAddressLow = 0x5,
    SemaphoreSequencePayload = 0x6,
    SemaphoreOperation = 0x7,
    NonStallInterrupt = 0x8,
    WrcacheFlush = 0x9,
    MemOpA = 0xA,
    MemOpB = 0xB,
    MemOpC = 0xC,
    MemOpD = 0xD,
    RefCnt = 0x14,
    SemaphoreAddrLo = 0x17,    ///< Ampere (with 0x18 to 0x1A): words of the next SEM_EXECUTE
    SemaphoreAddrHi = 0x18,
    SemaphorePayloadLo = 0x19,
    SemaphoreAcquire = 0x1A,
    SemaphoreRelease = 0x1B,
    SyncpointPayload = 0x1C,
    SyncpointOperation = 0x1D,
    WaitForIdle = 0x1E,
    CRCCheck = 0x1F,
    Yield = 0x20,
    NonPullerMethods = 0x40,
};

struct CommandListHeader {
    union {
        u64 raw;
        BitField<0, 40, GPUVAddr> addr;
        BitField<40, 1, u64> allow_flush;
        BitField<41, 1, u64> is_push_buffer;
        BitField<42, 21, u64> size;
        BitField<63, 1, u64> sync;
    };
};
static_assert(sizeof(CommandListHeader) == sizeof(u64), "CommandListHeader is incorrect size");

union CommandHeader {
    u32 argument;
    BitField<0, 13, u32> method;
    BitField<0, 24, u32> method_count_;
    BitField<13, 3, u32> subchannel;
    BitField<16, 13, u32> arg_count;
    BitField<16, 13, u32> method_count;
    BitField<29, 3, SubmissionMode> mode;
};
static_assert(std::is_standard_layout_v<CommandHeader>, "CommandHeader is not standard layout");
static_assert(sizeof(CommandHeader) == sizeof(u32), "CommandHeader has incorrect size!");

inline CommandHeader BuildCommandHeader(BufferMethods method, u32 arg_count, SubmissionMode mode) {
    CommandHeader result{};
    result.method.Assign(static_cast<u32>(method));
    result.arg_count.Assign(arg_count);
    result.mode.Assign(mode);
    return result;
}

struct CommandList final {
    CommandList() = default;
    explicit CommandList(std::size_t size) : command_lists(size) {}
    explicit CommandList(boost::container::small_vector<CommandHeader, 512>&& prefetch_command_list_)
        : prefetch_command_list{std::move(prefetch_command_list_)} {}

    boost::container::small_vector<CommandListHeader, 512> command_lists;
    boost::container::small_vector<CommandHeader, 512> prefetch_command_list;
    /// EDEN_NX2_PB_CHECK: hash of each entry's words when it was submitted.
    std::vector<u64> submit_hashes;
    /// EDEN_NX2_PB_CHECK=2: the entries' words as submitted (guest rewrites are logged in detail).
    std::vector<std::vector<u32>> submit_words;
    u64 pb_submit_ns{}; ///< EDEN_NX2_PB_CHECK: when the list was submitted (steady clock)
    /// EDEN_NX2_PB_CHECK: each entry's GPU write marks at its submit (PbGpuWriteCount).
    std::vector<u32> submit_write_counts;
    /// EDEN_NX2_PB_CHECK: entries whose pages had GPU data on its way to guest memory at the
    /// submit (PbGpuWritePending): a change after it is the GPU's, with no new mark.
    std::vector<bool> submit_pending;
    u64 capture_submit_id{};
    u64 capture_enqueue_id{};
    u64 prov_sub{};        ///< seq of the provenance sub record of the submission (nx2_prov.h)
    u64 prov_sub_window{}; ///< the provenance window that record is in
    const char* capture_origin{"untracked"};
    u64 lookahead_submit_ns{}; ///< EDEN_NX2_COMPUTE_LOOKAHEAD: when the guest submitted the list
};

/// EDEN_NX2_PB_CHECK: steady clock ns, 0 with the check off.
[[nodiscard]] u64 PbCheckNowNs() noexcept;
/// EDEN_NX2_PB_CHECK: the GPU write marks (Nx2GpuWriteCount) of the device pages under a command
/// list entry of `words` words at `address`.
[[nodiscard]] u32 PbGpuWriteCount(const MemoryManager& memory, GPUVAddr address, u64 words);
/// EDEN_NX2_PB_CHECK: whether GPU data for the pages under a command list entry may not be in
/// guest memory yet: a buffer cache range waiting for its download, or a recorded direct write the
/// host GPU has not run. Any thread.
[[nodiscard]] bool PbGpuWritePending(const MemoryManager& memory, GPUVAddr address, u64 words);
/// EDEN_NX2_COMPUTE_LOOKAHEAD (measurement): CLOCK_MONOTONIC_RAW ns, 0 with the census off.
[[nodiscard]] u64 ComputeLookaheadNowNs() noexcept;
/// EDEN_NX2_COMPUTE_LOOKAHEAD: lookahead_submit_ns of the command list the GPU thread took last
/// (the one it is processing, or a later one while an earlier list is parked). GPU thread.
inline u64 lookahead_taken_submit_ns = 0;

namespace GpfifoCapture {
bool Enabled() noexcept;
u64 BeginSubmission(s32 fd, u32 ioctl, u32 variant, u64 session,
                    std::span<const u8> input, std::size_t inline_size) noexcept;
void RecordEnqueue(u64 submit_id, s32 channel, const char* origin, CommandList& entries) noexcept;
void Flush(const char* reason) noexcept;
}

/// FNV-1a over pushbuffer words (EDEN_NX2_PB_CHECK).
inline u64 HashPushbufferWords(std::span<const u32> words) {
    u64 hash = 0xcbf29ce484222325ULL;
    for (const u32 word : words) {
        hash = (hash ^ word) * 0x100000001b3ULL;
    }
    return hash;
}

/// @brief The DmaPusher class implements DMA submission to FIFOs, providing an area of memory that the
/// emulated app fills with commands and tells PFIFO to process. The pushbuffers are then assembled
/// into a "command stream" consisting of 32-bit words that make up "commands".
/// See https://envytools.readthedocs.io/en/latest/hw/fifo/dma-pusher.html#fifo-dma-pusher for
/// details on this implementation.
class DmaPusher final {
public:
    explicit DmaPusher(Core::System& system_, MemoryManager& memory_manager_, Control::ChannelState& channel_state_);
    ~DmaPusher();

    void Push(CommandList&& entries) {
        lookahead_taken_submit_ns = entries.lookahead_submit_ns;
        dma_pushbuffer.push(std::move(entries));
    }

    void DispatchCalls();

    /// Switch 2: true while the channel is suspended on a semaphore acquire.
    [[nodiscard]] bool HasPendingAcquire() const {
        return puller.HasPendingAcquire();
    }
    /// Draw prep: a parked acquire whose command list end left its submit owed (gated on a
    /// fence-path reduction, EndCommandEpoch) gets it once its gate opened and it still waits.
    /// ResumeSource: what met the acquire CanResumeAcquire said yes to (Puller::ResumeSource).
    [[nodiscard]] bool CanResumeAcquire() {
        const bool can = puller.CanResumeAcquire(*this);
        if (!can && park_flush_owed && puller.PendingGateOpened()) {
            PayParkFlush();
        }
        return can;
    }
    [[nodiscard]] u8 ResumeSource() const {
        return puller.ResumeSource();
    }
    /// Acquire forwarding: whether a forwarded resume committed since the last call (cleared).
    [[nodiscard]] bool TakeForwardedResume() {
        return puller.TakeForwardedResume();
    }

    void BindSubchannel(Engines::EngineInterface* engine, u32 subchannel_id, Engines::EngineTypes engine_type) {
        subchannels[subchannel_id] = engine;
        subchannel_type[subchannel_id] = engine_type;
    }

    void BindRasterizer(VideoCore::RasterizerInterface* rasterizer);

private:
    static constexpr u32 non_puller_methods = 0x40;
    static constexpr u32 max_subchannels = 8;
    bool Step();
    /// Returns how many words were processed: fewer than given when a semaphore acquire
    /// suspended the channel. `copied`: the words given are a copy, not guest memory itself.
    size_t ProcessCommands(std::span<const CommandHeader> commands, size_t word_offset = 0,
                           bool synchronize_parameters = false, bool copied = false);
    size_t command_resume_offset{}; ///< Words of the current entry done before a suspension
    const char* prov_flush{}; ///< Provenance: the last command readback of the current entry

    void SetState(const CommandHeader& command_header);

    void CallMethod(u32 argument);
    void CallMultiMethod(const u32* base_start, u32 num_methods);
    void ReportUnboundSubchannel();
    void RecordCapture(const char* phase, std::span<const CommandHeader> commands = {},
                       std::size_t word_offset = 0) const noexcept;

public:
    /// Logs the GPFIFO entry being processed (and the one before it), read through the GPU MMU
    /// and straight from guest memory, to find pushbuffer desyncs. Debug aid for Switch 2.
    void DumpCurrentEntry(const char* reason);
    void CheckSubmitHash(const CommandListHeader& header, const CommandList& list, size_t index);
    /// EDEN_NX2_UPCENSUS: counts an entry that starts while a method still expects words.
    void CensusSplitEntry(const CommandList& list) const noexcept;
    u64 pb_check_wait_ns{}; ///< EDEN_NX2_PB_CHECK: when this channel last stopped at an acquire
    void RecordParsedEntry(const CommandListHeader& header, std::span<const CommandHeader> commands);
    /// Brings command list words the GPU wrote (still only in host buffers) to guest memory.
    void FlushGpuWrittenCommands(GPUVAddr address, size_t size);
    void FlushCommandReadback(const char* kind, GPUVAddr address, size_t size);
    bool TryNativeGpuCommandParameters(GPUVAddr address, size_t words);

private:

public:
    Common::ScratchBuffer<CommandHeader> command_headers; ///< Buffer for list of commands fetched at once

    std::queue<CommandList> dma_pushbuffer; ///< Queue of command lists to be processed
    std::size_t dma_pushbuffer_subindex{};  ///< Index within a command list within the pushbuffer

    struct DmaState {
        u32 method;            ///< Current method
        u32 subchannel;        ///< Current subchannel
        u32 method_count;      ///< Current method count
        u32 length_pending;    ///< Large NI command length pending
        GPUVAddr dma_get;      ///< Currently read segment
        u64 dma_word_offset;   ///< Current word offset from address
        bool non_incrementing; ///< Current command's NI flag
        bool is_last_call;
    };

    Core::System& system;
    MemoryManager& memory_manager;
    Control::ChannelState& channel_state;

    DmaState dma_state{};

    // Debug aid: hashes of the words of the last entries as they were parsed.
    struct ParsedEntry {
        GPUVAddr address;
        u32 size;
        u64 hash;
    };
    std::array<ParsedEntry, 64> parsed_entries{};
    size_t parsed_entry_count{};
    GPUVAddr split_method_end{}; ///< End of the last entry that ended inside a method

    std::array<Engines::EngineInterface*, max_subchannels> subchannels{};
    std::array<Engines::EngineTypes, max_subchannels> subchannel_type;

    Engines::Puller puller;
    std::mutex sync_mutex;
    std::condition_variable sync_cv;

    VideoCore::RasterizerInterface* rasterizer = nullptr;
    /// Draw prep (draw_prep.h): the channel's front, which checks the command reads.
    VideoCommon::PrepChannel* prep{};

    const bool ib_enable : 1 = true; ///< IB mode enabled
    bool dma_increment_once : 1 = false;
    bool signal_sync : 1 = false;
    /// DispatchCalls left the command list end's submit owed at a gated park (PayParkFlush).
    bool park_flush_owed = false;
    void PayParkFlush();
    bool synced = false;
};

} // namespace Tegra
