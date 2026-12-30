// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdlib>
#include <functional>
#include <optional>
#include <utility>

#include "common/common_types.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_early_done.h"
#include "video_core/nx2_book_door.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_held_words.h"
#include "video_core/nx2_report_words.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

#ifdef NX2_COH_DIAG
/// Planted faults, for the line nx2release. 1: the rule from before, UNPROMISED must rise. 2: every 16th held reduction lands at once, LANDED_UNPROMISED must rise.
[[nodiscard]] inline char ReleasePlant() {
    static const char planted = [] {
        const char* const value = std::getenv("EDEN_NX2_RELEASE_PLANT");
        return value != nullptr ? value[0] : '0';
    }();
    return planted;
}
#endif
/// Is a release or a reduction of this word a "done" that is held, or promised before its value is in memory (FenceManager::NextDone)? The one question
/// for all who write such a word or look for a held one. With EDEN_NX2_EARLY_DONE every word is: the pages of window writes stand open to reads until a
/// "done" is told, so a core that trusts a word nobody asked for could read old bytes there. Without it those pages are shut from the recording on, and
/// only the first page of a semaphore region is asked for.
[[nodiscard]] inline bool ReleaseIsDone(GPUVAddr address) {
#ifdef NX2_COH_DIAG
    if (ReleasePlant() == '1') {
        return Tegra::Nx2HeldDoneOn() && Tegra::Nx2InSemaphoreFirstPage(address);
    }
#endif
    return Tegra::Nx2HeldDoneOn() && (Common::EarlyDone::on || Tegra::Nx2InSemaphoreFirstPage(address));
}

/// The word a GPU acquire checks and a reduction builds on, also while its write waits for a
/// fence. The table before memory: a landing writes memory before its entry goes, so no entry
/// means that memory is new (LandRelease; formal-v3/few-split.txt).
[[nodiscard]] inline u32 ReadReleaseWord(VideoCore::RasterizerInterface& rasterizer,
                                         Tegra::MemoryManager& memory, GPUVAddr address) {
    if (ReleaseIsDone(address)) {
        if (const auto device = memory.GpuToCpuAddress(address)) {
            if (const auto held = rasterizer.PendingSemaphoreRelease(*device)) {
                return *held;
            }
        }
    }
    return memory.Read<u32>(address);
}

/// Whom the wake of a reduction is for: the word it was accepted at, also if its address leads elsewhere by now.
[[nodiscard]] inline std::optional<DAddr> ReducedAt(const Tegra::MemoryManager& memory, GPUVAddr address) {
    return HeldWords::t_landing != nullptr ? std::optional{HeldWords::t_landing->addr} : memory.GpuToCpuAddress(address);
}

/// A store or copy by address over [address, address + size): held words there land first (ReleaseHeldFences, the
/// recording thread's wait; no cache lock held). It can neither go into them nor be laid under them.
inline void LandHeldIn(VideoCore::RasterizerInterface& rasterizer, const Tegra::MemoryManager& memory, GPUVAddr address,
                       u64 size, [[maybe_unused]] GateDiag::Key key) {
    if (HeldWords::count.load(std::memory_order_relaxed) == 0 || size == 0) [[likely]] {
        return;
    }
    for (const auto& [at, bytes] : memory.GetSubmappedRange(address, size)) {
        if (const auto device = memory.GpuToCpuAddress(at); device && HeldWords::In(*device, bytes)) {
            GateDiag::Add(key);
            rasterizer.ReleaseHeldFences();
            return;
        }
    }
}

/// After a draw, dispatch or clear, its locks free: what it wrote over a held word would come back from the GPU after
/// that word, so the word lands now.
inline void LandWritten(VideoCore::RasterizerInterface& rasterizer) {
    if (std::exchange(HeldWords::written, false)) [[unlikely]] {
        GateDiag::Add(GateDiag::Key::HeldWaitAfter);
        rasterizer.ReleaseHeldFences();
    }
}

/// SignalFence for a reduction: `write` reduces the word in guest memory. Held as a release is
/// (QueryCacheBase::HoldRelease); `reduce` (old word to new one) gives the value entered.
template <typename Reduce>
void SignalReduction(VideoCore::RasterizerInterface& rasterizer, Tegra::MemoryManager& memory,
                     GPUVAddr address, Reduce&& reduce, std::function<void()>&& write) {
    using VideoCore::DoneMode;
    std::optional<DAddr> device;
    DoneMode mode = DoneMode::Now;
    // ReduceWord can run on the fencing thread behind a stub. Only the recorder
    // can submit an older R/G lease, so do the normal store check before queuing it.
    if (const auto at = memory.GpuToCpuAddress(address);
        at && !Common::Nx2Direct::BeforeGuestWrite(*at, sizeof(u32))) return;
    if (ReleaseIsDone(address)) {
        device = memory.GpuToCpuAddress(address);
        if (device) {
            rasterizer.BringOwed(*device, sizeof(u32)); // (before the word it builds on is read)
            mode = rasterizer.NextDone();
        }
    }
    if (mode == DoneMode::Now) {
#ifdef NX2_COH_DIAG
        if (device) {
            ReportWords::Word(*device, false, true); // (a held one is counted by TellWord)
        }
        if (const auto at = memory.GpuToCpuAddress(address)) {
            rasterizer.NoteRelease(address, *at, sizeof(u32), false);
        }
#endif
        rasterizer.SignalFence(std::move(write));
        return;
    }
    const u32 value = reduce(ReadReleaseWord(rasterizer, memory, address));
    const u64 seq = Coh::EmitReport(*device, false);
    const u64 id = HeldWords::Enter(*device, std::span{reinterpret_cast<const u8*>(&value), sizeof(value)});
#ifdef NX2_COH_DIAG
    const VideoCore::ReleaseTicket ticket = rasterizer.NoteRelease(address, *device, sizeof(value), true);
#endif
    const u64 place = CohBook::Feed::ReportNamed(*device, CohBook::Feed::HeldReport(id)).place;
    rasterizer.TellWord(*device, sizeof(value), seq, true);
    rasterizer.EnterRelease(*device, value);
    std::function<void()> land = [&rasterizer, addr = *device, value, id, place, write = std::move(write)
#ifdef NX2_COH_DIAG
                                  ,
                                  ticket
#endif
    ] {
#ifdef NX2_COH_DIAG
        rasterizer.NoteLanded(ticket, false);
#endif
        const HeldWords::Landing landing{addr, id, value, HeldWords::HostOf(place)};
        HeldWords::t_landing = &landing;
        {
            const CohBook::Feed::ReportOf book{CohBook::Feed::HeldReport(id)};
            write();
        }
        CohBook::Feed::ReportOver(addr, CohBook::Feed::HeldReport(id), place);
        HeldWords::t_landing = nullptr;
        (void)HeldWords::Land(id, [](bool) { return true; }); // (refused: gone all the same)
        rasterizer.LeaveRelease(addr, value);
        if (!landing.stored) [[unlikely]] {
            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(addr, value); // refused: nobody may wait for it for ever
        }
    };
#ifdef NX2_COH_DIAG
    if (static u32 held = 0; ReleasePlant() == '2' && ++held % 16 == 0) {
        return land();
    }
#endif
    if (mode == DoneMode::Held) {
        rasterizer.SignalHeldFence(std::move(land));
    } else {
        rasterizer.SignalFence(std::move(land));
    }
}

} // namespace VideoCommon
