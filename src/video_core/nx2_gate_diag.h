// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_page_gate.h"

/// Counts of the page gate (common/nx2_page_gate.h), DIAG builds only: a "gate" line of totals every 300 frames.
/// They change no decision. Expected 0: open_owed, uncollected_counted, store_under_lock.
namespace VideoCommon::GateDiag {

enum class Key : u8 {
    CountsLooked,       ///< Pages whose count was held against all who count them (TickFrame)
    CountsLow,          ///< ... and is lower: 0 expected
    CountsHigh,         ///< ... or higher: 0 expected
    DmaOwed,            ///< Pages of DMA downloads with a debt
    DmaOpen,            ///< ... and without one: they land as before the gate
    CutStore,           ///< Pages of a queued download with bytes guest stores took, in force at the commit
    CutVoid,            ///< ... with stored bytes that a later GPU write of the image made void (page_gate.h, "Not covered")
    VoidLanded,         ///< Bytes that landed over such a store
    VoidDiffer,         ///< ... and changed what was in guest memory: an upper limit of the harm
    Forced,             ///< Forced openings
    ForcedFrameMax,     ///< Most in one frame
    ForcedHoldUs,       ///< Time they held both cache locks
    ForcedHoldMaxUs,
    ForcedStillClosed,  ///< Forced openings after which the page was still closed: the access asks again
    DebtOnOpen,         ///< Debts taken on a counted page the attached process could still store to, by address (0 expected)
    DebtOnGone,         ///< ... whose guest mapping was just taken away, and the page has no other: an unmap under way, its address goes last
    DebtElsewhere,      ///< Addresses of other processes on such pages: whether they are closed is not looked at
    MapCounted,         ///< Pages a device map found counted: a cache had taken the hole as up to date
    MapGameCounted,     ///< ... of those, in a map by the game, told to the caches (the rest: sparse blocks)
    MapProtects,        ///< Protect calls for the counted ones (one for each run of pages)
    LateOpened,         ///< Pages a store opened because it found no reason (rule 7)
    OtherClosed,        ///< Guest addresses closed beside the device page's own, when a count or a map closes the page
    ListLocksMet,       ///< A lock of a list of addresses taken with one in hand (0 expected)
    MarkKept,           ///< Closed pages a partial write left GPU marks on: they stay closed (before the gate they
                        ///< opened, the case of the black pipes in Orbitals)
    StoreBacking,       ///< Stores of Memory::StoreBacking the caches were asked about
    StoreUnderLock,     ///< ... by a thread that holds a cache lock: it can deadlock (0 expected)
    ForcedWaited,       ///< Forced openings that met a download on its way and changed nothing: the core slept
    ForcedTurnUs,       ///< Time cores waited for the recorder's turn, all requests, its work on them included
    ForcedTurnMaxUs,
    ForcedTurnLong,     ///< ... turns over 2 ms
    ForcedSleepUs,      ///< Time those cores slept after it, for the landing alone
    ForcedSleepMaxUs,
    ForcedSleepLong,    ///< Sleeps over 2 ms (each with a line of its own)
    ForcedLongRow,      ///< Stores that had to ask more than three times: the recorder used the page again each time
    ForcedGivenUp,      ///< Bytes only a view had, refused at the write-back and given up at a forced opening
    OpenedOnItsWay,     ///< Openings with a download still on its way to the page (0 expected)
    HeldBrought,        ///< Held "done"s (HeldWords) whose own bytes the GPU had written, unqueued: flushed first
    HeldWaitPacket,     ///< ... with a download of them on its way: the recording thread waited first
    HeldWaitSource,     ///< Copies by address that waited because of their source
    HeldWaitTarget,     ///< ... stores and copies because of their target
    HeldWaitAfter,      ///< Draws, dispatches and clears that wrote over a held word and waited after
    HeldNoWindow,       ///< Direct windows refused over one
    HeldLaidOver,       ///< Pieces laid over a copy of guest memory
    HeldListMax,        ///< Longest list of held words (0: none was held, the next two say nothing)
    HeldWalks,          ///< Searches of that list, past the early test on count and range
    HeldWalksFrameMax,  ///< Most in one frame
    DrawsAsked,         ///< Draws whose written targets were asked for (GraphicsPipeline::CertainWriteSlots)
    DrawsMissed,        ///< ... that write, and wrote nothing by the rule before it: they took no number
    PagesImages,        ///< Images whose memory is not one device range (ImagePages), planted ones left out
    PagesRunsMax,       ///< ... most runs of one
    PagesTwice,         ///< ... those that use a page at several offsets
    PagesFoundBehind,   ///< Stores and unmaps that found one behind its first run: without the list it was missed
    PagesWritten,       ///< Writes of the GPU to one
    PagesCopiedAnew,    ///< Downloads of one whose list was replaced between the queueing and the copy
    PagesCopiedMarked,  ///< ... with a page marked in between by a store, not by the new mapping: only its bytes stay out
    PagesReplaced,      ///< Lists replaced under a live image
    JoinsScattered,     ///< New images whose memory is not one device range
    JoinsBehind,        ///< ... older images one shares memory with only outside its first address plus its size (missed before)
    JoinsForeign,       ///< ... images in that range which it shares no memory with (taken for older ones before)
    LayerLeftOver,      ///< Layers due and left over that were loaded before the GPU wrote into them
    LayerLeftOverMax,   ///< ... most bytes of them at once: staging memory past the budget
    PagesPlanted,       ///< EDEN_NX2_PLANT_PAGES: images in one range that got a list all the same
    PagesCompared,      ///< ... their counts and finds compared with first address plus size
    PagesDiffer,        ///< ... that differ (0 expected; not with EDEN_NX2_PLANT_PAGES=moved)
    StoreScopes,        ///< Stores of the command stream or the video unit over a range (MemoryManager::StoreScope)
    StoreScopeMaxNs,    ///< The longest time one kept its bytes cut
    StoreScopeMaxRanges, ///< The most ranges of device addresses one had
    StoreInPlace,       ///< Spans that wrote in place (copies by software, block-linear uploads, blits)
    StoreInPlaceRead,   ///< ... over direct memory a running draw still read: not waited for
    DrawTextures,       ///< Rasterizer::DrawTexture calls
    DrawTexturesWaited, ///< ... with a store the caches had not heard of: before, it drew without it
    StoreOnImage,       ///< Constants and short DMA copies over a page of an image: told at once
    StoreOnReport,      ///< ... over a page of a report that waits for its fence, no image there
    InlineStores,       ///< Inline uploads the CPU stored
    InlineToldNow,      ///< ... over a page with an image, a download or a waiting report or in pieces of device memory: told at once
    DownloadKeptPages,  ///< Pages without an image where a download of the texture cache could still land
    MarkSpans,          ///< nx2_p40_diag.h: times the old list of GPU writes under way became one range
    MarkSpanRefused,    ///< ... page transfers for a store that only this range refuses
    MarkRefused,        ///< ... that a GPU write noted on the page and not run yet refuses
    UsedRefused,        ///< ... that a buffer's use of the page not run yet refuses
    PagesOut,           ///< ... pages outside the direct windows now
    PagesOutFree,       ///< ... of those, without a GPU write and a store of the game in the last 8 frames
    ReportsWaited,      ///< Reports recorded while a store to their bytes waited in the batch (told first now)
    ReportDropped,      ///< Reports that found a store over them at their fence: not written
    ReportDroppedOlder, ///< ... that a newer report to the slot had followed: 0.3.1 wrote these
    ReportUnreservedWrite, ///< Reports written into direct memory where a GPU write is not done
    ReportUnreservedRead,  ///< ... where only GPU reads are not done
    CopyRowsTogether,   ///< Rows of a copy between linear layouts that shared one store (MemoryManager::CopyRows)
    CopyRowsAlone,      ///< ... that were a store each: one row, one in pieces, sparse memory, a row that reads what one before it stored
    LoadsWhole,         ///< Images loaded whole from guest memory (TextureCache::RefreshContents)
    LoadsUnclaimed,     ///< ... that do not say "in memory" after it, and have no number (0 expected)
    StoreToldAfter,     ///< Stores that found their page open and, after it, taken by a cache: told then (Memory::TellIfTracked)
    StoresAlone,        ///< Stores into closed pages carried out one by one, each a trap (no batch, no run)
    StoresVector,       ///< ... of those, ST1 to ST4: before, each of them forced its page open
    ForcedByExclusive,  ///< Requests for a forced opening by the instruction that asked (ForcedBy), planted ones left out
    ForcedByAtomic,     ///< ... LSE atomics, CAS, CASP
    ForcedByVector,     ///< ... ST1 to ST4 (0 expected but over the end of a page into one the guest may not write)
    ForcedByZva,        ///< ... DC ZVA
    ForcedByOther,
    SleptByExclusive,   ///< ... of those, the ones that met a download on its way: the core slept
    SleptByAtomic,
    SleptByVector,
    SleptByZva,
    SleptByOther,
    StoresRetold,       ///< Stores told a second time, because a cache counted pages meanwhile
    CountBelowZero,     ///< A page's count taken away that nobody held: must be 0
    StoresRetoldGather, ///< ... collected ones
    InlineCached,       ///< Inline writes by MemoryManager::WriteBlockCached
    InlineAccelerated,  ///< ... by AccelerateInlineToMemory past its window way: they read the page flags once more
    InlineSeveral,      ///< ... of both, on a page with several device addresses: through StoreScope
    BatchPages,         ///< Pages besides the faulting one that a run of emulated stores (hv_store_batch) came to
    BatchPagesLeased,   ///< ... that were closed by a cache AND leased to the GPU: before, the run stored there without a reservation
    CountsGateBusy,     ///< DIAG sampling attempts skipped: the gate lock is busy
    CountsShaderBusy,   ///< Sampled pages not compared: shader table busy or a transient count
    RemapsOther,        ///< Guest ranges mapped again of which an address got another page of memory (without an unmap in between)
    RemapsMoved,        ///< ... pages that only moved within the range: before, their GPU work was not waited for and the lease not told
    KernelEntries,      ///< The recorder entered the kernel for a memory operation
    KernelHandovers,    ///< ... and submitted its open work first: a submit more than before
    KernelGaveUp,       ///< ... and gave a block up because the page table lock stayed taken for HostLockBound: its write can be lost
    OldPagesHeld,       ///< Pages given up (unmapped, or their address got others) with GPU work in flight: held until it is done
    OldPagesUnheld,     ///< ... outside of the kernel's heap: nothing can hold them (0 expected)
    LeaseLifts,         ///< Ends of faults that found no lease held and lifted its bits
    LeaseLiftsMoved,    ///< ... whose address showed another page by then
    LeaseLiftsSpared,   ///< ... that was leased itself: before, the fault lifted that lease too
    StrandedSent,       ///< Open command lists handed over because a core waits and a save lay in them
    Count,
};

/// EDEN_NX2_GATE_TEST=1: what a store of the game into a closed page is made to meet, so that the forced opening is
/// seen to work on the game's own pages (ArmHypervisor).
enum class Plant : u8 {
    None,
    NoEmulation, ///< The store can't be emulated: the first way out
};

#ifdef NX2_COH_DIAG
inline constexpr bool On = true;
inline constexpr std::array Names{"counts_looked", "counts_low", "counts_high",
                                  "dma_owed", "dma_open",
                                  "cut_store", "cut_void", "void_landed",
                                  "void_differ",
                                  "forced", "forced_frame_max", "forced_hold_us",
                                  "forced_hold_max_us", "forced_still_closed",
                                  "debt_on_open", "debt_on_gone", "debt_elsewhere",
                                  "map_counted", "map_game_counted", "map_protects",
                                  "late_opened", "other_closed",
                                  "list_locks_met", "mark_kept", "store_backing",
                                  "store_under_lock",
                                  "forced_waited",
                                  "forced_turn_us", "forced_turn_max_us",
                                  "forced_turn_long", "forced_sleep_us", "forced_sleep_max_us",
                                  "forced_sleep_long", "forced_long_row", "forced_given_up",
                                  "opened_on_its_way",
                                  "held_brought", "held_wait_packet",
                                  "held_wait_source", "held_wait_target", "held_wait_after",
                                  "held_no_window", "held_laid_over",
                                  "held_list_max", "held_walks", "held_walks_frame_max",
                                  "draws_asked", "draws_missed",
                                  "pages_images", "pages_runs_max", "pages_twice",
                                  "pages_found_behind", "pages_written",
                                  "pages_copied_anew", "pages_copied_marked", "pages_replaced",
                                  "joins_scattered", "joins_behind", "joins_foreign",
                                  "layer_left_over", "layer_left_over_max",
                                  "pages_planted",
                                  "pages_compared", "pages_differ",
                                  "store_scopes", "store_scope_max_ns", "store_scope_max_ranges",
                                  "store_in_place", "store_in_place_read",
                                  "draw_textures", "draw_textures_waited",
                                  "store_on_image", "store_on_report", "inline_stores",
                                  "inline_told_now", "download_kept_pages", "mark_spans",
                                  "mark_span_refused", "mark_refused", "used_refused",
                                  "pages_out", "pages_out_free", "reports_waited",
                                  "report_dropped", "report_dropped_older",
                                  "report_unreserved_write", "report_unreserved_read",
                                  "copy_rows_together", "copy_rows_alone", "loads_whole",
                                  "loads_unclaimed", "store_told_after", "stores_alone",
                                  "stores_vector", "forced_by_exclusive", "forced_by_atomic",
                                  "forced_by_vector", "forced_by_zva", "forced_by_other",
                                  "slept_by_exclusive", "slept_by_atomic", "slept_by_vector",
                                  "slept_by_zva", "slept_by_other",
                                  "stores_retold", "count_below_zero",
                                  "stores_retold_gather",
                                  "inline_cached", "inline_accelerated", "inline_several", "batch_pages", "batch_pages_leased",
                                  "counts_gate_busy", "counts_shader_busy",
                                  "remaps_other", "remaps_moved", "kernel_entries", "kernel_handovers", "kernel_gave_up", "old_pages_held", "old_pages_unheld", "lease_lifts", "lease_lifts_moved", "lease_lifts_spared",
                                  "stranded_sent"};
static_assert(Names.size() == static_cast<size_t>(Key::Count));
inline std::array<std::atomic<u64>, static_cast<size_t>(Key::Count)> counts{};

inline void Add(Key key, u64 value = 1) noexcept {
    counts[static_cast<size_t>(key)].fetch_add(value, std::memory_order_relaxed);
}
inline void Max(Key key, u64 value) noexcept {
    auto& count = counts[static_cast<size_t>(key)];
    u64 seen = count.load(std::memory_order_relaxed);
    while (seen < value && !count.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}
inline void Set(Key key, u64 value) noexcept {
    counts[static_cast<size_t>(key)].store(value, std::memory_order_relaxed);
}
inline std::atomic<u64> frames{0};
/// Rasterizer::GateSelfTest's control: on its thread the tracker rule and the DMA's debt are off.
inline thread_local bool t_control = false;
inline thread_local bool t_store_backing = false; ///< In Memory::StoreBacking
[[nodiscard]] inline bool Control() noexcept {
    return t_control;
}
/// Rasterizer::GateSelfTestRescue's control: a forced opening on this thread cuts what is on its way, as before.
inline thread_local bool t_cuts_again = false;
[[nodiscard]] inline bool CutsAgain() noexcept {
    return t_cuts_again;
}

inline std::atomic<bool> plants{false};  ///< Set by the test's own cases (nx2_gsv.h GateTest)
inline std::atomic<u64> plant_page{0};   ///< Guest page of the plant under way
/// `pages`: the closed pages from `base` on that keep their count for a GPU mark. The first ones by name.
inline void NoteKept(u64 base, u64 pages) {
    if (pages == 0) [[likely]] {
        return;
    }
    Add(Key::MarkKept, static_cast<u64>(std::popcount(pages)));
    static std::atomic<u32> lines{0};
    if (lines.load(std::memory_order_relaxed) < 200) {
        lines.fetch_add(1, std::memory_order_relaxed);
        LOG_INFO(HW_GPU, "gate mark_kept frame={} device page {:#x} pages={}", frames.load(std::memory_order_relaxed),
                 base + (static_cast<u64>(std::countr_zero(pages)) << 12), std::popcount(pages));
    }
}
[[nodiscard]] inline u64 Get(Key key) noexcept {
    return counts[static_cast<size_t>(key)].load(std::memory_order_relaxed);
}
/// For a store into the closed guest page `page` (memory page `memory_page`): what it meets. One plant at a time,
/// 60 frames apart: some on pages a download owes bytes to, and some on others.
[[nodiscard]] inline Plant TakePlant(u64 page, u64 memory_page) noexcept {
    if (!plants.load(std::memory_order_relaxed)) {
        return Plant::None;
    }
    static std::atomic<u64> next{0};
    static std::array<std::atomic<u32>, 2> taken{}; // [owed]
    const u64 frame = frames.load(std::memory_order_relaxed);
    const bool owed = Common::PageGate::Load(memory_page).Owed();
    u64 due = next.load(std::memory_order_relaxed);
    if (frame < due || plant_page.load(std::memory_order_relaxed) != 0 || taken[owed].load() >= 3 ||
        !next.compare_exchange_strong(due, frame + 60)) {
        return Plant::None;
    }
    taken[owed].fetch_add(1);
    plant_page.store(page, std::memory_order_release);
    return Plant::NoEmulation;
}
/// The end of a forced opening: the plant it was made for, if any, ends with it.
inline void EndPlant(u64 page, bool owed_before, bool owed_after, bool closed_after) noexcept {
    if (page == 0 || plant_page.load(std::memory_order_acquire) != page) {
        return;
    }
    LOG_INFO(HW_GPU, "gate test (game's store): page {:#x} owed_before={} owed_after={} "
                     "closed_after={} (expected owed_after 0, closed_after 0)",
             page, owed_before ? 1 : 0, owed_after ? 1 : 0, closed_after ? 1 : 0);
    plant_page.store(0, std::memory_order_release);
}
/// The plant on `page` met a download on its way: it is over without a result, and the next one can come.
inline void FreePlant(u64 page) noexcept {
    if (page != 0 && plant_page.load(std::memory_order_acquire) == page) {
        LOG_INFO(HW_GPU, "gate test (game's store): page {:#x} freed, it waits for a download", page);
        plant_page.store(0, std::memory_order_release);
    }
}
/// A core waited `us` until the recorder had answered its forced opening.
inline void Turn(u64 us) noexcept {
    Add(Key::ForcedTurnUs, us);
    Max(Key::ForcedTurnMaxUs, us);
    Add(Key::ForcedTurnLong, us > 2000 ? 1 : 0);
}
/// A core slept `us` at a forced opening of `page`, for what was on its way there.
inline void Slept(u64 page, u64 us) {
    Add(Key::ForcedSleepUs, us);
    Max(Key::ForcedSleepMaxUs, us);
    if (us > 2000) {
        Add(Key::ForcedSleepLong);
        LOG_INFO(HW_GPU, "gate forced_sleep frame={} page={:#x} us={}", frames.load(std::memory_order_relaxed), page, us);
    }
}
/// ST1 to ST4, whole registers or one lane, with or without post-index.
[[nodiscard]] constexpr bool IsVectorStore(u32 instruction) noexcept {
    return (instruction & 0xBE400000) == 0x0C000000;
}
/// What kind of store `instruction` is, for ForcedBy: 0 exclusive, 1 atomic, 2 vector, 3 DC ZVA, 4 other.
[[nodiscard]] constexpr u32 StoreKind(u32 instruction) noexcept {
    if ((instruction & 0x3FA07C00) == 0x08A07C00 ||  // CAS
        (instruction & 0xBFA07C00) == 0x08207C00 ||  // CASP
        (instruction & 0x3F200C00) == 0x38200000) {  // LDADD, SWP, ...
        return 1;
    }
    if ((instruction & 0x3FC00000) == 0x08000000) { // STXR, STXP, STLXR, STLXP
        return 0;
    }
    if (IsVectorStore(instruction)) {
        return 2;
    }
    return (instruction & 0xFFFFFFE0) == 0xD50B7420 ? 3 : 4;
}
/// `instruction` at `pc` can't be carried out: it asked for a forced opening of `page`, and `slept` if it met a download.
inline void ForcedBy(u32 instruction, u64 pc, u64 page, bool slept) {
    static constexpr std::array KindNames{"exclusive", "atomic", "vector", "zva", "other"};
    const u32 kind = StoreKind(instruction);
    Add(static_cast<Key>(static_cast<u32>(Key::ForcedByExclusive) + kind));
    if (slept) {
        Add(static_cast<Key>(static_cast<u32>(Key::SleptByExclusive) + kind));
    }
    static std::array<std::atomic<bool>, KindNames.size()> named{};
    if (!named[kind].exchange(true, std::memory_order_relaxed)) {
        LOG_INFO(HW_GPU, "gate forced_by kind={} word={:#010x} pc={:#x} page={:#x}", KindNames[kind], instruction, pc, page);
    }
}
/// A store into a closed page was carried out by itself.
inline void StoredAlone(u32 instruction) noexcept {
    Add(Key::StoresAlone);
    Add(Key::StoresVector, IsVectorStore(instruction) ? 1 : 0);
}
/// The recording thread, once a frame.
inline void Frame() {
    static u64 forced = 0;
    const u64 now = counts[static_cast<size_t>(Key::Forced)].load(std::memory_order_relaxed);
    Max(Key::ForcedFrameMax, now - forced);
    forced = now;
    static u64 walks = 0;
    const u64 walked = counts[static_cast<size_t>(Key::HeldWalks)].load(std::memory_order_relaxed);
    Max(Key::HeldWalksFrameMax, walked - walks);
    walks = walked;
    const u64 frame = frames.fetch_add(1, std::memory_order_relaxed) + 1;
    if (frame % 300 != 0) {
        return;
    }
    Add(Key::ListLocksMet, Common::PageGate::g_list_locks_met.exchange(0, std::memory_order_relaxed));
    std::string line = fmt::format("gate frames={}", frame);
    for (size_t i = 0; i < counts.size(); ++i) {
        line += fmt::format(" {}={}", Names[i], counts[i].load(std::memory_order_relaxed));
    }
    if (Get(Key::HeldListMax) == 0) {
        line += " held_words=NOT_EXERCISED";
    }
    LOG_INFO(HW_GPU, "{}", line);
}
/// Whether a guest store to the page of the attached process traps (ArmHypervisor sets it; unknown counts as yes)
inline bool (*write_protected)(u64 guest) = nullptr;
[[nodiscard]] inline bool Protected(u64 guest) noexcept {
    return write_protected == nullptr || write_protected(guest);
}

#else
inline constexpr bool On = false;
inline void Add(Key, u64 = 1) noexcept {}
inline void Max(Key, u64) noexcept {}
inline void Frame() noexcept {}
[[nodiscard]] constexpr bool CutsAgain() noexcept {
    return false;
}
[[nodiscard]] constexpr bool Control() noexcept {
    return false;
}
constexpr void NoteKept(u64, u64) noexcept {}
constexpr void FreePlant(u64) noexcept {}
constexpr void Turn(u64) noexcept {}
constexpr void Slept(u64, u64) noexcept {}
constexpr void ForcedBy(u32, u64, u64, bool) noexcept {}
constexpr void StoredAlone(u32) noexcept {}
[[nodiscard]] constexpr Plant TakePlant(u64, u64) noexcept {
    return Plant::None;
}
#endif

} // namespace VideoCommon::GateDiag
