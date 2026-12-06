// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>
#include <span>

#include "common/common_types.h"
#include "common/nx2_env.h"

// EDEN_NX2_UPCENSUS (diagnostic, off by default): counts how often a title reaches the code
// paths that conditional upstream ports would change, and the gate counters of ported ones.
// One "upcensus totals" log line every 600 presents and at shutdown. The hooks are plain calls
// (the checks sit in the callees), so the functions they are in keep their PGO profile.
namespace Tegra::UpCensus {

enum class C : u32 {
    DrawGarbage,        ///< draws whose first + count passes 2^24 (92a1a0f703)
    DrawUnalignedStride, ///< draws with an enabled vertex stream whose stride is not 4-aligned
    DrawStride69,       ///< ... with a 69-byte stride (e38b738b84)
    TsReads,            ///< GPU timestamp reads on Switch 2 (2940d9fab0)
    AlphaRefRaw,        ///< distinct alpha test references in pipeline keys (ec3a455c6f)
    AlphaRefRounded,    ///< ... after rounding to 1/255
    BufJoinBig,         ///< overlap joins of a buffer >= 128 MiB (883fec0a0b)
    BufJoinBigPage,     ///< ... that shares no more than a page with the wanted range
    BufJoinMaxMib,      ///< largest joined buffer, MiB (maximum, not a sum)
    DmaCopy,            ///< accelerated DMA buffer copies (36bfb77158)
    DmaCopyOverImage,   ///< ... whose destination holds a registered image
    TicLoadStoreHint,   ///< texture descriptors read with load_store_hint set (9f0d96917b)
    TicLoadStoreHintBc7, ///< ... with a BC7 format
    SplitEntry,         ///< GPFIFO entries entered with a method unfinished (afb1c3af45)
    SplitMismatch,      ///< ... that do not start where the split one ended
    SplitParkCall,      ///< ... that upstream parks as a call (register write, resumes later)
    ForcedWait,         ///< forced fence waits (286a4dc411)
    ForcedWaitInline,   ///< ... whose operation ran inside the signal (no wait)
    ForcedWaitInlineReal, ///< ... while it or a fence queued before it still waited for the host GPU
    PbChecked,          ///< EDEN_NX2_PB_CHECK: entries checked
    PbChangedGpu,       ///< changed after submit, its pages marked GPU-written in between
    PbChangedGpuLate,   ///< ... no mark in between, but GPU data for its pages was still on its
                        ///< way to guest memory at the submit (a download or a direct write).
                        ///< Page-granular: a guest rewrite beside such data on the page counts here

    PbChangedCpuOnGpuPage, ///< of the guest rewrites below: on a page the GPU wrote at some time
    PbChangedCpuWaited, ///< rewritten by the guest after submit, its channel waited meanwhile
    PbChangedCpu,       ///< rewritten by the guest after submit with no channel wait between
    SemRegions,         ///< semaphore regions registered (a551b80888)
    SemRegionDrops,     ///< ... dropped because the table was full
    SemReleaseSecond,   ///< puller releases into the second page of a region (5837d06467 mirrors)
    SemReleaseFirst,    ///< puller releases into the first page of a region (direct releases)
    SemAcquireFirst,    ///< puller acquires that read the first page of a region
    SemAcquireSecond,   ///< puller acquires that read the second page of a region
    SparseMapRequests,  ///< nx2:gpu 216 sparse map requests (tile maps and unmaps)
    SharedRangeReuses,  ///< device ranges a second address space of a process took over (68f8d96368)
    BackingCheckPages,  ///< pages of reused device ranges compared with their CPU range (9d90f25bfe)
    BackingRefreshes,   ///< reused device ranges that pointed at old pages and were mapped again
    DestroyOtherRanges, ///< GPU ranges still mapped into memory nx2:gpu 102 destroyed (bcb37c49f7)
    SemMirrored,        ///< EDEN_NX2_SEM_MIRROR: second-page releases copied into the first page
    SemShadowed,        ///< ... that went to the shadow table (a word with direct releases)
    TexHeaderOffsetRemaps, ///< texture handles EDEN_NX2_TEX_HEADER_OFFSET reads as byte offsets
    WritebackOtherSpace, ///< image write-backs through their own address space, another one bound
    WritebackFallback,  ///< ... through another address space, their own closed (cd6c464d96)
    WritebackDropped,   ///< ... not written: no live address space maps the image
    UnregisterOtherSpace, ///< images unregistered while another address space was bound (d589f95322)
    RootTableSelects,   ///< root table selects (3D method 0x504)
    RootTableLoads,     ///< root table words loaded (3D method 0x508)
    RootTableBinds,     ///< draws' stages that got the root tables as bank 17
    RootTableStreams,   ///< ... that needed a new copy of the tables
    SparseHostWaits,    ///< sparse backings on host threads that waited (page table lock taken, or
                        ///< another thread backing the block): 2b87033b95 removes these waits
    SparseHostWaitNs,   ///< ... their total wait
    SparseHostWaitMaxNs, ///< ... their longest wait (maximum, not a sum)
    SparseHostDrops,    ///< ... that ended past the bound, the write's part dropped
    TexelViews,         ///< texel buffer views created (0f869c5d57: views live until their buffer)
    TexelViewsMax,      ///< ... most views one buffer holds (maximum, not a sum)
    MidDrawGeometryRebinds, ///< draws whose geometry binds were submitted before the draw (fced4c09e3)
    EmptyTextureDescriptors, ///< empty texture descriptors a shader read, compiled as 2D (dbf839e58f)
    Count,
};

inline const bool on = [] {
    const char* const value = std::getenv("EDEN_NX2_UPCENSUS");
    return value != nullptr && !Common::Nx2EnvOff(value);
}();
inline std::array<std::atomic<u64>, static_cast<size_t>(C::Count)> counts{};

/// Out of line, so a hook in a hot function is a plain call with the census off (no branch or
/// atomic in the caller, which keeps its PGO profile); the callee tests `on`.
[[gnu::noinline]] void Add(C counter, u64 amount = 1) noexcept;
/// Raises a maximum counter (with the census on).
[[gnu::noinline]] void Max(C counter, u64 value) noexcept;

/// One log line with every counter. `why`: "present" or "stop".
void Dump(const char* why) noexcept;
/// Called once per present: dumps every 600th.
void OnPresent() noexcept;

/// Draw entry. `first`/`count` of the vertex or index range, and the enabled streams' strides.
void Draw(u64 first, u64 count, std::span<const u32> strides) noexcept;
/// An alpha test reference entered a pipeline key (0 with the test not comparing).
void AlphaRef(u32 packed_reference) noexcept;
/// The buffer cache joins `overlap` (size, start) into a buffer for [wanted_begin, wanted_end).
void BufferJoin(u64 overlap_begin, u64 overlap_size, u64 wanted_begin, u64 wanted_end,
                u64 page_size) noexcept;
/// A texture descriptor was read; counted with load_store_hint (`hint`) set.
void TicLoadStoreHint(u32 hint, u32 format, bool bc7) noexcept;
/// A GPFIFO entry starts while `method` still has `method_count` words to read.
/// `resumes_later`: a later entry of the list starts at `split_end`.
void SplitEntry(u32 method, u32 method_count, u64 entry_address, u64 entry_words, u64 split_end,
                bool resumes_later, u32 macro_start) noexcept;
/// The fencing thread released a fence; `real`: one the host GPU had to pass.
void FenceReleased(bool real, std::atomic<u32>& released) noexcept;
/// A forced fence wait ended; `ran_inline`: its operation had run before the wait began.
void ForcedWait(bool ran_inline, bool real_fence) noexcept;

} // namespace Tegra::UpCensus
