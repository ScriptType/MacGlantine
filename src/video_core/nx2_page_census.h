// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// Hot-page census (EDEN_NX2_PAGE_CENSUS=1, diagnostic only; every hook is one branch on On()).
//
// Why do guest stores hit pages the buffer cache keeps protected as GPU-modified? The buffer
// cache reports each GPU-modified mark (with the binding that made it: kind, stage, binding index,
// shader hash, binding range, GPU tick), each ownership change (CPU invalidation, inline upload,
// DMA, download) and each GPU use of a range. The hypervisor brackets its precise-store emulation
// with BeginCpuStore/EndCpuStore, and Core::Memory reports the device addresses the store writes
// (CpuStore). Per device page the census keeps the CPU-written bytes between GPU uses (an epoch),
// the next consumer that ends the epoch (read-only or written), and at the epoch's first store a
// probe: is the mark's GPU work complete, how many GPU-modified bytes the page still holds, and do
// the buffer's bytes differ from guest memory (did the GPU really write the page)?
//
// Output: Dump(path), called by the guest profiler's dump trigger (EDEN_NX2_GUEST_PROF, into its
// directory as census.txt; its start trigger resets the census too) and when glantine-cli quits
// (DumpAtExit: EDEN_NX2_PAGE_CENSUS_OUT, default page_census.txt).

#include <array>
#include <bitset>
#include <cstdlib>
#include <functional>
#include <string>

#include "common/common_types.h"

namespace VideoCommon::PageCensus {

namespace detail {
inline const bool g_on = [] {
    const char* value = std::getenv("EDEN_NX2_PAGE_CENSUS");
    return value != nullptr && value[0] == '1';
}();

struct CpuStore {
    bool active;
    u64 pc;
    u64 far;
    u64 counted_page; ///< The device page this instruction's fault was counted on.
};
inline thread_local CpuStore t_store{};
inline thread_local bool t_inline{};
} // namespace detail

inline bool On() {
    return detail::g_on;
}

/// What marked, used or unmarked a range.
enum class Kind : u8 {
    None,
    SsboGfx,
    SsboCompute,
    TexBufGfx,
    TexBufCompute,
    Xfb,
    Obtain, ///< ObtainBuffer users (native indirect, queries, image DMA).
    DmaCopy,
    Sync, ///< Any other upload/synchronization of the range (vertex, index, uniform, ...).
    // Ownership changes only:
    CpuInvalidate, ///< A CPU write the caches saw while the range was GPU-modified.
    Inline,        ///< Inline upload of CPU-written bytes (precise stores, inline DMA).
    DmaCopyDst,
    DmaClear,
    Discard,
    Download,
    AsyncDownload,
    Count,
};

/// The shaders of the draw/dispatch whose bindings follow (this thread).
void SetGraphicsShaders(const std::array<u64, 6>& unique_hashes);
void SetComputeShader(u64 hash);

/// The GPU uses [daddr, daddr + size) through a binding (`written`: it may write it too). Ends
/// the CPU-store epochs of the pages in range, with this binding as their next consumer, and
/// makes the binding the writer of this thread's following Mark calls.
void Use(Kind kind, u32 stage, u32 index, u64 daddr, u64 size, bool written);
/// A synchronization of the range by anything else: ends epochs (consumer Kind::Sync) without
/// changing the current writer. Not while an inline upload of CPU-written bytes runs (InlineScope):
/// that is the stores' own flush, not a GPU use.
void Sync(u64 daddr, u64 size);
inline bool InInline() {
    return detail::t_inline;
}
struct InlineScope {
    InlineScope() {
        detail::t_inline = true;
    }
    ~InlineScope() {
        detail::t_inline = false;
    }
};
/// The range is marked GPU-modified, by the current writer of this thread.
void Mark(u64 daddr, u64 size);
/// The range stops being GPU-modified.
void Unmark(Kind kind, u64 daddr, u64 size);

/// The hypervisor emulates a store to a protected page (precise stores).
inline void BeginCpuStore(u64 pc, u64 far) {
    detail::t_store = {true, pc, far, ~u64{0}};
}
inline void EndCpuStore() {
    detail::t_store.active = false;
}
inline bool InCpuStore() {
    return detail::t_store.active;
}
/// Bytes the store in progress writes, by device address (one call per device alias).
void CpuStore(u64 daddr, u64 size);

inline constexpr u64 PageSize = 0x1000;

/// Buffer-cache state of a page, read under the cache's lock.
struct Probe {
    using Mask = std::bitset<PageSize>;
    bool found;          ///< A buffer covers the page.
    bool mapped;         ///< Its memory is host-readable: `diff` is valid.
    bool tracker_gpu;    ///< The memory tracker still has the page GPU-modified.
    u32 gpu_range_bytes; ///< Bytes of the page in the GPU-modified ranges.
    u32 diff_bytes;      ///< Bytes where the buffer differs from guest memory.
    Mask diff;
};

/// Set by the rasterizer: the page probe (takes the cache's lock), the current GPU tick and
/// whether a tick's work is complete.
void SetHooks(std::function<void(u64 page, Probe&)> probe, std::function<u64()> current_tick,
              std::function<bool(u64)> tick_done);

/// Clears the statistics (the guest profiler's start trigger).
void Reset();
void Dump(const std::string& path);
void DumpAtExit();

} // namespace VideoCommon::PageCensus
