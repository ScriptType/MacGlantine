// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

#ifdef NX2_COH_DIAG
#include <array>
#include <atomic>
#include <string>

#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#endif

/// Diagnosis only, decides nothing: stores of our own kernel through a host pointer do not ask whether the GPU still has to read the bytes through a direct
/// window (3.7n); a store of the game would wait there. How many were looked at, and how many met such a read, by who stores.
namespace Core::Memory::KernelStores {

enum class Case : u8 {
    Copy,     ///< Copies between processes
    EdgePage, ///< The first and last page of an IPC buffer, filled for the receiver
    Message,  ///< An IPC message buffer that is written
    ClearNew, ///< Pages just allocated
    ClearCode, ///< Code memory: pages the game still shows
    Count,
};

#ifdef NX2_COH_DIAG
struct Seen {
    std::atomic<u64> looked{}, met{};
};
inline std::array<Seen, static_cast<size_t>(Case::Count)> seen{};
inline constexpr std::array<const char*, static_cast<size_t>(Case::Count)> names{"copy", "edge_page", "message", "clear_new", "clear_code"};
inline std::atomic<u32> named{};

/// Before the bytes [host, host + size) are written.
inline void Look(Case who, const void* host, u64 size) noexcept {
    const auto asks = Common::Nx2Direct::g_gpu_reads_host;
    if (asks == nullptr || host == nullptr || size == 0) return; // (no direct windows: nothing to look at)
    Seen& at = seen[static_cast<size_t>(who)];
    at.looked.fetch_add(1, std::memory_order_relaxed);
    u64 offset = 0;
    if (!asks(static_cast<const u8*>(host), size, offset)) return;
    at.met.fetch_add(1, std::memory_order_relaxed);
    if (named.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_INFO(HW_Memory, "kernel_stores met an open GPU read: {} of {:#x} bytes, backing page {:#x}", names[static_cast<size_t>(who)], size, offset);
    }
}
inline void Report() {
    u64 looked = 0, met = 0;
    std::string text;
    for (size_t i = 0; i < seen.size(); ++i) {
        const u64 all = seen[i].looked.load(), hit = seen[i].met.load();
        looked += all;
        met += hit;
        text += fmt::format(" {}={}/{}", names[i], all, hit);
    }
    LOG_INFO(HW_Memory, "kernel_stores {}: looked at={} met an open GPU read={}; by case (looked at/met):{}", looked == 0 ? "NOT_EXERCISED" : met != 0 ? "MET" : "NONE_MET", looked, met, text);
}
#else
inline void Look(Case, const void*, u64) noexcept {}
inline void Report() {}
#endif

} // namespace Core::Memory::KernelStores
