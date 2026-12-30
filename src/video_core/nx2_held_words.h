// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_page_gate.h"
#include "video_core/nx2_gate_diag.h"

/// The releases and reductions told to the GPU's views while guest memory has them only at their fence
/// (EDEN_NX2_HELD_DONE). They are guest writes from their packet on: every cached view is told there, once, and what
/// reads guest memory for a view lays these bytes over it, in order (formal-v3/f6-held-g9). Entered by the recording
/// thread, taken out by the fencing thread together with the store.
namespace VideoCommon::HeldWords {

struct Piece {
    DAddr addr;
    u32 size; ///< 4, or 16 with a time stamp
    std::array<u8, 16> bytes;
    u64 id;
};
inline std::mutex mutex; ///< A leaf: nothing is locked or waited for under it
inline std::vector<Piece> pieces;
inline std::atomic<u32> count{};
inline std::atomic<DAddr> low{}, high{}; ///< Around all pieces while there is one
/// How many pieces lie on a page, and on a block of 64 pages; addresses that far apart share a number. Changed with `pieces`, under its lock.
/// Any word of the game can be held, from anywhere: `low` and `high` alone let every binding of a draw through to the walk below.
inline std::array<std::atomic<u16>, 4096> on_page{}, on_block{};
constexpr u32 PageShift = 12, BlockShift = 18;

inline void Mark(const Piece& p, bool enters) {
    const auto mark = [&](auto& on, u32 shift) {
        for (u64 at = p.addr >> shift; at <= (p.addr + p.size - 1) >> shift; ++at) {
            auto& n = on[at % on.size()];
            enters ? n.fetch_add(1, std::memory_order_release) : n.fetch_sub(1, std::memory_order_release);
        }
    };
    mark(on_page, PageShift);
    mark(on_block, BlockShift);
}

/// Can a piece lie in [addr, addr + size)? No is sure, and then memory has what left (Land).
[[nodiscard]] inline bool MayLie(DAddr addr, u64 size) {
    constexpr u64 Most = 16;
    const DAddr last = addr + (std::max<u64>)(size, 1) - 1;
    const auto any = [&](const auto& on, u32 shift) {
        for (u64 at = addr >> shift; at <= last >> shift; ++at) {
            if (on[at % on.size()].load(std::memory_order_acquire) != 0) {
                return true;
            }
        }
        return false;
    };
    if ((last >> PageShift) - (addr >> PageShift) < Most) {
        return any(on_page, PageShift);
    }
    return (last >> BlockShift) - (addr >> BlockShift) >= 4 * Most || any(on_block, BlockShift);
}
inline bool written = false; ///< Recording thread: the operation being recorded wrote over one (LandWritten)

/// The reduction the fencing thread is landing (MemoryManager::ReduceWord).
struct Landing {
    DAddr addr;
    u64 id;
    u32 told; ///< The value the views were told
    const u8* host; ///< Where the word lies (HostOf). Not asked for again: the game can map its addresses elsewhere before the fence. Null: no place was named
    mutable bool stored{}; ///< The word was written, its waiters are told by who wrote it
};
inline thread_local const Landing* t_landing = nullptr;

/// The memory of a report's place, as the book accepted it (CohBook::Feed::NamedReport).
[[nodiscard]] inline const u8* HostOf(u64 place) {
    return Common::PageGate::g_backing != nullptr && place >> 12 < Common::PageGate::g_pages ? Common::PageGate::g_backing + place : nullptr;
}

/// Whether [addr, addr + size) has a held byte. The recording thread sees all it entered; for others a snapshot.
[[nodiscard]] inline bool In(DAddr addr, u64 size) {
    if (count.load(std::memory_order_acquire) == 0 || addr >= high.load(std::memory_order_relaxed) ||
        addr + size <= low.load(std::memory_order_relaxed) || !MayLie(addr, size)) [[likely]] {
        return false;
    }
    GateDiag::Add(GateDiag::Key::HeldWalks);
    std::scoped_lock lock{mutex};
    return std::ranges::any_of(pieces, [&](const Piece& p) { return p.addr < addr + size && addr < p.addr + p.size; });
}

/// ... or the memory of an image that is not one range (ImagePages).
template <typename Pages>
[[nodiscard]] bool In(const Pages& pages) {
    if (const auto [begin, end] = pages.Around(); begin == end || !In(begin, end - begin)) [[likely]] {
        return false;
    }
    std::scoped_lock lock{mutex};
    return std::ranges::any_of(pieces, [&](const Piece& p) { return pages.Touches(p.addr, p.addr + p.size); });
}

[[nodiscard]] inline u64 Enter(DAddr addr, std::span<const u8> bytes) {
    static u64 last = 0;
    Piece piece{addr, static_cast<u32>(bytes.size()), {}, ++last};
    std::memcpy(piece.bytes.data(), bytes.data(), bytes.size());
    std::scoped_lock lock{mutex};
    const bool first = pieces.empty();
    low.store(first ? addr : (std::min)(low.load(), addr), std::memory_order_relaxed);
    high.store(first ? addr + piece.size : (std::max)(high.load(), addr + piece.size), std::memory_order_relaxed);
    pieces.push_back(piece);
    Mark(piece, true);
    GateDiag::Max(GateDiag::Key::HeldListMax, pieces.size());
    count.store(static_cast<u32>(pieces.size()), std::memory_order_release);
    return last;
}

/// A new session: the fences of one that ended took theirs along.
inline void Clear() {
    std::scoped_lock lock{mutex};
    for (const Piece& p : pieces) {
        Mark(p, false);
    }
    pieces.clear();
    count.store(0, std::memory_order_release);
    written = false;
}

/// Runs `store(newer)` (does a later piece hold bytes of this one too?) and takes the piece out if it returns true, in
/// one hold: who finds no piece reads new memory.
template <typename Store>
bool Land(u64 id, Store&& store) {
    std::scoped_lock lock{mutex};
    const auto it = std::ranges::find(pieces, id, &Piece::id);
    const bool newer = it != pieces.end() && std::any_of(it + 1, pieces.end(), [&](const Piece& p) {
        return p.addr < it->addr + it->size && it->addr < p.addr + p.size;
    });
    if (!store(newer)) {
        return false;
    }
    if (it != pieces.end()) {
        Mark(*it, false);
        pieces.erase(it);
        count.store(static_cast<u32>(pieces.size()), std::memory_order_release);
    }
    return true;
}

/// Made BEFORE guest memory is copied, laid over the copy after it: a piece that lands in between is in either.
class Laid {
public:
    Laid(DAddr addr_, u64 size_) : addr{addr_}, size{size_} {
        if (In(addr, size)) [[unlikely]] {
            std::scoped_lock lock{mutex};
            held = pieces;
        }
    }
    void Over(void* dest) const {
        for (const Piece& p : held) {
            const DAddr begin = (std::max)(addr, p.addr);
            const DAddr end = (std::min)(addr + size, p.addr + p.size);
            if (begin < end) {
                std::memcpy(static_cast<u8*>(dest) + (begin - addr), p.bytes.data() + (begin - p.addr), end - begin);
                GateDiag::Add(GateDiag::Key::HeldLaidOver);
            }
        }
    }

private:
    DAddr addr;
    u64 size;
    std::vector<Piece> held;
};

} // namespace VideoCommon::HeldWords
