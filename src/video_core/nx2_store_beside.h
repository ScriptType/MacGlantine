// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "common/common_types.h"
#include "common/logging.h"

/// Diagnosis only, decides nothing: a store of a core (or of the kernel for it) that waits for open work of the chip, or that makes its page hot: do its
/// bytes lie beside all that the chip writes and reads there? And which written bindings become copies only because of stores that lie beside.
/// DirectMemory notes every access of the chip here before it stamps the pages, so whoever sees the stamp sees the note. Line nx2beside.
namespace VideoCommon::StoreBeside {

enum Class : u32 {
    WritesOnly, ///< a: open writes alone, and beside all of them
    ReadsToo,   ///< b: open reads as well, and beside all of them too, by ends that are known
    Unknown,    ///< c: on something open whose bytes there are not known
    Overlap,    ///< d: on bytes the chip writes or reads
    None,       ///< Nothing open there
};
/// What stood in the way, bits. Several can.
enum Why : u32 { OnWrite = 1, OnRead = 2, GuessedWrite = 4, GuessedRead = 8, PageOnly = 16, NoSize = 32, Lost = 64, ByBound = 128 };
inline constexpr std::array<const char*, 8> why_names{"on_write", "on_read", "guessed_write", "guessed_read", "page_only", "no_size", "lost", "by_read_bound"};

struct Verdict {
    Class what{None};
    u32 why{};
};

enum Kind : u32 { Write = 1, Guess = 2, Bound = 4 }; ///< Bits. Bound: a read whose end only the program's read bound gave

/// The chip's accesses, newest last. Written by the recorder (seldom by another thread), read by whoever waits.
class Ring {
public:
    static constexpr u64 Size = u64{1} << 17;

    /// Pages [first, last] are stamped at `tick`; the chip touches the bytes [lo, hi) of the backing and no others (Guess: at most those).
    void Note(u64 first, u64 last, u64 lo, u64 hi, u64 tick, u32 kind) {
        Entry& last_same = recent[(first ^ (hi >> 4) ^ kind) % recent.size()]; // (a hint: whoever writes it, a wrong one only costs a place in the ring)
        if (last_same.Same(first, last, lo, hi, tick, kind)) return;
        const u64 at = head.fetch_add(1, std::memory_order_acq_rel);
        Entry& e = entries[at % Size];
        e.seq.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        e.Set(first, last, lo, hi, tick, kind);
        e.seq.store(at + 1, std::memory_order_release);
        last_same.Set(first, last, lo, hi, tick, kind);
    }

    /// The store of bytes [lo, hi) in the pages [first, last] (64 at most), of which `writes` and `reads` have open stamps (bits from `first` on).
    /// `done(tick)`: as of the look that found them open. `sized`: hi is known.
    template <class Done>
    [[nodiscard]] Verdict Judge(u64 first, u64 last, u64 lo, u64 hi, bool sized, u64 writes, u64 reads, const Done& done) const {
        if ((writes | reads) == 0) return {};
        u32 why = sized ? 0U : u32{NoSize};
        u64 seen_writes = 0, seen_reads = 0;
        const u64 newest = head.load(std::memory_order_acquire);
        u32 done_in_row = 0;
        // Backwards until the work is long done (the ticks rise but for what other threads note).
        for (u64 back = 0; back < newest && done_in_row < 256; ++back) {
            const u64 at = newest - 1 - back;
            const Entry& e = entries[at % Size];
            const u64 seq = e.seq.load(std::memory_order_acquire);
            if (back >= Size - 1 || seq > at + 1) {
                why |= Lost;
                break;
            }
            if (seq != at + 1) continue; // being written: its pages are not stamped yet
            const u64 e_first = e.first.load(std::memory_order_relaxed), e_last = e.last.load(std::memory_order_relaxed), e_lo = e.lo.load(std::memory_order_relaxed),
                      e_hi = e.hi.load(std::memory_order_relaxed), tick = e.tick.load(std::memory_order_relaxed);
            const u32 kind = e.kind.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (e.seq.load(std::memory_order_relaxed) != seq) {
                why |= Lost;
                break;
            }
            if (done(tick)) {
                ++done_in_row;
                continue;
            }
            done_in_row = 0;
            if (e_last < first || last < e_first) continue;
            const u64 from = (std::max)(first, e_first) - first, to = (std::min)(last, e_last) - first;
            ((kind & Write) != 0 ? seen_writes : seen_reads) |= (to >= 63 ? ~u64{0} : (u64{2} << to) - 1) & (~u64{0} << from);
            const bool on = e_lo < hi && lo < e_hi;
            if (on) why |= (kind & Guess) != 0 ? ((kind & Write) != 0 ? GuessedWrite : GuessedRead) : (kind & Write) != 0 ? OnWrite : OnRead;
            if (!on && (kind & Bound) != 0) why |= ByBound;
        }
        if ((writes & ~seen_writes) != 0 || (reads & ~seen_reads) != 0) why |= PageOnly;
        const Class what = (why & (OnWrite | OnRead)) != 0                                       ? Overlap
                           : (why & (GuessedWrite | GuessedRead | PageOnly | NoSize | Lost)) != 0 ? Unknown
                           : reads != 0                                                          ? ReadsToo
                                                                                                 : WritesOnly;
        return {what, why};
    }

private:
    struct Entry {
        std::atomic<u64> seq{}, first{}, last{}, lo{}, hi{}, tick{};
        std::atomic<u32> kind{};
        void Set(u64 f, u64 l, u64 a, u64 b, u64 t, u32 k) noexcept {
            constexpr auto r = std::memory_order_relaxed;
            first.store(f, r), last.store(l, r), lo.store(a, r), hi.store(b, r), tick.store(t, r), kind.store(k, r);
        }
        [[nodiscard]] bool Same(u64 f, u64 l, u64 a, u64 b, u64 t, u32 k) const noexcept {
            constexpr auto r = std::memory_order_relaxed;
            return tick.load(r) == t && lo.load(r) == a && hi.load(r) == b && first.load(r) == f && last.load(r) == l && kind.load(r) == k;
        }
    };
    std::unique_ptr<Entry[]> entries = std::make_unique<Entry[]>(Size);
    std::array<Entry, 1024> recent{};
    std::atomic<u64> head{};
};

/// The table of hot pages (DirectMemory::NoteCpuHot, ExpireCpuHot) once more, for some of its events only: would the page be hot without the others?
/// The caller holds cpu_hot_mutex.
class HotTable {
public:
    void Note(u64 addr, u64 size, u64 frame) {
        for (u64 page = addr >> 12; page < (addr + size + 0xfff) >> 12; ++page) {
            const u64 granule = page >> 4;
            auto it = hot.find(granule);
            if (it == hot.end()) {
                if (hot.size() >= 256) return;
                u8 level = 0;
                if (const auto known = levels.find(granule); known != levels.end()) {
                    level = static_cast<u8>((std::min)(known->second + 1, 4));
                    levels.erase(known);
                }
                it = hot.emplace(granule, Granule{.level = level}).first;
            }
            it->second.last_frame = (std::max)(it->second.last_frame, frame);
            it->second.pages |= static_cast<u16>(1U << (page & 15));
        }
    }
    [[nodiscard]] bool In(u64 addr, u64 size) const {
        const u64 last = (addr + size - 1) >> 12;
        for (const auto& [granule, at] : hot) { // (256 at most; the ranges can be larger)
            for (u64 page = 0; page < 16; ++page) {
                const u64 p = granule << 4 | page;
                if ((at.pages >> page & 1) != 0 && p >= addr >> 12 && p <= last) return true;
            }
        }
        return false;
    }
    void Expire(u64 frame) {
        std::erase_if(hot, [&](const auto& entry) {
            const bool cold = frame - entry.second.last_frame > (u64{8} << entry.second.level);
            if (cold) levels[entry.first] = entry.second.level;
            return cold;
        });
        if (levels.size() > 4096) levels.clear();
    }

private:
    struct Granule {
        u64 last_frame{};
        u16 pages{};
        u8 level{};
    };
    std::unordered_map<u64, Granule> hot;
    std::unordered_map<u64, u8> levels;
};

/// What the event being told to NoteCpuHot was. Set by the caller around the call.
inline thread_local Verdict t_event;

struct Tables {
    HotTable all, without_beside, overlap; ///< Every event / without a and b / d alone
    void Note(u64 addr, u64 size, u64 frame, Class what) {
        all.Note(addr, size, frame);
        if (what != WritesOnly && what != ReadsToo) without_beside.Note(addr, size, frame);
        if (what == Overlap) overlap.Note(addr, size, frame);
    }
    void Expire(u64 frame) {
        for (HotTable* const table : {&all, &without_beside, &overlap}) table->Expire(frame);
    }
};

struct Counts {
    std::array<std::array<u64, 5>, 2> waits{}; ///< Cores, kernel; by Class
    std::array<u64, 5> us{}, hot{}, save_due{};
    std::array<u64, 8> why{}; ///< Of the waits, by Why bit
    u64 crosses{}, again{};
    std::array<std::array<u64, 3>, 2> copies{}; ///< Read, written bindings over a hot page: gone without a and b, kept hot by c, by d
    std::array<u64, 2> kib{};                   ///< Of the written ones: gone, all
    u64 same{}, differs{}; ///< The table of all events said what the real one said
};
inline std::mutex mutex; ///< Counts and `last`. Taken at a wait and for a binding over a hot page
inline Counts counts;
inline std::array<std::pair<u64, u64>, 64> last{};
/// Pages stores have waited at lately: only over those is a binding's read bound worked out (AnyIn).
inline std::array<std::atomic<u64>, 64> met{};
inline std::atomic<u64> met_next{};

inline void Met(u64 page) {
    for (const auto& at : met) {
        if (at.load(std::memory_order_relaxed) == page + 1) return;
    }
    met[met_next.fetch_add(1, std::memory_order_relaxed) % met.size()].store(page + 1, std::memory_order_relaxed);
}
[[nodiscard]] inline bool AnyMet(u64 first, u64 last_page) {
    return std::ranges::any_of(met, [&](const auto& at) {
        const u64 page = at.load(std::memory_order_relaxed);
        return page > first && page <= last_page + 1;
    });
}

inline void Waited(bool kernel, const Verdict& verdict, u64 us, u64 page, u64 tick, bool crosses, bool save_due) {
    std::scoped_lock lock{mutex};
    ++counts.waits[kernel][verdict.what];
    counts.us[verdict.what] += us;
    counts.save_due[verdict.what] += save_due;
    counts.crosses += crosses;
    for (u32 bit = 0; bit < counts.why.size(); ++bit) counts.why[bit] += verdict.why >> bit & 1;
    // (a second core, or the next store of the same run, at the same page for the same work)
    counts.again += std::exchange(last[page % last.size()], std::pair{page, tick}) == std::pair{page, tick};
}

inline void Hot(const Verdict& verdict) {
    std::scoped_lock lock{mutex};
    ++counts.hot[verdict.what];
}

/// A binding over a hot page. The caller holds cpu_hot_mutex.
inline void Copied(const Tables& tables, u64 addr, u64 size, bool written) {
    const bool agrees = tables.all.In(addr, size);
    const u32 by = tables.overlap.In(addr, size) ? 2 : tables.without_beside.In(addr, size) ? 1 : 0;
    std::scoped_lock lock{mutex};
    ++(agrees ? counts.same : counts.differs);
    ++counts.copies[written][by];
    if (written) counts.kib[0] += by == 0 ? size >> 10 : 0, counts.kib[1] += size >> 10;
}

inline void Print(u64 picture) {
    Counts now;
    {
        std::scoped_lock lock{mutex};
        now = std::exchange(counts, {});
    }
    const auto four = [](const std::array<u64, 5>& at) { return fmt::format("{}/{}/{}/{}/{}", at[0], at[1], at[2], at[3], at[4]); };
    std::string why;
    for (u32 bit = 0; bit < now.why.size(); ++bit) why += fmt::format(" {}={}", why_names[bit], now.why[bit]);
    LOG_INFO(HW_GPU,
             "nx2beside {}: 300 pictures to {}: classes a_writes_only/b_reads_too/c_unknown/d_overlap/nothing_open | stores waited cores={} kernel={} us={} save_due={} "
             "(same page and work again={} into the next page={}) by:{} | made hot={} | written bindings over a hot page={} without_a_b_gone={} still_c={} still_d={} KiB={} "
             "gone_KiB={} | read bindings={}/{}/{} | hot table again: same={} differs={}",
             now.differs * 100 > now.same + now.differs ? "WRONG" : now.same != 0 ? "RIGHT" : "NOT_EXERCISED", picture, four(now.waits[0]), four(now.waits[1]), four(now.us),
             four(now.save_due), now.again, now.crosses, why, four(now.hot), now.copies[1][0] + now.copies[1][1] + now.copies[1][2], now.copies[1][0], now.copies[1][1],
             now.copies[1][2], now.kib[1], now.kib[0], now.copies[0][0], now.copies[0][1], now.copies[0][2], now.same, now.differs);
}

} // namespace VideoCommon::StoreBeside

#endif
