// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/logging.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_coh_measure.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_perf_counters.h"

namespace VideoCommon::CohHold {
namespace {

/// What a table counts (the production table also adds to the frame counters)
enum class Tally : u8 {
    Set,
    CertSync,    ///< certified when the +1 returned
    CertDebt,    ///< certified by the setting thread's own debt, at its scope's end
    CertDropped, ///< pending certificates whose hold had ended
    Stores,      ///< precise stores served on held pages
    ExitFallback, ///< the exits taken, held or not
    ExitForced,
    Refused,     ///< deferred fault unprotections refused (the page stays protected)
    Count,
};
constexpr std::array<Nx2Perf::Counter, static_cast<size_t>(Tally::Count)> TallyCounters{
    Nx2Perf::Counter::CohHoldSet,          Nx2Perf::Counter::CohHoldCertSync,
    Nx2Perf::Counter::CohHoldCertDebt,     Nx2Perf::Counter::CohHoldCertDropped,
    Nx2Perf::Counter::CohHoldStores,       Nx2Perf::Counter::CohHoldExitFallback,
    Nx2Perf::Counter::CohHoldExitForced,   Nx2Perf::Counter::CohHoldRefused,
};
constexpr std::array<Nx2Perf::Counter, static_cast<size_t>(End::Count)> EndCounters{
    Nx2Perf::Counter::CohHoldSettled,  Nx2Perf::Counter::CohHoldSuperseded,
    Nx2Perf::Counter::CohHoldRetired,  Nx2Perf::Counter::CohHoldInterval,
    Nx2Perf::Counter::CohHoldAbandonFallback, Nx2Perf::Counter::CohHoldAbandonForced,
};

constexpr u64 Page = 4096;
constexpr size_t Capacity = 256;
#ifndef NX2_COH_LEGACY_HOLD_WORDS
// DMM guest_max_as_bits = 39. Zero-fill, touched only for acquired guest
// pages. Like HeldGuest, membership is the union across all device aliases.
constexpr u64 GuestPages = (u64{1} << 39) / Page;
constinit u64 guest_words[GuestPages / 64]{};
u64 WordMask(u64 first, u64 end) {
    return (~u64{0} << (first & 63)) & (~u64{0} >> (63 - ((end - 1) & 63)));
}
#endif
#ifdef NX2_COH_MEASURE
std::atomic<u64> word_checked{}, word_unstable{}, word_mismatch{}, word_pending{};
#endif
std::atomic<u64> overflow{}, references{}, borrowed{}, peak{}, exceptions{};
#ifdef NX2_COH_DIAG
// Independent lifetimes survive physical merge/split and distinguish reuse.
// This diagnostic leaf serializes observation with membership publication;
// it never acquires the transition lock, runs callbacks or reads the directory.
namespace Sibling {
std::atomic<u64> serial{};
thread_local BindEvent bind;
thread_local PulseScope* pulse{};
std::mutex observation;
struct Lifetime {
    u64 begin, end, born;
    BindEvent creator;
    bool initialized;
};
std::vector<Lifetime> holds;
u64 checked{}, same_op{}, late{}, expected{}, delivered{}, missing{}, uninitialized{};
u64 disabled{}; // protected by observation; a partial trace cannot earn a verdict
void Membership(u64 begin, u64 end, bool add, bool initialized) noexcept try {
    if (disabled) return;
    if (add) {
        holds.push_back({begin, end, ++serial, bind, initialized});
        return;
    }
    for (size_t i = holds.size(); i--;) {
        auto h = holds[i];
        if (h.begin >= end || h.end <= begin) continue;
        holds[i] = holds.back();
        holds.pop_back();
        if (h.begin < begin) holds.push_back({h.begin, begin, h.born, h.creator, h.initialized});
        if (end < h.end) holds.push_back({end, h.end, h.born, h.creator, h.initialized});
    }
} catch (...) {
    // Never leave the real table's generation odd if the observer cannot grow.
    ++disabled;
    holds.clear();
}
void Check(std::span<const std::pair<u64, u64>> marks) {
    if (!bind.op || !pulse || pulse->visited) return;
    pulse->visited = true;
    if (disabled) return;
    ++checked;
    for (const auto& h : holds) {
        if (h.creator.op != bind.op || h.creator.accepted == bind.accepted) continue;
        const u64 lo = (std::max)(pulse->begin, h.begin), hi = (std::min)(pulse->end, h.end);
        if (lo >= hi) continue;
        ++same_op;
        // Only a hold born AFTER this sibling was accepted exercises the old gap.
        late += h.born > bind.accepted;
        uninitialized += !h.initialized;
        expected += hi - lo;
        u64 bytes = 0;
        for (auto [a, b] : marks)
            if (a < hi && b > lo) bytes += (std::min)(b, hi) - (std::max)(a, lo);
        delivered += bytes;
        missing += bytes != hi - lo;
    }
}
} // namespace Sibling
#endif
struct Run {
    u64 begin, end, guest, nonce;
    bool paid, certified;
};
// Immutable to readers between publications; the sequence prevents a reader seeing
// half of a split. The overflow path alone takes the membership leaf on lookup.
struct Slot {
    std::atomic<u64> begin{}, end{}, guest{};
    std::atomic<bool> certified{}, changed{};
};
class Table;
struct Pending { Table* table; u64 nonce; };
thread_local std::vector<Pending> t_pending;

class Table {
public:
    explicit Table(bool production_) : production{production_} { runs.reserve(Capacity); }
    void SetOps(const Ops& value) noexcept {
        std::scoped_lock lock{transitions};
        if (!ops.count) ops = value;
    }
    bool Ready() noexcept {
        std::scoped_lock lock{transitions};
        return ops.count != nullptr;
    }
    bool Set(u64 page) noexcept { return SetRange(page, page + Page); }
    bool SetRange(u64 begin, u64 end) noexcept {
        try {
            std::scoped_lock transition{transitions};
            if (!ops.count) return false;
            MergeOwed();
            bool added = false;
            for (u64 page = begin; page < end;) {
                u64 limit = end;
                const auto clip = [&](u64 lo, u64 hi) {
                    if (page >= lo && page < hi) page = hi;
                    else if (lo > page) limit = (std::min)(limit, lo);
                };
                const u64 start = page;
                for (auto [lo, hi] : retiring) clip(lo, hi);
                for (const auto& r : runs) clip(r.begin, r.end);
                if (start != page) continue;
                const u64 guest = ops.guest_page(ops.context, page);
                if (!guest) { page += Page; continue; }
                u64 stop = page + Page;
                if (runs.size() < Capacity) {
                    while (stop < limit && ops.guest_page(ops.context, stop) == guest + (stop - page))
                        stop += Page;
                }
                const u64 nonce = ++last_nonce;
                bool borrowed_any = false;
                for (u64 lo = page; lo < stop;) {
                    std::unique_lock<std::mutex> alias;
                    if (ops.alias_guard) {
                        COH_SCOPE(BorrowLock);
                        alias = std::unique_lock{*ops.alias_guard};
                    }
                    const auto paid = [&](u64 at) {
                        return !ops.protected_page || !ops.protected_page(ops.context, guest + at - page);
                    };
                    const bool take = paid(lo);
                    u64 hi = lo + Page;
                    while (hi < stop && paid(hi) == take) hi += Page;
                    if (take) {
                        // The DMM takes the alias lock itself. Once it returns, a
                        // zero edge on another alias must see the paid reference.
                        if (alias.owns_lock()) alias.unlock();
                        Change(lo, hi, 1);
                    }
                    {
                        // A borrow keeps the alias guard from sample to Publish.
                        // A pending hold always has actual no-write coverage.
                        std::scoped_lock lock{mutex};
                        runs.push_back({lo, hi, guest + lo - page, nonce, take, false});
                        Publish(lo, hi, true, guest + lo - page);
                    }
                    if (production) (take ? references : borrowed).fetch_add((hi - lo) / Page);
                    if (production && take) Nx2Perf::Add(Nx2Perf::Counter::CohHoldRefs, (hi - lo) / Page);
                    borrowed_any |= !take;
                    lo = hi;
                }
                if (borrowed_any && ops.cover) ops.cover(ops.context);
                Note(Tally::Set);
                if (ops.owes(ops.context)) t_pending.push_back({this, nonce});
                {
                    std::scoped_lock lock{mutex};
                    if (!ops.owes(ops.context)) Certify(nonce, Tally::CertSync);
                    Publish();
                }
                page = stop;
                added = true;
            }
            return added;
        } catch (...) {
            if (production) ++exceptions;
            return false;
        }
    }
    bool Release(u64 page, End reason) noexcept {
        std::scoped_lock transition{transitions};
        return ReleaseLocked(page, page + Page, reason);
    }
    void RetireRange(u64 begin, u64 end) noexcept {
        std::scoped_lock transition{transitions};
        retiring.emplace_back(begin, end);
        ReleaseLocked(begin & ~(Page - 1), (end + Page - 1) & ~(Page - 1), End::Retired);
    }
    void EndRetire(u64 begin, u64 end) noexcept {
        std::scoped_lock transition{transitions};
        const auto it = std::ranges::find(retiring, std::pair{begin, end});
        if (it != retiring.end()) retiring.erase(it);
    }
    void CertifyOwed() noexcept {
        // Kick callback: never wait for the transition owner. Its iterators
        // remain valid; it alone performs structural changes between walks.
        std::erase_if(t_pending, [&](Pending p) {
            if (p.table != this) return false;
            std::scoped_lock lock{mutex};
            Certify(p.nonce, Tally::CertDebt);
            Publish();
            return true;
        });
    }
#ifndef NX2_COH_LEGACY_HOLD_WORDS
    bool NoHeldGuests(u64 first, u64 pages) const noexcept {
        if (first >= GuestPages || pages > GuestPages - first) return false;
        const u64 before = generation.load();
        if (before & 1) return false;
        const size_t n = count.load();
        if (n > Capacity) return false;
        if (n) {
            for (const u64 end = first + pages; first < end;) {
                const u64 stop = (std::min)(end, (first | 63) + 1);
                if (std::atomic_ref{guest_words[first >> 6]}.load() & WordMask(first, stop))
                    return false;
                first = stop;
            }
        }
        return generation.load() == before;
    }
#endif
    bool HeldGuest(u64 guest) noexcept {
        // Each published mask is a complete snapshot. A collision costs a lookup;
        // pending and overflow holds participate in the same publication.
#ifdef NX2_COH_MEASURE
        static thread_local unsigned sample{};
        const bool probe = !production || (++sample & 15) == 0;
        const u64 before = probe ? generation.load() : 0;
        const bool actual =
#else
        return
#endif
            (guest_mask.load() & (u64{1} << ((guest >> 21) & 63))) && Lookup(guest, true);
#ifdef NX2_COH_MEASURE
        if (!probe) return actual;
        // Project the requested 64-page word from one generation, independently
        // of the lossy 2 MiB filter. No locks, retry, or permission decisions.
        const auto n = count.load();
        const u64 page = guest / Page, base = page & ~u64{63};
        u64 word = 0, pending = 0;
        for (size_t i = 0; i < (std::min)(n, Capacity); ++i) {
            const auto& slot = slots[i];
            const auto first = slot.guest.load() / Page;
            const auto last = first + (slot.end.load() - slot.begin.load()) / Page;
            const auto lo = (std::max)(base, first), hi = (std::min)(base + 64, last);
            if (lo >= hi) continue;
            const u64 mask = (~u64{0} << (lo - base)) & (~u64{0} >> (base + 64 - hi));
            word |= mask;
            if (!slot.certified.load()) pending |= mask;
        }
        if ((before & 1) || n > Capacity || generation.load() != before) {
            ++word_unstable;
        } else {
            ++word_checked;
            if (pending) ++word_pending;
            if (bool(word & (u64{1} << (page - base))) != actual) ++word_mismatch;
        }
        return actual;
#endif
    }
    u32 State(u64 page) noexcept { return Lookup(page, false); }
    size_t Size() noexcept { return count.load(); }
    u64 Overflows() const noexcept { return overflow_count; }
    u32 Exit(u64 guest, End reason) noexcept {
        Note(reason == End::AbandonForced ? Tally::ExitForced : Tally::ExitFallback);
        return count.load() ? EndGuest(guest, reason) : 0;
    }
    u32 EndGuest(u64 guest, End reason) noexcept {
        std::scoped_lock transition{transitions};
        u32 ended = 0;
        for (;;) {
            auto it = std::ranges::find_if(runs, [&](const Run& r) {
                return guest >= r.guest && guest - r.guest < r.end - r.begin;
            });
            if (it == runs.end()) break;
            u64 page = it->begin + guest - it->guest;
            if (!ReleaseLocked(page, page + Page, reason)) break;
            ++ended;
        }
        return ended;
    }
    void Changed(u64 begin, u64 end) noexcept {
#ifdef NX2_COH_DIAG
        std::scoped_lock observe{Sibling::observation};
#endif
        COH_M(std::scoped_lock observe{observation}; const auto before = generation.load();)
#if defined(NX2_COH_MEASURE) || defined(NX2_COH_DIAG)
        std::array<std::pair<u64,u64>,Capacity> marked;
        size_t used = 0;
#endif
        const size_t n = (std::min)(Capacity, count.load());
        for (size_t i = 0; i < n; ++i) {
            auto& slot = slots[i];
#if defined(NX2_COH_MEASURE) || defined(NX2_COH_DIAG)
            const auto lo = slot.begin.load();
            if (lo >= end) continue;
            const auto hi = slot.end.load();
            if (begin < hi) {
                slot.changed.store(true);
                marked[used++] = {(std::max)(lo,begin),(std::min)(hi,end)};
            }
#else
            if (slot.begin.load() < end && begin < slot.end.load()) slot.changed.store(true);
#endif
        }
#ifdef NX2_COH_DIAG
        if (production && Sibling::pulse && Sibling::pulse->begin == begin &&
            Sibling::pulse->end == end) Sibling::Check({marked.data(), used});
#endif
        COH_M(if (production) CohDir::SignalHoldDirty(begin,end,generation,before,{marked.data(),used});)
    }
    void ReleaseAll(End reason, u64 begin = 0, u64 end = ~u64{0}) noexcept {
        std::scoped_lock transition{transitions};
        MergeOwed();
        for (size_t i = runs.size(); i--;) {
            const auto& r = runs[i];
            const u64 lo = (std::max)(begin, r.begin), hi = (std::min)(end, r.end);
            if (lo >= hi) continue;
            if (reason == End::Settled) {
                if (begin == 0 && i < Capacity && !slots[i].changed.exchange(false)) continue;
                // Splitting appends both survivors; earlier indices remain stable.
                u64 cursor = lo;
                while (cursor < hi) {
                    u64 limit = hi;
                    if (!CohDir::Releasable(cursor, limit)) {
                        if (cursor < hi && i < Capacity) slots[i].changed.store(true);
                        break;
                    }
                    ReleaseLocked(cursor, limit, reason);
                    cursor = limit;
                }
                continue;
            }
            ReleaseLocked(lo, hi, reason);
        }
    }
    void Note(Tally what, u64 count = 1) noexcept {
        tallies[static_cast<size_t>(what)].fetch_add(count, std::memory_order_relaxed);
        if (production) {
            Nx2Perf::Add(TallyCounters[static_cast<size_t>(what)], count);
        }
    }

    u64 Told(Tally what) const noexcept {
        return tallies[static_cast<size_t>(what)].load(std::memory_order_relaxed);
    }
    u64 Ended(End reason) const noexcept {
        return ends[static_cast<size_t>(reason)].load(std::memory_order_relaxed);
    }
    static constexpr u64 PageSize = Page;
private:
    void Change(u64 lo, u64 hi, s32 delta) {
        if (ops.range) ops.range(ops.context, lo, hi, delta);
        else if (delta) for (; lo < hi; lo += Page) ops.count(ops.context, lo, delta);
    }
    void Certify(u64 nonce, Tally how) {
        bool found = false;
        for (auto& r : runs) {
            if (r.nonce != nonce || r.certified) continue;
            found = r.certified = true;
        }
        Note(found ? how : Tally::CertDropped);
        if (!found) return;
        if (how == Tally::CertDebt) merge_owed.store(true);
        else Merge(nonce); // synchronous owner already has both locks
    }
    void MergeOwed() {
        if (!merge_owed.load()) return;
        std::scoped_lock lock{mutex};
        merge_owed.store(false);
        Merge(0);
        Publish();
    }
    // Both locks held. A nonzero nonce limits the pass to the new synchronous run.
    void Merge(u64 nonce) {
        if (runs.size() > 1 && runs.size() <= Capacity) {
            for (size_t i = runs.size(); i--;) {
                if (!runs[i].certified || (nonce && runs[i].nonce != nonce)) continue;
                for (size_t j = 0; j < runs.size(); ++j) {
                    if (i == j || !runs[j].certified || runs[i].paid != runs[j].paid) continue;
                    auto& a = runs[i].begin < runs[j].begin ? runs[i] : runs[j];
                    auto& b = runs[i].begin < runs[j].begin ? runs[j] : runs[i];
                    if (a.end != b.begin || a.guest + (a.end - a.begin) != b.guest) continue;
                    runs[j] = {a.begin, b.end, a.guest, runs[i].nonce, a.paid, true};
                    runs.erase(runs.begin() + i);
                    break;
                }
            }
        }
    }
    // Membership leaf held. During count callbacks the previously published view
    // remains valid, including the pending (not yet certified) logical protection.
    void Publish(u64 begin = 0, u64 end = 0, bool add = false, [[maybe_unused]] u64 guest = 0) {
#ifdef NX2_COH_DIAG
        std::scoped_lock observe{Sibling::observation};
        bool initialized = false;
#endif
        COH_M(std::scoped_lock observe{observation}; bool initialized=false;)
        ++generation;
        if (production && runs.size() > peak.load()) peak.store(runs.size());
        if (runs.size() > Capacity && count.load() <= Capacity) {
            ++overflow_count;
            if (production) {
                ++overflow;
                Nx2Perf::Add(Nx2Perf::Counter::CohHoldOverflow);
            }
        }
        u64 mask = runs.size() > Capacity ? ~u64{0} : 0;
        for (size_t i = 0; i < (std::min)(Capacity, runs.size()); ++i) {
            const auto& r = runs[i];
            auto& s = slots[i];
            const u64 first = r.guest >> 21;
            const u64 span = ((r.guest + (r.end - r.begin) - 1) >> 21) - first + 1;
            mask |= span >= 64 ? ~u64{0} : std::rotl((u64{1} << span) - 1, int(first & 63));
            if (s.begin.load() != r.begin || s.end.load() != r.end || i >= count.load())
                s.changed.store(true);
#if defined(NX2_COH_DIAG) || defined(NX2_COH_MEASURE)
            if (add && begin == r.begin && end == r.end) initialized = s.changed.load();
#endif
            s.begin.store(r.begin);
            s.end.store(r.end);
            s.guest.store(r.guest);
            s.certified.store(r.certified);
        }
#ifndef NX2_COH_LEGACY_IMAGES
        if (production && begin < end) CohDir::ImageHoldRange(begin, end, add);
#endif
#ifdef NX2_COH_DIAG
        if (production && begin < end) Sibling::Membership(begin, end, add, initialized);
#endif
        COH_M(if (production && begin < end) CohDir::SignalHoldRange(begin,end,add,initialized);)
#ifndef NX2_COH_LEGACY_HOLD_WORDS
        // The membership leaf serializes writers. Certifying or coalescing a
        // run changes no bits. On removal a paid or borrowed alias can survive
        // even in the middle of the removed guest interval.
        if (production && begin < end) {
            const u64 limit = (std::min)(GuestPages, (guest + end - begin) / Page);
            for (u64 at = guest / Page; at < limit;) {
                const u64 stop = (std::min)(limit, (at | 63) + 1);
                std::atomic_ref word{guest_words[at >> 6]};
                const u64 bits = WordMask(at, stop);
                u64 value = word.load();
                if (add) {
                    value |= bits;
                } else {
                    value &= ~bits;
                    for (const auto& r : runs) {
                        const u64 lo = (std::max)(at, r.guest / Page);
                        const u64 hi = (std::min)(stop, (r.guest + r.end - r.begin) / Page);
                        if (lo < hi) value |= WordMask(lo, hi);
                    }
                }
                word.store(value);
                at = stop;
            }
        }
#endif
        guest_mask.store(mask);
        count.store(runs.size());
        if (production) live.store(static_cast<u32>(runs.size()));
        ++generation;
    }
    u32 Lookup(u64 address, bool guest) {
        for (;;) {
            const auto before = generation.load();
            if (before & 1) continue;
            const auto n = count.load();
            if (n > Capacity) {
                std::scoped_lock lock{mutex};
                for (const auto& r : runs) {
                    const auto base = guest ? r.guest : r.begin;
                    if (address >= base && address - base < r.end - r.begin) return r.certified ? 2 : 1;
                }
                return 0;
            }
            u32 result = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto& s = slots[i];
                const auto lo = s.begin.load(), base = guest ? s.guest.load() : lo;
                if (address >= base && address - base < s.end.load() - lo) {
                    result = s.certified.load() ? 2 : 1;
                    break;
                }
            }
            if (generation.load() == before) return result;
        }
    }
    bool ReleaseLocked(u64 begin, u64 end, End reason) {
        if (reason == End::AbandonForced || reason == End::AbandonFallback) {
            if (!State(begin)) return false;
            CohDir::AbandonTickets(begin);
        }
        bool removed = false;
        for (size_t i = runs.size(); i--;) {
            const auto lo = (std::max)(begin, runs[i].begin), hi = (std::min)(end, runs[i].end);
            if (lo >= hi) continue;
            bool paid;
            {
                std::scoped_lock lock{mutex};
                const Run old = runs[i];
                paid = old.paid;
                runs.erase(runs.begin() + i);
                if (lo > old.begin) runs.push_back({old.begin, lo, old.guest, old.nonce, paid, old.certified});
                if (hi < old.end) runs.push_back({hi, old.end, old.guest + hi - old.begin, old.nonce, paid, old.certified});
                Publish(lo, hi, false, old.guest + lo - old.begin);
            }
            Change(lo, hi, paid ? -1 : 0);
            removed = true;
            ends[static_cast<size_t>(reason)].fetch_add(1);
            if (production) Nx2Perf::Add(EndCounters[static_cast<size_t>(reason)]);
        }
        return removed;
    }
    const bool production;
    std::mutex transitions, mutex;
    // Diagnostic-only ordering of slot publication and dirty observation. Never
    // acquire a production lock or call a permission operation under this leaf.
    COH_M(std::mutex observation;)
    Ops ops;
    std::vector<std::pair<u64, u64>> retiring;
    std::vector<Run> runs;
    std::array<Slot, Capacity> slots{};
    std::atomic<size_t> count{};
    std::atomic<u64> generation{}, guest_mask{};
    std::atomic<bool> merge_owed{};
    u64 last_nonce{}, overflow_count{};
    std::array<std::atomic<u64>, static_cast<size_t>(Tally::Count)> tallies{};
    std::array<std::atomic<u64>, static_cast<size_t>(End::Count)> ends{};
};

Table& Holds() noexcept {
    static Table table{true};
    return table;
}

} // Anonymous namespace

#ifdef NX2_COH_DIAG
BindScope::BindScope(u64 op) noexcept : BindScope(BindEvent{op, ++Sibling::serial}) {}
BindScope::BindScope(BindEvent event) noexcept
    : current{event}, previous{std::exchange(Sibling::bind, event)} {}
BindScope::~BindScope() { Sibling::bind = previous; }
PulseScope::PulseScope(u64 lo, u64 hi) noexcept
    : begin{lo}, end{hi}, previous{std::exchange(Sibling::pulse, this)} {}
PulseScope::~PulseScope() {
    if (Sibling::bind.op && !visited) {
        // No Changed call, or a call with the wrong range: no delivery credit.
        std::scoped_lock lock{Sibling::observation};
        Sibling::Check({});
    }
    Sibling::pulse = previous;
}
#endif

Mode GetMode() noexcept {
    static const Mode mode = [] {
        if (CohDir::settle) {
            return Mode::Live;
        }
        const char* const value = std::getenv("EDEN_NX2_COH_HOLD");
        if (value == nullptr || std::string_view{value} != "trace") {
            return Mode::Off;
        }
        const char* const trace = std::getenv("EDEN_NX2_COH_DIR_TRACE");
        if (!(CohDir::on && CohCensus::on && Coh::mode != Coh::Mode::Off) ||
            (trace != nullptr && std::string_view{trace} == "1")) {
            LOG_WARNING(HW_GPU, "EDEN_NX2_COH_HOLD=trace ignored: it needs EDEN_NX2_COH_DIR, the "
                                "census and the fabric on, and no EDEN_NX2_COH_DIR_TRACE");
            return Mode::Off;
        }
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD=trace: at every present the pages of unsettled "
                         "GPU-owned entries under an open write epoch are held for the interval");
        return Mode::Trace;
    }();
    return mode;
}

void SetOps(const Ops& ops) noexcept {
    if (ops.count != nullptr && ops.guest_page != nullptr && ops.owes != nullptr) {
        Holds().SetOps(ops);
    }
}

bool Set(u64 device_page) noexcept {
    return Holds().Set(device_page & ~(Table::PageSize - 1));
}

void SetRange(u64 begin, u64 end) noexcept {
    if (end > begin) Holds().SetRange(begin & ~(Page - 1), (end + Page - 1) & ~(Page - 1));
}
void Changed(u64 begin, u64 end) noexcept {
    if (live.load(std::memory_order_relaxed)) Holds().Changed(begin, end);
}
void ReleaseUnused(u64 begin, u64 end) noexcept {
    if (live.load()) Holds().ReleaseAll(End::Settled, begin, end);
}
void Dump() noexcept {
#ifdef NX2_COH_DIAG
    {
        std::scoped_lock lock{Sibling::observation};
        if (Sibling::disabled) {
            LOG_ERROR(HW_GPU, "EDEN_NX2_COH_HOLD sibling_bind disabled={}", Sibling::disabled);
        } else {
            LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD sibling_bind checked={} same_op={} late={} "
                     "expected={} delivered={} missing={} uninitialized={}", Sibling::checked,
                     Sibling::same_op, Sibling::late, Sibling::expected, Sibling::delivered,
                     Sibling::missing, Sibling::uninitialized);
        }
    }
#endif
#ifdef NX2_COH_MEASURE
    LOG_INFO(HW_GPU, "coh signal: page checked={} pending={} unstable={} mismatch={}",
             word_checked.load(), word_pending.load(), word_unstable.load(), word_mismatch.load());
#endif
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD coh_hold_overflow={} coh_hold_refs={} coh_hold_borrowed={} "
             "peak={} exceptions={}", overflow.load(), references.load(), borrowed.load(),
             peak.load(), exceptions.load());
}

bool Certified(u64 device_page) noexcept {
    return Holds().State(device_page) == 2;
}

bool Release(u64 device_page, End reason) noexcept {
    if (live.load(std::memory_order_acquire) == 0) {
        return false;
    }
    return Holds().Release(device_page & ~(Table::PageSize - 1), reason);
}

void RetireRange(u64 device_addr, u64 size) noexcept {
    if (GetMode() == Mode::Off || size == 0) [[likely]] {
        return;
    }
    Holds().RetireRange(device_addr, device_addr + size);
}

void EndRetire(u64 device_addr, u64 size) noexcept {
    if (GetMode() != Mode::Off && size != 0) {
        Holds().EndRetire(device_addr, device_addr + size);
    }
}

#ifndef NX2_COH_LEGACY_HOLD_WORDS
bool NoHeldGuests(u64 first_page, u64 pages) noexcept {
    return Holds().NoHeldGuests(first_page, pages);
}
#endif

bool HeldGuest(u64 guest_page) noexcept {
    COH_SCOPE(HeldCheck);
    COH_COUNT(AliasHeldCheck);
    if (live.load(std::memory_order_acquire) == 0) {
        return false;
    }
    return Holds().HeldGuest(guest_page);
}

u32 ForceRepeats(u32 repeats, u64 guest_page, bool write) noexcept {
    return repeats > 1000 && !write && HeldGuest(guest_page) ? 0 : repeats;
}

void CertifyOwed() noexcept {
    if (t_pending.empty()) [[likely]] {
        return;
    }
    Holds().CertifyOwed();
}

void NoteStoreGuest(u64 guest_page) noexcept {
    if (live.load(std::memory_order_acquire) == 0) [[likely]] {
        return;
    }
    if (HeldGuest(guest_page)) {
        Holds().Note(Tally::Stores);
    }
}

void ExitGuest(u64 guest_page, End reason) noexcept {
    (void)Holds().Exit(guest_page, reason);
}

bool RefusesUnprotect(u64 guest_page) noexcept {
    if (live.load(std::memory_order_acquire) == 0) [[likely]] {
        return false;
    }
    if (!Holds().HeldGuest(guest_page)) {
        return false;
    }
    Holds().Note(Tally::Refused);
    return true;
}

void Present() noexcept {
    if (GetMode() == Mode::Live) {
        // Sweep at a cache-safe boundary, not from a CPU publisher holding a stripe.
        Holds().ReleaseAll(End::Settled);
        return;
    }
    if (GetMode() != Mode::Trace || !Holds().Ready()) {
        return;
    }
    try {
        Holds().ReleaseAll(End::Interval);
        constexpr u64 Budget = 256;
        static std::vector<std::pair<u64, u64>> runs;
        CohDir::TracePages(runs, Budget);
        for (const auto& [begin, end] : runs) {
            for (u64 page = begin; page < end; page += Table::PageSize) {
                (void)Holds().Set(page);
            }
        }
    } catch (...) {
    }
}

namespace {
// The self-test's fakes: counts in place of the device memory manager and the hypervisor
struct Fake {
    Table* table = nullptr;
    std::atomic<u32> owing{0};       ///< threads that owe a revocation
    std::atomic<u32> cross_kicks{0}; ///< covering kicks the +1 made for another thread's debt
    std::atomic<u32> kicked_certified{0}; ///< ... made for a page that was certified already
    std::atomic<s64> references{0};
};
thread_local bool t_fake_owes = false;
} // Anonymous namespace

bool TestRefused(u64 page) noexcept {
    Table table{false};
    s32 refs = 0;
    table.SetOps({
        .count = [](void* p, u64, s32 delta) { *static_cast<s32*>(p) += delta; },
        .guest_page = [](void*, u64 p) { return p; },
        .owes = [](void*) { return false; },
        .context = &refs,
    });
    if (!table.Set(page) || !table.SetRange(page, page + 2 * Page)) return false;
    table.ReleaseAll(End::Settled, page, page + 2 * Page);
    const bool retained = refs == 1 && table.State(page) == 2 && !table.State(page + Page);
    table.ReleaseAll(End::Interval);
    return retained && refs == 0;
}

bool TestForced(u64 page) noexcept {
    Table table{false};
    s32 refs = 0;
    table.SetOps({
        .count = [](void* p, u64, s32 delta) { *static_cast<s32*>(p) += delta; },
        .guest_page = [](void*, u64 p) { return p; },
        .owes = [](void*) { return false; },
        .context = &refs,
    });
    const bool both = table.SetRange(page, page + 2 * Page) && table.State(page) == 2 &&
                      table.Exit(page, End::AbandonForced) == 1 && refs == 1 &&
                      table.State(page + Page) == 2 &&
                      table.Exit(page + Page, End::AbandonFallback) == 1 && !refs &&
                      table.Told(Tally::ExitFallback) == 1 && table.Told(Tally::ExitForced) == 1;
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD exit_control fallback={} forced={}",
             table.Ended(End::AbandonFallback), table.Ended(End::AbandonForced));
    return both && table.Ended(End::AbandonFallback) == 1 && table.Ended(End::AbandonForced) == 1;
}

bool TestHeldRead(const Ops& ops, bool (*read)(void*), u64 page) noexcept {
    Table table{false};
    table.SetOps(ops);
    if (!table.Set(page)) {
        return false;
    }
    const bool passed = table.State(page) == 2 && table.HeldGuest(page) && read(ops.context) &&
                        table.State(page) == 2 && table.HeldGuest(page);
    return table.Release(page, End::Settled) && passed;
}

void SelfTest() noexcept {
    static std::atomic<bool> ran{};
    if (ran.exchange(true)) {
        return;
    }
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    try {
        Table table{false};
        Fake fake;
        fake.table = &table;
        table.SetOps({
            .count =
                [](void* context, u64 page, s32 delta) {
                    Fake& f = *static_cast<Fake*>(context);
                    f.references.fetch_add(delta);
                    // (Core::NoteTrackedAgain: another thread owes, so everything is invalidated
                    // before the caller goes on)
                    if (delta > 0 && f.owing.load() > (t_fake_owes ? 1U : 0U)) {
                        f.cross_kicks.fetch_add(1);
                        f.kicked_certified.fetch_add(f.table->State(page) == 2 ? 1 : 0);
                    }
                },
            .guest_page = [](void*, u64 page) {
                return page == 0xF000 ? u64{0} : page + 0x10000000;
            },
            .owes = [](void*) { return t_fake_owes; },
            .context = &fake,
        });
        constexpr u64 P = 0x1000, Q = 0x2000, R = 0x3000, S = 0x4000, T = 0x5000;
        const auto guest = [](u64 page) { return page + 0x10000000; };
        // 1. No debt anywhere: certified when the reference is taken, with no kick
        check(table.Set(R) && table.State(R) == 2 && fake.cross_kicks.load() == 0 &&
                  table.Told(Tally::CertSync) == 1,
              "1: a hold without debts is certified at once");
        check(!table.Set(R) && !table.Set(0xF000) && fake.references.load() == 1,
              "1: a held or an unmapped page takes no second hold");
        // 2. The crossed kick. Thread A owes a revocation and holds P: pending. This thread,
        //    owing nothing, holds Q meanwhile: one covering kick, made before Q is certified;
        //    P stays pending. P is abandoned and held again here: certified under a new nonce.
        //    A pays: its certificate for the old P matches nothing.
        std::atomic<int> stage{0};
        std::thread a{[&] {
            t_fake_owes = true;
            fake.owing.fetch_add(1);
            (void)table.Set(P);
            stage.store(1);
            while (stage.load() != 2) {
                std::this_thread::yield();
            }
            t_fake_owes = false; // (its scope's end: the invalidation, then the certificates)
            table.CertifyOwed();
            fake.owing.fetch_sub(1);
            stage.store(3);
        }};
        while (stage.load() != 1) {
            std::this_thread::yield();
        }
        check(table.State(P) == 1 && fake.cross_kicks.load() == 0,
              "2: a hold set under the thread's own debt is pending");
        check(table.Set(Q) && table.State(Q) == 2 && fake.cross_kicks.load() == 1 &&
                  fake.kicked_certified.load() == 0 && table.State(P) == 1,
              "2: another thread's hold is certified after one covering kick; the first stays "
              "pending");
        check(table.HeldGuest(guest(P)) && table.EndGuest(guest(P), End::AbandonFallback) == 1 &&
                  table.State(P) == 0 && !table.HeldGuest(guest(P)),
              "2: an abandon ends the pending hold");
        check(table.Set(P) && table.State(P) == 2 && fake.cross_kicks.load() == 2,
              "2: held again, the page is certified by its own kick");
        const u64 sync_before = table.Told(Tally::CertSync);
        stage.store(2);
        a.join();
        check(table.Told(Tally::CertDropped) == 1 && table.Told(Tally::CertDebt) == 0 &&
                  table.Told(Tally::CertSync) == sync_before && table.State(P) == 2,
              "2: the old certificate is dropped, nothing is certified twice");
        // 3. A thread's own debt certifies its hold when it pays
        t_fake_owes = true;
        fake.owing.fetch_add(1);
        check(table.Set(T) && table.State(T) == 1, "3: pending under its own debt");
        // 4. ... and an unmap in between drops the certificate
        check(table.Set(S) && table.State(S) == 1, "4: pending");
        table.RetireRange(S, S + 0x1000);
        check(table.State(S) == 0 && table.Ended(End::Retired) == 1 && !table.Set(S),
              "4: no new hold between invalidation and actual unmap");
        table.EndRetire(S, S + 0x1000);
        t_fake_owes = false;
        table.CertifyOwed();
        fake.owing.fetch_sub(1);
        check(table.State(T) == 2 && table.Told(Tally::CertDebt) == 1 &&
                  table.Told(Tally::CertDropped) == 2,
              "3/4: the debt certifies the hold that is left and nothing for the retired one");
        // 5. The ends give every reference back
        check(table.Release(T, End::Settled) && !table.Release(T, End::Settled) &&
                  table.EndGuest(guest(Q), End::AbandonForced) == 1,
              "5: a hold ends once");
        table.ReleaseAll(End::Interval);
        check(fake.references.load() == 0 && table.Size() == 0 &&
                  table.Ended(End::AbandonFallback) == 1 && table.Ended(End::AbandonForced) == 1 &&
                  table.Ended(End::Interval) == 2,
              "5: no reference and no entry is left");
        check(table.Set(S) && table.Release(S, End::Retired), "6: remapped page can be held");
        struct Race {
            std::atomic<bool> in_add{}, releasing{}, negative{};
            std::atomic<s32> refs{};
        } race;
        Table aliases{false};
        aliases.SetOps({
            .count = [](void* context, u64, s32 delta) {
                auto& r = *static_cast<Race*>(context);
                if (delta > 0 && !r.in_add.exchange(true)) {
                    while (!r.releasing.load()) {
                        std::this_thread::yield();
                    }
                    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                    while (std::chrono::steady_clock::now() < until && !r.negative.load()) {
                        std::this_thread::yield();
                    }
                }
                if (r.refs.fetch_add(delta) + delta < 0) {
                    r.negative.store(true);
                }
            },
            .guest_page = [](void*, u64) { return u64{0x8000}; },
            .owes = [](void*) { return false; },
            .context = &race,
        });
        std::thread setting{[&] { (void)aliases.Set(P); }};
        while (!race.in_add.load()) {
            std::this_thread::yield();
        }
        race.releasing.store(true);
        const bool released = aliases.Release(P, End::Settled);
        setting.join();
        check(released && !race.negative.load() && race.refs.load() == 0,
              "7: release cannot subtract before the in-flight add");
        check(aliases.Set(P) && aliases.Set(Q) && aliases.Release(Q, End::Settled) &&
                  aliases.HeldGuest(0x8000) && aliases.State(P) == 2 &&
                  aliases.Release(P, End::Settled) && !aliases.HeldGuest(0x8000),
              "8: one guest stays protected until its final alias releases");
        Table ranges{false};
        s32 paid = 0;
        ranges.SetOps({
            .count = [](void* p, u64, s32 by) { *static_cast<s32*>(p) += by; },
            .guest_page = [](void*, u64 page) { return page; },
            .owes = [](void*) { return false; },
            .context = &paid,
            .protected_page = [](void*, u64 page) { return page < 0x3000; },
        });
        check(ranges.SetRange(P, R) && ranges.State(Q) == 2 && paid == 0,
              "9: pre-protected range borrowed without a count");
        check(ranges.SetRange(R, T) && ranges.State(S) == 2 && paid == 2,
              "10: shadow-unprotected alias takes protection");
        ranges.ReleaseAll(End::Settled, P, T);
        check(paid == 0 && !ranges.Size(), "11: refused reservation returns only paid runs");
        // A separate device alias drops the only ordinary cached reference while
        // the hold borrows its no-write permission. Zero is a recheck, not a debit.
        struct Borrow {
            Table* holds;
            s32 refs{1}, debits{}, rechecks{};
            bool protected_now{true};
        };
        Table alias{false};
        Borrow state{&alias};
        const auto change = +[](void* context, u64, u64, s32 delta) {
            auto& b = *static_cast<Borrow*>(context);
            b.refs += delta;
            b.debits += delta < 0;
            b.rechecks += delta == 0;
            b.protected_now = b.refs || b.holds->HeldGuest(0x8000);
        };
        alias.SetOps({
            .count = [](void* p, u64, s32 delta) { static_cast<Borrow*>(p)->refs += delta; },
            .guest_page = [](void*, u64) { return u64{0x8000}; },
            .owes = [](void*) { return false; },
            .context = &state,
            .protected_page = [](void* p, u64) { return static_cast<Borrow*>(p)->protected_now; },
            .range = change,
        });
        check(alias.Set(P) && state.refs == 1, "12: borrowed without acquiring a reference");
        change(&state, Q, Q + Page, -1);
        check(state.protected_now && !state.refs && alias.Release(P, End::Settled) &&
                  !state.protected_now && !state.refs && state.debits == 1 && state.rechecks == 1,
              "12: untrack through alias stays protected until final borrowed release");
        ranges.Set(P); // borrowed; the rest of the fragmented table is paid
        for (u64 n = 1; n < Capacity; ++n) ranges.Set(0x10000 + n * 2 * Page);
        constexpr u64 beyond = 0x400000;
        check(ranges.SetRange(beyond, beyond + 2 * Page) && ranges.Overflows() == 1 &&
                  ranges.Size() == Capacity + 2 && ranges.State(beyond) == 2 &&
                  ranges.Release(beyond, End::Retired) && !ranges.State(beyond) &&
                  ranges.HeldGuest(beyond + Page), "13: counted overflow preserves page identity");
        check(ranges.Size() == Capacity + 1 && ranges.HeldGuest(P) && paid == Capacity &&
                  ranges.Release(P, End::Settled) && ranges.Size() == Capacity &&
                  ranges.Release(0x10000 + 2 * Page, End::Settled) &&
                  ranges.Size() == Capacity - 1 && ranges.State(beyond + Page) == 2 &&
                  !ranges.State(P) && paid == Capacity - 1,
              "13: return from overflow retains only paid surviving pages");
        ranges.ReleaseAll(End::Interval);
        check(!paid && !ranges.Size(), "13: overflow returns every reference");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD balance_control alias_debits={} rechecks={} "
                 "protected={} overflow={} refs={}", state.debits, state.rechecks,
                 state.protected_now, ranges.Overflows(), paid);
        // 14. The ordinary owner is still live on Q when borrowed P returns.
        const std::array devices{P, Q, R, S};
        const auto backing = [](u64 p) {
            return std::pair{p == R ? 2 : 1, p == S ? u64{0x9000} : u64{0x8000}};
        };
        state.refs = 1;
        state.protected_now = true;
        const auto ordinary = [&] {
            return CachedAlias(devices, P, 1, 0x8000, backing,
                               [&](u64 p) { return p != Q || state.refs > 0; });
        };
        const bool kept = alias.Set(P) && alias.Release(P, End::Settled) && ordinary() &&
                          state.protected_now && state.refs == 1;
        change(&state, Q, Q + Page, -1);
        const bool last_release = !ordinary() && !state.protected_now;
        check(kept && last_release, "14: only same-process same-guest ordinary aliases retain protection");
        // 15. Split a pending run, install its middle with a fresh nonce, then pay
        // the first debt. Coalescing must leave both retained pieces and the new one.
        t_fake_owes = true;
        const bool pending = table.SetRange(P, S) && table.State(Q) == 1 && table.HeldGuest(guest(Q));
        t_fake_owes = false;
        const bool replaced = table.Release(Q, End::Retired) && table.Set(Q) && table.State(Q) == 2;
        const auto before_kick = table.Size();
        table.CertifyOwed();
        const bool stable = before_kick == 3 && table.Size() == before_kick && table.State(R) == 2;
        (void)table.Set(Q); // next transition owner may now merge, never the kick callback
        const bool merged = stable && pending && replaced && table.Size() == 1 && table.State(P) == 2 &&
                            table.State(Q) == 2 && table.State(R) == 2 && fake.references == 3;
        table.ReleaseAll(End::Interval);
        check(merged && !fake.references, "15: debt coalesces split survivors under transition ownership");
        // 16. D's depth-7 schedule: save index one, complete the right-hand
        // debt, then touch that index. Marking must not move either run.
        table.Set(P);
        t_fake_owes = true;
        table.Set(Q);
        t_fake_owes = false;
        const auto right = table.Size() - 1;
        table.CertifyOwed();
        const bool traversal = right == 1 && right < table.Size() && table.State(Q) == 2 &&
                               table.Release(Q, End::Settled) && table.State(P) == 2;
        table.ReleaseAll(End::Interval);
        check(traversal && !fake.references, "16: debt does not erase the traversed right run");
        // 17. Track A+B then drop A. Also remove a paid A, track B before
        // returning the debit, then try the forced/deferred clear schedules.
        Table edges{false};
        struct Edges {
            Table* holds;
            std::mutex guard;
            int a{}, b{};
            bool wp{}, early{}, intervene{};
            bool Other() const {
                return CachedAlias(std::array{1, 2}, 1, 1, 0x8000,
                                   [](int) { return std::pair{1, 0x8000}; },
                                   [&](int p) { return p == 2 && b; });
            }
        } edge{&edges};
        const auto update = +[](void* context, u64 page, u64, s32 delta) {
            auto& e = *static_cast<Edges*>(context);
            std::scoped_lock lock{e.guard};
            if (delta > 0) {
                e.early |= e.holds->State(page) || e.holds->HeldGuest(0x8000);
                e.wp = true;
            }
            if (delta < 0 && e.intervene) e.b = 1;
            e.a += delta;
            if (!e.a && !e.holds->HeldGuest(0x8000) && !e.Other()) e.wp = false;
        };
        edges.SetOps({
            .count = [](void* p, u64, s32 by) { static_cast<Edges*>(p)->a += by; },
            .guest_page = [](void*, u64) { return u64{0x8000}; },
            .owes = [](void*) { return false; },
            .context = &edge,
            .alias_guard = &edge.guard,
            .protected_page = [](void* p, u64) { return static_cast<Edges*>(p)->wp; },
            .range = update,
        });
        update(&edge, P, Q, 1);
        edge.b = 1;
        update(&edge, P, Q, -1);
        const bool ordinary_edge = edge.wp && !edge.a && edge.b == 1;
        edge.b = 0;
        update(&edge, P, Q, 0);
        edge.intervene = true;
        const bool ordered = !edge.wp && edges.Set(P) && !edge.early && edge.a == 1 && edge.wp;
        const bool paid_edge = edges.Release(P, End::Settled) && !edge.a && edge.b == 1 && edge.wp;
        check(ordinary_edge && paid_edge && ordered, "17: all zero edges and protection before publication");
        const auto clear = [&] {
            return ClearIfUnused(edge.guard, [&] { return edges.HeldGuest(0x8000) || edge.Other(); },
                                 [&] { edge.wp = false; });
        };
        // 18. An ordinary owner remains after exit. A new borrow then wins
        // between the exit/negative probe and the final permission decision.
        const bool ordinary_exit = !edges.Exit(0x8000, End::AbandonForced) && !clear() && edge.wp;
        const bool acquired = edges.Set(P) && !edge.a;
        edge.b = 0;
        const bool reheld = acquired && !clear() && edge.wp && edges.Release(P, End::Settled) &&
                            !edge.wp && clear();
        check(ordinary_exit && reheld, "18: last coverage rechecked at both direct clears");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD review_control kept={} released={} merged={} "
                 "traversal={} ordinary={} paid={} ordered={} exit={} reheld={}", kept, last_release,
                 merged, traversal, ordinary_edge, paid_edge, ordered, ordinary_exit, reheld);
    } catch (...) {
        check(false, "exception");
    }
    Coh::SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "EDEN_NX2_COH_HOLD self-test: {} failed ({})", failed, detail);
    } else {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_HOLD self-test: passed (cases 1-18)");
    }
}

} // namespace VideoCommon::CohHold
