// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <deque>
#include <cstring>
#include "common/nx2_direct_hook.h"
#include <iterator>
#include <map>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>
#include <set>

#include "common/logging.h"
#include "core/memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_coh_measure.h"
#include "video_core/texture_cache/nx2_preserve.h"
#ifdef NX2_COH_MEASURE
#include "video_core/nx2.h"
#include "video_core/nx2_direct.h"
#endif
#include "video_core/nx2_dep_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_inval_skip.h"
#include <thread>
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon::CohDir {

#ifndef NX2_COH_LEGACY_REACH
namespace Lease {
Watch watch[InvalSkip::NUM_PAGES >> 4]{};
std::atomic<u64> written[InvalSkip::NUM_PAGES >> 10]{};
} // namespace Lease
#endif
#include "video_core/nx2_coh_scalar.inc"

bool Entry::Holds(const View& view) const noexcept {
    return std::find(replicas.begin(), replicas.begin() + replica_count, view) !=
           replicas.begin() + replica_count;
}

u8 Entry::HoldState(const View& view) const noexcept {
    for (u8 i = 0; i < replica_count; ++i) {
        if (replicas[i] == view) {
            return predicted[i] ? u8{2} : u8{1};
        }
    }
    return 0;
}

bool Entry::AddReplica(const View& view, bool by_prediction) noexcept {
    for (u8 i = 0; i < replica_count; ++i) {
        if (replicas[i] == view) {
            predicted[i] = predicted[i] && by_prediction;
            return true;
        }
    }
    if (replica_count == replicas.size()) {
        return false;
    }
    predicted[replica_count] = by_prediction;
    replicas[replica_count++] = view;
    return true;
}

void Entry::DropReplica(const View& view) noexcept {
    if (view.kind == Kind::BufCopy) {
        r1_filled = false;
    }
    for (u8 i = 0; i < replica_count; ++i) {
        if (replicas[i] == view) {
            for (u8 n = i; n + 1 < replica_count; ++n) {
                replicas[n] = replicas[n + 1];
                predicted[n] = predicted[n + 1];
            }
            --replica_count;
            replicas[replica_count] = View{};
            predicted[replica_count] = false;
            return;
        }
    }
}

bool Entry::SameAs(const Entry& other) const noexcept {
    return seq == other.seq && writer == other.writer && may == other.may &&
           announced == other.announced && unordered == other.unordered && blocked == other.blocked &&
           upload == other.upload && needs_repair == other.needs_repair && r1_filled == other.r1_filled &&
           replica_count == other.replica_count && replicas == other.replicas &&
           predicted == other.predicted &&
           settled == other.settled && owed_count == other.owed_count && owed == other.owed &&
           extent_begin == other.extent_begin && extent_end == other.extent_end;
}

namespace {

// ---- The write log

/// An accepted write or a void, indexed by device address.
struct Slot {
    u64 seq = 0; ///< 0: empty
    u64 begin = 0;
    u64 limit = 0;
    bool may = false;
    bool voided = false;
    Kind kind = Kind::None;
};

/// EDEN_NX2_COH_DIR_LOG: the run limit (a power of two; 8,192 unless set).
const u64 log_depth = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_DIR_LOG");
    const u64 asked = value != nullptr ? std::strtoull(value, nullptr, 0) : 0;
    return asked == 0 ? u64{8192} : std::bit_ceil(std::clamp<u64>(asked, 16, u64{1} << 20));
}();

std::mutex log_mutex; // only scalar membership nests below this index lock

std::atomic<u64> log_floor{0};

#include "video_core/nx2_coh_dir_diag.inc"

// Where the entries lie (published under dir_mutex, read without it: "is an entry near?")
#ifdef NX2_COH_LEGACY_REACH
std::atomic<u64> hull_begin{~u64{0}};
std::atomic<u64> hull_end{0};
#else
auto& hull_begin = Lease::low;
auto& hull_end = Lease::high;
#endif

[[nodiscard]] bool Near(u64 begin, u64 end) noexcept {
    return begin < hull_end.load(std::memory_order_relaxed) &&
           hull_begin.load(std::memory_order_relaxed) < end;
}

/// A part of a range with the newest record over all of it (seq 0: none).
struct LogPiece {
    u64 begin = 0;
    u64 end = 0;
    LogAnswer newest;
};

// Exact number of constituents touching each granule. Serialize only the zero edges;
// a re-register cannot return until a racing clear has restored every affected bit.
constexpr u64 GranuleBits = 16;
constexpr u64 Granules = InvalSkip::NUM_PAGES >> 4;
struct Granule {
    std::atomic<u32> count{};
#ifdef NX2_COH_LEGACY_REACH
    std::atomic<u32> images{};
#endif
    std::atomic<u32> logged{};
    std::atomic_flag transition{};
};
Granule interest[Granules]{};
u64 Interest(u64 begin, u64 end, int delta) noexcept {
    if (begin >= end) return 0;
    for (u64 g = begin >> GranuleBits; g < Granules && g <= (end - 1) >> GranuleBits; ++g) {
        auto& granule = interest[g];
        const u32 before = granule.count.fetch_add(delta);
        if ((delta > 0 && before != 0 &&
             (InvalSkip::g_page_flags[g * 16].load() & InvalSkip::CohBit) &&
             !granule.transition.test(std::memory_order_seq_cst)) || (delta < 0 && before != 1)) continue;
        while (granule.transition.test_and_set(std::memory_order_seq_cst)) {}
        if (!granule.count.load()) {
            for (u64 i = g * 16; i < g * 16 + 16; ++i)
                InvalSkip::g_page_flags[i].fetch_and(static_cast<u8>(~InvalSkip::CohBit));
        }
        if (granule.count.load()) {
            for (u64 i = g * 16; i < g * 16 + 16; ++i)
                InvalSkip::g_page_flags[i].fetch_or(InvalSkip::CohBit);
        }
        granule.transition.clear(std::memory_order_seq_cst);
    }
    return delta > 0 ? Coh::seq.load(std::memory_order_seq_cst) : 0;
}
// Splitting or coalescing changes just the granule shared across an unaligned edge.
void EdgeInterest(u64 at, int delta) noexcept {
    if (at & 65535) Interest(at, at + 1, delta);
}

// Requested heap bytes of the ownership index (entries, live views and their superseded
// runs). Count the pool allocations of both write indices, excluding verifier history.
class IndexMemory final : public std::pmr::memory_resource {
public:
    std::atomic<size_t> live{};
    std::atomic<size_t> peak{};

private:
    void* do_allocate(size_t bytes, size_t alignment) override {
        void* p = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        const size_t total = live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        size_t old = peak.load(std::memory_order_relaxed);
        while (old < total && !peak.compare_exchange_weak(old, total, std::memory_order_relaxed)) {
        }
        return p;
    }
    void do_deallocate(void* p, size_t bytes, size_t alignment) override {
        live.fetch_sub(bytes, std::memory_order_relaxed);
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};
IndexMemory index_memory;

enum class Origin : u8 { Bind, Standalone, Image, Seed, Ticket, Announce, Count };
struct JoinStats {
    std::atomic<u64> tracked{}, prefix{}, unknown{}, tracked_bytes{}, prefix_bytes{}, unknown_bytes{};
    std::atomic<u64> no_source{}, short_proof{}, late_missing{}, late_mismatch{}, late_bytes{};
} joins;
struct RegistrationCount {
    std::atomic<u64> late{}, blocked{};
};
std::array<RegistrationCount, static_cast<size_t>(Origin::Count)> registrations{};
RegistrationCount& Counts(Origin origin) {
    return registrations[static_cast<size_t>(origin)];
}

#ifdef NX2_COH_MEASURE
#include "video_core/nx2_coh_signal.inc"
#endif
#ifndef NX2_COH_LEGACY_IMAGES
bool ImageNear(u64 begin, u64 end);
#endif
#include "video_core/nx2_coh_log.inc"


// ---- The entries

#ifndef NX2_COH_LEGACY_REACH
void AcceptReach(u64 begin, u64 end, u64 seq) noexcept;
#endif
void AdoptTickets(const Entry& piece);
void RevokeTickets(u64 begin, u64 end, bool unmap, bool all);

constexpr size_t EntryCap = 1U << 18; // dynamic nodes, same budget for seeds and splits
size_t entry_limit = EntryCap; // lowered only in the boot test
size_t peak_entries = 0;
std::mutex dir_mutex;
std::pmr::map<u64, Entry> dir_entries{&index_memory}; // by begin; no two overlap
/// Moves when bytes gain or lose an entry (not when an entry changes hands)
std::atomic<u64> coverage_epoch{0};
#ifndef NX2_COH_LEGACY_REACH
// Exact occupied bytes per granule. Structural splits and merges do not
// change coverage. A zero after the log commit is a negative lookup only;
// even an empty walk must still pulse the current holds inside the hull.
void Occupy(u64 begin, u64 end, bool add) {
    for (u64 at = begin; at < end && (at >> 16) < Granules;) {
        const u64 stop = (std::min)(end, ((at >> 16) + 1) << 16);
        const auto bytes = static_cast<u32>(stop - at);
        Lease::watch[at >> 16].occupied.fetch_add(add ? bytes : 0U - bytes);
        at = stop;
    }
}
bool DirectoryNear(u64 begin, u64 end) {
    if (((end - 1) >> 16) >= Granules) return true;
    for (u64 g = begin >> 16; g <= (end - 1) >> 16; ++g)
        if (Lease::watch[g].occupied.load()) return true;
    return false;
}
#endif

using Iter = decltype(dir_entries)::iterator;
#ifndef NX2_COH_LEGACY_IMAGES
// Follower installation is cold. Only an unchanged set of certified,
// unsettled entries with this sole writer and class can follow. Never look
// up permissions under either the graph leaf or the directory lock.
void Follow(ImageLinks& source, View writer, u64 begin, u64 end, u64 stamp) noexcept try {
    if (!settle || selftest_running || source.begin != begin || source.end != end) return;
    struct Piece { u64 begin, end; };
#ifdef NX2_COH_LEGACY_PIECES
    std::array<Piece, 2> pieces{};
    size_t n = 0;
#else
    boost::container::small_vector<Piece, 2> pieces;
#endif
    const auto epoch = Scalar::hold_epoch.load();
    const auto stable = [&](const Entry& e) {
        return e.end <= end && e.writer == writer && e.seq == (stamp >> 1) &&
               e.may == bool(stamp & 1) && e.replica_count == 1 && e.replicas[0] == writer &&
               !e.predicted[0] && e.settled < e.seq && !e.owed_count && !e.announced &&
               !e.unordered && !e.blocked && !e.needs_repair && !e.upload && !e.r1_filled;
    };
    {
        std::scoped_lock lock{dir_mutex};
        for (auto it = dir_entries.lower_bound(begin); it != dir_entries.end() && it->first < end; ++it) {
            if (!stable(it->second)) return;
#ifdef NX2_COH_LEGACY_PIECES
            if (n == pieces.size()) return;
            pieces[n++] = {it->first, it->second.end};
#else
            pieces.push_back({it->first, it->second.end});
#endif
        }
    }
#ifndef NX2_COH_LEGACY_PIECES
    const auto n = pieces.size();
#endif
    if (!n) return;
    for (size_t i = 0; i < n; ++i)
        for (u64 page = pieces[i].begin & ~u64{4095}; page < pieces[i].end; page += 4096)
            if (!CohHold::Certified(page)) return;
    std::scoped_lock dir{dir_mutex};
    std::scoped_lock graph{Scalar::leaf};
    if (!source.slot || source.count || source.pending != 1 || source.claims || source.partial ||
        source.slot->stamp.load() != stamp || !source.holds || source.tickets ||
        Scalar::hold_epoch.load() != epoch) return;
#ifndef NX2_COH_LEGACY_PIECES
    source.followers.resize(n);
#endif
    u64 covered = 0;
    for (size_t i = 0; i < n; ++i) {
        auto it = dir_entries.find(pieces[i].begin);
        if (it == dir_entries.end() || it->second.end != pieces[i].end || !stable(it->second) ||
            Scalar::followers.contains(&it->second)) return;
        source.followers[i] = &it->second;
        covered += pieces[i].end - pieces[i].begin;
    }
    if (covered != source.covered) return;
    // A buffer intersection needs no second SeedChecked only if every byte
    // is already represented by these exact sole-writer pieces. Any gap,
    // replica change, claim, ticket or new buffer closes the shortcut.
    if (source.non_images != source.holds) {
        for (const auto& edge : source.edges) {
            if (edge.target->type != ImageLinks::Type::Buffer) continue;
            u64 at = edge.begin;
            for (size_t i = 0; i < n && at < edge.end; ++i) {
                if (pieces[i].begin > at) return;
                at = (std::max)(at, pieces[i].end);
            }
            if (at < edge.end) return;
        }
    }
    // The full set is installed under both locks or none of it is. Leave
    // the already committed entries on the exact path if allocation fails.
    try {
        for (; source.count < n; ++source.count)
            Scalar::followers.emplace(source.followers[source.count], &source);
    } catch (const std::bad_alloc&) {
        while (source.count) Scalar::followers.erase(source.followers[--source.count]);
        return;
    }
#ifdef NX2_COH_DIAG
    if (source.count > 2) ++overflow_installs;
    if (source.count == 5) ++five.installs;
#endif
    source.following = true; // Drain publishes the follower bit after the final pending pin.
} catch (const std::bad_alloc&) {
    // Temporary geometry or retained overflow allocation, before publication.
    return;
}
#endif

// Under dir_mutex. Count map entries, not copies used in proofs or trial updates.
size_t upload_entries{};
void UploadChange(bool before, bool after) {
    if (before == after) return;
    if (after) {
        if (!upload_entries++) uploads_pending.store(true, std::memory_order_release);
    } else if (!--upload_entries) {
        uploads_pending.store(false, std::memory_order_release);
    }
}

/// Under dir_mutex. A failed split may skip an event on the straddler, but never leave a
/// GPU claim over a CPU store. Preserve owed ids and the sequence barrier, not a fictional
/// settlement of untouched bytes. The blocked range cannot seed again through a gap.
void SplitAt(u64 at, u64 cpu_seq = 0) {
    Iter it = dir_entries.upper_bound(at);
    if (it == dir_entries.begin()) {
        return;
    }
    Entry& entry = (--it)->second;
    if (at >= entry.end || at == entry.begin) {
        return;
    }
#ifndef NX2_COH_LEGACY_IMAGES
    Scalar::Materialize(entry);
#endif
    if (dir_entries.size() < entry_limit) {
        try {
            Entry tail = entry;
            tail.begin = at;
            dir_entries.emplace(at, tail);
            UploadChange(false, tail.upload);
            EdgeInterest(at, +1);
            peak_entries = (std::max)(peak_entries, dir_entries.size());
            entry.end = at;
            return;
        } catch (const std::bad_alloc&) {
            Dropped(Drop::Exception);
        }
    }
    Tally(Nx2Perf::Counter::CohDirCap);
    if (cpu_seq == 0 || cpu_seq < entry.seq || (entry.blocked && entry.seq == cpu_seq)) {
        return;
    }
    entry.writer = UnknownView;
    entry.seq = cpu_seq;
    entry.blocked = true;
    UploadChange(entry.upload, false);
    entry.upload = entry.needs_repair = entry.r1_filled = false;
    entry.announced = 0;
    entry.unordered = entry.may = false;
    COH_M(Signal::Uncompared(&Signal::Counts::uncompared_split,entry.replica_count);)
    entry.replicas = {};
    entry.predicted = {};
    entry.replica_count = 0;
    Note(Extra::CpuSplitBlocked);
    if (!selftest_running && extras[static_cast<size_t>(Extra::CpuSplitBlocked)].load() <= 8) {
        LOG_WARNING(HW_GPU,
                    "EDEN_NX2_COH_DIR cpu_split_blocked: edge {:#x} seq {} invalidated [{:#x}, "
                    "{:#x}) owed {}", at, cpu_seq, entry.begin, entry.end, entry.owed_count);
    }
}

/// Under dir_mutex: equal neighbours that touch, from the entry before `begin` to the one after
/// `end`, become one.
void Coalesce(u64 begin, u64 end) {
    if (settle && !selftest_running) CohHold::Changed(begin, end);
    Iter it = dir_entries.lower_bound(begin);
    if (it != dir_entries.begin()) {
        --it;
    }
    while (it != dir_entries.end()) {
        const Iter next = std::next(it);
        if (next == dir_entries.end() || it->second.begin > end) {
            break;
        }
#ifndef NX2_COH_LEGACY_IMAGES
        if (it->second.end == next->second.begin) {
            Scalar::Materialize(it->second);
            Scalar::Materialize(next->second);
        }
#endif
        if (it->second.end == next->second.begin && it->second.SameAs(next->second)) {
            it->second.end = next->second.end;
            EdgeInterest(next->first, -1);
            UploadChange(next->second.upload, false);
            dir_entries.erase(next);
        } else {
            it = next;
        }
    }
    // (every change of the entries ends here: where they lie now)
    hull_begin.store(dir_entries.empty() ? ~u64{0} : dir_entries.begin()->second.begin,
                     std::memory_order_relaxed);
    hull_end.store(dir_entries.empty() ? 0 : dir_entries.rbegin()->second.end,
                   std::memory_order_relaxed);
}

// A sweep takes the hold transition lock, then checks this count and the directory. An
// installation which starts after that check has to pass Set's transition lock again.
std::atomic<u32> installing{};
struct Installation {
    COH_M(Signal::Installing shadow_installation;)
    bool active;
    Installation(u64 begin, u64 end, bool existing = false) : active{settle && !selftest_running} {
        if (!active) {
            return;
        }
#ifdef NX2_COH_FUSED_INLINE
        Lease::Enroll(installing);
#else
        ++installing;
#endif
        if (!existing) {
            CohHold::SetRange(begin, end);
            return;
        }
        // A guessed bind may span gigabytes. Protect only intersections and never
        // enter a permission callback under the directory leaf.
        for (u64 at = begin; at < end;) {
            u64 lo, hi;
            {
                std::scoped_lock lock{dir_mutex};
                auto it = dir_entries.lower_bound(at);
                if (it != dir_entries.begin() && std::prev(it)->second.end > at) --it;
                if (it == dir_entries.end() || it->first >= end) break;
                lo = (std::max)(at, it->first);
                hi = (std::min)(end, it->second.end);
                while (++it != dir_entries.end() && it->first <= hi && hi < end)
                    hi = (std::min)(end, it->second.end);
            }
            CohHold::SetRange(lo, hi);
            at = hi;
        }
    }
    ~Installation() {
        if (active) {
#if defined(NX2_COH_DIAG) && defined(NX2_COH_FUSED_INLINE)
            Lease::CheckParticipant(installing.fetch_sub(1));
#else
            --installing;
#endif
        }
    }
};

void Discard(const Entry& entry);
void OverwriteWitness(u64 begin, u64 end, u64 seq, bool unmap = false);
void CancelStores(u64 begin, u64 end, u64 seq);

/// Under dir_mutex: GPU-owned bytes are given up without having been settled. Counted; the
/// first ones are logged with their entry.
void Abandon(Nx2Perf::Counter reason, const Entry& entry) {
    Tally(reason, entry.end - entry.begin);
    static u32 logged = 0;
    if (logged < 48 && !selftest_running) {
        ++logged;
        LOG_INFO(HW_GPU,
                 "EDEN_NX2_COH_DIR abandoned ({}): [{:#x}, {:#x}) writer {} {:#x} seq {}{} "
                 "settled {} extent [{:#x}, {:#x})",
                 TallyNames[static_cast<size_t>(reason) - TallyFirst], entry.begin, entry.end,
                 KindNames[static_cast<size_t>(entry.writer.kind)], entry.writer.Handle(),
                 entry.seq, entry.may ? " may" : "", entry.settled, entry.extent_begin,
                 entry.extent_end);
    }
}

} // Anonymous namespace

// Direct log operations for the boot controls. Accepted writes always pass through
// PublishWrite with their registration, including the deferred read-before-write path.
void LogWrite(Kind kind, u64 begin, u64 limit, u64 seq, bool may) noexcept {
    LogAppend(kind, begin, limit, seq, may, false);
}

u64 ArmWrite(u64 begin, u64 end) noexcept {
    COH_SCOPE(Arm);
    if (!on || begin >= end) return 0;
    try {
        std::scoped_lock lock{log_mutex};
        return ArmLocked(begin, end);
    } catch (...) {
        Dropped(Drop::Exception);
        return 0;
    }
}
void CancelWrite(u64 registration) noexcept {
#ifndef NX2_COH_LEGACY_REACH
    if ((registration & Lease::Tag) && Lease::Release(registration)) return;
#endif
    ReleaseWrite(registration);
}
#ifndef NX2_COH_LEGACY_REACH
void Lease::Promote(u64 begin, u64 id) noexcept {
    std::scoped_lock lock{log_mutex};
    if (pending_writes.contains(id)) return;
    auto it = log_map.find(begin);
    if (it != log_map.end()) CloseLease(it->second);
}
#endif

void LogVoid(u64 begin, u64 end, u64 seq, bool guest) noexcept {
    LogAppend(guest ? Kind::Ram : Kind::None, begin, end, seq, false, true);
}

LogAnswer LogNewest(u64 begin, u64 end) noexcept {
    LogAnswer answer;
    if (!on || begin >= end) {
        return answer;
    }
    try {
        std::scoped_lock lock{log_mutex};
        DrainLog();
        VisitLog(begin, end, [&](const LogPiece& piece) {
            if (piece.newest.seq > answer.seq) answer = piece.newest;
        });
        if (verify_log) VerifyLog(begin, end);
    } catch (...) {
        Dropped(Drop::Exception);
    }
    return answer;
}

u64 LogFloor() noexcept {
    return log_floor.load(std::memory_order_relaxed);
}

Verdict Order(u64 image_stamp, u64 begin, u64 end) noexcept {
    const u64 image_seq = image_stamp >> 1;
    const bool image_may = (image_stamp & 1) != 0;
    const LogAnswer newest = LogNewest(begin, end);
    if (newest.seq == 0) {
        // No logged write there: the buffer side's last one, if any, lies at or below the floor
        return image_seq > LogFloor() && !image_may ? Verdict::Image : Verdict::Unknown;
    }
    if (image_seq == newest.seq) {
        return Verdict::Unordered; // one operation wrote both
    }
    if (image_seq > newest.seq) {
        return image_may ? Verdict::Unordered : Verdict::Image;
    }
    if (newest.voided) {
        // (superseded by the CPU, unmapped or lost after the image's write)
        return Verdict::Unknown;
    }
    return newest.may ? Verdict::Unordered : Verdict::BufCopy;
}

namespace {
u64 SeedLocked(const Entry& proto);
} // Anonymous namespace

u64 Seed(const Entry& proto) noexcept {
    if (!on || proto.end <= proto.begin) {
        return 0;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        return SeedLocked(proto);
    } catch (...) {
        Dropped(Drop::Exception);
        return 0;
    }
}

u64 Modify(u64 begin, u64 end, void (*change)(Entry&, void*), void* context) noexcept {
    if (!on || end <= begin) {
        return 0;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        SplitAt(begin);
        SplitAt(end);
        u64 changed = 0;
        for (Iter it = dir_entries.lower_bound(begin);
             it != dir_entries.end() && it->second.begin < end;) {
            if (it->second.end > end) {
                break; // split refused: never modify bytes beyond the request
            }
            const bool upload = it->second.upload;
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Materialize(it->second);
#endif
            change(it->second, context);
            UploadChange(upload, it->second.upload && it->second.writer.kind != Kind::None);
            changed += it->second.end - it->second.begin;
            // (a change that leaves no writer removes the piece)
            if (it->second.writer.kind == Kind::None) {
                Interest(it->first, it->second.end, -1);
#ifndef NX2_COH_LEGACY_REACH
                Occupy(it->first, it->second.end, false);
#endif
#ifndef NX2_COH_LEGACY_IMAGES
                Scalar::Cover(it->first, it->second.end, false);
#endif
                it = dir_entries.erase(it);
                coverage_epoch.fetch_add(1, std::memory_order_relaxed);
            } else {
                ++it;
            }
        }
        Coalesce(begin, end);
        return changed;
    } catch (...) {
        Dropped(Drop::Exception);
        return 0;
    }
}

u64 Cut(u64 begin, u64 end) noexcept {
    return Modify(begin, end, [](Entry& entry, void*) { entry.writer = View{}; }, nullptr);
}

u32 Collect(u64 begin, u64 end, Entry* out, u32 max) noexcept {
    if (!on || end <= begin) {
        return 0;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        u32 count = 0;
        Iter it = dir_entries.upper_bound(begin);
        if (it != dir_entries.begin() && std::prev(it)->second.end > begin) {
            --it;
        }
        for (; it != dir_entries.end() && it->second.begin < end && count < max; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Materialize(it->second);
#endif
            out[count] = it->second;
            out[count].begin = (std::max)(out[count].begin, begin);
            out[count].end = (std::min)(out[count].end, end);
            ++count;
        }
        return count;
    } catch (...) {
        Dropped(Drop::Exception);
        return 0;
    }
}

u32 Count() noexcept {
    std::scoped_lock lock{dir_mutex};
    return static_cast<u32>(dir_entries.size());
}

namespace {
/// Under dir_mutex, for the event functions: every entry piece inside [begin, end), split at
/// the edges, then equal neighbours joined. `fn` may clear the writer to remove the piece.
template <typename Fn>
void ForPieces(u64 begin, u64 end, Fn&& fn, u64 cpu_seq = 0) {
    SplitAt(begin, cpu_seq);
    SplitAt(end, cpu_seq);
    for (Iter it = dir_entries.lower_bound(begin);
         it != dir_entries.end() && it->second.begin < end;) {
        if (it->second.end > end) {
            break; // (a split refused at the cap)
        }
        const bool upload = it->second.upload;
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Materialize(it->second);
#endif
        fn(it->second);
        UploadChange(upload, it->second.upload && it->second.writer.kind != Kind::None);
        if (it->second.writer.kind == Kind::None) {
            Interest(it->first, it->second.end, -1);
#ifndef NX2_COH_LEGACY_REACH
            Occupy(it->first, it->second.end, false);
#endif
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Cover(it->first, it->second.end, false);
#endif
            it = dir_entries.erase(it);
            coverage_epoch.fetch_add(1, std::memory_order_relaxed);
        } else {
            ++it;
        }
    }
    Coalesce(begin, end);
}

/// Under dir_mutex: `proto` over the parts of its range without an entry. Returns the bytes.
u64 SeedLocked(const Entry& proto) {
    u64 seeded = 0;
    u64 cursor = proto.begin;
    Iter it = dir_entries.upper_bound(proto.begin);
    if (it != dir_entries.begin() && std::prev(it)->second.end > proto.begin) {
        cursor = (std::min)(std::prev(it)->second.end, proto.end);
    }
    std::vector<std::pair<u64, u64>> gaps;
    for (; it != dir_entries.end() && it->second.begin < proto.end; ++it) {
        if (it->second.begin > cursor) {
            gaps.emplace_back(cursor, it->second.begin);
        }
        cursor = (std::max)(cursor, (std::min)(it->second.end, proto.end));
    }
    if (cursor < proto.end) {
        gaps.emplace_back(cursor, proto.end);
    }
    for (const auto& [gap_begin, gap_end] : gaps) {
        if (dir_entries.size() >= entry_limit) {
            Tally(Nx2Perf::Counter::CohDirCap); // (every gap left out)
            continue;
        }
        Entry piece = proto;
        piece.begin = gap_begin;
        piece.end = gap_end;
        Interest(piece.begin, piece.end, +1);
        dir_entries.emplace(piece.begin, piece);
#ifndef NX2_COH_LEGACY_REACH
        Occupy(piece.begin, piece.end, true);
#endif
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Cover(piece.begin, piece.end, true);
#endif
        UploadChange(false, piece.upload);
        AdoptTickets(piece);
        peak_entries = (std::max)(peak_entries, dir_entries.size());
        seeded += piece.end - piece.begin;
    }
    if (seeded != 0) {
        coverage_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    Coalesce(proto.begin, proto.end);
    return seeded;
}

Entry Owned(View owner, u64 begin, u64 end, u64 seq, bool may, u64 extent_begin,
            u64 extent_end) noexcept {
    Entry entry;
    entry.begin = begin;
    entry.end = end;
    entry.seq = seq;
    entry.writer = owner;
    entry.may = may;
    entry.AddReplica(owner);
    if (owner.kind == Kind::Direct) {
        entry.AddReplica(RamView); // (a direct window is guest memory)
    }
    entry.settled = owner.kind == Kind::Ram || owner.kind == Kind::Direct ? seq : 0;
    entry.extent_begin = extent_begin;
    entry.extent_end = extent_end;
    return entry;
}

/// `view` holds the entry's content too (a full holder set is counted).
void Hold(Entry& entry, const View& view) noexcept {
    if (!entry.AddReplica(view)) {
        Dropped(Drop::Replicas);
    }
}

/// A new writer of an entry's bytes: it alone holds the content.
void Take(Entry& entry, View writer, u64 seq, bool may) noexcept {
    COH_M(Signal::Invalidate(entry,writer,seq);)
    COH_COUNT(TakeSame, entry.writer == writer);
    COH_COUNT(TakeChange, !(entry.writer == writer));
    COH_EVENT(Take, entry.begin, entry.end, seq, writer.Handle(),
              (static_cast<u64>(writer.kind) << 2) | (may << 1) | (entry.writer == writer));
    if (!(entry.writer == writer)) {
        Tally(Nx2Perf::Counter::CohDirMoves);
    }
    if (settle && CohCensus::on && !may) {
        OverwriteWitness(entry.begin, entry.end, seq);
    }
    entry.writer = writer;
    entry.seq = seq;
    entry.may = may;
    entry.announced = 0;
    entry.unordered = false;
    entry.blocked = false;
    entry.upload = entry.needs_repair = entry.r1_filled = false;
    entry.replicas = {};
    entry.predicted = {};
    entry.replica_count = 0;
    entry.AddReplica(writer);
}

/// A write with number `seq` through `writer` meets an entry: the newer number has the bytes.
/// An older write that arrives late changes nothing. The same number through another view is
/// one operation writing the bytes twice: the entry is marked unordered (counted,
/// coh_dir_tie) and keeps its writer; both views hold what they wrote. False: not taken.
bool TakeOver(Entry& entry, View writer, u64 seq, bool may) noexcept {
    if (seq < entry.seq || (entry.blocked && (may || seq == entry.seq))) {
        return false;
    }
    if (seq == entry.seq && !(entry.writer == writer)) {
        if (!entry.unordered) {
            Tally(Nx2Perf::Counter::CohDirTie);
        }
        entry.unordered = true;
        Hold(entry, writer);
        return false;
    }
    const bool predicted = may && (entry.needs_repair || entry.HoldState(writer) == 2 ||
        (!entry.Holds(writer) && (entry.writer.kind == Kind::Image ||
                                  entry.writer.kind == Kind::BufCopy ||
                                  entry.writer.kind == Kind::Const)));
    Take(entry, writer, seq, may);
    entry.needs_repair = predicted;
    return true;
}
} // Anonymous namespace

namespace {
// dir_mutex held. No permission callbacks and no other leaves in this commit.
void ConstLocked(u64 begin, u64 end, u32 pattern, u64 image, u64 extent_begin, u64 extent_end,
                 u64 seq) {
    const View constant{Kind::Const, pattern, 0};
    const View holder = View::Of(Kind::Image, image);
#ifdef NX2_COH_MEASURE
    Signal::Delivery constant_effect;
    Signal::Start(constant_effect,Signal::Family::Constant,begin,end,seq,image);
    Signal::Scope marking{constant_effect};
#endif
    // (the clear's image write came first: ImageWritten made the image the writer there)
    ForPieces(begin, end, [&](Entry& entry) {
        if (seq < entry.seq) {
            return; // (something newer was fed already)
        }
        // (the same number as the clear's image write: the constant is that write's content)
        Take(entry, constant, seq, false);
        if (image != 0) {
            Hold(entry, holder);
        }
        entry.extent_begin = extent_begin;
        entry.extent_end = extent_end;
    });
    Entry proto = Owned(constant, begin, end, seq, false, extent_begin, extent_end);
    if (image != 0) {
        proto.AddReplica(holder);
    }
    if (SeedLocked(proto) != 0) {
        Tally(Nx2Perf::Counter::CohDirSeedConst);
    }
}
} // Anonymous namespace

void ConstRecorded(u64 begin, u64 end, u32 pattern, u64 image, u64 extent_begin, u64 extent_end,
                   u64 seq) noexcept {
    if (!on || end <= begin) {
        return;
    }
    try {
        Installation protection{begin, end};
        std::scoped_lock lock{dir_mutex};
        ConstLocked(begin, end, pattern, image, extent_begin, extent_end, seq);
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void ImageWritten(u64 image, u64 begin, u64 end, u64 stamp, bool second_view) noexcept {
    COH_SCOPE(ImageDir);
    if (!on || end <= begin || stamp == 0 || (!second_view && !Near(begin, end))) {
        return;
    }
    try {
        Installation protection{begin, end, !second_view};
        std::scoped_lock lock{dir_mutex};
        const View writer = View::Of(Kind::Image, image);
        const u64 seq = stamp >> 1;
        const bool may = (stamp & 1) != 0;
        COH_COUNT(ImageWalk);
        COH_M(bool found_entry = false;)
        ForPieces(begin, end, [&](Entry& entry) {
            COH_COUNT(ImageEntries);
            COH_M(found_entry = true;)
            const bool needs = may && !entry.announced && !entry.unordered && seq > entry.seq &&
                               !entry.Holds(writer) && entry.writer.kind == Kind::BufCopy;
            const Entry before = entry;
            if (TakeOver(entry, writer, seq, may) && needs) {
                // (a write that may not cover the image goes through stale image bytes)
                Predict(Nx2Perf::Counter::CohDirPredR2, before, writer, "write");
            }
        });
        COH_COUNT(ImageHit, found_entry);
        if (second_view &&
            SeedLocked(Owned(writer, begin, end, seq, may, begin, end)) != 0) {
            Tally(Nx2Perf::Counter::CohDirSeedDemand);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void BufferWritten(Kind view, u64 buffer, u64 begin, u64 limit, u64 seq, bool may) noexcept {
    COH_SCOPE(BufferDir);
    if (!on || limit <= begin || seq == 0 || !Near(begin, limit)) {
        return;
    }
#ifdef NX2_COH_DIAG
    CohHold::PulseScope pulse{begin, limit};
#endif
#ifndef NX2_COH_LEGACY_REACH
    if (!DirectoryNear(begin, limit)) {
        if (settle && !selftest_running) CohHold::Changed(begin, limit);
        return;
    }
#endif
    try {
        Installation protection{begin, limit, true};
        std::scoped_lock lock{dir_mutex};
        const View writer = View::Of(view, view == Kind::BufCopy ? buffer : 0);
        COH_COUNT(BufferWalk);
        COH_M(bool found_entry = false;)
        ForPieces(begin, limit, [&](Entry& entry) {
            COH_COUNT(BufferEntries);
            COH_M(found_entry = true;)
            // (read for ownership: the writer inherits what it does not hold first)
            const bool needs = may && !entry.announced && !entry.unordered &&
                               seq > entry.seq && !entry.Holds(writer);
            const Entry before = entry;
            if (!TakeOver(entry, writer, seq, may)) {
                return;
            }
            if (needs && before.writer.kind == Kind::Const) {
                Predict(Nx2Perf::Counter::CohDirPredFill, before, writer, "write");
            } else if (needs && before.writer.kind == Kind::Image) {
                Predict(Nx2Perf::Counter::CohDirPredR3, before, writer, "write");
            }
            if (view == Kind::Direct) {
                Hold(entry, RamView); // (a direct window is guest memory)
                entry.settled = seq;
            }
        });
        COH_COUNT(BufferHit, found_entry);
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

Verdict SeedLink(u64 image, u64 buffer, u64 begin, u64 end, u64 stamp, u64 extent_begin,
                 u64 extent_end, SeedAt at) noexcept {
    if (!on || end <= begin) {
        return Verdict::Unknown;
    }
    const Verdict verdict = Order(stamp, begin, end); // (the log takes no lock)
    switch (verdict) {
    case Verdict::Image:
        SeedOwner(View::Of(Kind::Image, image), begin, end, stamp >> 1, (stamp & 1) != 0,
                  extent_begin, extent_end, at);
        break;
    case Verdict::BufCopy:
        SeedOwner(View::Of(Kind::BufCopy, buffer), begin, end, LogNewest(begin, end).seq, false,
                  extent_begin, extent_end, at);
        break;
    case Verdict::Unordered:
        Tally(Nx2Perf::Counter::CohDirTie);
        break;
    case Verdict::Unknown:
        Tally(Nx2Perf::Counter::CohDirUnknown);
        break;
    }
    return verdict;
}

namespace {
enum class Stores : u8 { Quiet, Flying, Moved };
Stores StoresOver(u64 gen, u64 begin, u64 end) noexcept;
void BlockUnsupported(u64 begin, u64 end, u64 stamp, Origin origin);

/// SeedOwner, unless a guest store was published over the bytes since `gen` was read or one
/// is being published there now (the verdict behind the seed may have missed it): then
/// nothing is seeded and false is returned.
bool SeedChecked(View owner, u64 begin, u64 end, u64 seq, bool may, u64 extent_begin,
                 u64 extent_end, SeedAt at, const u64* gen, bool accepted_image = false) noexcept {
    if (!on || end <= begin || FaultHit(Fault::Seed)) {
        return true;
    }
    // A generation is supplied only by LinkLive or a continuously covered write.
    // Legacy callers with no such proof must establish their own baseline first.
    const bool late = !gen && !selftest_running;
    if (late) ++Counts(Origin::Seed).late;
    const auto baseline = late ? Interest(begin, end, +1) : 0;
    struct EndSeed {
        u64 begin, end;
        bool held;
        ~EndSeed() { if (held) Interest(begin, end, -1); }
    } end_seed{begin, end, late};
    try {
        if (baseline > seq) {
            for (const auto& piece : LogPieces(begin, end)) {
                if (piece.newest.seq <= seq) BlockUnsupported(piece.begin, piece.end, seq, Origin::Seed);
            }
            return true;
        }
        Installation protection{begin, end};
        std::scoped_lock lock{dir_mutex};
        // (under the entries' lock: a publication takes it for its entry change, so one that
        // is in flight has not made that change yet, and one that ended moved the generation)
        if (gen != nullptr && StoresOver(*gen, begin, end) != Stores::Quiet) {
            return false;
        }
        // An independent link may have seeded an older snapshot after ImageWritten
        // saw a gap. Only the accepted image publication gets a second TakeOver:
        // history, guessed bindings and links are still gap-only evidence.
        if (accepted_image) {
            ForPieces(begin, end, [&](Entry& entry) {
                if (entry.seq < seq) TakeOver(entry, owner, seq, may);
            });
        }
        if (SeedLocked(Owned(owner, begin, end, seq, may, extent_begin, extent_end)) != 0) {
            Tally(at == SeedAt::Birth   ? Nx2Perf::Counter::CohDirSeedImage
                  : at == SeedAt::Write ? Nx2Perf::Counter::CohDirSeedDemand
                                        : Nx2Perf::Counter::CohDirSeedBinding);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    return true;
}
} // Anonymous namespace

void SeedOwner(View owner, u64 begin, u64 end, u64 seq, bool may, u64 extent_begin,
               u64 extent_end, SeedAt at) noexcept {
    (void)SeedChecked(owner, begin, end, seq, may, extent_begin, extent_end, at, nullptr);
}

void CpuStored(u64 begin, u64 end, u64 seq) noexcept {
    if (!on || end <= begin || !Near(begin, end) || FaultHit(Fault::Cut)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) {
            if (seq < entry.seq) {
                return; // (a store published before the write that owns the bytes now)
            }
            if (entry.writer.kind != Kind::Ram && entry.settled < entry.seq) {
                Abandon(Nx2Perf::Counter::CohDirAbCpu, entry);
            }
            if ((entry.announced & 2) != 0) {
                Note(Extra::EpochStored); // (an exact store under a write epoch's mark)
            }
            Take(entry, RamView, seq, false);
            entry.settled = seq; // (what was staged before stays owed: `owed` is not touched)
        }, seq);
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

bool Announced(u64 begin, u64 end, bool epoch) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return false;
    }
    const u8 bit = epoch ? 2 : 1;
    bool marked = false;
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) {
            if (!entry.blocked && entry.writer.kind != Kind::Ram && !entry.Holds(RamView)) {
                if (epoch && (entry.announced & bit) == 0) {
                    // (pages that "trapped while unsettled" would keep protected)
                    constexpr u64 PageMask = 0xfff;
                    Note(Extra::EpochPages,
                         (((entry.end + PageMask) & ~PageMask) - (entry.begin & ~PageMask)) >> 12);
                }
                marked |= (entry.announced & bit) == 0;
                entry.announced |= bit;
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
    return marked;
}

void Unannounced(u64 begin, u64 end) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        // (a store's mark only: a write epoch over the same bytes is not resolved by it)
        ForPieces(begin, end, [&](Entry& entry) { entry.announced &= static_cast<u8>(~1U); });
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

namespace {
/// An entry `view` (an image: `image`) wrote, or a constant that image holds.
bool WroteIt(const Entry& entry, Kind view, u64 image) noexcept {
    if (entry.blocked) {
        return false;
    }
    if (view == Kind::BufCopy) {
        return entry.writer.kind == Kind::BufCopy ||
               (entry.writer.kind == Kind::Const && entry.r1_filled);
    }
    const View holder = View::Of(Kind::Image, image);
    return entry.writer == holder || (entry.writer.kind == Kind::Const && entry.Holds(holder));
}

/// The snapshot `snapshot` is no longer owed by the entry.
void PruneOwed(Entry& entry, u64 snapshot) noexcept {
    u8 kept = 0;
    for (u8 i = 0; i < entry.owed_count; ++i) {
        if (entry.owed[i] != snapshot) {
            entry.owed[kept++] = entry.owed[i];
        }
    }
    std::fill(entry.owed.begin() + kept, entry.owed.end(), u64{0});
    entry.owed_count = kept;
}
} // Anonymous namespace

void Filled(u64 begin, u64 end, u32 pattern) noexcept {
    if (!on || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) {
            if (!entry.blocked && entry.writer.kind == Kind::Const && entry.writer.id == pattern) {
                entry.r1_filled = true;
                Hold(entry, BufView); // an actual fill also promotes a predicted replica
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void Staged(Kind view, u64 image, u64 begin, u64 end, u64 version, u64 snapshot) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        bool met = false;
        ForPieces(begin, end, [&](Entry& entry) {
            met = true;
            if (!WroteIt(entry, view, image) || entry.seq > version ||
                entry.settled >= entry.seq) {
                return;
            }
            if (entry.owed_count == entry.owed.size()) {
                Dropped(Drop::Owed);
                return;
            }
            entry.owed[entry.owed_count++] = snapshot;
        });
        if (met) {
            Note(Extra::StagedMet);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void Landed(Kind view, u64 image, u64 begin, u64 end, u64 version, u64 snapshot) noexcept {
    if (!on || end <= begin) {
        return;
    }
    if (!selftest_running) {
        Note(view == Kind::Image ? Extra::LandImage : Extra::LandBuffer);
    }
    if (!Near(begin, end)) {
        if (!selftest_running) {
            Note(view == Kind::Image ? Extra::LandImageNoEntry : Extra::LandBufferNoEntry);
        }
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        bool met = false;
        ForPieces(begin, end, [&](Entry& entry) {
            met = true;
            if (snapshot != 0) {
                PruneOwed(entry, snapshot); // (its own snapshot, whoever the writer is now)
            }
            if (!WroteIt(entry, view, image) || entry.seq > version) {
                // (another view's snapshot, or written again after it: guest memory got an
                // older version). Counted: what a landing filtered by its entry would keep
                // out of guest memory (2C-c, ruling 5)
                if (entry.seq > version && !selftest_running) {
                    Note(entry.writer.kind == Kind::Ram ? Extra::LandOverNewerRam
                                                        : Extra::LandOverNewerGpu);
                    static u32 logged = 0;
                    if (logged < 40) {
                        ++logged;
                        LOG_INFO(HW_GPU,
                                 "EDEN_NX2_COH_DIR landing over newer content: {} {:#x} version "
                                 "{} snapshot {} over [{:#x}, {:#x}) of the landing [{:#x}, "
                                 "{:#x}); the entry: writer {}:{:#x} seq {}{} settled {}",
                                 KindNames[static_cast<size_t>(view)], image, version, snapshot,
                                 entry.begin, entry.end, begin, end,
                                 KindNames[static_cast<size_t>(entry.writer.kind)],
                                 entry.writer.Handle(), entry.seq, entry.may ? " may" : "",
                                 entry.settled);
                    }
                }
                return;
            }
            entry.settled = entry.seq;
            Hold(entry, RamView);
            if (view == Kind::BufCopy) {
                const View landed = entry.writer;
                entry.DropReplica(landed);
                entry.writer = RamView; // (guest memory holds it now; the copy is tracked by
                                        // the buffer cache's own marks again)
            }
        });
        if (met) {
            Note(Extra::LandingsMet);
        } else if (!selftest_running) {
            Note(view == Kind::Image ? Extra::LandImageNoEntry : Extra::LandBufferNoEntry);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void Retired(u64 begin, u64 end, u64 snapshot) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) { PruneOwed(entry, snapshot); });
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

std::atomic<u64> refresh_image{}, refresh_buffer{}, refresh_equal{};
void Uploaded(View view, u64 begin, u64 end, bool equal) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        bool met = false;
        ForPieces(begin, end, [&](Entry& entry) {
            met = true;
            if (entry.Holds(RamView)) {
                Hold(entry, view); // (it took the entry's content)
                return;
            }
            // A proven equal comparison leaves the actual writer intact. No copy,
            // no credit for a RAM write and no abandonment of its outstanding data.
            if (equal) {
                if (Diagnostics && !selftest_running) refresh_equal += entry.end - entry.begin;
                return;
            }
            // It took an older version
            if (entry.writer == view) {
                if (settle && (entry.owed_count || entry.replica_count > 1)) {
                    entry.DropReplica(view);
                    if (entry.replica_count) {
                        entry.writer = entry.replicas[0];
                    }
                    return;
                }
                if (Diagnostics && !selftest_running) {
                    auto& bytes = view.kind == Kind::Image ? refresh_image : refresh_buffer;
                    if (bytes.fetch_add(entry.end - entry.begin) < 64)
                        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR refresh {} [{:#x},{:#x}) seq={} may={}",
                                 KindNames[static_cast<size_t>(view.kind)], entry.begin, entry.end,
                                 entry.seq, entry.may);
                }
                Abandon(Nx2Perf::Counter::CohDirAbRefresh, entry);
                if (settle) {
                    Discard(entry);
                    entry.DropReplica(view);
                    entry.writer = UnknownView;
                    entry.blocked = true;
                    return;
                }
                const u64 settled = entry.settled;
                Take(entry, RamView, settled, false);
                Hold(entry, view);
            } else {
                entry.DropReplica(view);
            }
        });
        if (met) {
            Note(Extra::UploadsMet);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void ViewGone(View view, u64 begin, u64 end, Gone why) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) {
            if (view.kind == Kind::BufCopy) {
                entry.r1_filled = false;
            }
            if (!entry.Holds(view)) {
                return;
            }
            // The download and not the recycled cache slot now owns the source.
            if (settle && entry.writer == view && entry.owed_count != 0 && entry.settled < entry.seq) {
                return;
            }
            entry.DropReplica(view);
            if (!(entry.writer == view)) {
                return;
            }
            if (entry.replica_count == 0) {
                // Nobody else holds what it wrote
                if (entry.settled < entry.seq) {
                    if (settle && why != Gone::Unmapped) {
                        // The live view has already been removed and the buffer history is
                        // voided by FeedBufferDead. Unlike a forced exit there is no stamp
                        // left which could re-seed this writer.
                        Discard(entry);
                        RevokeTickets(entry.begin, entry.end, false, true);
                    }
                    Abandon(why == Gone::Unmapped    ? Nx2Perf::Counter::CohDirAbUnmap
                            : why == Gone::Converted ? Nx2Perf::Counter::CohDirAbJoin
                                                     : Nx2Perf::Counter::CohDirAbDelete,
                            entry);
                }
                entry.writer = View{}; // (removed)
            } else {
                entry.writer = entry.replicas[0]; // (the content lives on in a replica)
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

namespace {
/// A judgement that counts as a disagreement (coh_dir_disagree).
constexpr bool Disagrees(Compared outcome) noexcept {
    return outcome == Compared::DisagreeKind || outcome == Compared::DisagreeWriter ||
           outcome == Compared::DisagreeHolder || outcome == Compared::DisagreeSettled ||
           outcome == Compared::Announced || outcome == Compared::Unordered ||
           outcome == Compared::Unjudged || outcome == Compared::SuppressedStore ||
           outcome == Compared::SuppressedUnordered;
}

// The hand-overs that changed an entry (or would have: the fault class skipped them), each
// held against the reads through its successor that the census's worker replays later
// (NoteSuccessorRead): is every one of them followed by a judged read, and what does the
// comparison make of a skipped one?
struct HandoverWatch {
    u64 from = 0;
    u64 to = 0;
    u64 begin = 0; ///< the bytes whose entries it changed
    u64 end = 0;
    bool whole = false;
    bool faulted = false;
    u32 reads = 0;     ///< cells read through the successor over the bytes, after it
    u32 judged = 0;    ///< ... judgements of such reads
    u32 disagreed = 0; ///< ... as a miss or a disagreement
    u8 first = 0xff;   ///< the first judgement (Compared)
};
std::mutex watch_mutex; // (a leaf)
std::vector<HandoverWatch> handover_watch;
constexpr size_t HandoverWatchCap = 512;
std::atomic<u32> handover_watched{0}; // (handover_watch.size(), for the captures)
} // Anonymous namespace

void HandedOver(u64 from, u64 to, u64 begin, u64 end, bool whole,
                bool from_stays) noexcept {
    if (!on || end <= begin) {
        return;
    }
    if (!Near(begin, end)) {
        // (handover_no_source counts the copies inside the hull of all entries, which is as
        // wide as the entries lie apart: with handover_far the two add up to the copies)
        Note(Extra::HandoverFar);
        return;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        const View source = View::Of(Kind::Image, from);
        const View successor = View::Of(Kind::Image, to);
        // What the copy does to one entry. False: nothing (the source does not hold it, or
        // a holder's partial copy, which proves nothing for the successor)
        const auto apply = [&](Entry& entry, bool trial) {
            if (!entry.Holds(source)) {
                return false;
            }
            if (!whole && !(entry.writer == source)) {
                return false;
            }
            if (!whole) {
                // The copy may not cover these bytes: the successor may hold them. It is the
                // writer from here, as a "may", at the same number; the source keeps its place
                entry.writer = successor;
                entry.may = true;
            }
            if (!entry.AddReplica(successor) && !trial) {
                Dropped(Drop::Replicas);
            }
            if (!from_stays) {
                entry.DropReplica(source);
                if (entry.writer == source) {
                    entry.writer = successor;
                }
            }
            return true;
        };
        if constexpr (Diagnostics) {
            // What the event would change, before anything is applied: a copy whose source holds
            // no entry there, or whose successor holds it already, is no hand-over (and no event
            // of the fault class)
            bool held = false;
            u64 lo = ~u64{0};
            u64 hi = 0;
            Iter it = dir_entries.upper_bound(begin);
            if (it != dir_entries.begin() && std::prev(it)->second.end > begin) {
                --it;
            }
            for (; it != dir_entries.end() && it->second.begin < end; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
                Scalar::Materialize(it->second);
#endif
                Entry after = it->second;
                held |= after.Holds(source);
                if (apply(after, true) && !after.SameAs(it->second)) {
                    lo = (std::min)(lo, (std::max)(begin, it->second.begin));
                    hi = (std::max)(hi, (std::min)(end, it->second.end));
                }
            }
            if (lo >= hi) {
                Note(held ? Extra::HandoverNoChange : Extra::HandoverNoSource);
                return;
            }
            Note(Extra::HandoverEffective);
            const bool faulted = FaultHit(Fault::HandOver);
            if (faulted) {
                Note(Extra::HandoverFaulted);
            }
            if (!selftest_running) {
                std::scoped_lock watch_lock{watch_mutex};
                if (handover_watch.size() < HandoverWatchCap) {
                    handover_watch.push_back({from, to, lo, hi, whole, faulted});
                    handover_watched.store(static_cast<u32>(handover_watch.size()),
                                           std::memory_order_release);
                } else {
                    Note(Extra::HandoverUnwatched);
                }
            }
            if (faulted) {
                return; // (injected: the copy hands nothing over)
            }
        } else if (selftest_running && FaultHit(Fault::HandOver)) {
            return;
        }
        ForPieces(begin, end, [&](Entry& entry) {
            if (apply(entry, false)) {
                Tally(Nx2Perf::Counter::CohDirHandover);
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

u64 DirectTouched(u64 begin, u64 end, bool write) noexcept {
    if (!on || end <= begin || !Near(begin, end)) {
        return 0;
    }
    std::array<Entry, 8> pieces;
    const u32 count = Collect(begin, end, pieces.data(), static_cast<u32>(pieces.size()));
    u64 bytes = 0;
    for (u32 i = 0; i < count; ++i) {
        bytes += pieces[i].end - pieces[i].begin;
    }
    if (bytes != 0) {
        Tally(write ? Nx2Perf::Counter::CohDirDirectWrite
                           : Nx2Perf::Counter::CohDirDirectRead);
    }
    return bytes;
}

Need Used(View view, u64 begin, u64 end) noexcept {
    Need need;
    if (!on || end <= begin || !Near(begin, end)) {
        return need;
    }
    try {
        std::scoped_lock lock{dir_mutex};
        ForPieces(begin, end, [&](Entry& entry) {
            if (entry.blocked || entry.Holds(view) || entry.announced || entry.unordered) {
                return; // (guest memory may be newer, or the writer is not known: no prediction)
            }
            const u64 bytes = entry.end - entry.begin;
            // (R1 is live: its fill really runs when the buffer copy is bound. The transfers
            // are predicted only: the view is a holder by prediction)
            bool by_prediction = true;
            if (view.kind == Kind::BufCopy && entry.writer.kind == Kind::Const) {
                need.fill += bytes;
                by_prediction = !Coh::r1_on;
                Predict(Nx2Perf::Counter::CohDirPredFill, entry, view, "read");
            } else if (view.kind == Kind::BufCopy && entry.writer.kind == Kind::Image) {
                need.r3 += bytes;
                Predict(Nx2Perf::Counter::CohDirPredR3, entry, view, "read");
            } else if (view.kind == Kind::Image && entry.writer.kind == Kind::BufCopy) {
                need.r2 += bytes;
                Predict(Nx2Perf::Counter::CohDirPredR2, entry, view, "read");
            } else {
                return; // (guest memory's bytes, or a pair no repair serves: as today)
            }
            if (!entry.AddReplica(view, by_prediction)) {
                Dropped(Drop::Replicas);
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
    return need;
}

// ---- The feed

namespace {
using ProofRuns = std::pmr::vector<std::pair<u64, u64>>;

template <class Fn>
void VisitRuns(const ProofRuns& points, u64 lo, u64 hi, Fn fn) {
    auto next = std::ranges::upper_bound(points, lo, {}, &ProofRuns::value_type::first);
    while (lo < hi) {
        const u64 stop = next == points.end() ? hi : (std::min)(hi, next->first);
        fn(lo, stop, std::prev(next)->second);
        lo = stop;
        if (next != points.end()) ++next;
    }
}

#ifdef NX2_COH_LAZY_JOINS
struct JoinProof;
struct JoinRecipe {
    std::shared_ptr<const JoinProof> prior, source;
    ImageInfo info;
    boost::container::small_vector<ImageCopy, 1> copies;
    u64 base, limit, birth, settled, from, before, first;
    size_t work;
    s32 trim;
    bool blocks, partial;
    template <class Fn>
    void Visit(u64 lo, u64 hi, Fn fn) const;
};
struct JoinProof {
    ProofRuns flat{&index_memory};
    std::optional<JoinRecipe> recipe;
    void Project(u64 lo, u64 hi, ProofRuns& out) const;
};
auto NewJoinProof() {
    return std::allocate_shared<JoinProof>(std::pmr::polymorphic_allocator<JoinProof>{&index_memory});
}
#endif

struct ViewRec;
void Supersede(ViewRec& rec, u64 lo, u64 hi) noexcept;
struct ViewRec {
    u64 end = 0;
    u64 handle = 0;
    ImageSlot slot{};
    u64 superseded_stamp{};
    bool invalidated{};
#ifdef NX2_COH_MEASURE
    // Previous accepted bounds for this incarnation; a repeat does not imply no intervening cut.
    u64 measured_begin{}, measured_end{}, measured_stamp{};
#endif
    bool joining{}; // predecessor has handed interest to this not-yet-registered image
    // Unlike the compact union below, these cuts retain ordering through a delayed
    // image apply. Whole CPU writes dominate older cuts; repeated cuts coalesce.
    std::pmr::vector<Slot> cuts{&index_memory};
    // Per-byte versions inherited by copies. A plain accepted write needs no map.
    // A nonempty map partitions the image, including holes (stamp zero).
    using Proof = ProofRuns;
#ifdef NX2_COH_LAZY_JOINS
    // Null is the ordinary whole-image case. Snapshot roots are immutable once shared;
    // an eager overlay takes a private partition before changing any points.
    std::shared_ptr<JoinProof> proof;
    bool HasProof() const { return proof && (proof->recipe || !proof->flat.empty()); }
    u64 FirstStamp() const {
        if (!HasProof()) return slot.stamp.load();
        return proof->recipe ? proof->recipe->first : proof->flat.front().second;
    }
    size_t Work() const { return proof && proof->recipe ? proof->recipe->work : 0; }
    Proof& Writable(u64 begin) {
        if (!proof) {
            proof = NewJoinProof();
        } else if (proof->recipe || proof.use_count() != 1) {
            auto next = NewJoinProof();
            if (HasProof()) proof->Project(begin, end, next->flat);
            proof = std::move(next);
        }
        return proof->flat;
    }
#else
    Proof proof{&index_memory};
    bool HasProof() const { return !proof.empty(); }
    Proof& Writable(u64) { return proof; }
#endif
    COH_M(Signal::Proofs proof_sources;)
    template <class Fn>
    void Pieces(u64 lo, u64 hi, Fn fn) const {
        if (hi <= lo) return;
        if (!HasProof()) return fn(lo, hi, slot.stamp.load());
#ifdef NX2_COH_LAZY_JOINS
        if (proof->recipe) {
            Proof clipped{&index_memory};
            proof->Project(lo, hi, clipped);
            return VisitRuns(clipped, lo, hi, fn);
        }
        VisitRuns(proof->flat, lo, hi, fn);
#else
        VisitRuns(proof, lo, hi, fn);
#endif
    }
    void ApplyCut(const Slot& cut) {
        Pieces(cut.begin, cut.limit, [&](u64 lo, u64 hi, u64 stamp) {
            if (cut.seq > (stamp >> 1)) Supersede(*this, lo, hi);
        });
    }
    void CutAt(u64 lo, u64 hi, u64 seq, bool overlay = false) {
        if (hi <= lo || (!overlay && !HasProof() && seq <= (slot.stamp.load() >> 1))) return;
        if (!cuts.empty() && cuts.back().begin == lo && cuts.back().limit == hi) {
            cuts.back().seq = (std::max)(seq, cuts.back().seq);
        } else {
            cuts.push_back({seq, lo, hi, false, true, Kind::Ram});
        }
        COH_M(if (!overlay) proof_sources.Read(lo,hi,4);)
        if (!overlay) { // FeedCopy replays cuts after committing its overlay
#ifdef NX2_COH_LAZY_JOINS
            // Later CPU stores probe the same partition. Fold it once, leaving any
            // borrowed snapshot immutable; a clipped first cut is not the view origin.
            if (Work()) Writable(slot.begin);
#endif
            ApplyCut(cuts.back());
        }
    }
    void RefreshCuts() {
        const u64 stamp = slot.stamp.load(std::memory_order_seq_cst);
        if (stamp == superseded_stamp) return;
        superseded_stamp = stamp;
        COH_M(proof_sources.runs.clear();)
        // A new accepted write replaces this view's proof, not another view's frozen input.
#ifdef NX2_COH_LAZY_JOINS
        if (proof) proof.reset();
#else
        proof.clear();
#endif
        superseded.clear();
        superseded_unknown = cpu_whole = false;
        std::erase_if(cuts, [stamp](const Slot& cut) { return cut.seq <= (stamp >> 1); });
        for (const auto& cut : cuts) Supersede(*this, cut.begin, cut.limit);
    }
    /// An image: the number up to which its bytes are known to be in guest memory or
    /// superseded there as a whole (a store over all of it). A stamp at or below it is "no
    /// data guest memory lacks".
    u64 settled = 0;
    /// An image: a copy that converts or resolves carried its bytes into a successor
    bool converted = false;
    /// An image: the parts of it CPU stores took since its last write (stores newer than its
    /// stamp; a newer write of the image drops them, as it takes an entry of guest memory's).
    /// Kept here, not only in the log's ring, so a later link does not give them back.
    std::pmr::vector<std::pair<u64, u64>> superseded{&index_memory};
    /// Allocation failed: no new claim from this stamp
    bool superseded_unknown = false;
    u64 birth = 0; ///< a handle can be recycled while an older snapshot is queued
    bool cpu_whole = false;
};

// Merge changes in copy order with the old partition. A partial write retains
// the old value in every intervening hole. Overlaps and backwards slices start
// a new pass over the result so equal versions still obey last-copy order.
struct ProofOverlay {
    ViewRec::Proof& points;
    const u64 base, end, scalar;
    COH_M(ViewRec& dst;)
    ProofOverlay(ViewRec& rec, u64 begin)
        : points{rec.Writable(begin)}, base{begin}, end{rec.end}, scalar{rec.slot.stamp.load()}
          COH_M(, dst{rec}) {}
#ifdef NX2_COH_LAZY_JOINS
    ProofOverlay(ProofRuns& runs, u64 begin, u64 limit)
        : points{runs}, base{begin}, end{limit}, scalar{} {}
#endif
    u64 at{base};
    size_t cursor{};
    ViewRec::Proof next{&index_memory};
    COH_M(Signal::Recipe recipe{};)

    void Through(u64 limit, u64 stamp = 0, u64 version = 0, bool replace = false) {
        while (at < limit) {
            const auto& old = points;
            while (cursor + 1 < old.size() && old[cursor + 1].first <= at) ++cursor;
            const u64 previous = old.empty() ? scalar : old[cursor].second;
            const u64 value = replace && (previous >> 1) <= version ? stamp : previous;
            if (next.empty() || next.back().second != value) next.emplace_back(at, value);
            COH_M(const u64 lo = at;)
            at = cursor + 1 < old.size() ? (std::min)(limit, old[cursor + 1].first) : limit;
            COH_M(recipe.Step(dst.proof_sources,lo,at,replace && (previous >> 1) <= version,value);)
        }
    }
    void Finish() {
        if (next.empty()) return;
        Through(end);
        COH_M(recipe.Commit(dst.proof_sources);)
        points.swap(next);
        next.clear();
        cursor = 0;
        at = base;
    }
    void Inherit(u64 lo, u64 hi, u64 stamp, u64 version) {
        if (hi <= lo) return;
        if (lo < at) Finish();
        Through(lo);
        Through(hi, stamp, version, true);
    }
};

#ifdef NX2_COH_LAZY_JOINS
#include "video_core/nx2_coh_recipe.inc"
#endif

/// The live views of one kind by address. They may overlap (aliases; a buffer and the ones it
/// is about to join).
struct ViewTable;
extern ViewTable view_images, view_buffers;
struct ViewTable {
    using Map = std::pmr::multimap<u64, ViewRec>;
    Map by_begin{&index_memory};
    u64 next_birth = 0;
    std::pmr::unordered_map<u64, Map::iterator> by_handle{&index_memory};
    u64 max_size = 0;

    bool Erase(u64 handle, u64* begin = nullptr, u64* end = nullptr) {
        const auto it = by_handle.find(handle);
        if (it == by_handle.end()) {
            return false;
        }
        if (begin != nullptr) {
            *begin = it->second->first;
            *end = it->second->second.end;
        }
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Detach(it->second->second.slot.links);
#endif
        COH_M(Signal::Detach({this == &view_images ? Signal::Type::Image : Signal::Type::Buffer,
                              it->second->second.birth});)
        by_begin.erase(it->second);
        by_handle.erase(it);
        return true;
    }
    ViewRec& Insert(u64 handle, u64 begin, u64 end, u64 stamp) {
        Erase(handle);
        auto it = by_begin.emplace(std::piecewise_construct, std::forward_as_tuple(begin), std::tuple<>{});
        try {
            by_handle.emplace(handle, it);
        } catch (...) {
            by_begin.erase(it);
            throw;
        }
        auto& rec = it->second;
        rec.end = end;
        rec.handle = handle;
        rec.slot.stamp.store(stamp);
        rec.birth = ++next_birth;
        rec.slot.birth = rec.birth;
#ifndef NX2_COH_LEGACY_IMAGES
        const bool image = this == &view_images;
        rec.slot.begin = begin;
        rec.slot.end = end;
        if (image || ImageNear(begin, end))
            rec.slot.links = Scalar::Attach(image ? Scalar::Type::Image : Scalar::Type::Buffer,
                                            begin, end, rec.birth, image ? &rec.slot : nullptr);
        if (image) view_buffers.ForOverlap(begin, end, [](u64 lo, ViewRec& buffer) {
            if (!buffer.slot.links)
                buffer.slot.links = Scalar::Attach(Scalar::Type::Buffer, lo, buffer.end, buffer.birth);
        });
#endif
        COH_M(Signal::Attach({this == &view_images ? Signal::Type::Image : Signal::Type::Buffer,
                              rec.birth},begin,end,handle,stamp);)
        max_size = (std::max)(max_size, end - begin);
        return rec;
    }
    template <typename Fn>
    void ForOverlap(u64 begin, u64 end, Fn&& fn) {
        for (auto it = by_begin.lower_bound(begin > max_size ? begin - max_size : 0);
             it != by_begin.end() && it->first < end; ++it) {
            if (it->second.end > begin) {
                fn(it->first, it->second);
            }
        }
    }
};

/// An overlap of a live view with a range, clipped to it, with the view's own extent.
struct Overlap {
    u64 begin = 0;
    u64 end = 0;
    u64 handle = 0;
    u64 stamp = 0;
    u64 settled = 0;
    u64 extent_begin = 0;
    u64 extent_end = 0;
    bool written = false; ///< a buffer-copy write was ever fed over one of its 64 KiB granules
};


std::mutex view_mutex; // only scalar membership nests below this view lock
ViewTable view_images;
ViewTable view_buffers;
std::pmr::unordered_map<u64, u64> view_alias{&index_memory}; // an image's second host image -> the registered one
std::pmr::unordered_set<u64> view_untracked{&index_memory};  // images that are not one device range (not fed)
#ifdef NX2_COH_LEGACY_REACH
std::array<std::atomic<u64>, Granules / 64> written_words{};
#else
auto& written_words = Lease::written;
#endif
/// Moves with every published guest store. A seed is formed without a lock: one formed under
/// an older generation may have missed a store over its bytes, and is formed again. The
/// stores are kept by range: the ones between their start and their end (in flight: the
/// generation moves at the end), and the last ones by the generation each made.
#ifdef NX2_COH_LEGACY_REACH
std::atomic<u64> store_gen{0};
#else
auto& store_gen = Lease::store_generation;
#endif
struct StoreRange {
    u64 begin = 0;
    u64 end = 0;
};
std::mutex store_mutex; // (a leaf)
constexpr size_t StoreRecent = 64;
std::array<StoreRange, StoreRecent> store_recent{}; // [g % StoreRecent]: made generation g + 1
std::array<StoreRange, 8> store_flying{};
u32 store_flying_count = 0;
u32 store_flying_unnamed = 0; // (more in flight than are kept: they count over every range)

/// A publication over [begin, end) starts. Returns whether its range is kept.
bool StoreStarts(u64 begin, u64 end) noexcept {
    std::scoped_lock lock{store_mutex};
    if (store_flying_count == store_flying.size()) {
        ++store_flying_unnamed;
        return false;
    }
    store_flying[store_flying_count++] = {begin, end};
    return true;
}

/// ... its entry change is done: the generation moves.
void StoreEnds(u64 begin, u64 end, bool named) noexcept {
    std::scoped_lock lock{store_mutex};
    if (!named) {
        --store_flying_unnamed;
    } else {
        for (u32 i = 0; i < store_flying_count; ++i) {
            if (store_flying[i].begin == begin && store_flying[i].end == end) {
                store_flying[i] = store_flying[--store_flying_count];
                break;
            }
        }
    }
    const u64 gen = store_gen.load(std::memory_order_relaxed);
    store_recent[gen % StoreRecent] = {begin, end};
    store_gen.store(gen + 1, std::memory_order_release);
}

/// The stores over [begin, end) since generation `gen` was read. A store counts where it
/// meets the range's granules (it clears the written granules it covers, and what it takes
/// of an image or of the log lies inside its own range). Flying: one is being published
/// there (its verdict comes after it). Moved: one was published there, or more were
/// published since than are kept.
Stores StoresOver(u64 gen, u64 begin, u64 end) noexcept {
    constexpr u64 GranuleMask = (u64{1} << GranuleBits) - 1;
    const u64 lo = begin & ~GranuleMask;
    const u64 hi = (end + GranuleMask) & ~GranuleMask;
    std::scoped_lock lock{store_mutex};
    if (store_flying_unnamed != 0) {
        return Stores::Flying;
    }
    for (u32 i = 0; i < store_flying_count; ++i) {
        if (store_flying[i].begin < hi && lo < store_flying[i].end) {
            return Stores::Flying;
        }
    }
    const u64 now = store_gen.load(std::memory_order_relaxed);
    if (now - gen > StoreRecent) {
        return Stores::Moved;
    }
    for (u64 g = gen; g < now; ++g) {
        const StoreRange& store = store_recent[g % StoreRecent];
        if (store.begin < hi && lo < store.end) {
            return Stores::Moved;
        }
    }
    return Stores::Quiet;
}

/// A staged snapshot: the bytes and the number every write up to which is in it.
struct StagedRange {
    u64 begin = 0;
    u64 end = 0;
    u64 version = 0;
    u64 image = 0; ///< the image it was taken from (0: the buffer copy, or an image not fed)
    u64 snapshot = 0; ///< its id (Entry::owed)
    u64 recorded = 0;
};
/// Per view kind (0 the images, 1 the buffer copies): the batch being collected and the queued
/// ones, oldest first (the caches' own queues, mirrored). Under view_mutex.
std::array<std::vector<StagedRange>, 2> stage_open;
std::array<std::deque<std::vector<StagedRange>>, 2> stage_queue;
/// The cache is landing its oldest batch (between FeedStagePop and FeedStageRetire)
std::array<bool, 2> stage_popping{};
std::atomic<u64> stage_next_id{0};

constexpr size_t StageIndex(Kind view) noexcept {
    return view == Kind::Image ? 0 : 1;
}

// The device memory's page walk (set once, before anything is fed)
const u8* (*host_pointer)(void*, u64) = nullptr;
void* host_context = nullptr;

/// Under view_mutex: a live image comes (+1) or goes (-1) over [begin, end).
void CountImage(u64 begin, u64 end, int by) {
    Interest(begin, end, by);
    for (u64 g = begin >> 16; g < Granules && g <= (end - 1) >> 16; ++g)
#ifdef NX2_COH_LEGACY_REACH
        interest[g].images.fetch_add(by);
#else
        Lease::watch[g].images.fetch_add(by);
#endif
}
bool ImageNear(u64 begin, u64 end) {
    if (begin >= end) return false;
    for (u64 g = begin >> 16; g < Granules && g <= (end - 1) >> 16; ++g)
#ifdef NX2_COH_LEGACY_REACH
        if (interest[g].images.load()) return true;
#else
        if (Lease::watch[g].images.load()) return true;
#endif
    return false;
}
void ClearWritten(u64 begin, u64 end) {
    for (u64 g = (begin + 65535) >> 16; g < (end >> 16) && g < Granules; ++g)
        written_words[g >> 6].fetch_and(~(u64{1} << (g & 63)));
}
bool GranulesWritten(u64 begin, u64 end) {
    if (begin >= end) return false;
    for (u64 g = begin >> 16; g <= (end - 1) >> 16 && g < Granules; ++g)
        if (written_words[g >> 6].load() & (u64{1} << (g & 63))) return true;
    return false;
}

/// Under view_mutex: the live views of `table` over [begin, end).
std::vector<Overlap> Overlaps(ViewTable& table, u64 begin, u64 end) {
    std::vector<Overlap> out;
    table.ForOverlap(begin, end, [&](u64 view_begin, ViewRec& rec) {
        if (rec.slot.coverage_only) return;
        LinkSlot(rec.slot);
        Overlap overlap;
        overlap.begin = (std::max)(begin, view_begin);
        overlap.end = (std::min)(end, rec.end);
        overlap.handle = rec.handle;
        overlap.stamp = rec.slot.stamp.load();
        overlap.settled = rec.settled;
        overlap.extent_begin = view_begin;
        overlap.extent_end = rec.end;
        overlap.written = GranulesWritten(overlap.begin, overlap.end);
        out.push_back(overlap);
    });
    return out;
}

/// An image and a buffer copy meet over [begin, end) (no lock held): who holds bytes guest
/// memory lacks there, piece by piece (the range is cut at the edges of the log's records, so
/// one small logged write does not claim the whole overlap). Per piece: one side only: it is
/// the owner, whatever its class; both: the order rule; a void newer than the image's stamp:
/// guest memory took the bytes; neither: no entry. `settled`: the image's bytes up to that
/// number are in guest memory. `superseded`: the parts of the image CPU stores took since its
/// last write (never the image's); `superseded_unknown`: more than were kept: the image owns
/// nothing that can be named (counted as unknown). A verdict without an entry is counted
/// where the link forms, not again by every read. `gen`: the store generation the caller read
/// before it looked at the image's record; false: a store was published meanwhile, the link
/// must be judged again.
bool Link(u64 image, u64 stamp, u64 settled, u64 begin, u64 end, u64 extent_begin,
          u64 extent_end, bool written, SeedAt at,
          std::span<const std::pair<u64, u64>> superseded = {},
          bool superseded_unknown = false, const u64* gen = nullptr) noexcept {
    const u64 image_seq = (stamp >> 1) > settled ? stamp >> 1 : 0;
    const bool image_may = (stamp & 1) != 0;
    const View image_view = View::Of(Kind::Image, image);

    const auto undecided = [&](Nx2Perf::Counter verdict) {
        if (at != SeedAt::Read) {
            Tally(verdict);
        }
    };
    LogPieces pieces;
    try {
        pieces.Read(begin, end);
    } catch (...) {
        Dropped(Drop::Exception);
        return true;
    }
    bool current = true;
    const u64 floor = LogFloor();
    for (const LogPiece& piece : pieces) {
        const LogAnswer& newest = piece.newest;
        const auto seed = [&](View owner, u64 seq, bool may, u64 lo, u64 hi) {
            current = current && SeedChecked(owner, lo, hi, seq, may, extent_begin, extent_end,
                                             at, gen);
        };
        // The image as owner: of the piece less what CPU stores took since its write
        const auto seed_image = [&] {
            if (superseded_unknown) {
                undecided(Nx2Perf::Counter::CohDirUnknown);
                return;
            }
            u64 at_byte = piece.begin;
            for (const auto& [lo, hi] : superseded) { // (sorted, apart)
                if (hi <= at_byte || lo >= piece.end) {
                    continue;
                }
                if (lo > at_byte) {
                    seed(image_view, image_seq, image_may, at_byte, lo);
                }
                at_byte = (std::max)(at_byte, hi);
            }
            if (at_byte < piece.end) {
                seed(image_view, image_seq, image_may, at_byte, piece.end);
            }
        };
        if (newest.seq == 0) {
            // No record: the buffer side has nothing newer than the floor
            const bool maybe_older = floor != 0 && written;
            if (image_seq == 0) {
                if (maybe_older) {
                    undecided(Nx2Perf::Counter::CohDirUnknown);
                }
            } else if (image_seq > floor || !maybe_older) {
                seed_image();
            } else {
                undecided(Nx2Perf::Counter::CohDirUnknown);
            }
        } else if (newest.voided) {
            // Guest memory took the bytes at that number (kind Ram): the image has them only
            // if it wrote later. Or the buffer side lost its history (the copy is gone, the
            // range was unmapped): that side holds nothing, the image's bytes stand
            if ((newest.kind == Kind::Ram || newest.may) ? image_seq > newest.seq : image_seq != 0) {
                seed_image();
            }
        } else if (image_seq == 0) {
            seed(View{newest.kind, 0, 0}, newest.seq, newest.may, piece.begin, piece.end);
        } else if (image_seq == newest.seq) {
            undecided(Nx2Perf::Counter::CohDirTie); // (one operation wrote both)
        } else if (image_seq > newest.seq) {
            if (image_may) {
                undecided(Nx2Perf::Counter::CohDirTie);
            } else {
                seed_image();
            }
        } else if (newest.may) {
            undecided(Nx2Perf::Counter::CohDirTie);
        } else {
            seed(View{newest.kind, 0, 0}, newest.seq, false, piece.begin, piece.end);
        }
        if (!current) {
            return false;
        }
    }
    return true;
}

/// Under view_mutex: the registered image a host image handle names (0: none the feed knows).
u64 Registered(u64 handle) {
    if (auto it = view_images.by_handle.find(handle); it != view_images.by_handle.end()) {
        return it->second->second.slot.coverage_only ? 0 : handle;
    }
    const auto alias = view_alias.find(handle);
    return alias != view_alias.end() && view_images.by_handle.contains(alias->second) &&
                   !view_images.by_handle.at(alias->second)->second.slot.coverage_only
               ? alias->second
               : 0;
}

/// The link of the live image `image` with the buffer copy over [begin, end), judged on the
/// image's record as it is now; judged again when a guest store is published meanwhile.
void LinkLive(u64 image, u64 begin, u64 end, SeedAt at) noexcept {
    u32 waits = 0;
    for (u32 attempt = 0; attempt < 16;) {
        const u64 gen = store_gen.load(std::memory_order_acquire);
        if (waits < 4096 && StoresOver(gen, begin, end) == Stores::Flying) {
            // (a publication over these bytes is short: the verdict comes after it. A wait
            // is no attempt)
            ++waits;
            std::this_thread::yield();
            continue;
        }
        ViewRec rec;
        u64 image_begin = 0;
        bool written = false;
        try {
            std::scoped_lock lock{view_mutex};
            const auto it = view_images.by_handle.find(image);
            if (it == view_images.by_handle.end()) {
                return;
            }
            image_begin = it->second->first;
            // Copy only the runs that can affect this link, not the whole fragmented image.
            ViewRec& src = it->second->second;
            LinkSlot(src.slot);
            src.RefreshCuts();
            rec.end = src.end;
            rec.slot.stamp.store(src.slot.stamp.load());
            rec.settled = src.settled;
            if (src.HasProof()) {
                COH_M(src.proof_sources.Read(begin,end,1);)
                auto& pieces = rec.Writable(begin);
                src.Pieces(begin, end, [&](u64 lo, u64, u64 stamp) { pieces.emplace_back(lo, stamp); });
            }
            rec.superseded_unknown = src.superseded_unknown;
            const auto first = std::lower_bound(src.superseded.begin(), src.superseded.end(), begin,
                                                [](auto run, u64 lo) { return run.second <= lo; });
            const auto last = std::lower_bound(first, src.superseded.end(), end,
                                               [](auto run, u64 hi) { return run.first < hi; });
            rec.superseded.assign(first, last);
            written = GranulesWritten(begin, end);
        } catch (...) {
            Dropped(Drop::Exception);
            return;
        }
        bool current = true;
        rec.Pieces(begin, end, [&](u64 lo, u64 hi, u64 stamp) {
            current = current && Link(image, stamp, rec.settled, lo, hi, image_begin, rec.end,
                                      written, at, rec.superseded, rec.superseded_unknown, &gen);
        });
        if (current) return;
        ++attempt; // (a store over the bytes was published, or began, while it was judged)
    }
    Dropped(Drop::Raced);
}

// A store's announce waits for that store's publication, which may come on another thread
// (a collected store is published by the gather): the open ones are shared.
struct OpenAnnounce {
    u64 begin = 0;
    u64 end = 0;
};
std::mutex announce_mutex; // (a leaf)
std::vector<OpenAnnounce> open_announces;
constexpr size_t OpenAnnounceCap = 256;

/// A store was published over [begin, end): the open store announces over its pages are
/// resolved, their marks go.
void ResolveAnnounces(u64 begin, u64 end) noexcept {
    constexpr u64 PageMask = 0xfff;
    const u64 lo = begin & ~PageMask;
    const u64 hi = (end + PageMask) & ~PageMask;
    std::array<OpenAnnounce, 16> resolved;
    size_t count = 0;
    {
        std::scoped_lock lock{announce_mutex};
        if (open_announces.empty()) {
            return;
        }
        std::erase_if(open_announces, [&](const OpenAnnounce& announce) {
            if (count < resolved.size() && announce.begin < hi && lo < announce.end) {
                Interest(announce.begin, announce.end, -1);
                resolved[count++] = announce;
                return true;
            }
            return false;
        });
    }
    for (size_t i = 0; i < count; ++i) {
        Unannounced(resolved[i].begin, resolved[i].end);
        Note(Extra::AnnounceResolved);
    }
}

size_t peak_superseded = 0; // largest number of disjoint runs on one image, under view_mutex

/// Under view_mutex: keep the exact sorted union, joining both overlaps and touching runs.
void Supersede(ViewRec& rec, u64 lo, u64 hi) noexcept {
    if (rec.superseded_unknown) {
        return;
    }
    auto& runs = rec.superseded;
    auto first = std::lower_bound(runs.begin(), runs.end(), lo,
                                  [](auto run, u64 at) { return run.second < at; });
    if (first == runs.end() || first->first > hi) {
        try {
            runs.insert(first, {lo, hi});
            peak_superseded = (std::max)(peak_superseded, runs.size());
        } catch (...) {
            runs.clear();
            rec.superseded_unknown = true;
            Dropped(Drop::Superseded);
        }
        return;
    }
    first->first = (std::min)(first->first, lo);
    auto last = std::next(first);
    while (last != runs.end() && last->first <= hi) {
        ++last;
    }
    first->second = (std::max)(hi, std::prev(last)->second);
    runs.erase(std::next(first), last);
}

/// New bytes in guest memory over [begin, end) at `seq` (a published CPU store, an inline
/// write, a report): the entries there are guest memory's. Where no entry exists the
/// supersession is kept for a later link: an image the store covers whole is settled at
/// `seq`; a part of a written image is added to that image's superseded ranges; logged
/// buffer-copy writes under the store get a void record, piece by piece.
void GuestWritten(u64 begin, u64 end, u64 seq) noexcept {
    COH_SCOPE(Guest);
    COH_EVENT(Guest, begin, end, seq);
    // In flight from here to the entry change's end: a seed judged or installed in between is
    // refused and judged again (it may have read the image's record before this store's
    // supersession was written, and would be installed after the entry change found nothing)
    const bool named = StoreStarts(begin, end);
    bool logged = false;
    try {
        std::scoped_lock lock{view_mutex};
        // This includes staged binds and direct windows. The historical bitmap alone
        // is not sufficient: a direct write can exist without any buffer registration.
        for (u64 g = begin >> 16; g < Granules && g <= (end - 1) >> 16; ++g) {
            if (interest[g].logged.load()) {
                logged = true;
                break;
            }
        }
        if (ImageNear(begin, end)) {
            view_images.ForOverlap(begin, end, [&](u64 view_begin, ViewRec& rec) {
                rec.RefreshCuts();
                if (!rec.HasProof() && seq <= (rec.slot.stamp.load() >> 1)) {
                    return; // (it holds nothing guest memory lacks, or it wrote after the store)
                }
#ifndef NX2_COH_LEGACY_IMAGES
                Scalar::Partial(rec.slot, true);
#endif
                if (begin <= view_begin && rec.end <= end) {
                    rec.cpu_whole = true;
                    rec.settled = (std::max)(rec.settled, seq);
                    rec.superseded.clear();
                    std::erase_if(rec.cuts, [seq](const Slot& cut) { return cut.seq <= seq; });
                }
                COH_M(Signal::Require(Signal::Type::Image,rec.birth,(std::max)(begin,view_begin),
                                      (std::min)(end,rec.end),&Signal::Counts::cuts);)
                rec.CutAt((std::max)(begin, view_begin), (std::min)(end, rec.end), seq);
            });
        }
        ClearWritten(begin, end);
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (settle) {
        std::scoped_lock lock{dir_mutex};
        CancelStores(begin, end, seq);
        OverwriteWitness(begin, end, seq);
    }
    if (!settle && logged && active_writes.load()) {
        // In shadow mode there was no ticket cancellation lock above. Order an
        // empty-hull check against the final commit of a pre-armed installer too.
        std::scoped_lock lock{dir_mutex};
    }
    CpuStored(begin, end, seq);
    if (logged) LogAppend(Kind::Ram, begin, end, seq, false, true, true);
    StoreEnds(begin, end, named);
    ResolveAnnounces(begin, end);
}

/// An accepted write through the buffer copy or a direct window over [begin, limit): the
/// entries there are its own; under an image without an entry it makes one (first demand).
void BufferSide(Kind view, u64 begin, u64 limit, u64 seq, bool may,
                u64 gen = store_gen.load(std::memory_order_seq_cst)) noexcept {
    std::vector<Overlap> images;
    try {
        if (view == Kind::BufCopy) {
            for (u64 g = begin >> 16; g < Granules && g <= (limit - 1) >> 16; ++g) {
                auto& word = written_words[g >> 6];
                const u64 bit = u64{1} << (g & 63);
                if (!(word.load() & bit)) word.fetch_or(bit);
            }
        }
        if (ImageNear(begin, limit)) {
            std::scoped_lock lock{view_mutex};
            images = Overlaps(view_images, begin, limit);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (settle && CohCensus::on && !may) {
        std::scoped_lock lock{dir_mutex};
        OverwriteWitness(begin, limit, seq);
    }
    BufferWritten(view, 0, begin, limit, seq, may);
    const View owner{view, 0, 0};
    for (const Overlap& image : images) {
        if (!SeedChecked(owner, image.begin, image.end, seq, may, image.extent_begin,
                         image.extent_end, SeedAt::Write, &gen)) {
            // A store was published meanwhile: the general rule, on the log and the record
            LinkLive(image.handle, image.begin, image.end, SeedAt::Write);
        }
    }
}

// An unsupported interval is not a RAM version. Retain the sequence barrier and
// outstanding neighbors; neither Gap admission nor a predicted holder can bypass it.
void BlockUnsupported(u64 begin, u64 end, u64 stamp, Origin origin) {
    std::scoped_lock lock{dir_mutex};
    const auto block = [&](Entry& entry) {
        if (entry.seq > stamp || (entry.seq == stamp && entry.blocked)) return;
        entry.writer = UnknownView;
        entry.blocked = true;
        entry.seq = stamp;
        entry.upload = entry.r1_filled = entry.needs_repair = false;
        COH_M(Signal::Uncompared(&Signal::Counts::uncompared_barrier,entry.replica_count);)
        entry.replica_count = 0;
        entry.replicas = {};
        entry.predicted = {};
        if (!selftest_running) Counts(origin).blocked.fetch_add(entry.end - entry.begin);
    };
    ForPieces(begin, end, block);
    Entry barrier{};
    barrier.begin = begin;
    barrier.end = end;
    barrier.seq = stamp;
    barrier.writer = UnknownView;
    barrier.blocked = true;
    const auto bytes = SeedLocked(barrier);
    if (!selftest_running) Counts(origin).blocked.fetch_add(bytes);
}

void PublishWrite(Kind view, u64 begin, u64 end, u64 stamp, bool may, u64 id,
                  Origin origin) noexcept {
    COH_SCOPE(Publish);
    COH_COUNT(Standalone, origin == Origin::Standalone);
    if (!on || begin >= end || !stamp) {
        ReleaseWrite(id);
        return;
    }
    try {
        // Sample before observing cuts. A concurrent store after that snapshot must
        // either win TakeOver by sequence or force SeedChecked to retry the link.
        const u64 gen = store_gen.load(std::memory_order_seq_cst);
        LogRuns surviving, crossed;
        bool late = false;
        {
            std::scoped_lock lock{log_mutex};
            if (!id) {
                if (!selftest_running) ++Counts(origin).late;
                id = ArmLocked(begin, end);
            }
            auto& arm = Pending(id);
            late = arm.baseline > stamp;
            COH_EVENT(Publish, begin, end, stamp, id, (static_cast<u64>(view) << 2) |
                      (may << 1) | (origin == Origin::Standalone));
#ifdef NX2_COH_LEGACY_REACH
            const bool ordered = Coh::seq.load() == stamp;
#else
            // An unrelated global tick says nothing about overlap. The leaf
            // tracks all committed positives and voids, not just GPU writes.
            const bool ordered = newest_log <= stamp && Coh::seq.load() == stamp;
#endif
            if (arm.cuts.empty() && !late && ordered) {
                COH_SCOPE(FastLog);
                COH_COUNT(ClockFast);
                COH_EVENT(Clock, begin, end, stamp, id, 0);
                AppendLocked(view, begin, end, stamp, may, false);
                surviving.push_back({begin, end, {stamp, may, false, view}});
            } else {
#ifdef NX2_COH_MEASURE
                COH_SCOPE(SlowLog);
                // Short-circuit order matters: a clock mismatch is observed only when
                // neither a cut nor a late arm prevented the production clock comparison.
                const bool miss = arm.cuts.empty() && !late;
                COH_COUNT(ClockMiss, miss);
                COH_COUNT(Late, late);
                COH_COUNT(HasCut, !arm.cuts.empty());
                COH_COUNT(CutPieces, arm.cuts.size());
                bool newer_cut = false, newer_run = false;
#endif
                // Compare versions before flags: a newer void (including CPU RAM)
                // is evidence too. In particular a late barrier cannot replace it.
                DrainLog();
                for (const auto& cut : arm.cuts) {
                    COH_M(newer_cut |= cut.seq > stamp;)
                    COH_EVENT(Cut, cut.begin, cut.limit, cut.seq, id, cut.seq > stamp);
                    if (cut.seq > stamp)
                        AppendLocked(cut.kind, cut.begin, cut.limit, cut.seq, false, true);
                }
                VisitLog(begin, end, [&](const LogPiece& piece) {
                    COH_M(newer_run |= piece.newest.seq > stamp;)
                    if (piece.newest.seq <= stamp) surviving.push_back(piece);
                    else if (piece.newest.voided && piece.newest.kind == Kind::Ram)
                        crossed.push_back(piece);
                });
                COH_COUNT(NewerCut, newer_cut);
                COH_COUNT(NewerRun, newer_run);
                COH_COUNT(MissNoConflict, miss && !newer_run);
                COH_EVENT(Clock, begin, end, stamp, id, miss | (late << 1) |
                          (!arm.cuts.empty() << 2) | (newer_cut << 3) | (newer_run << 4));
                for (const auto& piece : surviving)
                    AppendLocked(late ? Kind::None : view, piece.begin, piece.end, stamp,
                                 late || may, late);
            }
        }
        // A store that landed while no directory entry existed also vetoes a
        // subsequent buffer-only ticket. Keep its exact known RAM run, not a
        // settled range spanning neighbors and not a synthetic write sequence.
        for (const auto& piece : crossed) {
            std::scoped_lock lock{dir_mutex};
            SeedLocked(Owned(RamView, piece.begin, piece.end, piece.newest.seq, false,
                             piece.begin, piece.end));
        }
        for (const auto& piece : surviving) {
            if (late) BlockUnsupported(piece.begin, piece.end, stamp, origin);
            else BufferSide(view, piece.begin, piece.end, stamp, may, gen);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    ReleaseWrite(id);
}

void ApplyImageWrite(u64 handle, u64 begin, u64 end, u64 stamp, ImageLinks* pin = nullptr) noexcept;

// What a committing operation writes waits for its reads (per thread). A direct dispatch
// commits (its binds, their log records, its storage-image writes) before its reads are
// captured, and a read must be judged on the bytes as they were before the operation's own
// writes. The writes are kept in order and applied when the operation's reads were fed
// (FeedAccesses), or before the next other feed event of the thread (a clear has no reads:
// its constant record, the next event, applies its image write first).
struct HeldWrite {
    u8 type = 0; ///< 1 an armed bind, 2 an image write
    Kind view = Kind::None;
    bool may = false;
    u64 a = 0; ///< begin; an image write: the handle
    u64 b = 0; ///< limit; an image write: begin
    u64 c = 0; ///< seq; an image write: end
    u64 d = 0; ///< arm id; an image write: the stamp
#ifndef NX2_COH_LEGACY_IMAGES
    ImageLinks* pin{};
#endif
#ifdef NX2_COH_DIAG
    CohHold::BindEvent event{};
#endif
    COH_M(mutable Signal::Delivery delivery{};)
};
struct HeldWrites {
    std::vector<HeldWrite> writes;
    u32 gen = 0;       ///< the operation they belong to (Coh::g_op.gen)
    u32 reads_gen = 0; ///< the operation whose reads were fed last on this thread
    bool reads_known = false;
    bool clear = false; ///< a clear command's image write is among them (no reads will come)
};
thread_local HeldWrites t_held;

void FlushHeld(COH_M(CohMeasure::Key reason = CohMeasure::Key::DrainOther)) noexcept {
    HeldWrites& held = t_held;
    if (held.writes.empty()) {
        return;
    }
    COH_SCOPE(Flush);
    COH_M(CohMeasure::Count(reason);)
    COH_EVENT(Drain, 0, held.writes.size(), held.gen, static_cast<u64>(reason));
    std::vector<HeldWrite> writes;
    writes.swap(held.writes); // (applying one may feed another event of this thread)
    held.clear = false;
    for (const HeldWrite& write : writes) {
#ifdef NX2_COH_DIAG
        CohHold::BindScope applying{write.event};
#endif
        COH_M(Signal::Scope applying{write.delivery};)
        if (write.type == 1) {
            COH_COUNT(DrainedBind);
            PublishWrite(write.view, write.a, write.b, write.c, true, write.d, Origin::Bind);
        } else {
            COH_COUNT(DrainedImage);
#ifdef NX2_COH_LEGACY_IMAGES
            ApplyImageWrite(write.a, write.b, write.c, write.d);
#else
            ApplyImageWrite(write.a, write.b, write.c, write.d, write.pin);
#endif
        }
    }
    // A reentrant batch has its own credit. Do not expose zero while applying this one.
    Lease::queued.fetch_sub(1);
    // Reentrant feeds may have queued the next batch; never overwrite it.
    if (held.writes.empty() && held.writes.capacity() < writes.capacity()) {
        writes.clear();
        held.writes.swap(writes);
    }
}

/// Another feed event of this thread: held writes go in first, in order.
void FlushBinds(COH_M(CohMeasure::Key reason = CohMeasure::Key::DrainOther)) noexcept {
    if (!t_held.writes.empty()) {
        if (!Coh::g_op.open && t_held.gen == Coh::g_op.gen &&
            !(t_held.reads_known && t_held.reads_gen == t_held.gen)) {
            // (the operation is committed and its reads have not come: should they come,
            // they will see its own writes. Counted; a clear command's on their own: it
            // has no reads)
            Note(t_held.clear ? Extra::HeldEarlyClear : Extra::HeldEarly);
        }
        FlushHeld(COH_M(reason));
    }
}

/// A write of the operation being committed: kept when its reads are still to come. False:
/// not kept, the caller applies it now.
bool HoldWrite(u8 type, Kind view, u64 a, u64 b, u64 c, bool may) noexcept {
    HeldWrites& held = t_held;
    const u32 gen = Coh::g_op.gen;
    if (!held.writes.empty() && held.gen != gen) {
        FlushHeld(COH_M(CohMeasure::Key::DrainGen)); // (an operation before this one)
    }
    // Inside a commit the operation is open. Its reads were fed already (a draw, an indirect
    // dispatch: the capture comes before the commit): nothing waits
    if (!Coh::g_op.open || (held.reads_known && held.reads_gen == gen)) {
        FlushHeld(COH_M(CohMeasure::Key::DrainImmediate));
        return false;
    }
    try {
        held.gen = gen;
        held.writes.push_back({type, view, may, a, b, c, 0});
        if (held.writes.size() == 1) Lease::queued.fetch_add(1);
        return true;
    } catch (...) {
        Dropped(Drop::Binds);
        FlushHeld(COH_M(CohMeasure::Key::DrainOther));
        return false;
    }
}
} // Anonymous namespace

#ifndef NX2_COH_LEGACY_REACH
#ifdef NX2_COH_DIAG
std::mutex& Lease::HistoryMutex() noexcept {
    return log_mutex;
}
void Lease::Record(Kind kind, u64 begin, u64 end, u64 seq) noexcept {
    // Independent history only: never update log_map on behalf of the production CAS.
    if (verify_log) Remember({seq, begin, end, true, false, kind});
    Tally(Nx2Perf::Counter::CohDirLog);
    if (BindAuditAvailable() && !selftest_running) {
        AuditClose();
        Seen(Flow::Bind, begin, end, false);
        t_audit_bind = {begin, end, seq, true};
        audit_open.fetch_add(1, std::memory_order_relaxed);
    }
}
#endif
void Lease::Finish(Kind kind, u64 begin, u64 end, u64 seq, u64 gen) noexcept {
    BufferSide(kind, begin, end, seq, true, gen);
}
void Lease::Pulse(u64 begin, u64 end) noexcept {
#ifdef NX2_COH_DIAG
    CohHold::PulseScope pulse{begin, end};
#endif
    if (settle && !selftest_running) CohHold::Changed(begin, end);
}
#endif

void FeedBufferBorn(u64 handle, u64 begin, u64 end) noexcept {
    if (!on || end <= begin) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainLife));
    std::vector<Overlap> images;
    try {
        std::scoped_lock lock{view_mutex};
        view_buffers.Insert(handle, begin, end, 0);
        images = Overlaps(view_images, begin, end);
    } catch (...) {
        Dropped(Drop::Exception);
    }
    for (const Overlap& image : images) {
        LinkLive(image.handle, image.begin, image.end, SeedAt::Birth);
    }
}

void FeedBufferDead(u64 handle) noexcept {
    if (!on) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainLife));
    // What no other live buffer covers of it: there the copy is lost
    std::vector<std::pair<u64, u64>> lost;
    try {
        std::scoped_lock lock{view_mutex};
        u64 begin = 0;
        u64 end = 0;
        if (!view_buffers.Erase(handle, &begin, &end)) {
            return;
        }
        u64 cursor = begin;
        view_buffers.ForOverlap(begin, end, [&](u64 other_begin, const ViewRec& other) {
            if (other_begin > cursor) {
                lost.emplace_back(cursor, other_begin);
            }
            cursor = (std::max)(cursor, (std::min)(other.end, end));
        });
        if (cursor < end) {
            lost.emplace_back(cursor, end);
        }
        for (const auto& [lost_begin, lost_end] : lost) {
            ClearWritten(lost_begin, lost_end);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    for (const auto& [begin, end] : lost) {
        COH_M(Signal::With([&](Signal::Graph& g) { g.Disconnect(begin,end,false); });)
        ViewGone(BufView, begin, end, Gone::Deleted);
        const LogAnswer newest = LogNewest(begin, end);
        if (newest.seq != 0 && !newest.voided) {
            LogVoid(begin, end, Coh::seq.load(std::memory_order_relaxed), false);
        }
    }
}

void FeedImageBorn(u64 handle, u64 begin, u64 end, u64 stamp, bool scattered) noexcept {
    if (!on) {
        return;
    }
    COH_SCOPE(Born);
    FlushBinds(COH_M(CohMeasure::Key::DrainLife));
    COH_EVENT(Born, begin, end, stamp, handle, scattered);
    std::vector<Overlap> buffers;
    try {
        std::scoped_lock lock{view_mutex};
        auto joining = view_images.by_handle.find(handle);
        if (scattered || end <= begin) {
            if (joining != view_images.by_handle.end() && joining->second->second.joining) {
                CountImage(joining->second->first, joining->second->second.end, -1);
                view_images.Erase(handle);
            }
            view_untracked.insert(handle); // (its writes and its death are no drops)
            return;
        }
        if (joining != view_images.by_handle.end() && joining->second->second.joining &&
            joining->second->first == begin && joining->second->second.end == end) {
            auto& rec = joining->second->second;
            rec.joining = false;
            rec.slot.stamp.store((std::max)(rec.slot.stamp.load(), stamp));
            rec.RefreshCuts();
            buffers = Overlaps(view_buffers, begin, end);
        } else {
            u64 old_begin = 0;
            u64 old_end = 0;
            if (view_images.Erase(handle, &old_begin, &old_end)) {
                CountImage(old_begin, old_end, -1); // (registered again without a death between)
            }
            view_untracked.erase(handle);
            bool linked = false;
#ifndef NX2_COH_LEGACY_IMAGES
            if (Diagnostics || selftest_running)
#endif
            {
                linked = Near(begin, end);
                view_images.ForOverlap(begin, end, [&](u64, ViewRec& rec) {
                    LinkSlot(rec.slot);
                    linked = true;
                });
            }
            auto& inserted = view_images.Insert(handle, begin, end, stamp);
            CountImage(begin, end, +1);
            buffers = Overlaps(view_buffers, begin, end);
#ifndef NX2_COH_LEGACY_IMAGES
            if (Diagnostics || selftest_running)
#endif
                inserted.slot.linked.store(linked || !buffers.empty());
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    for (const Overlap& buffer : buffers) {
        LinkLive(handle, buffer.begin, buffer.end, SeedAt::Birth);
    }
}

void FeedImageAlias(u64 handle, u64 other) noexcept {
    if (!on || handle == other) {
        return;
    }
    try {
        std::scoped_lock lock{view_mutex};
        if (view_images.by_handle.contains(handle)) {
            view_alias[other] = handle;
        } else if (view_images.by_handle.contains(other)) {
            view_alias[handle] = other;
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void FeedImageDead(u64 handle) noexcept {
    if (!on) {
        return;
    }
    COH_SCOPE(Dead);
    FlushBinds(COH_M(CohMeasure::Key::DrainLife));
    COH_EVENT(Dead, 0, 0, 0, handle);
    u64 begin = 0;
    u64 end = 0;
    bool converted = false;
    try {
        std::scoped_lock lock{view_mutex};
        if (const auto alias = view_alias.find(handle);
            alias != view_alias.end() && view_untracked.contains(alias->second))
            handle = alias->second;
        if (view_untracked.erase(handle) != 0) {
            if (view_images.Erase(handle, &begin, &end)) CountImage(begin, end, -1);
            std::erase_if(view_alias, [&](const auto& a) { return a.second == handle; });
            view_alias.erase(handle);
            return;
        }
        // (the handle may be the image's second host image: resolved before its alias goes)
        const u64 registered = Registered(handle);
        view_alias.erase(handle);
        if (registered == 0) {
            Dropped(Drop::DeadUnregistered);
            return;
        }
        handle = registered;
        converted = view_images.by_handle[handle]->second.converted;
        view_images.Erase(handle, &begin, &end);
        CountImage(begin, end, -1);
        std::erase_if(view_alias, [&](const auto& alias) { return alias.second == handle; });
    } catch (...) {
        Dropped(Drop::Exception);
        return;
    }
    ViewGone(View::Of(Kind::Image, handle), begin, end,
             converted ? Gone::Converted : Gone::Deleted);
}

namespace {
void ApplyImageWrite(u64 handle, u64 begin, u64 end, u64 stamp, ImageLinks* pin) noexcept {
    COH_SCOPE(Apply);
    COH_EVENT(Apply, begin, end, stamp, handle);
#ifndef NX2_COH_LEGACY_IMAGES
    if (pin && Scalar::Commit(pin, stamp)) {
        if (CohCensus::on && settle && !(stamp & 1)) {
            std::scoped_lock lock{dir_mutex};
            OverwriteWitness(begin, end, stamp >> 1);
        }
        return;
    }
    struct Drain {
        ImageLinks* source;
        ~Drain() { Scalar::Drain(source); }
    } drain{pin};
#endif
    const u64 gen = store_gen.load(std::memory_order_acquire);
    std::vector<Overlap> buffers;
    boost::container::small_vector<std::pair<u64, u64>, 2> remaining;
    try {
        std::scoped_lock lock{view_mutex};
        const u64 registered = Registered(handle);
        if (registered == 0) {
            if (!view_untracked.contains(handle)) {
                Dropped(Drop::WriteUnregistered);
            }
            return; // (not one device range, or not registered: no view of these bytes)
        }
        handle = registered;
        buffers = Overlaps(view_buffers, begin, end);
        COH_COUNT(Buffers, buffers.size());
        COH_COUNT(WithBuffer, !buffers.empty());
        if ((!buffers.empty() || Near(begin, end)) && FaultHit(Fault::Stamp)) {
            return; // (injected: a write under a second view or over an entry is not fed)
        }
        ViewRec& rec = view_images.by_handle[handle]->second;
#ifndef NX2_COH_LEGACY_IMAGES
        if (pin && pin != rec.slot.links) return;
#endif
        if (rec.slot.stamp.load() > stamp) return;
#ifdef NX2_COH_MEASURE
        const bool repeat = rec.measured_begin == begin && rec.measured_end == end &&
                            ((rec.measured_stamp ^ stamp) & 1) == 0;
        COH_COUNT(ImageRepeat, repeat);
        COH_COUNT(ImageSame, repeat && rec.measured_stamp == stamp);
        rec.measured_begin = begin;
        rec.measured_end = end;
        rec.measured_stamp = stamp;
#endif
        rec.slot.stamp.store(stamp, std::memory_order_seq_cst);
        rec.RefreshCuts();
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Partial(rec.slot, rec.invalidated || rec.HasProof() || !rec.cuts.empty() ||
                                    rec.cpu_whole || rec.superseded_unknown || !rec.superseded.empty());
#endif
        u64 at = begin;
        for (auto [lo, hi] : rec.superseded) {
            if (lo > at) remaining.emplace_back(at, (std::min)(lo, end));
            at = (std::max)(at, hi);
            if (at >= end) break;
        }
        if (at < end) remaining.emplace_back(at, end);
    } catch (...) {
        Dropped(Drop::Exception);
        return;
    }
    const View owner = View::Of(Kind::Image, handle);
    for (auto [lo, hi] : remaining) {
        if (settle && CohCensus::on && !(stamp & 1)) {
            std::scoped_lock lock{dir_mutex};
            OverwriteWitness(lo, hi, stamp >> 1);
        }
        ImageWritten(handle, lo, hi, stamp, false);
        for (const Overlap& buffer : buffers) {
            const u64 first = (std::max)(lo, buffer.begin), limit = (std::min)(hi, buffer.end);
            if (first < limit && !SeedChecked(owner, first, limit, stamp >> 1, (stamp & 1) != 0,
                                              begin, end, SeedAt::Write, &gen, true))
                LinkLive(handle, first, limit, SeedAt::Write);
        }
    }
#ifndef NX2_COH_LEGACY_IMAGES
    if (pin && remaining.size() == 1 && remaining[0].first == begin &&
        remaining[0].second == end && Near(begin, end)) Follow(*pin, owner, begin, end, stamp);
#endif
}
} // Anonymous namespace

static void QueueImageWrite(u64 handle, u64 begin, u64 end, u64 stamp, bool clear,
                            ImageLinks* pin) noexcept {
    if (!on || end <= begin || (stamp >> 1) == 0) {
        return;
    }
    COH_COUNT(ImageLinked);
    if (!selftest_running) {
        Fed(Flow::ImageWrite, begin, end);
    }
    COH_M(auto* const accepting = Signal::active;)
    // (inside a commit whose reads are still to come it waits with the operation's binds)
    if (HoldWrite(2, Kind::Image, handle, begin, end, false)) {
        COH_COUNT(HeldImage);
        COH_EVENT(QueueImage, begin, end, stamp, handle, clear);
#ifdef NX2_COH_MEASURE
        if (!selftest_running) {
            if (accepting && accepting == Signal::active && accepting->family == Signal::Family::Image &&
                accepting->version == (stamp >> 1) && accepting->begin == begin && accepting->end == end)
                t_held.writes.back().delivery = std::move(*accepting);
            else Signal::With([](Signal::Graph& g) { ++g.failures; });
        }
#endif
        t_held.writes.back().d = stamp;
#ifndef NX2_COH_LEGACY_IMAGES
        t_held.writes.back().pin = pin;
#endif
        t_held.clear |= clear;
        return;
    }
    COH_COUNT(NowImage);
    ApplyImageWrite(handle, begin, end, stamp, pin);
}

void FeedImageWrite(u64 handle, u64 begin, u64 end, u64 stamp, bool clear) noexcept {
    QueueImageWrite(handle, begin, end, stamp, clear, nullptr);
}

void FeedRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size, u64 seq,
               u64 registration) noexcept {
    if (on && kind == Coh::KindBind) {
        if (!BindAuditAvailable()) return;
        // The mint of the bind whose log record was just appended: the same reach and number
#ifdef NX2_COH_DIAG
        Fed(Flow::Bind, device_addr, device_addr + size);
#endif
        AuditBind& bind = t_audit_bind;
        if (bind.open) {
            audit_open.fetch_sub(1, std::memory_order_relaxed);
        }
        if (!std::exchange(bind.open, false)) {
            Note(Extra::AuditNoLog);
        } else if (bind.begin != device_addr || bind.limit != device_addr + size ||
                   bind.seq != seq) {
            Note(Extra::AuditDiffer);
        } else {
            Note(Extra::AuditBinds);
        }
        return;
    }
    // (an unprotect mints nothing)
    if (!on || size == 0 || seq == 0 || kind == Coh::KindUnprotect || view == Coh::ViewImage) {
        return;
    }
    if (view == Coh::ViewRam && kind != Coh::KindReprotect) {
        // A write to guest memory: the production points feed it in every run since 2C-c
        // step 2 (ProdRange, ProdCollected), also with the census on
        return;
    }
    Fed(view != Coh::ViewRam ? Flow::Write : Flow::Epoch, device_addr, device_addr + size);
    FlushBinds(COH_M(CohMeasure::Key::DrainRange));
    const u64 end = device_addr + size;
    if (view == Coh::ViewRam) {
        // A closed write epoch: its pages may hold CPU writes nobody saw. The page run takes
        // nothing: it marks, and nothing resolves the mark but a later write
        if (Announced(device_addr, end, true)) {
            Note(Extra::AnnounceEpoch);
        }
        return;
    }
    const Kind own = view == Coh::ViewDirect ? Kind::Direct : Kind::BufCopy;
    if (own == Kind::Direct) {
        Note(Extra::DirectLooked);
        (void)DirectTouched(device_addr, end, true); // (ruling 6: counted before it is taken)
    }
#ifdef NX2_COH_MEASURE
    Signal::Delivery delivery;
    Signal::Start(delivery,own == Kind::Direct ? Signal::Family::Direct : Signal::Family::Buffer,
                  device_addr,end,seq,0,!certain);
    Signal::Scope publishing{delivery};
#endif
#ifndef NX2_COH_LEGACY_REACH
    AcceptReach(device_addr, end, seq);
#endif
    PublishWrite(own, device_addr, end, seq, !certain, registration, Origin::Standalone);
}

void Standalone(u8 view, u64 begin, u64 size, u64 seq, u64 registration) noexcept {
    if ((Coh::ProdState() & 3) == 0) {
        Seen(Flow::Write, begin, begin + size, false);
        FeedRange(view, Coh::KindDma, false, begin, size, seq, registration);
    } else {
        ReleaseWrite(registration);
    }
}

void FeedBind(Kind view, u64 begin, u64 limit, u64 seq, u64 registration,
              bool defer) noexcept {
    COH_SCOPE(Bind);
#ifdef NX2_COH_DIAG
    CohHold::BindScope applying{selftest_running ? 0 : seq};
#endif
    if (!on || limit <= begin || seq == 0) {
        ReleaseWrite(registration);
        return;
    }
    if (BindAuditAvailable() && !selftest_running) {
        AuditClose();
#ifdef NX2_COH_DIAG
        Seen(Flow::Bind, begin, limit, false);
#endif
        t_audit_bind = {begin, limit, seq, true};
        audit_open.fetch_add(1, std::memory_order_relaxed);
    }
    if (view == Kind::Direct) {
        Note(Extra::DirectLooked);
        (void)DirectTouched(begin, limit, true); // (ruling 6: counted before it is taken)
    }
#ifdef NX2_COH_MEASURE
    Signal::Delivery delivery;
    Signal::Start(delivery,view == Kind::Direct ? Signal::Family::Direct : Signal::Family::Buffer,
                  begin,limit,seq,0,true);
    Signal::Scope publishing{delivery};
#endif
#ifdef NX2_COH_LEGACY_REACH
    (void)defer;
#else
    AcceptReach(begin, limit, seq);
    // Draw and indirect dispatch reads precede commit. Preserve the order
    // of earlier held writes, including an exceptional image in this op.
    if (!defer) {
        FlushHeld(COH_M(CohMeasure::Key::DrainImmediate));
        COH_COUNT(NowBind);
        PublishWrite(view, begin, limit, seq, true, registration, Origin::Bind);
        return;
    }
#endif
    if (HoldWrite(1, view, begin, limit, seq, true)) {
        COH_COUNT(HeldBind);
        COH_EVENT(QueueBind, begin, limit, seq, registration, static_cast<u64>(view));
        COH_M(t_held.writes.back().delivery = std::move(delivery);)
#ifdef NX2_COH_DIAG
        t_held.writes.back().event = applying.current;
#endif
        t_held.writes.back().d = registration;
    } else {
        COH_COUNT(NowBind);
        PublishWrite(view, begin, limit, seq, true, registration, Origin::Bind);
    }
}

void FeedAnnounce(u64 device_addr, u64 size, bool epoch) noexcept {
    if (!on || size == 0) {
        return;
    }
    Fed(epoch ? Flow::Epoch : Flow::Announce, device_addr, device_addr + size);
    if (!Near(device_addr, device_addr + size)) return;
    // Coverage spans the mark and its publication to open_announces. This is a
    // subscription, not a content claim: there is no version to mint or inherit.
    Interest(device_addr, device_addr + size, +1);
    if (!Announced(device_addr, device_addr + size, epoch)) {
        Interest(device_addr, device_addr + size, -1);
        return;
    }
    if (epoch) {
        Interest(device_addr, device_addr + size, -1);
        Note(Extra::AnnounceEpoch); // (a write epoch opens: its writes are unseen)
        return;
    }
    Note(Extra::AnnounceSet);
    try {
        std::scoped_lock lock{announce_mutex};
        if (open_announces.size() >= OpenAnnounceCap) {
            Dropped(Drop::Announces); // (the oldest stays marked)
            Interest(open_announces.front().begin, open_announces.front().end, -1);
            open_announces.erase(open_announces.begin());
        }
        open_announces.push_back({device_addr, device_addr + size});
    } catch (...) {
        Interest(device_addr, device_addr + size, -1);
        Dropped(Drop::Exception);
    }
}

void FeedStores(std::span<const std::pair<u64, std::size_t>>, u64) noexcept {
    // (the census's point: the batch is fed by the production point in every run since 2C-c
    // step 2, ProdStores)
}

namespace {
thread_local u64 clear_arm{};

// Snapshot the installer's exact cuts before taking the directory leaf. A store
// in flight or completed across that snapshot forces a fresh cut list. Stores
// starting after validation must take dir_mutex to cancel tickets before CpuStored.
bool InstallConst(u64 begin, u64 end, u32 pattern, u64 image, u64 extent_begin, u64 extent_end,
                  u64 seq) {
    const u64 gen = store_gen.load(std::memory_order_acquire);
    boost::container::small_vector<std::pair<u64, u64>, 2> cuts;
    {
        std::scoped_lock lock{log_mutex};
        for (const auto& cut : Pending(clear_arm).cuts) {
            if (cut.seq > seq && cut.limit > begin && cut.begin < end)
                cuts.emplace_back((std::max)(begin, cut.begin), (std::min)(end, cut.limit));
        }
    }
    std::ranges::sort(cuts);
    std::scoped_lock lock{dir_mutex};
    if (StoresOver(gen, begin, end) != Stores::Quiet) return false;
    u64 cursor = begin;
    for (auto [lo, hi] : cuts) {
        if (cursor < lo) ConstLocked(cursor, lo, pattern, image, extent_begin, extent_end, seq);
        cursor = (std::max)(cursor, hi);
    }
    if (cursor < end) ConstLocked(cursor, end, pattern, image, extent_begin, extent_end, seq);
    return true;
}
} // Anonymous namespace

void FeedConst(u64 begin, u64 end, u32 pattern, u64 extent_begin, u64 extent_end,
               u64 seq) noexcept {
    if (!on || end <= begin) {
        return;
    }
    FlushHeld(COH_M(CohMeasure::Key::DrainClear)); // (the clear's image write first; a clear has no reads to wait for)
    // Its image: the one over exactly that extent the clear just wrote
    u64 image = 0;
    try {
        std::scoped_lock lock{view_mutex};
        view_images.ForOverlap(extent_begin, extent_end, [&](u64 view_begin, ViewRec& rec) {
            if (rec.slot.coverage_only) return;
            LinkSlot(rec.slot);
            if (view_begin == extent_begin && rec.end == extent_end &&
                (image == 0 || (rec.slot.stamp.load() >> 1) == seq)) {
                image = rec.handle;
            }
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
    try {
        if (!clear_arm) return; // the failed arm was already counted
        Installation protection{begin, end};
        while (!InstallConst(begin, end, pattern, image, extent_begin, extent_end, seq))
            std::this_thread::yield();
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void FeedUnmap(u64 device_addr, u64 size) noexcept {
    if (!on || size == 0) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainLife));
    const u64 end = device_addr + size;
    COH_EVENT(Unmap, device_addr, end, 0);
    COH_M(Signal::With([&](Signal::Graph& g) { g.Disconnect(device_addr,end,true); });)
    bool written = false;
    try {
        {
            std::scoped_lock lock{view_mutex};
            view_images.ForOverlap(device_addr, end, [&](u64, ViewRec& rec) {
#ifndef NX2_COH_LEGACY_IMAGES
                Scalar::Partial(rec.slot, true);
#endif
                rec.invalidated = true;
            });
            written = GranulesWritten(device_addr, end);
            ClearWritten(device_addr, end);
        }
        std::scoped_lock lock{dir_mutex};
        OverwriteWitness(device_addr, end, ~u64{0}, true);
        RevokeTickets(device_addr, end, true, true); // before the old mapping loses its entries
        ForPieces(device_addr, end, [&](Entry& entry) {
            if (entry.writer.kind != Kind::Ram && entry.settled < entry.seq) {
                Abandon(Nx2Perf::Counter::CohDirAbUnmap, entry);
            }
            COH_M(Signal::Uncompared(&Signal::Counts::uncompared_unmap,entry.replica_count);)
            entry.writer = View{}; // (removed)
        });
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (written) {
        const LogAnswer newest = LogNewest(device_addr, end);
        if (newest.seq != 0 && !newest.voided) {
            LogVoid(device_addr, end, Coh::seq.load(std::memory_order_relaxed), false);
        }
    }
}

namespace {
/// Copies out of a written source, counted by the two images' first bytes (under view_mutex)
std::map<std::pair<u64, u64>, u64> copy_pairs;
} // Anonymous namespace

u64 FeedCopy(const CopyNote& note) noexcept {
    COH_SCOPE(Join);
    COH_COUNT(JoinSpans, note.spans.size());
    COH_EVENT(Copy, note.from_begin, note.from_end, note.from_stamp, note.from, note.to);
    if (!(note.from_stamp >> 1)) {
        if (on) Note(Extra::CopiesUnwritten);
        return 0;
    }
    using VideoCore::Surface::GetFormatType;
    using VideoCore::Surface::PixelFormat;
    const bool converts = note.from_astc != note.to_astc || note.from_samples != note.to_samples ||
        GetFormatType(static_cast<PixelFormat>(note.from_format)) !=
            GetFormatType(static_cast<PixelFormat>(note.to_format));
    const bool whole = note.from_begin == note.to_begin && note.from_end == note.to_end &&
                       note.from_levels == note.to_levels && note.from_layers == note.to_layers;
    if (!on) return converts ? 0 : note.from_stamp | u64{!whole};
    FlushBinds(COH_M(CohMeasure::Key::DrainCopy));
    if (note.scattered_destination || !note.to || note.to_begin >= note.to_end) return 0;
    u64 from = 0, to = 0, result = 0;
    COH_M(Signal::Delivery inheritance;)
    boost::container::small_vector<std::pair<u64, u64>, 2> unsupported;
    boost::container::small_vector<Slot, 2> transfers;
    boost::container::small_vector<std::pair<u64, u64>, 2> cuts;
    try {
        {
            std::unique_lock lock{view_mutex};
            if (Diagnostics && (copy_pairs.size() < 4096 || copy_pairs.contains({note.from_begin, note.to_begin})))
                ++copy_pairs[{note.from_begin, note.to_begin}];
            from = Registered(note.from);
            auto it = view_images.by_handle.find(from ? from : note.from);
            if (it == view_images.by_handle.end() && view_alias.contains(note.from))
                it = view_images.by_handle.find(view_alias.at(note.from));
            ViewRec* src = it == view_images.by_handle.end() ? nullptr : &it->second->second;
            // Insert can rehash by_handle. Only the stable address-ordered node
            // and its copied key survive that insertion, never the iterator.
            const u64 source_base = src ? it->second->first : 0;
            if (converts) {
                if (src) src->converted = true;
                Tally(Nx2Perf::Counter::CohDirHandoverDrop);
            }
            to = Registered(note.to);
            if (!to) {
                to = note.to;
                view_images.Insert(to, note.to_begin, note.to_end, 0);
                CountImage(note.to_begin, note.to_end, +1);
                view_images.by_handle.at(to)->second.joining = true;
            }
            auto& dst = view_images.by_handle.at(to)->second;
            if (src == &dst && !converts) return dst.slot.stamp.load();
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Partial(dst.slot, true);
#endif
            LinkSlot(dst.slot);
            dst.RefreshCuts();
            if (src) {
                LinkSlot(src->slot);
                src->RefreshCuts();
            }
            const bool valid = !converts && src && !src->superseded_unknown && !src->invalidated &&
                note.source_slot == &src->slot && note.source_birth == src->birth &&
                source_base == note.from_begin && src->slot.stamp.load() == note.from_stamp;
            const bool prefix = valid && src->slot.coverage_only;
            auto spans = note.spans;
#ifdef NX2_COH_LAZY_JOINS
            CopySpans expanded;
            if (note.info && spans.empty()) {
                std::shared_ptr<const JoinProof> retained;
                const auto path = CaptureJoin(note, src, dst, valid, whole, retained);
                if (!selftest_running) {
                    join_paths[static_cast<size_t>(path)].fetch_add(1, std::memory_order_relaxed);
                }
                if (retained) {
                    const auto& r = *retained->recipe;
                    result = r.from | u64{r.partial};
                    const u64 birth = dst.birth;
                    lock.unlock();
                    if (!JoinCoverage(r.base, r.limit)) return result;
                    // A late installation needs exactly the same live transfer as an eager
                    // copy. Do not replay the overlay: its roots were already committed.
                    if (!selftest_running) join_rechecks.fetch_add(1, std::memory_order_relaxed);
                    r.Visit(r.base, r.limit, [&](u64 a, u64 b, u64 stamp, u64 seq) {
                        if (stamp) transfers.push_back({seq, a, b, bool(stamp & 1)});
                    });
                    lock.lock();
                    auto target = view_images.by_handle.find(to);
                    if (target == view_images.by_handle.end() || target->second->second.birth != birth) {
                        Dropped(Drop::Raced);
                        return 0;
                    }
                    const auto& live = target->second->second;
                    if (live.superseded_unknown || live.invalidated) return result;
                    cuts.assign(live.superseded.begin(), live.superseded.end());
                } else {
                    expanded = CohCopySpans(*note.info, note.from_begin,
                                            (std::max)(note.from_begin, note.to_begin),
                                            (std::min)(note.from_end, note.to_end),
                                            {note.descriptors, note.count},
                                            note.block_units, note.trim);
                    spans = {expanded.data(), expanded.size()};
                    if (spans.empty()) return 0;
                    // A fallback may ask for thousands of consecutive input spans. Fold
                    // the source at most once rather than traversing its ancestry per span.
                    if (valid && src->Work()) src->Writable(source_base);
                }
            }
            if (spans.empty() && transfers.empty()) return result;
            if (!spans.empty()) {
#endif
            ProofOverlay overlay{dst, note.to_begin};
            overlay.next.reserve(overlay.points.size() + 2 * spans.size() + 1);
            u64 proved = 0, unknown = 0;
            const auto reject = [&](u64 lo, u64 hi) {
                if (lo >= hi) return;
                unsupported.emplace_back(lo, hi);
                unknown += hi - lo;
                overlay.Inherit(lo, hi, 0, note.from_stamp >> 1);
            };
            for (auto [start, stop] : spans) {
                const u64 lo = (std::max)(start, note.to_begin);
                const u64 hi = (std::min)(stop, note.to_end);
                if (hi <= lo) continue;
                if (!valid || lo < note.from_begin || lo >= src->end) {
                    reject(lo, hi);
                    continue;
                }
                const u64 limit = (std::min)(hi, src->end);
                COH_M(src->proof_sources.Read(lo,limit,2);)
                COH_COUNT(ProofInputs);
                COH_COUNT(ProofLookups, src->HasProof());
                src->Pieces(lo, limit, [&](u64 a, u64 b, u64 stamp) {
                    COH_COUNT(ProofPieces);
                    COH_COUNT(ProofBytes, b - a);
                    COH_EVENT(Proof, a, b, stamp, note.from, note.to);
                    // A zero in a source partition is unclaimed, never the maximum
                    // from some unrelated piece of that source.
                    if (!stamp || (stamp >> 1) <= src->settled) {
                        COH_COUNT(ProofHoles);
                        overlay.Inherit(a, b, 0, stamp >> 1);
                        return;
                    }
                    const u64 inherited = stamp | u64{!whole};
                    overlay.Inherit(a, b, inherited, stamp >> 1);
                    result = (std::max)(result, inherited);
                    proved += b - a;
                    if (Near(a, b)) transfers.push_back({stamp >> 1, a, b, bool(inherited & 1)});
                });
                for (const auto& cut : src->cuts)
                    dst.CutAt((std::max)(cut.begin, lo), (std::min)(cut.limit, limit), cut.seq, true);
                reject(limit, hi);
            }
            overlay.Finish();
            // Advancing the summary for B must not retire an older CPU cut on A.
            dst.superseded_stamp = (std::max)(dst.slot.stamp.load(), result);
            dst.slot.stamp.store(dst.superseded_stamp);
            COH_M(Signal::With([&](Signal::Graph& g) {
                g.Inherit(inheritance,dst.birth,dst.superseded_stamp,note);
            });)
            if (!dst.cuts.empty()) {
                dst.cpu_whole = false;
                dst.superseded.clear();
                for (const auto& cut : dst.cuts) dst.ApplyCut(cut);
            }
            if (!transfers.empty()) cuts.assign(dst.superseded.begin(), dst.superseded.end());
            if (!selftest_running) {
                if (proved) {
                    ++(prefix ? joins.prefix : joins.tracked);
                    (prefix ? joins.prefix_bytes : joins.tracked_bytes) += proved;
                }
                if (unknown) {
                    ++joins.unknown;
                    joins.unknown_bytes += unknown;
                    ++(valid ? joins.short_proof : joins.no_source);
                }
            }
#ifdef NX2_COH_LAZY_JOINS
            }
#endif
        }
        // No leaf nesting. Preserve newer versions including voids; the barrier
        // itself is not a content claim and cannot certify a hand-over.
        for (auto [lo, hi] : unsupported) {
            for (const auto& run : LogPieces(lo, hi)) {
                if (run.newest.seq <= (note.from_stamp >> 1))
                    BlockUnsupported(run.begin, run.end, note.from_stamp >> 1, Origin::Image);
            }
        }
        // A coverage-only source has no replica to hand over. A real copy may
        // nevertheless update an older live alias. Never let this install a gap,
        // override a newer log run (even a void), or mask a skipped same-seq handoff.
        COH_M(Signal::Scope inheriting{inheritance};)
        const View owner = View::Of(Kind::Image, to);
        for (const auto& transfer : transfers) {
            const auto update = [&](u64 lo, u64 hi) {
                if (lo >= hi) return;
                Entry overlap;
                if (!Collect(lo, hi, &overlap, 1)) return;
                for (const auto& run : LogPieces(lo, hi)) {
                    if (run.newest.seq > transfer.seq) continue;
                    if (from) HandedOver(from, to, run.begin, run.end, whole, true);
                    Installation protection{run.begin, run.end, true};
                    std::scoped_lock lock{dir_mutex};
                    ForPieces(run.begin, run.end, [&](Entry& entry) {
                        if (entry.seq < transfer.seq && TakeOver(entry, owner, transfer.seq, transfer.may)) {
                            entry.extent_begin = note.to_begin;
                            entry.extent_end = note.to_end;
                        }
                    });
                }
            };
            u64 at = transfer.begin;
            for (auto [lo, hi] : cuts) {
                if (lo >= transfer.limit) break;
                if (hi <= at) continue;
                update(at, lo);
                at = hi;
            }
            update(at, transfer.limit);
        }
        return result;
    } catch (...) {
        Dropped(Drop::Exception);
        return 0;
    }
}

#include "video_core/nx2_coh_landing.inc"

Ticket FeedStaged(Kind view, u64 image, u64 begin, u64 end, u64 queued) noexcept {
    Ticket ticket = CaptureTicket(view == Kind::Image ? Path::ImagePop : Path::BufferPop,
                                  image, begin, end);
    if (!ticket) {
        return {};
    }
    const u64 version = ticket->version;
    const u64 snapshot = ticket->id;
    try {
        if (Diagnostics && view == Kind::Image && !selftest_running) {
            std::scoped_lock lock{dir_mutex};
            Age& age = ticket_ages[{begin, end}];
            age.queue_peak = (std::max)(age.queue_peak, ticket->recorded - queued);
        }
        std::scoped_lock lock{view_mutex};
        if (view == Kind::Image) {
            image = Registered(image); // (0: not fed; the snapshot is kept for the mirror)
        }
        stage_open[StageIndex(view)].push_back({begin, end, version, image, snapshot, ticket->recorded});
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (view == Kind::BufCopy || image != 0) {
        Staged(view, image, begin, end, version, snapshot);
    }
    return ticket;
}

void FeedStageCommit(Kind view) noexcept {
    if (!on) {
        return;
    }
    try {
        std::scoped_lock lock{view_mutex};
        const size_t index = StageIndex(view);
        stage_queue[index].push_back(std::move(stage_open[index]));
        stage_open[index].clear();
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void FeedStagePop(Kind view) noexcept {
    if (!on) {
        return;
    }
    std::scoped_lock lock{view_mutex};
    stage_popping[StageIndex(view)] = true;
}

void FeedStageRetire(Kind view) noexcept {
    if (!on) {
        return;
    }
    // What the batch staged is no longer owed (what landed took its id out already)
    std::vector<StagedRange> retired;
    {
        std::scoped_lock lock{view_mutex};
        const size_t index = StageIndex(view);
        stage_popping[index] = false;
        auto& queue = stage_queue[index];
        if (!queue.empty()) {
            retired = std::move(queue.front());
            queue.pop_front();
        }
    }
    for (const StagedRange& staged : retired) {
        if (Diagnostics && view == Kind::Image && !selftest_running) {
            std::scoped_lock lock{dir_mutex};
            RecordAge(staged.begin, staged.end, staged.recorded, true);
        }
        Retired(staged.begin, staged.end, staged.snapshot);
    }
}

void FeedLanding(Kind view, u64 image, u64 begin, u64 end) noexcept {
    if ((settle && !selftest_running) || !on || end <= begin) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainLanding));
    // Its version and snapshot. A landing while the cache pops its oldest batch is that
    // batch's, where the batch staged these bytes from this view. Any other is a synchronous
    // download: it holds everything up to now and is nobody's owed snapshot
    u64 version = Coh::seq.load(std::memory_order_relaxed);
    u64 snapshot = 0;
    try {
        std::scoped_lock lock{view_mutex};
        if (view == Kind::Image) {
            image = Registered(image);
        }
        const size_t index = StageIndex(view);
        const auto& queue = stage_queue[index];
        if (stage_popping[index] && !queue.empty()) {
            for (const StagedRange& staged : queue.front()) {
                if (staged.begin < end && begin < staged.end && staged.image == image &&
                    staged.version <= version) {
                    version = staged.version;
                    snapshot = staged.snapshot;
                }
            }
        }
        if (view == Kind::Image && image != 0) {
            // (what it held up to the version is in guest memory)
            ViewRec& landed = view_images.by_handle[image]->second;
            landed.settled = (std::max)(landed.settled, version);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (view == Kind::BufCopy || image != 0) {
        Landed(view, image, begin, end, version, snapshot);
    } else {
        Note(Extra::LandImage); // (an image the feed does not know: it lands as today)
        Note(Extra::LandImageNoEntry);
    }
}

void FeedImageUpload(u64 handle, u64 begin, u64 end) noexcept {
    if (!on || end <= begin) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainUpload));
    bool whole = false;
    try {
        std::scoped_lock lock{view_mutex};
        handle = Registered(handle);
        if (handle == 0) {
            return; // (uploaded before it is registered, or not one device range)
        }
        auto& view = *view_images.by_handle[handle];
        whole = begin <= view.first && view.second.end <= end;
        if (whole) {
            // (all of it is guest memory's bytes now: it holds nothing guest memory lacks)
            view.second.settled = (std::max)(view.second.settled, view.second.slot.stamp.load() >> 1);
            view.second.cuts.clear();
            view.second.superseded.clear();
            view.second.superseded_unknown = false;
            view.second.cpu_whole = false;
        }
    } catch (...) {
        Dropped(Drop::Exception);
        return;
    }
    // The exact form, over the bytes that were uploaded: the image is a holder where guest
    // memory holds the entry's content, and stops being one where stale guest bytes went
    // over what it held
    Uploaded(View::Of(Kind::Image, handle), begin, end);
}

void FeedImageUploads(u64 handle, u64 image_begin,
                      std::span<const std::pair<u64, u64>> ranges) noexcept {
    if (!on) {
        return;
    }
    for (const auto& [lo, hi] : ranges) {
        FeedImageUpload(handle, image_begin + lo, image_begin + hi);
    }
}

void FeedImageLayerUploads(u64 handle, u64 image_begin, u64 layer_stride,
                           std::span<const u32> layers) noexcept {
    if (!on || layer_stride == 0) {
        return;
    }
    for (const u32 layer : layers) {
        const u64 begin = image_begin + u64{layer} * layer_stride;
        FeedImageUpload(handle, begin, begin + layer_stride);
    }
}

void FeedBufferUpload(u64 buffer_addr, std::span<const BufferCopy> copies) noexcept {
    if (!on) {
        return;
    }
    FlushBinds(COH_M(CohMeasure::Key::DrainUpload));
    for (const BufferCopy& copy : copies) {
        const u64 begin = buffer_addr + copy.dst_offset;
        Uploaded(BufView, begin, begin + copy.size);
    }
}

void SetMemory(const u8* (*pointer)(void*, u64), void* context) noexcept {
    host_context = context;
    host_pointer = pointer;
}

namespace {
/// Recording thread: a direct window's access over the host bytes [host_begin, host_end). The
/// entries' pages are walked once per change of what they cover; an access that meets one is
/// counted (ruling 6: these pages would leave direct use).
void DirectAccess(u64 host_begin, u64 host_end, bool write) noexcept {
    static std::vector<std::pair<u64, u64>> runs; // host [begin, end) of the entries' pages
    static u64 runs_epoch = ~u64{0};
    constexpr u64 PageMask = 0xfff;
    if (host_pointer == nullptr || host_end <= host_begin) {
        return;
    }
    Note(Extra::DirectLooked);
    try {
        const u64 epoch = coverage_epoch.load(std::memory_order_relaxed);
        if (epoch != runs_epoch) {
            runs_epoch = epoch;
            runs.clear();
            std::array<Entry, 256> entries;
            for (u64 cursor = 0;;) {
                const u32 count =
                    Collect(cursor, ~u64{0}, entries.data(), static_cast<u32>(entries.size()));
                for (u32 i = 0; i < count; ++i) {
                    for (u64 page = entries[i].begin & ~PageMask; page < entries[i].end;
                         page += PageMask + 1) {
                        const u64 host = reinterpret_cast<u64>(host_pointer(host_context, page));
                        if (host == 0) {
                            continue;
                        }
                        if (!runs.empty() && runs.back().second == host) {
                            runs.back().second = host + PageMask + 1;
                        } else {
                            runs.emplace_back(host, host + PageMask + 1);
                        }
                    }
                }
                if (count < entries.size()) {
                    break;
                }
                cursor = entries[count - 1].end; // (every entry, however many)
            }
            std::ranges::sort(runs);
        }
        const auto it = std::ranges::upper_bound(
            runs, host_begin, {}, [](const auto& run) { return run.second; });
        if (it != runs.end() && it->first < host_end) {
            Tally(write ? Nx2Perf::Counter::CohDirDirectWrite
                        : Nx2Perf::Counter::CohDirDirectRead);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}
} // Anonymous namespace

namespace {
// Witness build 1: how many candidate intervals a guessed access has (accesses by count)
constexpr std::array<const char*, 7> WitnessBins{"0", "1", "2", "3-4", "5-8", "9-16", "17+"};
std::array<std::atomic<u64>, 7> witness_bins{};
std::atomic<u64> witness_max{0};

std::atomic<WitnessHook> witness_hook{nullptr};

/// The candidate intervals of a guessed access over [begin, bound_end): the live images under
/// the bound that do not hold the base. Left in the capture; counted.
void WitnessFill(DepCensus::Capture& capture, u32 access, u64 begin, u64 bound_end) noexcept {
    try {
        DepCensus::WitnessCandidates row{};
        row.access = access;
        {
            std::scoped_lock lock{view_mutex};
            view_images.ForOverlap(begin, bound_end, [&](u64 image_begin, const ViewRec& rec) {
                if (rec.slot.coverage_only) return;
                if (image_begin <= begin && begin < rec.end) {
                    // (the base's image: inside the reach already. It is the control: the
                    // shader is expected to touch it)
                    row.control.second = (std::max)(row.control.second,
                                                    (std::min)(rec.end, bound_end) - begin);
                    return;
                }
                if (row.count < row.intervals.size()) {
                    row.intervals[row.count] = {(std::max)(image_begin, begin) - begin,
                                                (std::min)(rec.end, bound_end) - begin};
                }
                ++row.count;
            });
        }
        const u32 n = row.count;
        const size_t bin =
            n == 0 ? 0 : n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 3 : n <= 8 ? 4 : n <= 16 ? 5 : 6;
        witness_bins[bin].fetch_add(1, std::memory_order_relaxed);
        u64 seen = witness_max.load(std::memory_order_relaxed);
        while (n > seen &&
               !witness_max.compare_exchange_weak(seen, n, std::memory_order_relaxed)) {
        }
        if (n != 0 || row.control.second != 0) {
            capture.witness.push_back(row); // (a control alone still shows that the marks work)
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}
} // Anonymous namespace

void SetWitnessHook(WitnessHook hook) noexcept {
    witness_hook.store(hook, std::memory_order_release);
}

bool WitnessOn() noexcept {
    return witness_hook.load(std::memory_order_relaxed) != nullptr;
}

void NoteWitness(Witness what) noexcept {
    static_assert(static_cast<size_t>(Extra::WitnessRows) -
                          static_cast<size_t>(Extra::WitnessParked) + 1 ==
                      static_cast<size_t>(Witness::Count));
    extras[static_cast<size_t>(Extra::WitnessParked) + static_cast<size_t>(what)].fetch_add(
        1, std::memory_order_relaxed);
}

void FeedAccesses(DepCensus::Capture& capture) noexcept {
    if (!on) {
        return;
    }
    using DepCensus::Access;
    const WitnessHook hook = witness_hook.load(std::memory_order_acquire);
    // Binds held on this thread: an operation that is still open has not committed, so they
    // are an earlier one's and go in first. With the operation closed they are its own (a
    // direct dispatch commits before its reads are captured): they wait for the reads
    if (Coh::g_op.open) {
        FlushHeld(COH_M(CohMeasure::Key::DrainReads));
    }
    capture.dir_handovers = handover_watched.load(std::memory_order_acquire);
    const size_t count = capture.accesses.size();
    for (size_t i = 0; i < count; ++i) {
        const Access& access = capture.accesses[i];
        if (hook != nullptr && access.type == Access::Buffer && access.unproven &&
            access.key == 1 && access.end > access.begin) {
            // The witness: a guessed access through a direct window (keyed by host address),
            // read or written: its candidates by the device address its binder gave
            for (u32 n = 0; n < capture.device_count; ++n) {
                if (capture.device_access[n] == i) {
                    WitnessFill(capture, static_cast<u32>(i), capture.device_addr[n],
                                capture.device_addr[n] + (access.end - access.begin));
                    break;
                }
            }
        }
        if (hook != nullptr && access.write && access.type == Access::Buffer &&
            access.unproven && access.key != 1) {
            // The witness: a guessed write's candidates, as a guessed read's below
            u64 begin = 0;
            u64 bound_end = 0;
            try {
                std::scoped_lock lock{view_mutex};
                const auto it = view_buffers.by_handle.find(access.key);
                if (it != view_buffers.by_handle.end()) {
                    const u64 size = it->second->second.end - it->second->first;
                    if (access.begin < size) {
                        begin = it->second->first + access.begin;
                        bound_end = it->second->first + (std::min)(size, access.reach_end);
                    }
                }
            } catch (...) {
                Dropped(Drop::Exception);
            }
            if (bound_end > begin) {
                WitnessFill(capture, static_cast<u32>(i), begin, bound_end);
            }
        }
        if (access.write || (access.type != Access::Buffer && access.type != Access::Image)) {
            continue; // (a write is fed where it is accepted)
        }
        if (access.type == Access::Buffer && access.key == 1) {
            // A direct window (the capture keys it as guest memory by host address); a
            // guessed size counts for its first page
            DirectAccess(access.begin,
                         access.unproven ? access.begin + 0x1000
                                         : (std::min)(access.end, access.reach_end),
                         false);
            continue;
        }
        // The read's view and bytes, and the views of the other kind it meets
        const bool image = access.type == Access::Image;
        u64 handle = access.key;
        u64 begin = 0;
        u64 end = 0;
        std::vector<Overlap> others;
        try {
            std::scoped_lock lock{view_mutex};
            if (image) {
                handle = Registered(handle);
                if (handle == 0) {
                    continue;
                }
                const auto& view = *view_images.by_handle[handle];
                begin = view.first;
                end = view.second.end;
                others = Overlaps(view_buffers, begin, end);
            } else {
                const auto it = view_buffers.by_handle.find(handle);
                if (it == view_buffers.by_handle.end()) {
                    continue; // (a staging buffer, a direct window: no buffer copy)
                }
                const u64 size = it->second->second.end - it->second->first;
                if (access.begin >= size) {
                    continue;
                }
                begin = it->second->first + access.begin;
                // (the descriptor's end; of a guessed size: its bound)
                end = it->second->first + (std::min)(size, access.reach_end);
                if (!access.unproven) {
                    others = Overlaps(view_images, begin, end);
                }
            }
        } catch (...) {
            Dropped(Drop::Exception);
            continue;
        }
        if (!image && access.unproven) {
            // A guessed size: the one reach rule (Coh::GuessedReadLimit, the read form of the
            // rule the binds' cuts, inherits and mints go by): the base must lie in an image,
            // the read ends with the furthest such image, clipped to the descriptor
            Note(Extra::GuessedReads);
            u8 source = 0;
            const u64 bound_end = end;
            const u64 limit =
                end > begin ? Coh::GuessedReadLimit(begin, end - begin, &source) : begin;
            Note((source & 4) != 0 ? Extra::ReachLockNotHeld : Extra::ReachLockHeld);
            if ((source & 1) != 0) {
                Note(Extra::ReachImageHit);
            }
            if ((source & 2) != 0) {
                Note(Extra::ReachR1Hit);
            }
            WitnessFill(capture, static_cast<u32>(i), begin, bound_end);
            if (limit <= begin) {
                Note(Extra::GuessedEmpty);
                continue;
            }
            end = limit;
            try {
                std::scoped_lock lock{view_mutex};
                others = Overlaps(view_images, begin, end);
            } catch (...) {
                Dropped(Drop::Exception);
                continue;
            }
        }
        if (end <= begin) {
            continue;
        }
        const View reader = image ? View::Of(Kind::Image, handle) : BufView;
        const auto verdict = [&] {
            // What the directory says of the read's bytes now, gaps included, for the worker:
            // the writer, and whether the read's view and guest memory hold the content
            const auto gap = [&](u64 lo, u64 hi) {
                capture.dir.push_back(
                    {lo, hi, 0, static_cast<u32>(i), 0, 0, 0, false, false, false});
            };
            try {
                u64 at = begin;
                while (at < end && Near(at, end)) {
                    std::array<Entry, 64> entries;
                    const u32 found =
                        Collect(at, end, entries.data(), static_cast<u32>(entries.size()));
                    for (u32 n = 0; n < found; ++n) {
                        const Entry& entry = entries[n];
                        if (entry.begin > at) {
                            gap(at, entry.begin);
                        }
                        u64 writer = entry.writer.kind == Kind::Image ? entry.writer.Handle() : 0;
                        if (entry.writer.kind == Kind::Const) {
                            for (u8 r = 0; r < entry.replica_count; ++r) {
                                if (entry.replicas[r].kind == Kind::Image) {
                                    writer = entry.replicas[r].Handle();
                                    break;
                                }
                            }
                        }
                        capture.dir.push_back({entry.begin, entry.end, writer,
                                               static_cast<u32>(i),
                                               entry.writer.kind == Kind::Const
                                                   ? entry.writer.id
                                                   : 0,
                                               static_cast<u8>(entry.writer.kind),
                                               entry.HoldState(reader), entry.Holds(RamView),
                                               entry.announced, entry.unordered});
                        at = entry.end;
                    }
                    if (found < entries.size()) {
                        break;
                    }
                }
                if (at < end) {
                    gap(at, end);
                }
            } catch (...) {
                Dropped(Drop::Exception);
            }
        };
        if (others.empty() && !Near(begin, end)) {
            verdict(); // (one view, no entry: said so)
            continue;
        }
        // The first read under a second view makes the entry before the repair is predicted
        for (const Overlap& other : others) {
            LinkLive(image ? handle : other.handle, other.begin, other.end, SeedAt::Read);
        }
        verdict();
        (void)Used(reader, begin, end);
    }
    if (hook != nullptr) {
        hook(capture); // (the candidates into the operation's witness row)
    }
    // The operation's own writes, now that its reads are fed
    t_held.reads_gen = Coh::g_op.gen;
    t_held.reads_known = true;
    FlushHeld(COH_M(CohMeasure::Key::DrainReads));
}

// ---- EDEN_NX2_COH_DIR_TRACE

namespace {
std::atomic<void (*)(void*)> trace_hook{nullptr};
void* trace_context = nullptr;
} // Anonymous namespace

bool TraceWanted() noexcept {
    if (!Diagnostics) return false;
    static const bool wanted = [] {
        if (settle && CohCensus::on) {
            return true; // first-access sampling of discarded intervals only
        }
        const char* const value = std::getenv("EDEN_NX2_COH_DIR_TRACE");
        const bool asked = value != nullptr && std::string_view{value} == "1";
        if (asked && !(on && CohCensus::on && Coh::mode != Coh::Mode::Off)) {
            LOG_WARNING(HW_GPU, "EDEN_NX2_COH_DIR_TRACE ignored: it needs EDEN_NX2_COH_DIR, the "
                                "census and the fabric on");
            return false;
        }
        return asked;
    }();
    return wanted;
}

void SetTraceHook(void (*hook)(void*), void* context) noexcept {
    trace_context = context;
    trace_hook.store(hook, std::memory_order_release);
}

void TraceNow() noexcept {
    if (const auto hook = trace_hook.load(std::memory_order_acquire); hook != nullptr) {
        hook(trace_context);
    }
}

void TracePresent() noexcept {
#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
    FiveStats frame;
    u64 present{};
#endif
    if (on) {
        std::scoped_lock lock{dir_mutex};
        ++present_count;
#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
        std::scoped_lock graph{Scalar::leaf};
        frame = std::exchange(five, FiveStats{});
        present = present_count;
#endif
    }
#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
    const auto revoked = frame.demand + frame.coverage + frame.partial + frame.attach +
                         frame.detach + frame.retirement + frame.changed_class + frame.retry;
    if (frame.installs || frame.publications || revoked) {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR follower_five frame={} installs={} publications={} "
                 "revoked={} demand={} coverage={} partial={} attach={} detach={} retire={} "
                 "class={} retry={}", present, frame.installs, frame.publications, revoked,
                 frame.demand, frame.coverage, frame.partial, frame.attach, frame.detach,
                 frame.retirement, frame.changed_class, frame.retry);
    }
#endif
    TraceNow();
}

void TracePages(std::vector<std::pair<u64, u64>>& runs, u64 max_pages) noexcept {
    runs.clear();
    constexpr u64 PageBits = 12;
    try {
        std::scoped_lock lock{dir_mutex};
        u64 pages = 0;
        if (settle && CohCensus::on) {
            // Arm each page on introduction. A native store can invalidate the saved
            // value; do not keep sampling the same first page on subsequent presents.
            for (auto& d : discarded) {
                if (!d.armed) {
                    const u64 lo = d.begin & ~u64{4095};
                    const u64 hi = (d.end + 4095) & ~u64{4095};
                    runs.emplace_back(lo, hi);
                    arm_requested += (hi - lo) >> PageBits;
                }
            }
            return;
        }
        for (auto& [begin, entry] : dir_entries) {
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Materialize(entry);
#endif
            if (entry.blocked || entry.writer.kind == Kind::Ram || entry.settled >= entry.seq) {
                continue; // (guest memory's, or settled: nothing a store could cost)
            }
            const u64 last = (entry.end - 1) >> PageBits;
            for (u64 page = entry.begin >> PageBits; page <= last && pages < max_pages; ++page) {
                if (!Coh::PageEpochOpen(page)) {
                    continue; // (protected: its stores are heard)
                }
                if (!runs.empty() && runs.back().second == page << PageBits) {
                    runs.back().second += u64{1} << PageBits;
                } else if (runs.empty() || runs.back().second <= page << PageBits) {
                    runs.emplace_back(page << PageBits, (page + 1) << PageBits);
                } else {
                    continue; // (the page of the entry before)
                }
                ++pages;
            }
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void NoteTraceUntouched(u64 pages) noexcept {
    Note(Extra::TraceUntouched, pages);
}

void NoteTraceArmed(u64 pages) noexcept {
    if (settle && CohCensus::on) {
        std::scoped_lock lock{dir_mutex};
        ++arm_attempts;
        arm_new += pages;
    }
    if (pages != 0) {
        Note(Extra::TracePresents);
        Note(Extra::TraceArmed, pages);
    }
}

void NoteTracedAccess(bool write) noexcept {
    Note(write ? Extra::TraceWriteFirst : Extra::TraceReadFirst);
}

// ---- The production feed (2C-c step 1)

namespace {
std::atomic<u64> gate_fail{}, gate_checked{}, gate_pass{};
#ifdef NX2_COH_DIAG
const bool verify_gate = [] {
    const char* value = std::getenv("EDEN_NX2_COH_GATE");
    return value && std::string_view{value} == "verify";
}();
#endif
bool Interested(u64 begin, u64 size) {
    if (InvalSkip::FlagsIn(begin, size) & InvalSkip::CohBit) return true;
#ifdef NX2_COH_DIAG
    VerifySkipped(begin, size, false);
#endif
    return false;
}
} // Anonymous namespace

#ifdef NX2_COH_DIAG
// Read-only replay of GuestWritten's effects. Snapshot each source under its own leaf;
// recheck the bit there to distinguish a concurrent installation from missed interest.
void VerifySkipped(u64 begin, u64 size, bool batch) noexcept {
    if (batch) GateDecision(GatePath::Survivor, false);
    if (!verify_gate || !size || !on) return;
    ++gate_checked;
    const u64 end = begin + size;
    const auto missed = [&] { return !(InvalSkip::FlagsIn(begin, size) & InvalSkip::CohBit); };
    {
        std::scoped_lock lock{view_mutex};
        bool overlap = false;
        view_images.ForOverlap(begin, end, [&](u64, const ViewRec&) { overlap = true; });
        if (overlap && missed()) ++gate_fail;
    }
    {
        std::scoped_lock lock{dir_mutex};
        auto it = AtOrAfter(begin);
        bool hit = it != dir_entries.end() && it->first < end;
        for (auto [ticket, hi] : TicketsIn(begin, end)) hit |= ticket->end > begin;
        for (const auto& d : discarded) hit |= d.begin < end && begin < d.end;
        if (hit && missed()) ++gate_fail;
    }
    {
        std::scoped_lock lock{announce_mutex};
        for (const auto& a : open_announces)
            if (a.begin < ((end + 4095) & ~u64{4095}) && (begin & ~u64{4095}) < a.end && missed()) ++gate_fail;
    }
    {
        std::scoped_lock lock{log_mutex};
        bool hit = false;
        VisitLog(begin, end, [&](const LogPiece& p) { hit |= p.newest.seq && !p.newest.voided; });
        ForPending([&](u64, const PendingWrite& arm) {
            hit |= arm.begin < end && begin < arm.end;
        });
#ifdef NX2_COH_LEGACY_REACH
        for (size_t i = 0; !hit && i < dirty_count; ++i) {
            const auto& slot = combining[dirty_slots[i]];
            hit = slot.begin < end && begin < slot.limit;
        }
#endif
        if (hit && missed()) ++gate_fail;
    }
}
#endif

#ifdef NX2_COH_MEASURE
void SignalBufferMark(bool modified) noexcept {
    // Physical invalidation may be joined/rounded. Never manufacture a link to
    // the most recent exact store just because their device addresses overlap.
    Signal::Uncompared(&Signal::Counts::uncompared_buffer);
    if (modified) Signal::Uncompared(&Signal::Counts::uncompared_gpu_cut);
}
void SignalHoldRange(u64 begin, u64 end, bool add, bool initialized) noexcept {
    Signal::With([&](Signal::Graph& g) { g.HoldRange(begin,end,add,initialized); });
}
void SignalHoldDirty(u64 begin,u64 end,const std::atomic<u64>& generation,u64 before,
                     std::span<const std::pair<u64,u64>> marked) noexcept {
    Signal::With([&](Signal::Graph& g) {
        g.Dirty(begin,end,generation,before,marked);
    });
}
void SignalFrame(u64 frame, bool complete) noexcept {
    Signal::With([&](Signal::Graph& g) {
        if (g.current && complete) {
            auto& prev = g.frames.at(g.current);
            prev.cells = g.cells.size();
            prev.complete = true;
        }
        g.current = frame;
        if (frame) g.frames.try_emplace(frame);
    });
}
void SignalSkipped(u64 addr, u64 size) noexcept {
    if (!on || !size || (Coh::ProdState() & 1)) return;
    const u64 seq = Coh::CpuSeq();
    if (!seq) return;
    Signal::Delivery delivery;
    Signal::Start(delivery,Signal::Family::Batch,addr,addr+size,seq);
}
#endif

void PrepareStores() noexcept {
    if (on) FlushBinds(COH_M(CohMeasure::Key::DrainBatch));
}

void ProdAnnounce(u64 device_addr, u64 size) noexcept {
    if (!on || size == 0 || (Coh::ProdState() & 1) != 0) {
        return;
    }
    Seen(Flow::Announce, device_addr, device_addr + size, false);
    FeedAnnounce(device_addr, size, false);
}

void ProdRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size, u64 standalone,
               u64 registration) noexcept {
    if (!on || size == 0 || kind == Coh::KindBind || view == Coh::ViewImage) {
        return;
    }
    const u8 state = Coh::ProdState();
    if ((state & 3) != 0) {
        return; // (the fabric's self-test; a materialisation mints nothing)
    }
    const u64 end = device_addr + size;
    const bool epoch = kind == Coh::KindUnprotect || kind == Coh::KindReprotect;
    const Flow flow = epoch ? Flow::Epoch : view == Coh::ViewRam ? Flow::Store : Flow::Write;
    // (a marked store's publication, bit 2, is made in every mode since 2C-c step 2)
    if (flow != Flow::Store) {
        Seen(flow, device_addr, end, (state & 8) != 0 || epoch);
    }
    if ((state & 8) != 0) {
        Note(Extra::BlockPublished);
    }
    if (Diagnostics && (state & 4) != 0) {
        // A marked host store's publication at its section's end: what the fabric off does
        // not have today (precondition 1). Does it meet an entry?
        Note(Extra::MarkedPublished);
        std::array<Entry, 8> pieces;
        const u32 count = Collect(device_addr, end, pieces.data(), static_cast<u32>(pieces.size()));
        bool unsettled = false;
        for (u32 i = 0; i < count; ++i) {
            unsettled |= pieces[i].writer.kind != Kind::Ram && pieces[i].settled < pieces[i].seq;
        }
        if (count != 0) {
            Note(Extra::MarkedMeetsEntry);
        }
        if (unsettled) {
            Note(Extra::MarkedMeetsUnsettled);
        }
    }
    if (epoch) {
        return; // (the census's points feed epochs: they exist only with the fabric on)
    }
    if (view == Coh::ViewRam) {
        // A write to guest memory, fed here in every run. Its number: a CPU publication's own
        // (its section's for a store section's aliases; none for the gather of a collector's
        // rounded chunk, whose exact bytes the section's end published).
        const u64 seq = standalone;
        if (seq == 0) {
            Note(Extra::GatherUnminted);
            return;
        }
        // Only actual publications belong on either side of the feed comparison.
        Seen(flow, device_addr, end, (state & 8) != 0);
        Fed(Flow::Store, device_addr, end);
        FlushBinds(COH_M(CohMeasure::Key::DrainStore));
#ifdef NX2_COH_MEASURE
        Signal::Delivery delivery;
        Signal::Start(delivery,kind == Coh::KindInline ? Signal::Family::Inline : Signal::Family::Guest,
                      device_addr,end,seq);
        Signal::Scope publishing{delivery};
#endif
        const bool interested = Interested(device_addr, size);
        GateDecision((state & 4) ? GatePath::Marked : GatePath::Other, interested);
        if (interested) GuestWritten(device_addr, end, seq);
        return;
    }
    FeedRange(view, kind, certain, device_addr, size, standalone, registration);
}

void CollectedSpill(u64 extra) noexcept {
    if (on) {
        Note(Extra::AliasSpill, extra);
    }
}

void ProdCollected(u64 device_addr, u64 size, u64 seq) noexcept {
    if (!on || size == 0 || seq == 0 || (Coh::ProdState() & 1) != 0) {
        return;
    }
    const u64 end = device_addr + size;
    Note(Extra::CollectedPublished);
    Seen(Flow::Store, device_addr, end, false);
    Fed(Flow::Store, device_addr, end);
    FlushBinds(COH_M(CohMeasure::Key::DrainStore));
#ifdef NX2_COH_MEASURE
    Signal::Delivery delivery;
    Signal::Start(delivery,Signal::Family::Guest,device_addr,end,seq);
    Signal::Scope publishing{delivery};
#endif
    const bool interested = Interested(device_addr, size);
    GateDecision(GatePath::Collected, interested);
    if (interested) GuestWritten(device_addr, end, seq);
}

void ProdVoid(u64 device_addr, u64 size) noexcept {
    if (!on || size == 0 || (Coh::ProdState() & 1) != 0) {
        return;
    }
    // The section's own announce goes (one, by its range); the entries' marks with it unless
    // another open announce still lies on those bytes
    const u64 end = device_addr + size;
    bool found = false;
    bool other = false;
    try {
        std::scoped_lock lock{announce_mutex};
        for (auto it = open_announces.begin(); it != open_announces.end(); ++it) {
            if (it->begin == device_addr && it->end == end) {
                Interest(it->begin, it->end, -1);
                open_announces.erase(it);
                found = true;
                break;
            }
        }
        for (const OpenAnnounce& announce : open_announces) {
            other |= announce.begin < end && device_addr < announce.end;
        }
    } catch (...) {
        Dropped(Drop::Exception);
        return;
    }
    if (found && !other) {
        Unannounced(device_addr, end);
        Note(Extra::AnnounceVoid);
    }
}

void ProdStores(std::span<const std::pair<u64, std::size_t>> ranges, bool classified,
                u64 batch_seq) noexcept {
    if (!on || ranges.empty() || (Coh::ProdState() & 1) != 0) return;
    const u64 seq = batch_seq ? batch_seq : Coh::CpuSeq();
    for (const auto& [addr, size] : ranges) {
        if (!size || !seq) continue;
#ifdef NX2_COH_MEASURE
        Signal::Delivery delivery;
        Signal::Start(delivery,Signal::Family::Batch,addr,addr+size,seq);
        Signal::Scope publishing{delivery};
#endif
        const bool interested = classified || Interested(addr, size);
        GateDecision(classified ? GatePath::Survivor : GatePath::KeepAll, interested);
        if (!interested) continue;
        Seen(Flow::Stores, addr, addr + size, false);
        Fed(Flow::Stores, addr, addr + size);
        Nx2Perf::Add(Nx2Perf::Counter::CohGatePass);
        if constexpr (Diagnostics) ++gate_pass;
        GuestWritten(addr, addr + size, seq);
    }
}

#if defined(NX2_COH_DIAG) && !defined(NX2_COH_LEGACY_IMAGES)
void RecordImage(ImageSlot& slot, u64 stamp) noexcept {
    Seen(Flow::ImageWrite, slot.begin, slot.end, false);
    Fed(Flow::ImageWrite, slot.begin, slot.end);
    if (!selftest_running) ++slot_unlinked;
    if (slot.stamp.word.load() & ImageSlot::Committed::Follower) {
        std::scoped_lock lock{Scalar::leaf};
        if (slot.links->following && slot.links->count > 2) ++overflow_publications;
        if (slot.links->following && slot.links->count == 5) ++five.publications;
    }
    if (CohCensus::on && settle && !(stamp & 1)) {
        std::scoped_lock lock{dir_mutex};
        OverwriteWitness(slot.begin, slot.end, stamp >> 1);
    }
}
#endif

void ProdImageWrite(ImageSlot* slot, u64 handle, u64 device_addr, u64 size, u64 stamp, bool clear,
                    bool defer) noexcept {
    COH_SCOPE(ImageSlot);
    if (!on || handle == 0 || size == 0 || (stamp >> 1) == 0 || (Coh::ProdState() & 3) != 0) {
        return;
    }
#ifdef NX2_COH_MEASURE
    Signal::Delivery delivery;
    Signal::Start(delivery,Signal::Family::Image,device_addr,device_addr+size,stamp >> 1,
                  slot ? slot->birth : 0,stamp & 1);
    Signal::Scope publishing{delivery};
#endif
#ifndef NX2_COH_LEGACY_IMAGES
    if (slot && slot->links && (!defer || !Coh::g_op.open) &&
        slot->Publish(device_addr, device_addr + size, stamp)) {
        COH_COUNT(ImageUnlinked);
#ifdef NX2_COH_DIAG
        RecordImage(*slot, stamp);
#endif
        return;
    }
#endif
    Seen(Flow::ImageWrite, device_addr, device_addr + size, false);
#ifndef NX2_COH_LEGACY_IMAGES
    if (slot && slot->links) {
        auto* pin = Scalar::Accept(*slot, device_addr, device_addr + size, stamp, dir_mutex);
        if (slot->coverage_only) {
            COH_COUNT(ImageCoverage);
            slot->stamp.store((std::max)(slot->stamp.load(), stamp));
            Scalar::Drain(pin);
            Fed(Flow::ImageWrite, device_addr, device_addr + size);
            return;
        }
        if (Diagnostics && !selftest_running) ++slot_linked;
        QueueImageWrite(handle, device_addr, device_addr + size, stamp, clear, pin);
        return;
    }
#else
    if (slot && slot->coverage_only) {
        COH_COUNT(ImageCoverage);
        slot->stamp.store(stamp, std::memory_order_seq_cst);
        Fed(Flow::ImageWrite, device_addr, device_addr + size);
        return;
    }
    if (slot && !slot->linked.load(std::memory_order_seq_cst)) {
        slot->stamp.store(stamp, std::memory_order_seq_cst);
        if (!slot->linked.load(std::memory_order_seq_cst)) {
            COH_COUNT(ImageUnlinked);
            if (Diagnostics && !selftest_running) ++slot_unlinked;
            Fed(Flow::ImageWrite, device_addr, device_addr + size);
            if (CohCensus::on && settle && !(stamp & 1)) {
                std::scoped_lock lock{dir_mutex};
                OverwriteWitness(device_addr, device_addr + size, stamp >> 1);
            }
            return;
        }
    }
    if (Diagnostics && slot && !selftest_running) ++slot_linked;
#endif
    FeedImageWrite(handle, device_addr, device_addr + size, stamp, clear);
}

void ProdUnmap(u64 device_addr, u64 size) noexcept {
    if (on) {
        FeedUnmap(device_addr, size);
    }
}

void ProdBufferBorn(u64 handle, u64 device_addr, u64 size, bool host_only) noexcept {
    if (on && size != 0 && !host_only) {
        // Every buffer-copy write (BufferSide) lies inside a born guest-backed buffer: its
        // pages carry raw GPU order evidence from birth (Coh::Ingress, per 4 KiB page).
        if (Coh::Ingress::active && !selftest_running) [[unlikely]] {
            Coh::Ingress::Raw(device_addr, size);
        }
        FeedBufferBorn(handle, device_addr, device_addr + size);
    }
}

void ProdBufferDead(u64 handle) noexcept {
    if (on) {
        FeedBufferDead(handle);
    }
}

ImageSlot* ProdImageBorn(u64 handle, u64 begin, u64 end, u64 stamp, bool scattered, u64 prefix) noexcept try {
    if (!on || !handle) return nullptr;
    if (scattered && prefix && !stamp && end > begin && prefix <= end - begin) {
        FeedImageBorn(handle, begin, end, 0, true);
        std::unique_lock lock{view_mutex};
        u64 old_begin, old_end;
        if (view_images.Erase(handle, &old_begin, &old_end)) CountImage(old_begin, old_end, -1);
        auto& slot = view_images.Insert(handle, begin, begin + prefix, 0).slot;
        CountImage(begin, begin + prefix, +1);
        slot.coverage_only = true;
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Partial(slot, true); // the cache's full extent is never scalar here
        lock.unlock();
        DiscoverParked(begin, begin + prefix);
#endif
        return &slot;
    }
    if (!scattered && begin < end && stamp) {
        bool inherited = false;
        {
            std::scoped_lock lock{view_mutex};
            const auto prior = view_images.by_handle.find(handle);
            if (!selftest_running && prior == view_images.by_handle.end()) ++joins.late_missing;
            inherited = prior != view_images.by_handle.end() && prior->second->second.joining &&
                        prior->second->first == begin && prior->second->second.end == end &&
                        prior->second->second.slot.stamp.load() == stamp;
            if (!selftest_running && !inherited) {
                if (prior != view_images.by_handle.end()) ++joins.late_mismatch;
                joins.late_bytes += end - begin;
            }
        }
        if (!inherited) {
            // No live predecessor supplied the stamp. Never expose a historical
            // GPU claim over a missed publication, even temporarily at birth.
            const auto baseline = Interest(begin, end, +1);
            struct EndBirth {
                u64 begin, end;
                ~EndBirth() { Interest(begin, end, -1); }
            } end_birth{begin, end};
            if (!selftest_running) ++Counts(Origin::Image).late;
            if (baseline > (stamp >> 1)) {
                for (const auto& piece : LogPieces(begin, end)) {
                    if (piece.newest.seq <= (stamp >> 1))
                        BlockUnsupported(piece.begin, piece.end, stamp >> 1, Origin::Image);
                }
                stamp = 0;
            }
            FeedImageBorn(handle, begin, end, stamp, scattered);
        } else {
            FeedImageBorn(handle, begin, end, stamp, scattered);
        }
    } else {
        FeedImageBorn(handle, begin, end, stamp, scattered);
    }
#ifndef NX2_COH_LEGACY_IMAGES
    if (!scattered && begin < end) DiscoverParked(begin, end);
#endif
    std::scoped_lock lock{view_mutex};
    const auto it = view_images.by_handle.find(handle);
    return it == view_images.by_handle.end() ? nullptr : &it->second->second.slot;
} catch (...) {
    Dropped(Drop::Exception);
    return nullptr;
}

void ProdImageAlias(u64 handle, u64 other) noexcept {
    if (on && handle != other) {
        FeedImageAlias(handle, other);
    }
}

void ProdImageDead(u64 handle) noexcept {
    if (on) {
        FeedImageDead(handle);
    }
}

void ProdBufferLanding(u64 device_addr, u64 size) noexcept {
    if (on && !settle) {
        FeedLanding(Kind::BufCopy, 0, device_addr, device_addr + size);
    }
}

void NoteCompared(Compared outcome) noexcept {
    static_assert(static_cast<size_t>(Extra::CmpSkipped) - static_cast<size_t>(Extra::CmpAgree) +
                      1 ==
                  static_cast<size_t>(Compared::Count));
    extras[static_cast<size_t>(Extra::CmpAgree) + static_cast<size_t>(outcome)].fetch_add(
        1, std::memory_order_relaxed);
    if (outcome == Compared::Miss) {
        Tally(Nx2Perf::Counter::CohDirMiss);
    } else if (Disagrees(outcome)) {
        // (the marked and the unjudged ones too: a disagreement with a known possible cause
        // is not a pass: a skipped cut, a missing view, a withheld repair look the same. Not
        // the repair a write epoch's mark alone withholds: SuppressedEpoch)
        Tally(Nx2Perf::Counter::CohDirDisagree);
    }
}

void NoteSuccessorRead(u64 image, u64 begin, u64 end, u32 handovers, Compared outcome) noexcept {
    if (!on || handovers == 0 || end <= begin) {
        return;
    }
    try {
        std::scoped_lock lock{watch_mutex};
        const size_t count = (std::min<size_t>)(handovers, handover_watch.size());
        for (size_t i = 0; i < count; ++i) {
            HandoverWatch& watch = handover_watch[i];
            if (watch.to != image || end <= watch.begin || watch.end <= begin) {
                continue;
            }
            if (outcome == Compared::Count) {
                ++watch.reads;
                continue;
            }
            ++watch.judged;
            watch.disagreed += outcome == Compared::Miss || Disagrees(outcome) ? 1 : 0;
            if (watch.first == 0xff) {
                watch.first = static_cast<u8>(outcome);
            }
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void Dump() noexcept {
    COH_M(Signal::Dump();)
    constexpr std::array names{"bind", "standalone", "image", "seed", "ticket", "announce"};
    if (on) {
        CohHold::Dump();
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR fast_publications lease={} image={}",
                 lease_fast.load(), image_fast.load());
#ifdef NX2_COH_LAZY_JOINS
        const auto count = [](JoinPath path) {
            return join_paths[static_cast<size_t>(path)].load(std::memory_order_relaxed);
        };
        // tracked/prefix byte totals below are for expanded copies only.
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR recipe deferred={} unsupported={} prefix={} cut={} geometry={} "
                 "witness={} live={} pressure={} rechecks={}", count(JoinPath::Deferred),
                 count(JoinPath::Unsupported), count(JoinPath::Prefix), count(JoinPath::Cut),
                 count(JoinPath::Geometry),
                 count(JoinPath::Witness), count(JoinPath::Live), count(JoinPath::Pressure),
                 join_rechecks.load());
#endif
        // Growth persists across calls; only disposable allocations are spills.
        DumpQueries();
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR join tracked={} prefix={} unknown={} tracked_bytes={} "
                 "prefix_bytes={} unknown_bytes={} no_source={} short_proof={} late_missing={} "
                 "late_mismatch={} late_bytes={}", joins.tracked.load(), joins.prefix.load(),
                 joins.unknown.load(), joins.tracked_bytes.load(), joins.prefix_bytes.load(),
                 joins.unknown_bytes.load(), joins.no_source.load(), joins.short_proof.load(),
                 joins.late_missing.load(), joins.late_mismatch.load(), joins.late_bytes.load());
        for (size_t i = 0; i < registrations.size(); ++i) {
            LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR registration {} late={} blocked_bytes={}",
                     names[i], registrations[i].late.load(), registrations[i].blocked.load());
        }
    }
    if (!Diagnostics) return;
    if (!on) {
        return;
    }
    try {
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR refresh_bytes buffer={} image={} compared_no_copy={}",
                 refresh_buffer.load(), refresh_image.load(), refresh_equal.load());
        DumpLandings();
        DumpPaths();
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR coh_gate_fail={} coh_gate_checked={} coh_gate_pass={}",
                 gate_fail.load(), gate_checked.load(), gate_pass.load());
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR coh_log_diff={} coh_log_queries={}", log_diff.load(), log_queries.load());
        AuditClose();
        // (a bind logged on another thread and never minted)
        const s64 open_audits = audit_open.exchange(0, std::memory_order_relaxed);
        for (s64 i = 0; i < open_audits; ++i) {
            Note(Extra::AuditNoEmit);
        }
        std::string totals;
        for (size_t i = 0; i < TallyCount; ++i) {
            totals += fmt::format("{}{}={}", i == 0 ? "" : " ", TallyNames[i],
                                  tallies[i].load(std::memory_order_relaxed));
        }
        for (size_t i = 0; i < drops.size(); ++i) {
            if (const u64 count = drops[i].load(std::memory_order_relaxed); count != 0) {
                totals += fmt::format(" dropped_{}={}", DropNames[i], count);
            }
        }
        totals += " | witness_candidates";
        for (size_t i = 0; i < witness_bins.size(); ++i) {
            totals += fmt::format(" n{}={}", WitnessBins[i],
                                  witness_bins[i].load(std::memory_order_relaxed));
        }
        totals += fmt::format(" max={} |", witness_max.load(std::memory_order_relaxed));
        for (size_t i = 0; i < extras.size(); ++i) {
            totals += fmt::format(" {}={}", ExtraNames[i],
                                  extras[i].load(std::memory_order_relaxed));
        }
        {
            // (parked cells whose row never came: still waiting at shutdown)
            const auto extra = [](Extra what) {
                return extras[static_cast<size_t>(what)].load(std::memory_order_relaxed);
            };
            const u64 resolved = extra(Extra::WitnessClear) + extra(Extra::WitnessReadOk) +
                                 extra(Extra::WitnessReadUnder) +
                                 extra(Extra::WitnessWriteUnder) +
                                 extra(Extra::WitnessOverflow) +
                                 extra(Extra::WitnessRoutedMaybe);
            const u64 parked = extra(Extra::WitnessParked);
            totals += fmt::format(" witness_parked_end={}", parked > resolved ? parked - resolved : 0);
            // The two feeds: the classes in which the production points did not see exactly
            // what the census's note points fed (a count or the ranges' sum differs)
            u32 differ = 0;
            for (size_t i = 0; i < flows.size(); ++i) {
#ifdef NX2_COH_DIAG
                if (i == static_cast<size_t>(Flow::Bind) && !BindAuditAvailable()) {
                    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR feed bind: unavailable");
                    continue;
                }
#endif
                const FlowTally& flow = flows[i];
                const u64 fed = flow.fed.load(std::memory_order_relaxed);
                const u64 seen = flow.seen.load(std::memory_order_relaxed);
                const bool same = fed == seen && flow.fed_sum.load(std::memory_order_relaxed) ==
                                                     flow.seen_sum.load(std::memory_order_relaxed);
                differ += same ? 0 : 1;
                LOG_INFO(HW_GPU,
                         "EDEN_NX2_COH_DIR feed {}: census fed {} production saw {} ({}) of "
                         "which only with the fabric on {}",
                         FlowNames[i], fed, seen, same ? "same ranges" : "DIFFER",
                         flow.fabric_only.load(std::memory_order_relaxed));
            }
            totals += fmt::format(" feed_diff={} feed_by={}", differ,
                                  CohCensus::on ? "census" : "production");
            if (WitnessOn()) {
                // (of the comparison's skipped cells: the ones whose row was not back)
                const u64 skipped = extra(Extra::CmpSkipped);
                const u64 told = extra(Extra::WitnessSkippedClear) +
                                 extra(Extra::WitnessSkippedHit) +
                                 extra(Extra::WitnessSkippedNoVerdict);
                totals += fmt::format(" witness_skipped_pending={}",
                                      skipped > told ? skipped - told : 0);
            }
        }
        size_t images = 0;
        size_t buffers = 0;
        {
            std::scoped_lock lock{view_mutex};
            totals += fmt::format(" peak_superseded={}", peak_superseded);
            images = view_images.by_handle.size();
            buffers = view_buffers.by_handle.size();
            // The copies out of written sources: how many address pairs, and the busiest
            std::vector<std::pair<u64, std::pair<u64, u64>>> busiest;
            u64 copies = 0;
            for (const auto& [pair, count] : copy_pairs) {
                busiest.push_back({count, pair});
                copies += count;
            }
            std::ranges::sort(busiest, std::greater{});
            std::string text;
            for (size_t i = 0; i < busiest.size() && i < 6; ++i) {
                text += fmt::format(" {:#x}->{:#x} x{}", busiest[i].second.first,
                                    busiest[i].second.second, busiest[i].first);
            }
            LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR copies of written sources: {} over {} address pairs:{}",
                     copies, copy_pairs.size(), text);
        }
        {
            // The watched hand-overs: what the replayed reads through each successor made of it
            static constexpr std::array<const char*, static_cast<size_t>(Compared::Count)>
                OutcomeNames{"agree",          "agree_gpu",        "settled",
                             "announced",      "unordered",        "unjudged",
                             "miss",           "kind",             "writer",
                             "holder",         "settled_differ",   "suppressed_epoch",
                             "suppressed_store", "suppressed_unordered", "skipped"};
            std::scoped_lock lock{watch_mutex};
            // [faulted]: all, judged, disagreed, read but not judged, never read
            std::array<std::array<u32, 5>, 2> sums{};
            for (size_t i = 0; i < handover_watch.size(); ++i) {
                const HandoverWatch& watch = handover_watch[i];
                std::array<u32, 5>& sum = sums[watch.faulted ? 1 : 0];
                ++sum[0];
                sum[1] += watch.judged != 0 ? 1 : 0;
                sum[2] += watch.disagreed != 0 ? 1 : 0;
                sum[3] += watch.judged == 0 && watch.reads != 0 ? 1 : 0;
                sum[4] += watch.reads == 0 ? 1 : 0;
                LOG_INFO(HW_GPU,
                         "EDEN_NX2_COH_DIR handover {} {:#x} -> {:#x} [{:#x}, {:#x}) {}{} "
                         "cells_read {} judged {} disagreed {} first {}",
                         i, watch.from, watch.to, watch.begin, watch.end,
                         watch.whole ? "whole" : "partial", watch.faulted ? " FAULTED" : "",
                         watch.reads, watch.judged, watch.disagreed,
                         watch.first < OutcomeNames.size() ? OutcomeNames[watch.first] : "-");
            }
            for (size_t f = 0; f < 2; ++f) {
                LOG_INFO(HW_GPU,
                         "EDEN_NX2_COH_DIR handover_watch {}: {} judged {} disagreed {} "
                         "read_unjudged {} unread {}",
                         f == 0 ? "applied" : "faulted", sums[f][0], sums[f][1], sums[f][2],
                         sums[f][3], sums[f][4]);
            }
        }
        std::scoped_lock lock{dir_mutex};
        totals += fmt::format(" peak_entries={} peak_index_bytes={}", peak_entries,
                              index_memory.peak.load(std::memory_order_relaxed));
        LOG_INFO(HW_GPU,
                 "EDEN_NX2_COH_DIR since boot: {} | entries {} live images {} buffers {} log "
                 "floor {} hull [{:#x}, {:#x})",
                 totals, dir_entries.size(), images, buffers, LogFloor(),
                 hull_begin.load(std::memory_order_relaxed),
                 hull_end.load(std::memory_order_relaxed));
        u32 shown = 0;
        for (auto& [begin, entry] : dir_entries) {
#ifndef NX2_COH_LEGACY_IMAGES
            Scalar::Materialize(entry);
#endif
            if (shown++ == 64) {
                break;
            }
            std::string holders;
            for (u8 i = 0; i < entry.replica_count; ++i) {
                holders += fmt::format(" {}:{:#x}{}",
                                       KindNames[static_cast<size_t>(entry.replicas[i].kind)],
                                       entry.replicas[i].Handle(),
                                       entry.predicted[i] ? "(predicted)" : "");
            }
            LOG_INFO(HW_GPU,
                     "EDEN_NX2_COH_DIR entry [{:#x}, {:#x}) seq {}{}{}{} writer {}:{:#x} settled "
                     "{} holders{} extent [{:#x}, {:#x})",
                     entry.begin, entry.end, entry.seq, entry.may ? " may" : "",
                     entry.announced ? " announced" : "", entry.unordered ? " unordered" : "",
                     KindNames[static_cast<size_t>(entry.writer.kind)], entry.writer.Handle(),
                     entry.settled, holders, entry.extent_begin, entry.extent_end);
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

void SelfTest() noexcept {
    if (!on) {
        return;
    }
    // Synthetic addresses at the end of the device address space (no mapping uses them); the
    // sequence numbers are the test's own (nothing else has logged yet at boot)
    constexpr u64 Base = (u64{1} << 36) - 0x800000;
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    const u64 perf_log = Nx2Perf::counters.values[static_cast<size_t>(Nx2Perf::Counter::CohDirLog)]
                             .load(std::memory_order_relaxed);
#ifdef NX2_COH_MEASURE
    const bool signal_control = Signal::Control();
    check(signal_control, "signal edge lifetime and negative controls");
    LOG_INFO(HW_GPU, "coh signal: control passed={}", signal_control);
#endif
    selftest_running = true;
    // 1. The log: the newest overlapping record answers; a void record ends history
    LogWrite(Kind::BufCopy, Base, Base + 0x1000, 10, false);
    LogWrite(Kind::BufCopy, Base + 0x800, Base + 0x2000, 12, true);
    LogWrite(Kind::Direct, Base + 0x4000, Base + 0x5000, 11, false);
    LogAnswer a = LogNewest(Base, Base + 0x100);
    check(a.seq == 10 && !a.may && !a.voided, "1: the record over the range");
    a = LogNewest(Base + 0x900, Base + 0xA00);
    check(a.seq == 12 && a.may, "1: the newest of two");
    check(LogNewest(Base + 0x3000, Base + 0x3800).seq == 0, "1: no record, no answer");
    LogVoid(Base, Base + 0x1000, 13, true);
    a = LogNewest(Base, Base + 0x100);
    check(a.seq == 13 && a.voided, "1: a void record ends history");
    // 2. The order of an image against the log (stamp = number * 2 + may)
    check(Order(20 * 2, Base + 0x4000, Base + 0x5000) == Verdict::Image, "2: image newer");
    check(Order(5 * 2, Base + 0x4000, Base + 0x5000) == Verdict::BufCopy, "2: proven write newer");
    check(Order(11 * 2, Base + 0x4000, Base + 0x5000) == Verdict::Unordered, "2: one operation");
    check(Order(5 * 2, Base + 0x1800, Base + 0x2000) == Verdict::Unordered, "2: a may on top");
    check(Order(20 * 2 + 1, Base + 0x4000, Base + 0x5000) == Verdict::Unordered,
          "2: the image's may on top");
    check(Order(5 * 2, Base, Base + 0x100) == Verdict::Unknown, "2: voided after the image");
    check(Order(20 * 2, Base, Base + 0x100) == Verdict::Image, "2: image after the void");
    check(Order(0, Base + 0x6000, Base + 0x7000) == Verdict::Unknown, "2: nothing known");
    // Repeated identical writes combine. Only distinct surviving runs advance the floor.
    for (u64 i = 0; i < log_depth; ++i) {
        LogWrite(Kind::BufCopy, Base + 0x100000 + i * 2, Base + 0x100001 + i * 2, 100 + i, false);
    }
    (void)LogNewest(Base, Base + 1); // drain the combining front
    check(LogFloor() == 13 && LogNewest(Base, Base + 0x1000).seq == 0, "2: the floor");
    check(Order(13 * 2, Base, Base + 0x100) == Verdict::Unknown &&
              Order(14 * 2, Base, Base + 0x100) == Verdict::Image,
          "2: at the floor unknown, above it the image");
    ResetLog();
    log_floor.store(13);
    // 3. The entries: seed only where none is, split and join, cut
    Entry proto;
    proto.begin = Base;
    proto.end = Base + 0x4000;
    proto.seq = 7;
    proto.writer = {Kind::Image, 3, 1};
    proto.AddReplica(proto.writer);
    check(Seed(proto) == 0x4000 && Count() == 1, "3: seeded");
    Entry other = proto;
    other.begin = Base + 0x2000;
    other.end = Base + 0x6000;
    other.seq = 9;
    other.writer = {Kind::BufCopy, 0, 4};
    other.replica_count = 0;
    other.replicas = {};
    other.AddReplica(other.writer);
    check(Seed(other) == 0x2000 && Count() == 2, "3: a seed fills only the gap");
    const View ram{Kind::Ram, 0, 0};
    u64 store_seq = 15;
    const u64 changed = Modify(
        Base + 0x1000, Base + 0x1800,
        [](Entry& entry, void* context) {
            entry.writer = View{Kind::Ram, 0, 0};
            entry.seq = *static_cast<u64*>(context);
            entry.settled = entry.seq;
            entry.replica_count = 0;
            entry.replicas = {};
            entry.AddReplica(entry.writer);
        },
        &store_seq);
    std::array<Entry, 8> pieces{};
    u32 count = Collect(Base, Base + 0x6000, pieces.data(), 8);
    check(changed == 0x800 && count == 4 && pieces[0].end == Base + 0x1000 &&
              pieces[1].writer == ram && pieces[1].seq == 15 && pieces[1].settled == 15 &&
              pieces[1].begin == Base + 0x1000 && pieces[1].end == Base + 0x1800 &&
              pieces[2].writer.kind == Kind::Image && pieces[2].end == Base + 0x4000 &&
              pieces[3].writer.kind == Kind::BufCopy,
          "3: a change splits the entry at its edges");
    check(Cut(Base + 0x1000, Base + 0x1800) == 0x800 && Count() == 3, "3: cut");
    proto.begin = Base + 0x1000;
    proto.end = Base + 0x1800;
    check(Seed(proto) == 0x800 && Count() == 2, "3: equal neighbours are one entry again");
    count = Collect(Base + 0x3F00, Base + 0x4100, pieces.data(), 8);
    check(count == 2 && pieces[0].begin == Base + 0x3F00 && pieces[1].end == Base + 0x4100,
          "3: collected pieces are clipped");
    check(Cut(Base, Base + 0x10000) == 0x6000 && Count() == 0, "3: empty after");
    // 4. The events, on one image A over four pages with a buffer copy X under it
    {
        constexpr u64 A = 0xA0000001;
        constexpr u64 C = 0xC0000001;
        constexpr u64 X = 0xB0000001;
        const View image_a = View::Of(Kind::Image, A);
        const View image_c = View::Of(Kind::Image, C);
        const View buffer_x = View::Of(Kind::BufCopy, X);
        const auto piece_at = [&](u64 at) {
            std::array<Entry, 1> one{};
            return Collect(at, at + 1, one.data(), 1) == 1 ? one[0] : Entry{};
        };
        ImageWritten(A, Base, Base + 0x4000, 20 * 2, false);
        check(Count() == 0, "4: an image nobody else covers makes no entry");
        ImageWritten(A, Base, Base + 0x4000, 20 * 2, true);
        check(Count() == 1 && piece_at(Base).writer == image_a && piece_at(Base).seq == 20,
              "4: first demand: the image is the writer");
        ConstRecorded(Base, Base + 0x4000, 0x55, A, Base, Base + 0x4000, 21);
        Entry e = piece_at(Base);
        check(e.writer.kind == Kind::Const && e.seq == 21 && e.Holds(image_a) && Count() == 1,
              "4: a recorded constant, held by its image");
        Need need = Used(buffer_x, Base, Base + 0x1000);
        check(need.fill == 0x1000 && need.r3 == 0 && piece_at(Base).Holds(buffer_x) &&
                  !piece_at(Base + 0x1000).Holds(buffer_x),
              "4: a buffer use needs the constant filled, over its bytes only");
        check(Used(buffer_x, Base, Base + 0x1000).fill == 0, "4: once");
        BufferWritten(Kind::BufCopy, X, Base + 0x1000, Base + 0x2000, 22, true);
        e = piece_at(Base + 0x1000);
        check(e.writer == buffer_x && e.seq == 22 && e.may && !e.Holds(image_a),
              "4: a buffer write takes its reach");
        need = Used(image_a, Base + 0x1000, Base + 0x2000);
        check(need.r2 == 0x1000 && piece_at(Base + 0x1000).Holds(image_a),
              "4: the image's use needs the buffer copy's bytes");
        CpuStored(Base + 0x2000, Base + 0x2800, 23);
        e = piece_at(Base + 0x2000);
        check(e.writer == RamView && e.seq == 23 && e.settled == 23 && !e.Holds(image_a),
              "4: a CPU store makes its bytes guest memory's");
        Landed(Kind::BufCopy, 0, Base + 0x1000, Base + 0x2000, 22, 0);
        e = piece_at(Base + 0x1000);
        check(e.writer == RamView && e.settled == 22 && e.Holds(RamView) && e.Holds(image_a) &&
                  !e.Holds(buffer_x),
              "4: a landed buffer copy: guest memory holds it");
        HandedOver(A, C, Base, Base + 0x4000, true, false);
        e = piece_at(Base + 0x3000);
        check(e.writer.kind == Kind::Const && e.Holds(image_c) && !e.Holds(image_a),
              "4: a join copy hands the predecessor's place over");
        ImageWritten(C, Base, Base + 0x4000, 24 * 2 + 1, false);
        // (the pieces stay apart where guest memory holds different versions)
        const auto taken = [&](u64 at) {
            const Entry piece = piece_at(at);
            return piece.writer == image_c && piece.seq == 24 && piece.may &&
                   piece.replica_count == 1;
        };
        check(taken(Base) && taken(Base + 0x1000) && taken(Base + 0x2000) && taken(Base + 0x3000),
              "4: an image write takes every entry of its range");
        ViewGone(image_c, Base, Base + 0x4000, Gone::Deleted);
        check(Count() == 0, "4: the last holder gone, the entry is given up");
        // ... a link that forms late is ordered by the log
        constexpr u64 L = Base + 0x8000;
        LogWrite(Kind::BufCopy, L, L + 0x1000, 30, false);
        LogWrite(Kind::BufCopy, L + 0x2000, L + 0x3000, 31, false);
        check(SeedLink(A, X, L, L + 0x1000, 25 * 2, L, L + 0x1000, SeedAt::Birth) ==
                      Verdict::BufCopy &&
                  piece_at(L).writer == buffer_x && piece_at(L).seq == 30,
              "4: a proven buffer write newer than the image");
        check(SeedLink(A, X, L + 0x2000, L + 0x3000, 31 * 2, L, L + 0x3000,
                       SeedAt::Birth) ==
                      Verdict::Unordered &&
                  Count() == 1,
              "4: one operation wrote both: no entry");
        // (cases 1 and 2 left a floor: only a number above it is known to be newer)
        check(SeedLink(A, X, L + 0x4000, L + 0x5000, (LogFloor() + 40) * 2, L, L + 0x5000,
                       SeedAt::Birth) ==
                      Verdict::Image &&
                  piece_at(L + 0x4000).writer == image_a,
              "4: the image newer than everything logged");
        check(Cut(Base, Base + 0x100000) == 0x2000 && Count() == 0, "4: empty after");
    }
    // 5. Order by number, ties, announces, a partial copy, the log cut into pieces
    {
        constexpr u64 A = 0xA0000002;
        constexpr u64 C = 0xC0000002;
        constexpr u64 B5 = Base + 0x40000;
        const View image_a = View::Of(Kind::Image, A);
        const View image_c = View::Of(Kind::Image, C);
        const auto piece_at = [&](u64 at) {
            std::array<Entry, 1> one{};
            return Collect(at, at + 1, one.data(), 1) == 1 ? one[0] : Entry{};
        };
        ImageWritten(A, B5, B5 + 0x4000, 50 * 2, true);
        BufferWritten(Kind::BufCopy, 0, B5, B5 + 0x1000, 40, true);
        check(piece_at(B5).writer == image_a && piece_at(B5).seq == 50,
              "5: an older write that arrives late changes nothing");
        BufferWritten(Kind::BufCopy, 0, B5, B5 + 0x1000, 50, true);
        check(piece_at(B5).unordered && piece_at(B5).writer == image_a &&
                  piece_at(B5).Holds(BufView) && !piece_at(B5 + 0x1000).unordered &&
                  Used(BufView, B5, B5 + 0x1000).r3 == 0,
              "5: one number through two views: the entry is marked unordered");
        BufferWritten(Kind::BufCopy, 0, B5, B5 + 0x1000, 52, false);
        check(!piece_at(B5).unordered && piece_at(B5).writer == BufView,
              "5: the next newer write clears the mark");
        Announced(B5 + 0x1000, B5 + 0x2000, false);
        check(piece_at(B5 + 0x1000).announced && !piece_at(B5 + 0x2000).announced &&
                  Used(BufView, B5 + 0x1000, B5 + 0x2000).r3 == 0 &&
                  Used(BufView, B5 + 0x2000, B5 + 0x3000).r3 == 0x1000,
              "5: nothing is predicted from an announced entry");
        BufferWritten(Kind::BufCopy, 0, B5 + 0x1000, B5 + 0x2000, 51, false);
        check(!piece_at(B5 + 0x1000).announced && piece_at(B5 + 0x1000).writer == BufView,
              "5: the write that takes an announced entry clears the mark");
        Announced(B5 + 0x2000, B5 + 0x3000, false);
        Announced(B5 + 0x2000, B5 + 0x3000, true);
        Unannounced(B5 + 0x2000, B5 + 0x3000);
        check(piece_at(B5 + 0x2000).announced == 2,
              "5: a store's publication resolves its announce, not a write epoch's mark");
        HandedOver(A, C, B5 + 0x3000, B5 + 0x4000, false, true);
        Entry e = piece_at(B5 + 0x3000);
        check(e.writer == image_c && e.may && e.seq == 50 && e.Holds(image_a),
              "5: a partial copy makes the successor a may-writer at the same number");
        check(piece_at(B5 + 0x2000).HoldState(BufView) == 2,
              "5: a predicted transfer makes a holder by prediction only");
        check(Cut(Base, Base + 0x100000) == 0x4000 && Count() == 0, "5: empty after");
        constexpr u64 P = Base + 0x80000;
        LogWrite(Kind::BufCopy, P, P + 0x3000, 60, false);
        LogWrite(Kind::Direct, P + 0x1000, P + 0x2000, 61, true);
        const LogPieces query{P, P + 0x4000};
        const auto pieces = query.view;
        check(pieces.size() == 4 && pieces[0].end == P + 0x1000 && pieces[0].newest.seq == 60 &&
                  pieces[0].newest.kind == Kind::BufCopy && pieces[1].newest.seq == 61 &&
                  pieces[1].newest.kind == Kind::Direct && pieces[1].newest.may &&
                  pieces[2].newest.seq == 60 && pieces[2].begin == P + 0x2000 &&
                  pieces[3].newest.seq == 0 && pieces[3].begin == P + 0x3000,
              "5: the log's records cut a range into pieces, each with its newest");
    }
    // 6. Snapshots land at their version; a void says why
    {
        constexpr u64 A = 0xA0000003;
        constexpr u64 R = Base + 0xC0000;
        const View image_a = View::Of(Kind::Image, A);
        const auto piece_at = [&](u64 at) {
            std::array<Entry, 1> one{};
            return Collect(at, at + 1, one.data(), 1) == 1 ? one[0] : Entry{};
        };
        ImageWritten(A, R, R + 0x1000, 90 * 2, true);
        Staged(Kind::Image, A, R, R + 0x1000, 90, 7001);
        check(piece_at(R).owed_count == 1 && piece_at(R).owed[0] == 7001,
              "6: a staged snapshot is owed");
        Landed(Kind::Image, 0xA00000FF, R, R + 0x1000, 95, 0);
        check(piece_at(R).owed_count == 1 && piece_at(R).settled == 0 &&
                  !piece_at(R).Holds(RamView),
              "6: another image's synchronous landing settles nothing and prunes nothing");
        ImageWritten(A, R, R + 0x1000, 91 * 2 + 1, false);
        Landed(Kind::Image, A, R, R + 0x1000, 90, 7001);
        Entry e = piece_at(R);
        check(e.owed_count == 0 && e.settled == 0 && !e.Holds(RamView) && e.seq == 91,
              "6: a snapshot older than the entry's write settles nothing");
        Staged(Kind::Image, A, R, R + 0x1000, 91, 7002);
        Retired(R, R + 0x1000, 7002);
        check(piece_at(R).owed_count == 0 && piece_at(R).settled == 0,
              "6: a retired snapshot is no longer owed and settles nothing");
        Staged(Kind::Image, A, R, R + 0x1000, 91, 7003);
        Landed(Kind::Image, A, R, R + 0x1000, 91, 7003);
        e = piece_at(R);
        check(e.owed_count == 0 && e.settled == 91 && e.Holds(RamView) && e.writer == image_a,
              "6: the snapshot of the entry's write settles it");
        ConstRecorded(R, R + 0x1000, 0x77, A, R, R + 0x1000, 92);
        Landed(Kind::Image, A, R, R + 0x1000, 92, 0);
        e = piece_at(R);
        check(e.writer.kind == Kind::Const && e.settled == 92 && e.Holds(RamView),
              "6: the landing of the image that holds a constant settles the constant");
        check(Cut(Base, Base + 0x100000) == 0x1000 && Count() == 0, "6: empty after");
        constexpr u64 Q = Base + 0xD0000;
        LogVoid(Q, Q + 0x1000, 70, true);
        Link(A, 60 * 2, 0, Q, Q + 0x1000, Q, Q + 0x3000, false, SeedAt::Birth);
        check(Count() == 0, "6: guest memory superseded the image's bytes: no entry");
        Link(A, 80 * 2 + 1, 0, Q, Q + 0x1000, Q, Q + 0x3000, false, SeedAt::Birth);
        check(piece_at(Q).writer == image_a && piece_at(Q).may,
              "6: an image written after the store owns the bytes");
        LogVoid(Q + 0x2000, Q + 0x3000, 70, false);
        Link(A, 60 * 2 + 1, 0, Q + 0x2000, Q + 0x3000, Q, Q + 0x3000, false, SeedAt::Birth);
        check(piece_at(Q + 0x2000).writer == image_a && piece_at(Q + 0x2000).seq == 60,
              "6: a lost buffer copy leaves the image's bytes standing");
        Link(A, 60 * 2, 60, Q + 0x1000, Q + 0x2000, Q, Q + 0x3000, false, SeedAt::Birth);
        check(piece_at(Q + 0x1000).writer.kind == Kind::None,
              "6: an image settled at its stamp holds nothing guest memory lacks");
        check(Cut(Base, Base + 0x100000) == 0x2000 && Count() == 0, "6: empty after the links");
    }
    // 7. The injected faults: each class, forced once, leaves the entries without what its
    // event would have done (the comparison with the oracle then has something to find)
    {
        constexpr u64 A = 0xA0000004;
        constexpr u64 C = 0xC0000004;
        constexpr u64 F = Base + 0xE0000;
        const View image_a = View::Of(Kind::Image, A);
        const View image_c = View::Of(Kind::Image, C);
        const auto piece_at = [&](u64 at) {
            std::array<Entry, 1> one{};
            return Collect(at, at + 1, one.data(), 1) == 1 ? one[0] : Entry{};
        };
        fault_forced = Fault::Seed;
        SeedOwner(image_a, F, F + 0x1000, 100, false, F, F + 0x1000, SeedAt::Birth);
        fault_forced = Fault::None;
        check(Count() == 0, "7: seed fault: no entry where a link forms");
        SeedOwner(image_a, F, F + 0x1000, 100, false, F, F + 0x1000, SeedAt::Birth);
        fault_forced = Fault::Cut;
        CpuStored(F, F + 0x800, 101);
        fault_forced = Fault::None;
        // (piece_at clips to the byte asked for: the whole entry is still one, and the image's)
        check(piece_at(F).writer == image_a && piece_at(F + 0x900).writer == image_a &&
                  Count() == 1,
              "7: cut fault: a store leaves the bytes with the GPU writer");
        fault_forced = Fault::HandOver;
        HandedOver(A, C, F, F + 0x1000, true, true);
        fault_forced = Fault::None;
        check(!piece_at(F).Holds(image_c), "7: hand-over fault: the successor holds nothing");
        // (stamp: through the feed, which needs the image registered and a buffer under it)
        FeedBufferBorn(0xB0000004, F, F + 0x1000);
        FeedImageBorn(A, F, F + 0x1000, 100 * 2, false);
        fault_forced = Fault::Stamp;
        FeedImageWrite(A, F, F + 0x1000, 102 * 2, false);
        fault_forced = Fault::None;
        check(piece_at(F).seq == 100, "7: stamp fault: the image write is not fed");
        FeedImageWrite(A, F, F + 0x1000, 102 * 2, false);
        check(piece_at(F).seq == 102, "7: ... and without the fault it is");
        FeedImageDead(A);
        FeedBufferDead(0xB0000004);
        check(Cut(Base, Base + 0x100000) == 0 && Count() == 0, "7: empty after");
    }
    {
        // 8. The published stores by range: one elsewhere does not disturb a verdict; one over
        // the bytes' granules does, in flight and after its end, for a generation read before
        const u64 S = Base + 0x200000;
        const u64 gen = store_gen.load(std::memory_order_relaxed);
        check(StoresOver(gen, S, S + 0x1000) == Stores::Quiet, "8: no store, quiet");
        const bool named = StoreStarts(S + 0x40000, S + 0x41000);
        check(named && StoresOver(gen, S, S + 0x1000) == Stores::Quiet,
              "8: a store in flight elsewhere");
        check(StoresOver(gen, S + 0x48000, S + 0x48100) == Stores::Flying,
              "8: a store in flight in the bytes' granule");
        StoreEnds(S + 0x40000, S + 0x41000, named);
        check(StoresOver(gen, S + 0x40800, S + 0x40900) == Stores::Moved,
              "8: a store published over the bytes since");
        check(StoresOver(gen, S, S + 0x1000) == Stores::Quiet, "8: a store published elsewhere");
        check(StoresOver(gen + 1, S + 0x40800, S + 0x40900) == Stores::Quiet,
              "8: a generation read after it");
        check(StoresOver(gen + 1 - StoreRecent - 1, S, S + 0x1000) == Stores::Moved,
              "8: more stores since than are kept");
        // Check the directory itself, not the diagnostic trial or watch counters.
        constexpr u64 A = 0xA0000008, C = 0xC0000008;
        ImageWritten(A, S, S + 0x1000, 110 * 2, true);
        Entry expected = Owned(View::Of(Kind::Image, A), S, S + 0x1000, 110, false, S, S + 0x1000);
        const auto matches = [&] {
            Entry actual{};
            return Count() == 1 && Collect(S - 1, S + 0x1001, &actual, 1) == 1 &&
                   actual.begin == S && actual.end == S + 0x1000 && actual.SameAs(expected);
        };
        check(matches(), "8: only the source holds the original version");
        HandedOver(C, A, S, S + 0x1000, true, true);
        check(matches(), "8: no change without source ownership");
        HandedOver(A, C, S, S + 0x1000, true, true);
        expected.replicas[1] = View::Of(Kind::Image, C);
        expected.replica_count = 2;
        check(matches(), "8: whole copy adds exactly one real holder and keeps the writer");
        HandedOver(A, C, S, S + 0x1000, true, true);
        const bool repeat = matches();
        check(repeat, "8: repeated hand-over preserves bounds, version, holders and debt");
        // Negative: change only the new replica's prediction bit, as a bad
        // second hand-over could. The same full-entry predicate must fail.
        Modify(S, S + 0x1000, [](Entry& e, void*) { e.predicted[1] = true; }, nullptr);
        const bool caught = !matches();
        check(caught, "8: a mutated repeat must be detected");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR repeat_control stable={} caught={}", repeat, caught);
        check(Cut(Base, Base + 0x400000) == 0x1000 && Count() == 0, "8: empty after");
    }
    {
        // 9. Force both splits of a partial CPU store to fail on a staged image.
        constexpr u64 A = 0xA0000009;
        ImageWritten(A, Base, Base + 0x1000, 120 * 2, true);
        Staged(Kind::Image, A, Base, Base + 0x1000, 120, 9001);
        entry_limit = Count();
        CpuStored(Base + 4, Base + 8, 121);
        entry_limit = EntryCap;
        ImageWritten(A, Base, Base + 0x1000, 122 * 2 + 1, true);
        Entry e;
        check(Collect(Base, Base + 0x1000, &e, 1) == 1 && e.blocked && e.seq == 121 &&
                  e.writer == UnknownView && e.replica_count == 0 && e.settled == 0 &&
                  e.owed_count == 1 && e.owed[0] == 9001 && !WroteIt(e, Kind::Image, A) &&
                  extras[static_cast<size_t>(Extra::CpuSplitBlocked)].load() == 1,
              "9: refused split blocks the old image, no invented settlement");
        CpuStored(Base, Base + 0x1000, 123);
        check(Collect(Base, Base + 0x1000, &e, 1) == 1 && !e.blocked && e.settled == 123 &&
                  e.Holds(RamView), "9: a full store supersedes the barrier");
        check(Cut(Base, Base + 0x1000) == 0x1000 && Count() == 0, "9: empty after");
        ViewRec rec;
        for (u64 n = 0; n < 128; ++n) {
            Supersede(rec, n * 4, n * 4 + 2);
        }
        check(!rec.superseded_unknown && rec.superseded.size() == 128,
              "9: all disjoint CPU runs retained");
        Supersede(rec, 2, 508);
        check(rec.superseded.size() == 1 && rec.superseded.front().first == 0 &&
                  rec.superseded.front().second == 510, "9: touching runs coalesce");
    }
    {
        // 10. A buffer-only snapshot, a late link, remap, and the two-owner exit.
        const u64 saved = Coh::seq.exchange(200);
        constexpr u64 F = Base + 0x300000;
        constexpr u64 A = 0xA0000010;
        LogWrite(Kind::BufCopy, F, F + 0x1000, 130, false);
        BufferSide(Kind::BufCopy, F, F + 0x1000, 130, false);
        const Ticket old = FeedStaged(Kind::BufCopy, 0, F, F + 0x1000);
        FeedStageCommit(Kind::BufCopy);
        check(old && Count() == 0, "10: staging a lone buffer creates no demand");
        SeedOwner(BufView, F, F + 0x1000, 130, false, F, F + 0x1000, SeedAt::Birth);
        const auto decide = [&](const Ticket& ticket) {
            Entry e;
            return ticket && !ticket->runs.empty() && Collect(F, F + 1, &e, 1) == 1
                       ? Judge(*ticket, ticket->runs.front(), &e, F) : Decision::NoProof;
        };
        check(decide(old) == Decision::Admit, "10: a late link adopts the queued snapshot");
        FeedUnmap(F + 0x1000, 0x1000);
        check(decide(old) == Decision::Admit, "10: unrelated unmap leaves the ticket intact");
        FeedUnmap(F, 0x1000);
        SeedOwner(BufView, F, F + 0x1000, 130, false, F, F + 0x1000, SeedAt::Birth);
        check(decide(old) == Decision::Unmapped, "10: a remap cannot revive a ticket");
        FeedStageRetire(Kind::BufCopy);
        ConstRecorded(F, F + 0x1000, 0x55, A, F, F + 0x1000, 140);
        Filled(F, F + 0x1000, 0x55);
        const Ticket fill = CaptureTicket(Path::BufferSync, 0, F, F + 0x1000);
        check(decide(fill) == Decision::Admit, "10: R1 filled a proven replica");
        CpuStored(F + 32, F + 64, 141);
        const auto plan = PlanPage(*fill, F, F, F + 64, 0, 0, {});
        check(plan.written[0] == 0xffffffff && Count() == 3, "10: mixed-owner exact mask");
        check(CohHold::TestRefused(F), "10: refusal keeps a prior owed hold");
        check(CohHold::TestForced(F) && decide(fill) == Decision::Cancelled && Count() == 3,
              "10: forced exit cancels the queued source");
        if (settle) {
            Entry parts[3];
            check(Collect(F, F + 4096, parts, 3) == 3 && parts[0].blocked && parts[2].blocked &&
                      !parts[0].replica_count && !parts[2].replica_count &&
                      parts[0].settled < 140 && parts[2].settled < 140 && !OwesPage(F) &&
                      parts[1].writer == RamView && parts[1].settled == 141,
                  "10: live exit abandons GPU claims without minting or touching the CPU run");
        }
        FeedUnmap(F, 0x1000);
        // 11. A store between the queued image write and its first demand owns a RAM gap.
        FeedImageBorn(A, F, F + 0x1000, 150 * 2, false);
        GuestWritten(F + 16, F + 20, 151);
        const Ticket image = FeedStaged(Kind::Image, A, F, F + 0x1000);
        FeedStageCommit(Kind::Image);
        const auto mixed = PlanPage(*image, F, F, F + 64, 0, 0, {});
        check(mixed.written[0] == ~(u64{15} << 16) && mixed.upload == mixed.written,
              "11: CPU bytes survive the first image snapshot");
        FeedStageRetire(Kind::Image);
        FeedImageDead(A);
        ConstRecorded(F, F + 0x1000, 0x77, A, F, F + 0x1000, 160);
        Filled(F, F + 0x1000, 0x77);
        BufferWritten(Kind::BufCopy, 0, F, F + 0x1000, 161, true);
        const Ticket written = CaptureTicket(Path::BufferSync, 0, F, F + 0x1000);
        check(decide(written) == Decision::Admit, "11: fill then may-write is a proven source");
        FeedUnmap(F, 0x1000);
        check(Count() == 0, "11: empty after");
        if (settle) {
            // 12. Real landing into isolated backing, not a verdict-only test. The two
            // pop queues are independent: an older buffer copy lands after the image.
            std::array<u8, 4096> ram{};
            const auto saved_pointer = host_pointer;
            void* const saved_context = host_context;
            const auto chunks = pending_chunks;
            pending_chunks = nullptr;
            SetMemory([](void* data, u64 at) -> const u8* {
                return (at & ~u64{4095}) == F ? static_cast<u8*>(data) + (at - F) : nullptr;
            }, ram.data());
            SeedOwner(BufView, F, F + 128, 180, false, F, F + 128, SeedAt::Birth);
            const auto stale = FeedStaged(Kind::BufCopy, 0, F, F + 128);
            FeedStageCommit(Kind::BufCopy);
            FeedImageBorn(A, F, F + 128, 181 * 2, false);
            ImageWritten(A, F, F + 128, 181 * 2, false);
            const auto latest = FeedStaged(Kind::Image, A, F, F + 128);
            FeedStageCommit(Kind::Image);
            std::array<u8, 128> bytes{};
            bytes.fill(0x5a);
            FeedStagePop(Kind::Image);
            const u64 good = LandGuest(latest, F, F + 128, false, bytes.data());
            FeedStageRetire(Kind::Image);
            bytes.fill(0xa5);
            FeedStagePop(Kind::BufCopy);
            const u64 bad = LandGuest(stale, F, F + 128, false, bytes.data());
            FeedStageRetire(Kind::BufCopy);
            Entry final;
            check(good == 128 && bad == 0 && Collect(F, F + 128, &final, 1) == 1 &&
                      final.settled == 181 && !final.owed_count && !OwesPage(F) &&
                      std::all_of(ram.begin(), ram.begin() + 128, [](u8 b) { return b == 0x5a; }),
                  "12: image then superseded buffer pop");
            LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR late_pop image={} old_buffer={}", good, bad);
            if (CohCensus::on) {
                // 13. Exercise each bucket once. The repeated read and subsequent
                // overwrite of the first two bytes must not consume them again.
                Interest(F, F + 5, +1);
                discarded.push_back({F, F + 5, 181, View::Of(Kind::Image, A), {}});
                auto sample = SampleDiscard(A, F, F + 5);
                TraceConfirmed(F, F + 4096);
                OverwriteWitness(F + 2, F + 3, 182);
                OverwriteWitness(F + 3, F + 4, ~u64{0}, true);
                WitnessRead(F, 4);
                WitnessRead(F, 2, ram.data());
                OverwriteWitness(F, F + 2, 183);
                const u64 early = awaiting;
                if (sample) {
                    ResolveDiscard(sample, {0x5a, 0xa5, 0xa5, 0xa5, 0x5a}, {});
                }
                const auto left = Remaining();
                check(early == 2 && !awaiting && !left.unknown && !left.unarmed &&
                      left.untouched == 1 && retired_bytes == 1 && replaced_bytes == 1 &&
                      witnessed == 2 && different == 1,
                      "13: abandon witness disjoint first-access accounting");
                LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR abandon_control early={} compared={} "
                         "differing_reads={} unavailable={} overwritten={} retired={} untouched={}",
                         early, witnessed, different, unavailable, replaced_bytes, retired_bytes,
                         left.untouched);
                for (auto& d : discarded) Interest(d.begin, d.end, -1);
                discarded.clear();
                awaiting = unavailable = different = witnessed = captured_bytes = 0;
                retired_bytes = replaced_bytes = lost_trace = 0;
                testing_refresh = true;
                const u64 word = F + 256;
                SeedOwner(BufView, word, word + 4, 200, false, word, word + 4, SeedAt::Birth);
                Uploaded(BufView, word, word + 4, true);
                Entry unchanged;
                const bool equal = discarded.empty() && Collect(word, word + 4, &unchanged, 1) &&
                                   unchanged.writer == BufView && !unchanged.blocked;
                const std::array<BufferCopy, 1> upload{{{0, 0, 4}}};
                FeedBufferUpload(word, upload);
                auto old_buffer = SampleDiscard(0, word, word + 4, true);
                const std::array<u8, 4> consumed{1, 2, 3, 4};
                WitnessRead(word, 4, consumed.data());
                const bool deferred = awaiting == 4;
                if (old_buffer) ResolveDiscard(old_buffer, {1, 2, 3, 4}, {});
                const auto owner = View::Of(Kind::Image, A);
                SeedOwner(owner, word + 4, word + 8, 201, false, word + 4, word + 8, SeedAt::Birth);
                Uploaded(owner, word + 4, word + 8);
                auto old_image = SampleDiscard(A, word + 4, word + 8);
                if (old_image) ResolveDiscard(old_image, {1, 2, 3, 5}, {});
                WitnessRead(word + 4, 4, consumed.data());
                testing_refresh = false;
                check(equal && deferred && old_image && old_buffer && witnessed == 8 &&
                      different == 1 && !unavailable && !awaiting && discarded.empty(),
                      "13: pre-refresh buffer and image values, equal comparison is not a copy");
                LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR refresh_control equal={} deferred={} "
                         "compared={} differing={} unavailable={}", equal, deferred, witnessed,
                         different, unavailable);
                awaiting = unavailable = different = witnessed = captured_bytes = discard_bytes = 0;
            }
            FeedImageDead(A);
            FeedUnmap(F, 4096);
            SetMemory(saved_pointer, saved_context);
            pending_chunks = chunks;
        }
        Coh::seq.store(saved);
    }
    if constexpr (Diagnostics) {
        constexpr u64 test = Base + 0x740000;
        const u64 saved = Coh::seq.load();
        std::atomic<bool> minted{}, installed{};
        std::thread setter([&] {
            while (!minted.load()) std::this_thread::yield();
            LogAppend(Kind::BufCopy, test, test + 64, saved + 2, false, false);
            BufferSide(Kind::BufCopy, test, test + 64, saved + 2, false);
            installed.store(true);
        });
        const auto delayed = Coh::seq.fetch_add(1) + 1;
        minted.store(true);
        while (!installed.load()) std::this_thread::yield();
        const bool observed = Interested(test, 64);
        if (observed) GuestWritten(test, test + 64, delayed);
        setter.join();
        check(observed && LogNewest(test, test + 64).seq == saved + 2,
              "14: delayed store sees registration but cannot void a newer bind");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR coh_gate_delay observed={} newer={}", observed,
                 LogNewest(test, test + 64).seq == saved + 2);
        Coh::seq.store(saved);
    }
    if (settle) {
        // 15. Use the same production entry points with or without the observer.
        constexpr u64 F = Base + 0x620000, A = 0xA0000015, Scaled = 0xC0000015;
        const u64 saved = Coh::seq.exchange(301);
        SeedOwner(BufView, F, F + 4096, 301, false, F, F + 4096, SeedAt::Birth);
        const auto queued = CaptureTicket(Path::BufferPop, 0, F, F + 4096);
        ProdAnnounce(F, 16);
        Entry current;
        const bool announced = Collect(F, F + 1, &current, 1) == 1 && (current.announced & 1);
        const u64 store = Coh::seq.fetch_add(1) + 1;
        ProdRange(Coh::ViewRam, Coh::KindCpu, true, F, 16, store);
        const bool written = Collect(F, F + 1, &current, 1) == 1 && current.writer == RamView &&
                             current.seq == store && !current.announced && queued &&
                             !queued->runs.empty() &&
                             Judge(*queued, queued->runs.front(), &current, F) == Decision::Cancelled;
        ProdUnmap(F, 4096);
        const bool unmapped = queued && !queued->runs.empty() && !Count() &&
                              Judge(*queued, queued->runs.front(), nullptr, F) == Decision::Unmapped;
        check(announced && written && unmapped, "15: production announce, live ticket cut and unmap");

        // 16. A parked image and its scaled handle must not name a recycled lifetime.
        auto* slot = ProdImageBorn(A, F, F + 4096, 0, false);
        ProdImageAlias(A, Scaled);
        ProdImageWrite(slot, Scaled, F, 4096, 302 * 2, false);
        const bool stamped = slot && slot->stamp.load() == 302 * 2;
        const auto parked = FeedStaged(Kind::Image, Scaled, F, F + 4096);
        FeedStageCommit(Kind::Image);
        std::array<u8, 4096> backing{}, pixels{};
        const auto pointer = host_pointer;
        void* const context = host_context;
        const auto chunks = std::exchange(pending_chunks, nullptr);
        SetMemory([](void* data, u64 at) -> const u8* {
            return (at & ~u64{4095}) == F ? static_cast<u8*>(data) + (at - F) : nullptr;
        }, backing.data());
        FeedStagePop(Kind::Image);
        const auto landed = LandGuest(parked, F, F + 4096, false, pixels.data());
        FeedStageRetire(Kind::Image);
        SetMemory(pointer, context);
        pending_chunks = chunks;
        const bool normalized = parked && parked->source == View::Of(Kind::Image, A) &&
                                slot && slot->linked.load();
        ProdImageDead(Scaled);
        const bool gone = !Registered(A) && !Registered(Scaled);
        auto* replacement = ProdImageBorn(A, F, F + 4096, 0, false);
        const bool fresh = replacement && parked && landed == 4096 && !replacement->stamp.load() &&
                           view_images.by_handle.at(A)->second.birth != parked->birth &&
                           !FinishImage(parked, true);
        ProdImageAlias(A, Scaled);
        ProdImageWrite(replacement, Scaled, F, 4096, 303 * 2, false);
        const bool reused = stamped && normalized && gone && fresh &&
                            replacement->stamp.load() == 303 * 2;
        check(reused, "16: parked scaled ticket cannot settle a new slot incarnation");
        ProdImageDead(A);
        ProdUnmap(F, 4096);
        Coh::seq.store(saved);
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR production_control diag={} announce={} write={} "
                 "unmap={} scale_reuse={}", Diagnostics, announced, written, unmapped, reused);
    }
    if (settle) {
        // 17. The model's delayed first registration: the GPU already minted 1,
        // and a completed CPU store minted 2 before any subscription was present.
        ResetLog();
        constexpr u64 F = Base + 0x690000;
        const u64 saved = Coh::seq.exchange(0);
        const auto mint = [] { return Coh::seq.fetch_add(1) + 1; };
        const u64 old = mint();
        const u64 cpu = mint();
        const bool skipped = !Interested(F, 64);
        ProdCollected(F, 64, cpu);
        // Negative control: the old unguarded insertion produces the stale claim.
        LogWrite(Kind::BufCopy, F, F + 64, old, true);
        const auto unguarded = LogNewest(F, F + 64);
        const bool reproduced = unguarded.seq == old && !unguarded.voided;
        check(reproduced, "17: old unguarded rule exposes the stale claim");
        ResetLog();
        FeedBind(Kind::BufCopy, F, F + 64, old, 0);
        FlushBinds();
        const auto late = LogNewest(F, F + 64);
        const auto ticket = CaptureTicket(Path::BufferSync, 0, F, F + 64);
        Entry entry;
        const bool blocked = skipped && late.voided && late.may && late.seq == old &&
                             Collect(F, F + 64, &entry, 1) == 1 && entry.blocked &&
                             entry.writer == UnknownView && !entry.replica_count && !entry.settled && ticket &&
                             !PlanPage(*ticket, F, F, F + 64, 0, 0, {}).written[0];
        check(blocked, "17: a skipped newer CPU write forbids the late first claim");
        ProdUnmap(F, 4096);
        ResetLog();
        // 18. Pre-arm before the mint. A newer partial cut removes only the
        // middle and a different address advancing the clock removes nothing.
        Coh::seq.store(0);
        const auto arm = ArmWrite(F, F + 64);
        const auto claim = mint();
        const auto early = CaptureTicket(Path::BufferSync, 0, F, F + 64);
        check(early && !PlanPage(*early, F, F, F + 64, 0, 0, {}).written[0],
              "18: interest is not a readable gap while a writer installs");
        ProdCollected(F + 16, 16, mint());
        FeedBind(Kind::BufCopy, F, F + 64, claim, arm);
        FlushBinds();
        const LogPieces query{F, F + 64};
        const auto runs = query.view;
        const bool partial = runs.size() == 3 && runs[0].newest.seq == 1 && runs[0].end == F + 16 &&
            runs[1].newest.voided && runs[1].newest.kind == Kind::Ram && runs[1].newest.seq == 2 &&
            runs[1].end == F + 32 && runs[2].newest.seq == 1 && !runs[2].newest.voided;
        check(partial, "18: both neighbors survive a crossing CPU cut");
        const auto next_arm = ArmWrite(F + 64, F + 128);
        const auto next = mint();
        ProdCollected(F + 0x10000, 16, mint());
        FeedBind(Kind::BufCopy, F + 64, F + 128, next, next_arm);
        FlushBinds();
        const auto other = LogNewest(F + 64, F + 128);
        const bool unrelated = other.seq == next && !other.voided;
        check(unrelated, "18: unrelated tick does not block a pre-armed range");
        ProdUnmap(F, 4096);
        ResetLog();
        // 19. A void outranks a stale late claim just as a positive run does.
        Coh::seq.store(0);
        const auto first = mint();
        const auto newer_arm = ArmWrite(F, F + 64);
        FeedBind(Kind::BufCopy, F, F + 64, mint(), newer_arm);
        FlushBinds();
        ProdCollected(F, 64, mint());
        FeedBind(Kind::BufCopy, F, F + 64, first, 0);
        FlushBinds();
        const auto cut = LogNewest(F, F + 64);
        const bool kept = cut.seq == 3 && cut.voided && !cut.may && cut.kind == Kind::Ram;
        check(kept && !active_writes.load(), "19: stamp 1, run 2, CPU void 3, late arm");
        ProdUnmap(F, 4096);
        Coh::seq.store(saved);
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR registration_control skipped={} blocked={} "
                 "partial={} unrelated={} kept_void={} old_stale={}", skipped, blocked, partial, unrelated, kept, reproduced);
    }
    if (settle) {
        // 20. Sixteen disjoint copied spans. Only the first source is a regular
        // image; the other fifteen extend beyond their mapped payload. The CPU
        // takes one byte between writes 2 and 3. A later copy must not reclaim it.
        constexpr u64 F = Base + 0x660000, A = 0xA0000100, D = 0xD0000100;
        constexpr u64 stride = 512, end = F + 16 * stride;
        const u64 saved = Coh::seq.load();
        using VideoCore::Surface::PixelFormat;
        ImageInfo slice{};
        slice.type = ImageType::e3D;
        slice.size = {16, 8, 1};
        slice.format = PixelFormat::A8B8G8R8_UNORM;
        slice.block = {0, 0, 4};
        auto volume = slice;
        volume.size.depth = 16;
        const auto offsets = CalculateSliceOffsets(volume);
        bool geometry = offsets.size() == 16 && CalculateGuestSizeInBytes(slice) == 16 * stride;
        // Reinterpret 16x16 RGBA16 blocks as one 64x64 BC4 subresource.
        // Compare the actual runs in the last, padded slice against independently
        // swizzled texel markers (zero elsewhere, no padded byte touched).
        auto blocks = slice;
        blocks.size = {16, 16, 1};
        blocks.format = PixelFormat::R16G16B16A16_UINT;
        auto compressed = volume;
        compressed.size = {64, 64, 64};
        compressed.format = PixelFormat::BC4_UNORM;
        const auto last_offset = CalculateSliceOffsets(compressed).back();
        const auto bytes = CalculateGuestSizeInBytes(compressed);
        const std::array alias_copy{ImageCopy{.dst_offset = {0, 0, 63}, .extent = blocks.size}};
        const auto alias_spans = CohCopySpans(blocks, F + last_offset, F, F + bytes, alias_copy, true);
        std::vector<u8> texels(CalculateUnswizzledSizeBytes(compressed)), expected(bytes), actual(bytes);
        std::fill_n(texels.end() - 2048, 2048, u8{1});
        SwizzleImageToSpan(compressed, FullDownloadCopies(compressed), texels, expected, true);
        for (auto [lo, hi] : alias_spans) std::fill(actual.begin() + (lo - F), actual.begin() + (hi - F), 1);
        const bool reinterpret_ok = actual == expected && std::ranges::count(actual, u8{1}) == 2048;
        check(reinterpret_ok, "20: reinterpret alias spans match swizzled destination bytes");
        // Host level zero after trimming is guest level one. Mark only the latter
        // through the independent download layout, including its initial offset.
        auto mip = slice;
        mip.type = ImageType::e2D;
        mip.size = {32, 16, 1};
        mip.block = {0, 0, 0};
        mip.resources.levels = 2;
        const auto download = FullDownloadCopies(mip);
        const std::array host_copy{ImageCopy{.extent = {16, 8, 1}}};
        std::vector<u8> pixels(CalculateUnswizzledSizeBytes(mip)), mask(CalculateGuestSizeInBytes(mip));
        std::fill(pixels.begin() + download[1].buffer_offset, pixels.end(), u8{1});
        SwizzleImageToSpan(mip, download, pixels, mask, true);
        const auto matches = [&](s32 trim) {
            std::vector<u8> covered(mask.size());
            for (auto [lo, hi] : CohCopySpans(mip, F, F, F + mask.size(), host_copy, false, trim))
                std::fill(covered.begin() + (lo - F), covered.begin() + (hi - F), u8{1});
            return mask == covered && std::ranges::count(mask, u8{1}) == 512;
        };
        const bool trimmed = matches(1) && !matches(0);
        check(trimmed, "20: host mip zero matches only guest mip one after trim");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR trim_control mip={}", trimmed);
        const auto join = [&](bool reverse, bool alias, bool missing) {
            ResetLog();
            Coh::seq.store(1);
            std::array<ImageSlot*, 16> sources{};
            if (alias) ProdImageBorn(D, F, end, 0, false);
            for (size_t i = 0; i != 16; ++i) {
                const auto lo = F + offsets[i];
                sources[i] = ProdImageBorn(A + i, lo, lo + (i ? 16 : 1) * stride, 0,
                                          i != 0, (i && !(missing && i == 6)) ? end - lo : 0);
                const u64 n = ++Coh::seq;
                ProdImageWrite(sources[i], A + i, lo, stride, 2 * n + 1, false);
                if (i == 1) GuestWritten(lo, lo + 1, ++Coh::seq);
            }
            constexpr u64 prior = F + 2 * stride + 4;
            constexpr u64 newer = F + 3 * stride + 4;
            constexpr u64 hole = F + 4 * stride + 4;
            const auto older = View::Of(Kind::Image, D + 1);
            if (alias) {
                SeedOwner(older, prior, prior + 1, 1, false, F, end, SeedAt::Birth);
                Staged(Kind::Image, D + 1, prior, prior + 1, 1, 998);
                SeedOwner(older, newer, newer + 1, 19, false, F, end, SeedAt::Birth);
                SeedOwner(older, hole, hole + 1, 1, false, F, end, SeedAt::Birth);
                LogVoid(hole, hole + 1, 20, false);
                Coh::seq.store(20);
            }
            u64 summary = 0;
            for (size_t n = 0; n != 16; ++n) {
                const auto i = reverse ? 15 - n : n;
                const auto lo = F + offsets[i];
                const auto stamp = 2 * (i + (i < 2 ? 2 : 3)) + 1;
                const auto copies = MakeShrinkImageCopies(volume, slice, {0, static_cast<s32>(i)}, 1, 0);
                const auto spans = CohCopySpans(slice, lo, lo, end, copies, false);
                geometry &= spans.size() == 1 && spans.front().first == lo && spans.front().second == lo + stride;
                const CopyNote note{.from = A + i, .from_begin = lo,
                    .from_end = lo + (i ? 16 : 1) * stride, .from_stamp = stamp,
                    .to = D, .to_begin = F, .to_end = end, .from_samples = 1, .to_samples = 1,
                    .from_levels = 1, .to_levels = 1, .from_layers = 1, .to_layers = 16,
                    .source_slot = sources[i], .source_birth = sources[i] ? sources[i]->birth : 0,
                    .spans = spans};
                const auto inherited = FeedCopy(note);
                summary = (std::max)(summary, inherited);
                if (!alias) ProdImageDead(A + i);
            }
            ++Coh::seq; // unrelated publication before the delayed birth
            if (!alias) ProdImageBorn(D, F, end, summary, false);
            const auto part = [](u64 at) {
                Entry e{};
                return Collect(at, at + 1, &e, 1) ? e : Entry{};
            };
            const auto current = part(prior);
            const bool retained = !alias || (current.seq == 5 && current.writer == View::Of(Kind::Image, D) &&
                current.owed_count == 1 && current.owed[0] == 998 && !current.settled &&
                part(newer).writer == older && part(newer).seq == 19 && part(hole).writer == older &&
                part(hole).seq == 1 && LogNewest(hole, hole + 1).voided && !part(prior + 1).seq);
            LinkLive(D, F, end, SeedAt::Birth);
            bool ok = retained && summary == 37 && part(F + stride).writer.kind == Kind::None;
            for (size_t i = 0; i != 16; ++i) {
                const auto entry = part(F + i * stride + 1);
                if (missing && i == 6) {
                    const u64 at = F + i * stride;
                    const auto ticket = CaptureTicket(Path::ImageSync, D, at, at + stride);
                    ok &= entry.writer == UnknownView && entry.blocked && !entry.replica_count &&
                          ticket && !PlanPage(*ticket, at & ~u64{4095}, at, at + stride,
                                             0, 0, {}).written[(at & 4095) >> 6];
                } else {
                    ok &= entry.writer == View::Of(Kind::Image, D) && !entry.blocked &&
                          entry.seq == i + (i < 2 ? 2 : 3);
                }
            }
            if (alias) for (size_t i = 0; i != 16; ++i) ProdImageDead(A + i);
            ProdImageDead(D);
            ProdUnmap(F, end - F);
            return ok && !Count();
        };
        const bool forward = join(false, false, false);
        const bool reverse = join(true, false, false);
        const bool alias = join(false, true, false);
        const bool unknown = join(false, false, true);
        check(geometry && forward && reverse && alias && unknown, "20: per-copy authority and persistent unknown");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR join_control slices=16 untracked=15 forward={} "
                 "reverse={} alias={} unknown={} geometry={} reinterpret={}", forward, reverse,
                 alias, unknown, geometry, reinterpret_ok);
        Coh::seq.store(saved);
    }
    if (settle) {
        constexpr u64 F = Base + 0x690000, A = 0xA0000200, B = A + 1, D = A + 2;
        const auto saved = Coh::seq.exchange(8);
        const auto piece = [](u64 at) {
            Entry e{};
            return Collect(at, at + 1, &e, 1) ? e : Entry{};
        };
        const auto copy = [&](u64 handle, u64 lo, u64 seq) {
            auto* slot = ProdImageBorn(handle, lo, lo + 512, 0, false);
            ProdImageWrite(slot, handle, lo, 512, 2 * seq + 1, false);
            if (seq == 1 && handle == B) GuestWritten(lo, lo + 1, 2);
            const std::array spans{std::pair{lo, lo + 512}};
            return FeedCopy({.from = handle, .from_begin = lo, .from_end = lo + 512,
                .from_stamp = 2 * seq + 1, .to = D, .to_begin = F, .to_end = F + 1024,
                .source_slot = slot, .source_birth = slot ? slot->birth : 0, .spans = spans});
        };
        // 21. Both sources are tracked. The second stamp cannot promote the
        // first slice or clear a CPU byte newer than that first slice.
        const auto two = [&](bool cpu) {
            ResetLog();
            const auto first = cpu ? B : A, second = cpu ? A : B;
            const auto lo = copy(first, F, 1);
            ProdImageDead(first);
            const auto hi = copy(second, F + 512, cpu ? 3 : 2);
            ProdImageDead(second);
            ProdImageBorn(D, F, F + 1024, (std::max)(lo, hi), false);
            LinkLive(D, F, F + 1024, SeedAt::Birth);
            const bool ok = piece(F + 1).seq == 1 && piece(F + 512).seq == (cpu ? 3 : 2) &&
                            (cpu ? piece(F).writer.kind == Kind::None : piece(F).seq == 1);
            ProdImageDead(D);
            ProdUnmap(F, 4096);
            return ok;
        };
        const bool versions = two(false), cut = two(true);
        check(versions && cut, "21: early version and cut survive a later tracked copy");
        // 22. Inspect an existing obligation immediately after the source dies,
        // before any demand link can mask the skipped hand-over by reseeding it.
        const auto handoff = [&](bool fault) {
            ResetLog();
            SeedOwner(View::Of(Kind::Image, A), F, F + 512, 1, true, F, F + 512, SeedAt::Birth);
            if (fault) fault_forced = Fault::HandOver;
            const auto stamp = copy(A, F, 1);
            fault_forced = Fault::None;
            ProdImageDead(A);
            ProdImageBorn(D, F, F + 1024, stamp, false);
            const auto now = piece(F);
            const bool retained = now.seq == 1 && now.Holds(View::Of(Kind::Image, D));
            ProdImageDead(D);
            ProdUnmap(F, 4096);
            return retained;
        };
        const bool retained = handoff(false), lost = !handoff(true);
        check(retained && lost, "22: partial hand-over and source-death negative control");
        // 23. SlotConcurrent depth 8: mark, snapshot 1, apply 3 over a gap,
        // link seed 1, write seed 3. Historical seeds alone stay gap-only.
        ResetLog();
        const auto owner = View::Of(Kind::Image, A);
        const u64 gen = store_gen.load();
        ImageWritten(A, F, F + 512, 7, false);
        SeedChecked(owner, F, F + 512, 1, true, F, F + 512, SeedAt::Birth, &gen);
        SeedChecked(owner, F, F + 512, 3, true, F, F + 512, SeedAt::Write, &gen);
        const bool stale = piece(F).seq == 1;
        Staged(Kind::Image, A, F, F + 512, 1, 991);
        SeedChecked(owner, F, F + 512, 3, true, F, F + 512, SeedAt::Write, &gen, true);
        const auto fixed = piece(F);
        const bool newest = fixed.seq == 3 && fixed.owed_count == 1 && fixed.owed[0] == 991;
        BlockUnsupported(F, F + 512, 4, Origin::Image);
        SeedChecked(owner, F, F + 512, 5, true, F, F + 512, SeedAt::Write, &gen, true);
        check(stale && newest && piece(F).writer == UnknownView && piece(F).seq == 4,
              "23: accepted writer beats stale link but not an opaque barrier");
        ProdUnmap(F, 4096);
        Coh::seq.store(saved);
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR proof_control versions={} cut={} retained={} lost={} "
                 "stale={} newest={}", versions, cut, retained, lost, stale, newest);
    }
    if (settle) {
        // 24. R1 has published, but the clear still has no directory entry. A
        // completed store cuts the record, another is still being published.
        constexpr u64 F = Base + 0x6B0000, A = 0xA0000300;
        const u64 saved = Coh::seq.exchange(100);
        ResetLog();
        clear_arm = ArmWrite(F, F + 4096);
        Coh::R1Reserve(F, F + 4096);
        const u64 clear = ++Coh::seq;
        Coh::R1Record(F, F + 4096, 24);
        Coh::R1CpuTouch(F + 7, 1, Coh::R1FunnelSectionEnd);
        GuestWritten(F + 7, F + 8, ++Coh::seq);
        const bool named = StoreStarts(F + 9, F + 10);
        const bool flying = !InstallConst(F, F + 4096, 24, A, F, F + 4096, clear);
        StoreEnds(F + 9, F + 10, named);
        GuestWritten(F + 9, F + 10, ++Coh::seq);
        const bool committed = InstallConst(F, F + 4096, 24, A, F, F + 4096, clear);
        Coh::R1ReserveEnd();
        EndClear();
        std::vector<Coh::R1PendingRun> pending;
        Coh::R1TakePending(pending);
        Entry entry{};
        const auto owns = [&](u64 offset) {
            return Collect(F + offset, F + offset + 1, &entry, 1) &&
                   entry.writer.kind == Kind::Const && entry.seq == clear;
        };
        const bool clipped = committed && !Coh::R1Overlaps(F, 4096) && owns(6) && !owns(7) &&
                             owns(8) && !owns(9) && owns(10);
        check(flying && clipped, "24: R1 handoff respects completed and in-flight CPU stores");
        ProdUnmap(F, 4096);
        Coh::seq.store(saved);
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR clear_control flying={} clipped={}", flying, clipped);
    }
    if (settle) {
        // 25. One upload splits into two obligations around a repaired hole.
        // Overwrite one and erase the other; neither may leave a global positive.
        constexpr u64 F = Base + 0x6C0000;
        auto ram = Owned(RamView, F, F + 64, 10, false, F, F + 64);
        ram.upload = true;
        const auto initial = upload_entries;
        Seed(ram);
        std::vector<UploadRun> runs;
        TakeUploads(F + 8, F + 16, runs);
        const bool split = upload_entries == initial + 2 && runs.size() == 1;
        CpuStored(F, F + 8, 11);
        const bool replaced = upload_entries == initial + 1;
        Cut(F, F + 64);
        check(split && replaced && upload_entries == initial && uploads_pending.load() == (initial != 0),
              "25: upload counter follows split, drain, overwrite and erase");
    }
    {
        // 26. Grow the inner snapshot while the outer one is live. A separate
        // pool keeps the synthetic high-water mark out of production warm-up.
        ResetLog();
        constexpr u64 F = Base + 0x6E0000;
        const u64 n = (std::min)(log_depth, u64{338});
        for (u64 i = 0; i < n; ++i)
            LogWrite(Kind::BufCopy, F + 2 * i, F + 2 * i + 1, 200 + i, false);
        const u64 length = 2 * n - 1;
        const u64 short_length = (std::min)(length, u64{359});
        auto pool = std::make_unique<LogPieces::Pool>();
        const LogPieces outer{F, F + short_length, *pool};
        const auto* original = outer.view.data();
        const LogPiece* grown{};
        bool nested, fallback;
        {
            const LogPieces inner{F, F + length, *pool};
            const LogPieces deep{F + 2, F + 3, *pool};
            grown = inner.view.data();
            nested = !outer.spills && !outer.growth && !inner.spills && inner.growth == (length > 512) &&
                     outer.view.size() == short_length && inner.view.size() == length && grown != original &&
                     outer.view.front().newest.seq == 200 && inner.view.back().newest.seq == 199 + n;
            fallback = deep.spills == 1 && deep.view.size() == 1 && deep.view.front().newest.seq == 201;
        }
        const LogPieces again{F - 1, F - 1 + length, *pool};
        const bool reused = !again.spills && !again.growth && again.view.size() == length &&
                            again.view.data() == grown && !again.view.front().newest.seq &&
                            outer.view.data() == original && !outer.view.empty() && outer.view.front().newest.seq == 200;
        check(nested && fallback && reused, "26: inner growth retained without changing the outer result");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR query_control runs={} inner={} growth={} nested={} fallback={} reused={}",
                 short_length, length, pool->growth, nested, fallback, reused);
    }
    {
        // 27. Unbounded append-only reference, also in stripped builds. Resolve
        // each byte from history without the map, combining slots or floor.
        ResetLog();
        constexpr u64 F = Base + 0x700000;
        const u64 width = (std::min)(log_depth - 1, u64{675});
        std::vector<Slot> history;
        const auto write = [&](u64 lo, u64 hi, u64 seq, Kind kind, bool may, bool cut) {
            history.push_back({seq, lo, hi, may, cut, kind});
            if (cut) LogVoid(lo, hi, seq, kind == Kind::Ram);
            else LogWrite(kind, lo, hi, seq, may);
        };
        write(F + 2, F + 2 * width, 1, Kind::BufCopy, false, false); // leading gap
        for (u64 i = 1; i < width; i += 2) {
            const u64 lo = F + 2 * i;
            const bool cut = i % 5 == 0;
            const auto kind = cut ? (i % 3 ? Kind::Ram : Kind::None)
                                  : (i % 3 ? Kind::Direct : Kind::BufCopy);
            // Same-version neighbours must rejoin, even after an older replay.
            for (u64 at : {lo, lo + 1}) write(at, at + 1, i + 10, kind, !cut && (i & 2), cut);
            if (i % 7 == 0) write(lo, lo + 2, 2, Kind::BufCopy, true, false);
        }
        auto pool = std::make_unique<LogPieces::Pool>();
        const auto compare = [&](u64 pieces, bool inject) {
            const LogPieces actual{F, F + 2 * pieces, *pool};
            u64 diff = actual.view.size() != pieces;
            for (u64 i = 0; i < (std::min<u64>)(pieces, actual.view.size()); ++i) {
                auto got = actual.view[i];
                if (inject && i == pieces / 2) ++got.newest.seq;
                const u64 lo = F + 2 * i;
                bool bad = got.begin != lo || got.end != lo + 2;
                for (u64 at : {lo, lo + 1}) {
                    const Slot gap{};
                    const Slot* best = &gap;
                    for (const auto& event : history) {
                        if (event.begin <= at && at < event.limit && event.seq >= best->seq)
                            best = &event;
                    }
                    bad |= best->seq != got.newest.seq || best->kind != got.newest.kind ||
                           best->may != got.newest.may || best->voided != got.newest.voided;
                }
                diff += bad;
            }
            return diff;
        };
        const u64 small = (std::min)(width, u64{371});
        const u64 differences = compare(small, false) + compare(width, false);
        const u64 injected = compare(width, true);
        check(!differences && injected == 1, "27: independent wide log history and one-piece negative");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR wide_control first={} second={} diff={} injected={}",
                 small, width, differences, injected);
    }
    const bool rectangles = CohCopySpansSelfTest();
    check(rectangles, "28: analytic copy spans match the randomized GOB walk");
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR rectangle_control layouts=384 comparisons=768 stride_cases=4 passed={}", rectangles);
    {
        // 29. Overlapping and backwards writes, including a zero-stamp hole,
        // an equal-version replacement and an older alias under a newer one.
        ViewRec dst;
        dst.end = 64;
        dst.slot.stamp.store(4);
        std::array<u64, 64> expected{};
        expected.fill(4);
        ProofOverlay overlay{dst, 0};
        const auto apply = [&](u64 lo, u64 hi, u64 stamp, u64 version) {
            overlay.Inherit(lo, hi, stamp, version);
            for (u64 k = lo; k < hi; ++k)
                if ((expected[k] >> 1) <= version) expected[k] = stamp;
        };
        apply(6, 12, 8, 4);
        apply(16, 29, 19, 9);
        apply(9, 24, 9, 4);
        apply(4, 17, 0, 5);
        apply(29, 41, 19, 9);
        apply(35, 40, 18, 9);
        overlay.Finish();
        bool exact = true;
        u64 covered = 0;
        dst.Pieces(0, dst.end, [&](u64 lo, u64 hi, u64 stamp) {
            exact &= lo == covered && lo < hi && (lo == 0 || expected[lo - 1] != stamp);
            for (u64 k = lo; k < hi; ++k) exact &= expected[k] == stamp;
            covered = hi;
        });
        check(exact && covered == dst.end, "29: ordered flat proof and canonical change points");
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR overlay_control covered={} exact={}", covered, exact);
    }
    check(outstanding.empty(), "all captured tickets unlinked");
    if constexpr (Diagnostics) landing_counts = {};
    stage_next_id.store(0);
    peak_entries = peak_superseded = 0;
    index_memory.peak.store(index_memory.live.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);
    // (the log is left as it would be at boot: empty, floor 0; its counter put back)
    ResetLog();
    Nx2Perf::counters.values[static_cast<size_t>(Nx2Perf::Counter::CohDirLog)].store(
        perf_log, std::memory_order_relaxed);
    // (and the other counters the events of case 4 moved; the tallies since boot start here)
    for (size_t i = 0; i < TallyCount; ++i) {
        Nx2Perf::counters.values[TallyFirst + i].store(i == 0 ? perf_log : 0,
                                                       std::memory_order_relaxed);
        tallies[i].store(0, std::memory_order_relaxed);
    }
    for (auto& extra : extras) {
        extra.store(0, std::memory_order_relaxed);
    }
    for (FlowTally& flow : flows) {
        flow.fed.store(0, std::memory_order_relaxed);
        flow.fed_sum.store(0, std::memory_order_relaxed);
        flow.seen.store(0, std::memory_order_relaxed);
        flow.seen_sum.store(0, std::memory_order_relaxed);
        flow.fabric_only.store(0, std::memory_order_relaxed);
    }
    {
        std::scoped_lock lock{announce_mutex};
        for (auto a : open_announces) Interest(a.begin, a.end, -1);
        open_announces.clear();
    }
    lease_fast.store(0);
    image_fast.store(0);
    selftest_running = false;
    Coh::SelftestFailed(failed);
    if (failed != 0) {
        LOG_ERROR(HW_GPU, "EDEN_NX2_COH_DIR self-test: {} failed ({})", failed, detail);
    } else {
        LOG_INFO(HW_GPU,
                 "EDEN_NX2_COH_DIR self-test: passed (log of {} writes, order, entries, events, "
                 "rules, snapshots, faults, capacity, tickets, mixed exit, CPU gap, R1 replica)",
                 log_depth);
    }
    if (fault_config.cls != Fault::None) {
        LOG_WARNING(HW_GPU, "EDEN_NX2_COH_DIR_FAULT: every {} event(s) of class {} is skipped",
                    fault_config.every, FaultNames[static_cast<size_t>(fault_config.cls)]);
    }
}

} // namespace VideoCommon::CohDir

#include "video_core/nx2_coh_ingress.inc"
