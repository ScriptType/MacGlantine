// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by nx2_coh_dir.cpp inside CohDir. The download owns its ticket. All mutable
// ticket fields and the address index of outstanding downloads are under dir_mutex.
struct Snapshot {
    enum class Proof : u8 { Holder, Predicted, Other, Gap };
    struct Run {
        u64 begin, end, seq;
        Proof proof;
    };
    Path path{};
    View source{};
    u64 birth = 0;
    u64 id = 0;
    u64 version = 0; // upper bound only, not a substitute for a run's content sequence
    COH_M(u64 signal_id{};)
#ifndef NX2_COH_LEGACY_IMAGES
    ImageLinks* observer{};
#endif
    u64 mapping = 0;
    u64 begin = 0, end = 0;
    boost::container::small_vector<Run, 2> runs;
    std::vector<StoreRange> revoked;
    std::vector<StoreRange> unmapped;
    std::vector<StoreRange> unsupported;
    std::vector<StoreRange> ram; // CPU-owned gaps and exact post-capture image store cuts
    u64 recorded = 0;
    bool captured = false;
    bool complete = true;
    bool landed = false;
    bool has_buffer = false;
    std::vector<StoreRange> adopted;
    bool invalid = false;
    // Its bytes are in Maxwell GOB order (an image decided Maxwell, Coh::Ingress): no mark.
    bool maxwell = false;
};

Ticket::Ticket() noexcept = default;
Ticket::Ticket(std::shared_ptr<Snapshot> snapshot) noexcept : state{std::move(snapshot)} {}
Ticket::Ticket(const Ticket&) noexcept = default;
Ticket::Ticket(Ticket&&) noexcept = default;
Ticket& Ticket::operator=(const Ticket&) noexcept = default;
Ticket& Ticket::operator=(Ticket&&) noexcept = default;
Ticket::~Ticket() = default;

BufferTickets::BufferTickets(u64 base, std::span<const BufferCopy> copies) noexcept
    : first{copies.data()} {
    if (!on) {
        return;
    }
    try {
        tickets.reserve(copies.size());
        for (const BufferCopy& copy : copies) {
            const u64 begin = base + copy.src_offset;
            tickets.push_back(CaptureTicket(Path::BufferSync, 0, begin, begin + copy.size));
        }
    } catch (...) {
        tickets.clear();
        Dropped(Drop::Exception);
    }
}
BufferTickets::~BufferTickets() = default;
const Ticket& BufferTickets::operator[](const BufferCopy& copy) const noexcept {
    static const Ticket empty;
    return tickets.empty() ? empty : tickets[&copy - first];
}

struct DiscardSample {
    u64 base{};
    std::vector<u8> bytes, mask;
    std::vector<std::pair<u64, u8>> early_reads;
};

namespace {
#if defined(NX2_COH_LEGACY_IMAGES) && !defined(NX2_COH_LEGACY_REACH)
namespace Scalar {
void Veto(Snapshot*, u64, u64) noexcept;
}
#endif
#if !defined(NX2_COH_LEGACY_IMAGES) || !defined(NX2_COH_LEGACY_REACH)
// Ticket attachment and delivery are both serialized against the actual
// landing store by dir_mutex. Keep exact vetoes even after source retirement.
void Scalar::Veto(Snapshot* ticket, u64 begin, u64 end) noexcept {
    try {
        auto& cuts = ticket->revoked;
        auto it = cuts.begin();
        while (it != cuts.end() && it->end < begin) ++it;
        while (it != cuts.end() && it->begin <= end) {
            begin = (std::min)(begin, it->begin);
            end = (std::max)(end, it->end);
            it = cuts.erase(it);
        }
        cuts.insert(it, {begin, end});
    } catch (...) {
        ticket->invalid = true;
        Dropped(Drop::Exception);
    }
}
#endif
using Proof = Snapshot::Proof;
// Intervals sorted by start. Prefix maxima let even nested downloads find their first
// possible overlap by binary search. Registration and final unlink are under dir_mutex.
struct IndexedTicket {
    Snapshot* ticket;
    u64 through;
};
std::vector<IndexedTicket> outstanding;
#ifndef NX2_COH_LEGACY_REACH
auto& any_tickets = Lease::tickets;
// Writers are serialized by dir_mutex, but the reservation owner probes
// these counters without the lock. Publish before sampling the ticket.
void CountTicket(u64 begin, u64 end, int delta) {
    for (u64 g = begin >> 16; g < Granules && g <= (end - 1) >> 16; ++g) {
        auto& count = Lease::watch[g].tickets;
        count.store(count.load(std::memory_order_relaxed) + delta);
    }
}
#endif
std::pmr::synchronized_pool_resource ticket_pool;
auto TicketAt(u64 begin) {
    return std::lower_bound(outstanding.begin(), outstanding.end(), begin,
                            [](const auto& item, u64 at) { return item.ticket->begin < at; });
}
void ReindexTickets(decltype(outstanding)::iterator it) {
    u64 hi = it == outstanding.begin() ? 0 : std::prev(it)->through;
    for (; it != outstanding.end(); ++it) {
        hi = it->through = (std::max)(hi, it->ticket->end);
    }
}
void UnlinkSnapshot(Snapshot* ticket) noexcept {
    {
        std::scoped_lock lock{dir_mutex};
        auto it = TicketAt(ticket->begin);
        while (it != outstanding.end() && it->ticket->begin == ticket->begin) {
            if (it->ticket == ticket) {
#ifndef NX2_COH_LEGACY_IMAGES
                Scalar::Detach(ticket->observer);
#endif
                COH_M(Signal::Detach({Signal::Type::Ticket,ticket->signal_id});)
                Interest(ticket->begin, ticket->end, -1);
                ReindexTickets(outstanding.erase(it));
#ifndef NX2_COH_LEGACY_REACH
                CountTicket(ticket->begin, ticket->end, -1);
                if (outstanding.empty()) any_tickets.store(false);
#endif
                break;
            }
            ++it;
        }
    }
}
void DropSnapshot(Snapshot* ticket) noexcept {
    UnlinkSnapshot(ticket);
    std::pmr::polymorphic_allocator<Snapshot>{&ticket_pool}.delete_object(ticket);
}
auto TicketsIn(u64 begin, u64 end) {
    const auto last = TicketAt(end);
    auto first = std::upper_bound(outstanding.begin(), last, begin,
                                  [](u64 at, const auto& item) { return at < item.through; });
    return std::ranges::subrange(first, last);
}
#ifndef NX2_COH_LEGACY_REACH
// A preexisting gap ticket has no directory entry to invalidate it later.
// Serialize with landing at acceptance, not at the deferred publication.
// A registrar missing the SC probe sees either the outstanding installer
// or the committed partition before it can freeze its proof.
void AcceptReach(u64 begin, u64 end, u64 seq) noexcept {
    if (!any_tickets.load() || (((end - 1) >> 16) < Granules && !Lease::TicketNear(begin, end)))
        return;
    std::scoped_lock lock{dir_mutex};
    for (auto [ticket, through] : TicketsIn(begin, end)) {
        if (ticket->end > begin && ticket->version <= seq)
            Scalar::Veto(ticket, (std::max)(begin, ticket->begin), (std::min)(end, ticket->end));
    }
}
#endif
#ifdef NX2_COH_MEASURE
// Independent registry under dir_mutex. Even if the producer stays the same and
// no replica is dropped, an older ticket can be vetoed at its later Judge call.
void Signal::CheckVersions(const Entry& entry, u64 seq) {
    for (auto [ticket, through] : TicketsIn(entry.begin,entry.end)) {
        if (ticket->invalid || ticket->signal_id == own_ticket || ticket->end <= entry.begin) continue;
        const u64 lo = (std::max)(ticket->begin,entry.begin), hi = (std::min)(ticket->end,entry.end);
        if (lo >= hi) continue;
        if (seq > ticket->version) {
            Require(Type::Ticket,ticket->signal_id,lo,hi,&Counts::versions);
        } else if (ticket->captured && ticket->path != Path::Dma && ticket->path != Path::Mirror &&
                   ticket->path != Path::Inline) {
            for (const auto& run : ticket->runs) {
                const u64 a=(std::max)(lo,run.begin), b=(std::min)(hi,run.end);
                if (a < b && run.seq && seq > run.seq)
                    Require(Type::Ticket,ticket->signal_id,a,b,&Counts::versions);
            }
        }
    }
}
#endif
u64 mapping_generation = 1; // diagnostic label, never a global validity test
u64 present_count = 0;
// A plain untracked gap can still be transferred. A currently installing claim
// cannot supply proof, even between its log update and its directory publication.
// This query never nests the log and directory leaves.
void SnapshotInstallations(Snapshot& ticket) {
    if (!active_writes.load()) return;
    std::scoped_lock lock{log_mutex};
#ifndef NX2_COH_LEGACY_REACH
    CloseLeases(ticket.begin, ticket.end);
#endif
    ForPending([&](u64, const PendingWrite& arm) {
        const u64 lo = (std::max)(arm.begin, ticket.begin);
        const u64 hi = (std::min)(arm.end, ticket.end);
        if (lo < hi) ticket.unsupported.push_back({lo, hi});
    });
}
void RegisterSnapshot(Snapshot* ticket, u64 begin, u64 end) {
    ticket->mapping = mapping_generation;
    ticket->recorded = present_count;
    // Publish the interval first. Any overlapping unmap during capture cuts this
    // ticket under dir_mutex; an unrelated mapping change cannot invalidate it.
#ifndef NX2_COH_LEGACY_REACH
    CountTicket(begin, end, +1);
    any_tickets.store(true);
#endif
    ticket->version = Interest(begin, end, +1);
    ReindexTickets(outstanding.insert(TicketAt(begin), IndexedTicket{ticket, end}));
#ifndef NX2_COH_LEGACY_IMAGES
    if (ImageNear(begin, end))
        ticket->observer = Scalar::Attach(Scalar::Type::Ticket, begin, end, ticket->id, nullptr, ticket);
#endif
#ifdef NX2_COH_MEASURE
    Signal::With([&](Signal::Graph& g) {
        ticket->signal_id = ++g.ticket_id;
        g.Subscribe({Signal::Type::Ticket,ticket->signal_id},begin,end,0,0);
    });
#endif
}
#ifndef NX2_COH_LEGACY_IMAGES
// Publish image presence before taking either registry lock. A registrar
// that missed the SC presence test is visible here; a later one sees the
// producer itself. Interest and protection never depend on this optimization.
void DiscoverParked(u64 begin, u64 end) {
    {
        std::scoped_lock lock{dir_mutex};
        for (auto [ticket, through] : TicketsIn(begin, end)) {
            if (!ticket->observer && ticket->end > begin)
                ticket->observer = Scalar::Attach(Scalar::Type::Ticket, ticket->begin,
                                                   ticket->end, ticket->id, nullptr, ticket);
        }
    }
    std::scoped_lock lock{log_mutex};
#ifndef NX2_COH_LEGACY_REACH
    CloseLeases(begin, end);
#endif
    ForPending([&](u64 id, PendingWrite& arm) {
        if (!arm.claim && arm.begin < end && arm.end > begin)
            arm.claim = Scalar::Attach(Scalar::Type::Claim, arm.begin, arm.end, id);
    });
}
#endif
struct Age {
    u64 peak = 0, over_four = 0, retired = 0, queue_peak = 0;
};
std::map<std::pair<u64, u64>, Age> ticket_ages;
std::atomic<u64> landing_busy{};
void (*pending_chunks)(void*, u64, u64&) = nullptr;
void* chunks_context = nullptr;

enum class Decision : u8 {
    Admit, Untracked, Stored, UnknownChunk, Unmapped, Cancelled, Blocked, NewRam, NewGpu,
    Predicted, NotHolder, NoProof, NotOwed, Ambiguous, Count,
};
constexpr std::array decision_names{"admit", "untracked", "stored", "unknown_chunk", "unmapped",
                                    "cancelled", "blocked", "newer_ram", "newer_gpu", "predicted",
                                    "not_holder", "no_proof", "not_owed", "ambiguous"};
constexpr std::array path_names{"buffer_pop", "buffer_sync", "image_pop", "image_sync",
                                "collector", "transfer", "dma", "mirror", "inline"};
static_assert(decision_names.size() == static_cast<size_t>(Decision::Count));
static_assert(path_names.size() == static_cast<size_t>(Path::Count));
struct LandingCounts {
    std::array<u64, decision_names.size()> bytes{};
    u64 tickets = 0, adopted = 0, revoked = 0, upload = 0;
    std::array<u32, decision_names.size()> printed{};
};
std::array<LandingCounts, path_names.size()> landing_counts{};
std::atomic<u64> span_bytes{}, span_differ{};

// A new link adopts still-queued buffer copies only on their intersection with the seed.
// This is an exact obligation on the ticket, not a page mark or a cache-lock lookup.
void AdoptTickets(const Entry& piece) {
    for (auto [ticket, through] : TicketsIn(piece.begin, piece.end)) {
        if (!ticket || !ticket->captured || ticket->path != Path::BufferPop || ticket->invalid ||
            ticket->begin >= piece.end || ticket->end <= piece.begin) {
            continue;
        }
        const u64 lo = (std::max)(ticket->begin, piece.begin);
        const u64 hi = (std::min)(ticket->end, piece.end);
        // ClearDownload and unmap remove only their own bytes. Never adopt those on a re-link.
        u64 at = lo;
        for (const auto& cut : ticket->revoked) {
            if (cut.end <= at || cut.begin >= hi) {
                continue;
            }
            if (cut.begin > at) {
                ticket->adopted.push_back({at, cut.begin});
            }
            at = (std::max)(at, cut.end);
        }
        if (at < hi) {
            ticket->adopted.push_back({at, hi});
        }
        if (Diagnostics && !selftest_running && at < hi) {
            ++landing_counts[static_cast<size_t>(ticket->path)].adopted;
        }
    }
}

void RevokeTickets(u64 begin, u64 end, bool unmap, bool all) {
#ifdef NX2_COH_MEASURE
    Signal::Delivery veto;
    Signal::Start(veto,Signal::Family::Revoke,begin,end,0);
    Signal::Scope revocation{veto};
#endif
    if (unmap) {
        ++mapping_generation;
    }
    for (auto [ticket, through] : TicketsIn(begin, end)) {
        if (!ticket || ticket->invalid || (!all && ticket->path != Path::BufferPop) ||
            begin >= ticket->end || end <= ticket->begin) {
            continue;
        }
        try {
            auto& cuts = ticket->revoked;
            StoreRange range{(std::max)(begin, ticket->begin), (std::min)(end, ticket->end)};
            COH_M(Signal::Require(Signal::Type::Ticket,ticket->signal_id,range.begin,range.end,
                                  &Signal::Counts::revokes);)
            if (unmap) {
                ticket->unmapped.push_back(range);
            }
            auto it = cuts.begin();
            while (it != cuts.end() && it->end < range.begin) {
                ++it;
            }
            while (it != cuts.end() && it->begin <= range.end) {
                range.begin = (std::min)(range.begin, it->begin);
                range.end = (std::max)(range.end, it->end);
                it = cuts.erase(it);
            }
            cuts.insert(it, range);
        } catch (...) {
            ticket->invalid = true;
            Dropped(Drop::Exception);
        }
        if (Diagnostics && !selftest_running) {
            ++landing_counts[static_cast<size_t>(ticket->path)].revoked;
        }
    }
}

// Keep the hot publisher's control flow and the ticket layout unchanged. A
// revocation alone is not evidence that RAM owns the byte (abandon/unmap).
[[gnu::noinline]] void NoteImageStore(Snapshot& ticket) noexcept {
    if (ticket.path != Path::ImagePop) return;
    try {
        ticket.ram.push_back(ticket.revoked.back());
    } catch (...) {
        ticket.invalid = true;
        Dropped(Drop::Exception);
    }
}

// A store after capture also cancels a buffer-only gap: there need not be an entry
// to carry its new RAM sequence yet. The publication and the pop share the stripe.
void CancelStores(u64 begin, u64 end, u64 seq) {
    for (auto [t, through] : TicketsIn(begin, end)) {
        if (seq > t->version && t->begin < end && begin < t->end) {
            try {
                COH_M(Signal::Require(Signal::Type::Ticket,t->signal_id,(std::max)(begin,t->begin),
                                      (std::min)(end,t->end),&Signal::Counts::revokes);)
                t->revoked.push_back({(std::max)(begin, t->begin), (std::min)(end, t->end)});
                NoteImageStore(*t);
                std::ranges::sort(t->revoked, {}, &StoreRange::begin);
            } catch (...) {
                t->invalid = true;
                Dropped(Drop::Exception);
            }
        }
    }
}

#include "video_core/nx2_coh_landing_diag.inc"

bool ImagePath(Path path) {
    return path == Path::ImagePop || path == Path::ImageSync || path == Path::Collector;
}

// Under dir_mutex: the first possibly overlapping entry, including a straddler.
Iter AtOrAfter(u64 at) {
    Iter it = dir_entries.lower_bound(at);
    if (it != dir_entries.begin() && std::prev(it)->second.end > at) {
        --it;
    }
    return it;
}

// Keep proof at snapshot time, never infer it from a newer state at the pop. In a gap
// only an actual logged buffer write can prove a version if a link forms later.
void Freeze(Snapshot& ticket, std::span<const LogPiece> history) {
    u64 at = ticket.begin;
    auto log = history.begin();
    const auto gap = [&](u64 end) {
        while (at < end) {
            while (log != history.end() && log->end <= at) {
                ++log;
            }
            const u64 limit = log == history.end() ? end : (std::min)(end, log->end);
            const u64 seq = log != history.end() && !log->newest.voided &&
                                    log->newest.kind == Kind::BufCopy
                                ? log->newest.seq : 0;
            const bool unsupported = log != history.end() && log->newest.voided && log->newest.may;
            ticket.runs.push_back({at, limit, seq, unsupported ? Proof::Other : Proof::Gap});
            at = limit;
        }
    };
    for (Iter it = AtOrAfter(at); it != dir_entries.end() && it->first < ticket.end; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Materialize(it->second);
#endif
        const Entry& entry = it->second;
        gap(entry.begin);
        const u64 limit = (std::min)(ticket.end, entry.end);
        const u8 held = entry.HoldState(ticket.source);
        const bool real = WroteIt(entry, ticket.source.kind, ticket.source.Handle()) ||
                          (held == 1 && entry.writer.kind != Kind::Const);
        const Proof proof = held == 2 || (real && entry.needs_repair) ? Proof::Predicted
                            : real && !entry.unordered && !entry.blocked ? Proof::Holder
                                                                        : Proof::Other;
        ticket.runs.push_back({at, limit, entry.seq, proof});
        at = limit;
    }
    gap(ticket.end);
}

// Exact result of one page, still under the stripe and directory lock.
struct PagePlan {
    std::array<u64, 64> written{};
    std::array<u64, 64> upload{}; // admitted image bytes only, never the containing page
};

Decision Judge(const Snapshot& ticket, const Snapshot::Run& run, const Entry* entry, u64 at) {
    if (ticket.invalid) {
        return Decision::Unmapped;
    }
    for (const auto& cut : ticket.unmapped) {
        if (cut.begin <= at && at < cut.end) {
            return Decision::Unmapped;
        }
    }
    for (const auto& cut : ticket.revoked) {
        if (cut.begin <= at && at < cut.end) {
            return Decision::Cancelled;
        }
    }
    if (std::ranges::any_of(ticket.unsupported, [&](const StoreRange& range) {
            return range.begin <= at && at < range.end;
        })) return Decision::NoProof;
    if (entry == nullptr) {
        if (std::ranges::any_of(ticket.ram, [&](const StoreRange& range) {
                return range.begin <= at && at < range.end;
            })) {
            return Decision::NewRam;
        }
        return run.proof == Proof::Gap ? Decision::Untracked : Decision::NoProof;
    }
    if (entry->blocked) {
        return Decision::Blocked;
    }
    const bool raw = ticket.path == Path::Dma || ticket.path == Path::Mirror || ticket.path == Path::Inline;
    if (entry->seq > ticket.version || (!raw && run.seq && entry->seq > run.seq)) {
        return entry->writer.kind == Kind::Ram ? Decision::NewRam : Decision::NewGpu;
    }
    if (raw) {
        return Decision::Admit;
    }
    if (entry->unordered) {
        return Decision::Ambiguous;
    }
    if (run.proof == Proof::Predicted) {
        return Decision::Predicted;
    }
    if (run.proof == Proof::Other) {
        return Decision::NotHolder;
    }
    if (!run.seq || run.seq != entry->seq) {
        return Decision::NoProof;
    }
    if (ticket.path == Path::ImagePop || ticket.path == Path::BufferPop) {
        const bool owed = std::find(entry->owed.begin(), entry->owed.begin() + entry->owed_count,
                                    ticket.id) != entry->owed.begin() + entry->owed_count;
        if (!owed && !std::ranges::any_of(ticket.adopted, [&](const StoreRange& range) {
                return range.begin <= at && at < range.end;
            })) {
            return Decision::NotOwed;
        }
    }
    return Decision::Admit;
}

// Under the stripe and then dir_mutex. Boundaries include ticket cancellation and late links,
// neither of which need coincide with a current entry edge. Each byte gets exactly one reason.
PagePlan PlanPage(const Snapshot& ticket, u64 page, u64 begin, u64 end, u64 pending,
                  u64 present, const std::array<u64, 64>& stored, bool certified = true,
                  const u64* candidates = nullptr, u64* superseded = nullptr) {
    PagePlan plan;
    auto& sums = landing_counts[static_cast<size_t>(ticket.path)];
    auto run = std::lower_bound(ticket.runs.begin(), ticket.runs.end(), begin,
                                [](const auto& r, u64 x) { return r.end <= x; });
    auto it = AtOrAfter(begin);
    for (u64 at = begin; at < end;) {
        while (it != dir_entries.end() && it->second.end <= at) {
            ++it;
        }
        while (run != ticket.runs.end() && run->end <= at) {
            ++run;
        }
#ifndef NX2_COH_LEGACY_IMAGES
        if (it != dir_entries.end() && it->first <= at) Scalar::Materialize(it->second);
#endif
        const Entry* entry = it != dir_entries.end() && it->first <= at ? &it->second : nullptr;
        u64 limit = it == dir_entries.end() ? end : (std::min)(end, entry ? entry->end : it->first);
        if (run != ticket.runs.end()) {
            limit = (std::min)(limit, at < run->begin ? run->begin : run->end);
        }
        const auto clip = [&](const auto& ranges) {
            for (const auto& range : ranges) {
                if (range.end > at) {
                    limit = (std::min)(limit, at < range.begin ? range.begin : range.end);
                }
            }
        };
        clip(ticket.revoked);
        clip(ticket.unmapped);
        clip(ticket.unsupported);
        clip(ticket.ram);
        clip(ticket.adopted);
        Decision decision = run == ticket.runs.end() || run->begin > at
                                ? Decision::Unmapped : Judge(ticket, *run, entry, at);
        if (decision == Decision::Admit && entry && entry->settled < entry->seq && !certified) {
            decision = Decision::Blocked; // no credit under an outstanding revocation
        }
        // The earlier comparison covered the publication; this later judgment
        // has no reliable reverse event link. Report it separately, never matched.
        COH_M(if (decision == Decision::NewGpu) Signal::Uncompared(&Signal::Counts::uncompared_version);)
        const size_t reason = static_cast<size_t>(decision);
        const bool admit = decision == Decision::Admit || decision == Decision::Untracked;
        if (Diagnostics && !admit && !selftest_running && sums.printed[reason]++ < 12) {
            LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR would_skip {} {} [{:#x},{:#x}) ticket {} map {} "
                     "source {:#x}/{} version {} run {} current {}", path_names[static_cast<size_t>(ticket.path)],
                     decision_names[reason], at, limit, ticket.id, ticket.mapping, ticket.source.Handle(),
                     ticket.birth, ticket.version, run == ticket.runs.end() ? 0 : run->seq,
                     entry ? entry->seq : 0);
        }
        while (at < limit) {
            const u64 index = (at - page) >> 6;
            const u64 stop = (std::min)(limit, (at | 63) + 1);
            const u64 bits = (~u64{0} << (at & 63)) & (~u64{0} >> (63 - ((stop - 1) & 63))) &
                             (candidates ? candidates[index] : ~u64{0});
            const bool unknown = ((pending & ~present) >> index) & 1;
            const u64 cpu = unknown ? bits : bits & stored[index];
            if (Diagnostics && !selftest_running) {
                sums.bytes[static_cast<size_t>(unknown ? Decision::UnknownChunk : Decision::Stored)] +=
                    std::popcount(cpu);
                sums.bytes[reason] += std::popcount(bits & ~cpu);
            }
            if (superseded) {
                // An unknown chunk is not an exact CPU store. Nor does an arbitrary
                // ticket cancellation prove that a later writer owns these bytes.
                // Scalar delivery can veto the ticket before Judge observes a
                // newer entry. Check the actual owner under the same directory lock.
                const bool newer = entry && entry->seq > ticket.version && !entry->unordered &&
                    !entry->blocked && !entry->needs_repair && entry->writer.kind != Kind::Unknown &&
                    entry->writer.kind != Kind::None;
                const bool cut = decision == Decision::NewRam || decision == Decision::NewGpu ||
                    (decision == Decision::Cancelled && (newer || std::ranges::any_of(ticket.ram,
                        [&](const auto& r) { return r.begin <= at && at < r.end; })));
                *superseded += std::popcount(cut ? bits : unknown ? u64{} : cpu);
            }
            if (admit) {
                plan.written[index] |= bits & ~cpu;
                if (ImagePath(ticket.path)) {
                    plan.upload[index] |= bits & ~cpu;
                }
            }
            at = stop;
        }
    }
    return plan;
}

} // Anonymous namespace

u64 QueuePresent() noexcept {
    if (!on) {
        return 0;
    }
    std::scoped_lock lock{dir_mutex};
    return present_count;
}

static bool (*try_no_chunks)(void*, u64) = nullptr;
void SetChunks(void (*chunks)(void*, u64, u64&), void* context,
               bool (*try_empty)(void*, u64)) noexcept {
    try_no_chunks = try_empty;
    pending_chunks = chunks;
    chunks_context = context;
}

static u64 LandSnapshot(Snapshot* ticket, u64 begin, u64 end, bool locked, const u8* data,
                        u64* superseded = nullptr, const Preserve::Access* access = nullptr) noexcept;

#ifdef NX2_COH_FUSED_INLINE
// Only the recorder's synchronous inline path, under buffer_cache.mutex and
// BackingWriteScope. The front drains the split queue before changing a mapped
// GPU page. The separate device pin includes unmap intent before invalidation.
static bool TryInlineGap(Tegra::MemoryManager& memory, u64 begin, u64 size, const u8* data) noexcept {
#ifdef NX2_COH_DIAG
    if (!Core::Memory::BackingWriteScope::recorder_depth) std::abort();
#endif
    const u64 page = begin & ~u64{4095};
    if (size > 4096 - (begin - page) || !host_pointer || !try_no_chunks ||
        !Common::Nx2Direct::g_try_inline_write) return false;
    auto pin = memory.TryPinInline();
    if (!pin || memory.DeviceMultiMapped(begin, size)) return false;
    auto* const host = const_cast<u8*>(host_pointer(host_context, page));
    if (!host) return false;
    std::unique_lock<std::mutex> owner;
    if (!Common::Nx2Direct::g_try_inline_write(host, owner)) return false;
    std::unique_lock stripe{Core::Memory::CachedWriteLock(host), std::try_to_lock};
    if (!stripe || !try_no_chunks(chunks_context, page)) return false;
    std::unique_lock graph{dir_mutex, std::try_to_lock};
    if (!graph || Lease::queued.load()) return false;
    const u64 end = begin + size;
    if (DirectoryNear(begin, end)) {
        const auto it = AtOrAfter(begin);
        if (it != dir_entries.end() && it->first < end) return false;
    }
    if ((begin >> 16) >= Granules ||
        (Lease::TicketNear(begin, end) && !TicketsIn(begin, end).empty())) return false;

    // Directory effects are pinned above; a completed claim leaving only log
    // history cannot affect Freeze(local, {}). Never call out or acquire another
    // lock under the high bits: a blocked ArmLocked can hold log_mutex.
    size_t empty = 0;
    if (!active_writes.compare_exchange_strong(empty, Lease::CopyBit<size_t>)) return false;
    u32 idle = 0;
#ifdef NX2_COH_DIAG
    u32 prior_install{};
#endif
    const bool admitted = installing.compare_exchange_strong(idle, Lease::CopyBit<u32>);
    if (admitted) {
        std::memmove(host + (begin - page), data, size);
#ifdef NX2_COH_DIAG
        prior_install =
#endif
        installing.fetch_sub(Lease::CopyBit<u32>);
    }
#ifdef NX2_COH_DIAG
    const size_t prior_active =
#endif
    active_writes.fetch_sub(Lease::CopyBit<size_t>);
#ifdef NX2_COH_DIAG
    // Check both RMW return values only after dropping both reservations.
    if (!(prior_active & Lease::CopyBit<size_t>) ||
        (admitted && !(prior_install & Lease::CopyBit<u32>))) std::abort();
#endif
    if constexpr (Diagnostics) {
        if (admitted) landing_counts[static_cast<size_t>(Path::Inline)]
                          .bytes[static_cast<size_t>(Decision::Untracked)] += size;
    }
    return admitted;
}
#endif

u64 LandInline(Tegra::MemoryManager& memory, u64 gpu, u64 size, const u8* data) noexcept {
    if (!on) {
        return 0;
    }
    COH_SCOPE(Inline);
    COH_COUNT(InlineCalls);
#ifdef NX2_COH_FUSED_INLINE
    if (settle && data && size && size <= 4096 - (gpu & 4095) &&
        Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder &&
        memory.MaxContinuousRange(gpu, size) == size) {
        if (const auto addr = memory.GpuToCpuAddress(gpu)) {
            FlushBinds();
            if (TryInlineGap(memory, *addr, size, data)) return size;
        }
    }
    // A refusal attempted neither a store nor a wait. Translate afresh and
    // register before any ownership wait. Never retry a landed prefix.
#endif
    u64 total = 0;
    while (size) {
        const u64 mapped = memory.MaxContinuousRange(gpu, size);
        const u64 bytes = (std::min)(size, mapped ? mapped : 4096 - (gpu & 4095));
        if (const auto addr = memory.GpuToCpuAddress(gpu); addr && mapped) {
            // Inline copies do not own the stripe until LandSnapshot. Keep the
            // revocation registration over that gap, but never allocate a shared owner.
            FlushBinds(COH_M(CohMeasure::Key::DrainInline));
            COH_COUNT(InlineRuns);
            COH_COUNT(InlineBytes, bytes);
            Snapshot local;
            local.path = Path::Inline;
            local.source = View::Of(Kind::Direct, 0);
            local.begin = *addr;
            local.end = *addr + bytes;
#ifdef NX2_COH_MEASURE
            // Separate admission census, before this operation creates its own ticket.
            // Actual accepted content is counted later, at EmitRange or batch publication.
            Signal::Delivery admission;
            Signal::Start(admission,Signal::Family::Admission,local.begin,local.end,0);
#endif
            try {
                {
                    COH_SCOPE(Register);
                    std::scoped_lock lock{dir_mutex};
                    RegisterSnapshot(&local, local.begin, local.end);
                }
                COH_SCOPE(Freeze);
                SnapshotInstallations(local);
                std::scoped_lock lock{dir_mutex};
                Freeze(local, {});
#ifdef NX2_COH_MEASURE
                const bool gap = local.runs.size() == 1 && local.runs.front().proof == Proof::Gap;
                COH_COUNT(InlineFrozenGap, gap);
                COH_EVENT(Run, local.begin, local.end, local.version, local.runs.size(), gap);
#endif
                local.captured = true;
                if constexpr (Diagnostics) ++landing_counts[static_cast<size_t>(Path::Inline)].tickets;
            } catch (...) {
                UnlinkSnapshot(&local);
                Dropped(Drop::Exception);
                return total;
            }
            COH_M(Signal::OwnTicket own{local.signal_id};)
            total += LandSnapshot(&local, local.begin, local.end, false, data);
            COH_SCOPE(Unlink);
            UnlinkSnapshot(&local);
        }
        data += bytes;
        gpu += bytes;
        size -= bytes;
    }
    return total;
}

void MarkTicketMaxwell(const Ticket& ticket) noexcept {
    if (ticket) ticket->maxwell = true;
}

void LandMirror(u64 begin, u64 size) noexcept {
    if (on) {
        LandGuest(CaptureTicket(Path::Mirror, 0, begin, begin + size), begin, begin + size);
    }
}

// The HV holds the page, both caches and the backing exclusion throughout the transfer.
// A word's last CAS attempt is the one that won; a zero-difference word was never attempted.
void LandTransfer(u64 begin, u64 size, const u64* differ, const u64* changed,
                  const u8* predicted) noexcept {
    if (!on || settle || predicted) {
        return;
    }
    const Ticket ticket = CaptureTicket(Path::Transfer, 0, begin, begin + size);
    for (u64 word = 0; word < size / 8; ++word) {
        if (((differ[word / 8] >> ((word % 8) * 8)) & 0xff) == 0) {
            continue;
        }
        u64 bytes = 0;
        for (u32 i = 0; i < 8; ++i) {
            bytes |= u64{static_cast<u8>(changed[word] >> (8 * i)) != 0} << i;
        }
        Coh::ForEachByteRun(bytes, [&](u32 first, u32 count) {
            const u64 at = begin + word * 8 + first;
            LandGuest(ticket, at, at + count, true);
        });
    }
}

void NoteTransfer(u64 begin, u64 size, const u8* predicted) noexcept {
    if (!settle && !predicted) {
        CohDir::ProdBufferLanding(begin, size);
        CohCensus::NoteLanding(begin, size); // legacy shadow settlement, after the admission probe
    }
}

void NoteSpan(u64 bytes, bool equal) noexcept {
    if (!Diagnostics) return;
    span_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (!equal) {
        span_differ.fetch_add(1, std::memory_order_relaxed);
    }
}

void CancelBufferTickets(u64 begin, u64 end) noexcept {
    if (on && begin < end) {
        std::scoped_lock lock{dir_mutex};
        RevokeTickets(begin, end, false, false);
    }
}

void ReserveClear(u64 begin, u64 end) noexcept {
    // The recorder's one open clear: before its stamp until both R1 and the
    // directory have consumed it, including a refused/fully cut reservation.
    clear_arm = ArmWrite(begin, end);
    if (settle) {
        FlushBinds(COH_M(CohMeasure::Key::DrainClear)); // a covering re-protect can itself flush held operations
        Installation reserve{begin, end}; // the clear and sweep are on the same recorder
    }
}

void EndClear() noexcept {
    ReleaseWrite(std::exchange(clear_arm, 0));
}

bool OwesPage(u64 page) noexcept {
    return OwesRange(page, page + 4096);
}

bool OwesRange(u64 page, u64 end) noexcept {
    std::scoped_lock lock{dir_mutex};
    if (installing.load()) {
        return true;
    }
    for (auto it = AtOrAfter(page); it != dir_entries.end() && it->first < end; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Materialize(it->second);
#endif
        const auto& e = it->second;
        if (!e.blocked && e.settled < e.seq && e.writer.kind != Kind::Ram) {
            return true;
        }
    }
    return false;
}

bool Releasable(u64& begin, u64& end) noexcept {
    std::scoped_lock lock{dir_mutex};
    if (installing.load()) return false;
    for (auto it = AtOrAfter(begin); it != dir_entries.end() && it->first < end; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Materialize(it->second);
#endif
        const auto& e = it->second;
        if (e.blocked || e.settled >= e.seq || e.writer.kind == Kind::Ram) continue;
        const u64 page = e.begin & ~u64{4095};
        if (page > begin) {
            end = page;
            break;
        }
        begin = (std::max)(begin, (e.end + 4095) & ~u64{4095});
        if (begin >= end) return false;
    }
    return begin < end;
}

void AbandonTickets(u64 page) noexcept {
    if (!on) {
        return;
    }
    if (settle && !selftest_running) {
        Coh::R1CpuTouch(page, 4096); // cut the source, not a publication
    }
    try {
        std::scoped_lock lock{dir_mutex};
        RevokeTickets(page, page + 4096, false, true);
        if (settle) {
            ForPieces(page, page + 4096, [](Entry& entry) {
                if (entry.blocked || entry.writer.kind == Kind::Ram || entry.settled >= entry.seq) {
                    return;
                }
                // An opaque barrier against resurrection by the old view/log stamp. No
                // current holder, no RAM publication, no change to the settled sequence.
                Discard(entry);
                entry.writer = UnknownView;
                entry.blocked = true;
                COH_M(Signal::Uncompared(&Signal::Counts::uncompared_abandon,entry.replica_count);)
                entry.replicas = {};
                entry.predicted = {};
                entry.owed = {};
                entry.owed_count = entry.replica_count = 0;
                entry.r1_filled = entry.upload = false;
            });
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
}

std::vector<UploadRun> CurrentCpuMarks(u64 image, u64 begin, u64 end) {
    std::vector<UploadRun> runs;
    std::scoped_lock lock{view_mutex};
    const auto it = view_images.by_handle.find(Registered(image));
    if (it == view_images.by_handle.end()) {
        return runs;
    }
    auto& rec = it->second->second;
    rec.RefreshCuts();
    if (rec.cpu_whole) {
        runs.push_back({begin, end});
    } else {
        for (const auto& cut : rec.superseded) {
            if (cut.first < end && begin < cut.second) {
                runs.push_back({(std::max)(begin, cut.first), (std::min)(end, cut.second)});
            }
        }
    }
    return runs;
}

void TakeUploads(u64 begin, u64 end, std::vector<UploadRun>& runs) {
    if (end <= begin) {
        return;
    }
    std::scoped_lock lock{dir_mutex};
    for (auto it = AtOrAfter(begin); it != dir_entries.end() && it->first < end; ++it) {
#ifndef NX2_COH_LEGACY_IMAGES
        Scalar::Materialize(it->second);
#endif
        const Entry& e = it->second;
        if (e.upload && !e.blocked && e.settled == e.seq && e.Holds(RamView)) {
            runs.push_back({(std::max)(begin, e.begin), (std::min)(end, e.end)});
        }
    }
    for (auto run : runs) {
        ForPieces(run.begin, run.end, [](Entry& e) { e.upload = false; });
    }
    for (u64 page = begin >> 12; page <= (end - 1) >> 12 && page < (1U << 24); ++page) {
        auto& word = upload_words[page >> 6];
        const u64 bit = u64{1} << (page & 63);
        if (!(word.load() & bit)) continue;
        auto it = AtOrAfter(page << 12);
        const u64 stop = (page + 1) << 12;
        while (it != dir_entries.end() && it->first < stop && !it->second.upload) ++it;
        if (it == dir_entries.end() || it->first >= stop) word.fetch_and(~bit);
    }
}

Ticket CaptureTicket(Path path, u64 image, u64 begin, u64 end) noexcept {
    if (!on || begin >= end) {
        return {};
    }
    try {
        FlushBinds(COH_M(CohMeasure::Key::DrainLanding));
        std::pmr::polymorphic_allocator<Snapshot> pool{&ticket_pool};
        std::shared_ptr<Snapshot> ticket{pool.new_object<Snapshot>(), DropSnapshot, pool};
        ticket->id = stage_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
        ticket->path = path;
        ticket->begin = begin;
        ticket->end = end;

        const bool buffer = path == Path::BufferPop || path == Path::BufferSync || path == Path::Transfer;
        ticket->source = buffer ? BufView : View::Of(Kind::Direct, 0);
        {
            std::scoped_lock lock{dir_mutex};
            RegisterSnapshot(ticket.get(), begin, end);
        }
        SnapshotInstallations(*ticket);
        // Registration already lets CancelStores append to ticket->ram under dir_mutex.
        // Keep the view's cuts private until we can merge both sets before Freeze.
        std::vector<StoreRange> view_cuts;
        std::vector<Overlap> others;
        bool written = false;
        {
            std::scoped_lock lock{view_mutex};
            if (ImagePath(path)) {
                image = Registered(image);
                ticket->source = View::Of(Kind::Image, image);
                if (image) {
                    ViewRec& rec = view_images.by_handle.at(image)->second;
                    LinkSlot(rec.slot);
                    rec.RefreshCuts();
                    ticket->birth = rec.birth;
                    if (rec.cpu_whole || rec.superseded_unknown) {
                        view_cuts.push_back({begin, end});
                    } else {
                        for (const auto& [lo, hi] : rec.superseded) {
                            if (lo < end && begin < hi) {
                                view_cuts.push_back({(std::max)(lo, begin), (std::min)(hi, end)});
                            }
                        }
                    }
                }
            } else if (buffer) {
                others = Overlaps(view_images, begin, end);
                written = GranulesWritten(begin, end);
            }
        }
        if (ImagePath(path) && image) {
            LinkLive(image, begin, end, SeedAt::Write);
        }
        for (const auto& other : others) {
            LinkLive(other.handle, other.begin, other.end, SeedAt::Write);
        }
        const auto history = written ? LogPieces(begin, end) : LogPieces{};
        std::scoped_lock lock{dir_mutex};
        if (!view_cuts.empty()) {
            if (ticket->ram.empty()) {
                ticket->ram = std::move(view_cuts);
            } else {
                ticket->ram.insert(ticket->ram.end(), view_cuts.begin(), view_cuts.end());
            }
        }
        Freeze(*ticket, history.view);
        ticket->captured = true;
        if (Diagnostics && !selftest_running) {
            ++landing_counts[static_cast<size_t>(path)].tickets;
        }
        return Ticket{std::move(ticket)};
    } catch (...) {
        Dropped(Drop::Exception);
        return {};
    }
}

namespace {
// Coalesce runs across chunk boundaries before cutting entries or sending census events.
template <typename Fn>
void WrittenRuns(u64 page, const std::array<u64, 64>& written, Fn&& fn) {
    u64 lo = 0, hi = 0;
    for (size_t i = 0; i < written.size(); ++i) {
        Coh::ForEachByteRun(written[i], [&](u32 first, u32 count) {
            const u64 at = page + i * 64 + first;
            if (at != hi) {
                if (lo < hi) {
                    fn(lo, hi);
                }
                lo = at;
            }
            hi = at + count;
        });
    }
    if (lo < hi) {
        fn(lo, hi);
    }
}

// Only the successful copy (or final CAS) gets settlement credit. The caller owns the
// stripe and directory lock; no mapping calls, cache calls or waits in this section.
void Credit(const Snapshot& ticket, u64 begin, u64 end) {
    if (!Near(begin, end)) {
        return;
    }
    ForPieces(begin, end, [&](Entry& entry) {
        if (ticket.path == Path::Mirror || ticket.path == Path::Dma || ticket.path == Path::Inline) {
            return; // a new raw write is not a copy of the previous directory owner
        }
        PruneOwed(entry, ticket.id);
        entry.settled = entry.seq;
        Hold(entry, RamView);
        if (ImagePath(ticket.path)) {
            COH_M(if (entry.Holds(BufView)) Signal::Uncompared(&Signal::Counts::uncompared_landing);)
            entry.DropReplica(BufView);
            entry.r1_filled = false;
            if (ticket.has_buffer) {
                COH_M(Signal::Uncompared(&Signal::Counts::uncompared_upload);)
                entry.upload = true;
                for (u64 page = entry.begin >> 12; page <= (entry.end - 1) >> 12; ++page)
                    upload_words[page >> 6].fetch_or(u64{1} << (page & 63), std::memory_order_release);
            }
        } else if (entry.writer == BufView) {
            COH_M(if (entry.Holds(BufView)) Signal::Uncompared(&Signal::Counts::uncompared_landing);)
            entry.DropReplica(BufView);
            entry.writer = RamView;
        }
    });
}

void NotifyWritten(const Snapshot& t, u64 lo, u64 hi) {
    if (selftest_running) {
        return;
    }
    if (ImagePath(t.path)) {
        Coh::R1NoteWriteBack(lo, hi - lo);
        CohCensus::NoteImageRun(t.source.Handle(), lo, hi - lo);
    } else if (t.path == Path::BufferSync || t.path == Path::BufferPop || t.path == Path::Transfer) {
        CohDir::ProdBufferLanding(lo, hi - lo);
        CohCensus::NoteLanding(lo, hi - lo);
    }
}
} // Anonymous namespace

u64 LandGuest(const Ticket& ticket, u64 begin, u64 end, bool locked, const u8* data) noexcept {
    return ticket ? LandSnapshot(&*ticket, begin, end, locked, data) : 0;
}

bool LandPreserved(const Ticket& ticket, u64 birth, u64 begin, u64 end, const u8* data,
                   const Preserve::Access* access) noexcept {
    if (!settle || !ticket || ticket->path != Path::ImagePop || ticket->birth != birth ||
        (!birth && ticket->source.Handle()) || !data || begin >= end ||
        begin < ticket->begin || end > ticket->end) return false;
    u64 superseded{};
    const u64 written = LandSnapshot(&*ticket, begin, end, false, data, &superseded, access);
    return written + superseded == end - begin;
}

static u64 LandSnapshot(Snapshot* ticket, u64 begin, u64 end, bool locked, const u8* data,
                        u64* superseded, const Preserve::Access* access) noexcept {
    if (!ticket || begin >= end) {
        return 0;
    }
    u64 total = 0;
    try {
        if (settle && ImagePath(ticket->path)) {
            std::scoped_lock lock{view_mutex};
            if (ticket->birth) {
                auto it = view_images.by_handle.find(ticket->source.Handle());
                if (it == view_images.by_handle.end() || it->second->second.birth != ticket->birth)
                    return 0;
            }
            // A buffer may have appeared after capture, before this pop.
            view_buffers.ForOverlap(ticket->begin, ticket->end,
                                    [&](u64, const ViewRec&) { ticket->has_buffer = true; });
        }
#ifdef NX2_COH_MEASURE
        const bool inlined = ticket->path == Path::Inline;
        CohMeasure::Probe admit{inlined ? CohMeasure::Path::Admit : CohMeasure::Path::OtherLand};
#endif
        if (settle && !locked && data &&
            !Common::Nx2Direct::BeforeGuestWrite(begin, end - begin)) [[unlikely]] {
            return 0;
        }
        // Image bytes the emulator swizzled land below, including the entry-free shortcut:
        // mark their physical pages first (one fence, mxw-ord C4). Inline and transfer bytes
        // are the game's; a mirror is a raw copy (its caller inherits the source evidence);
        // buffer landings carry raw GPU bytes, covered by the raw page bits set when the
        // write was accepted (BufferSide) and moved to the backing on unmap or replace.
        if ((ImagePath(ticket->path) || ticket->path == Path::Dma) && Coh::Ingress::active &&
            !ticket->maxwell && !selftest_running) [[unlikely]] {
            Coh::Ingress::MarkDevice(begin, end - begin);
        }
        for (u64 at = begin; at < end;) {
            const u64 page = at & ~u64{4095};
            const u64 stop = (std::min)(end, page + 4096);
            COH_COUNT(InlinePages, inlined);
            std::unique_lock<std::mutex> stripe;
            if (!locked && host_pointer) {
                if (const u8* host = host_pointer(host_context, page)) {
#ifdef NX2_COH_MEASURE
                    CohMeasure::Probe acquire{inlined ? CohMeasure::Path::Stripe : CohMeasure::Path::OtherStripe};
#endif
                    stripe = std::unique_lock{Core::Memory::CachedWriteLock(host), std::try_to_lock};
                    if (!stripe.owns_lock()) {
                        COH_COUNT(InlineBusy, inlined);
                        static const bool debug = [] {
                            const char* value = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
                            return value && value[0] == '1';
                        }();
                        if (debug) {
                            // The debug vCPU may be waiting for this thread with the stripe held.
                            landing_busy.fetch_add(1, std::memory_order_relaxed);
                        COH_COUNT(InlineSkipped, inlined);
                        COH_M(if (inlined) COH_EVENT(Page, at, stop, ticket->version, 0, 2);)
                            at = stop;
                            continue;
                        }
                        auto& waiters = Core::Memory::CachedWriteLockWaiters();
                        waiters.fetch_add(1, std::memory_order_relaxed);
                        stripe.lock();
                        waiters.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
            }
            // The admission hint precedes waits. Recheck under the raw cut
            // after them, through the actual store, credit and notification.
            std::unique_lock<std::mutex> publication;
            if (access) {
                publication = std::unique_lock{access->publication};
                if (access->run.Revoked()) return total;
            }
            u64 pending = 0;
            if (pending_chunks && (locked || stripe.owns_lock()) && ticket->path != Path::Transfer) {
                pending_chunks(chunks_context, page, pending);
            }
            std::array<u64, 64> stored{};
            const u64 present = pending ? Coh::ExactStoredPage(page, stored.data(), pending) : 0;
            auto* host = host_pointer ? const_cast<u8*>(host_pointer(host_context, page)) : nullptr;
            if (settle && (!data || !host || (!locked && !stripe.owns_lock()))) {
                COH_COUNT(InlineSkipped, inlined);
                COH_M(if (inlined) COH_EVENT(Page, at, stop, ticket->version, pending, 2);)
                at = stop;
                continue;
            }
            COH_COUNT(InlinePending, inlined && pending != 0);
            std::optional<Core::Memory::BackingWriteScope> backing;
            if (settle) {
                backing.emplace();
            }
            const bool certified = !settle || selftest_running || CohHold::Certified(page);
            PagePlan plan;
            {
                std::unique_lock lock{dir_mutex};
                // No entry, no revocation and no pending CPU mask: the entire current
                // gap can land directly. Mapping and stripe checks have already passed.
                if (settle && !pending && !ticket->invalid && ticket->revoked.empty() &&
                    ticket->unmapped.empty() && ticket->unsupported.empty() && ticket->ram.empty() && ticket->runs.size() == 1 &&
                    ticket->runs.front().proof == Proof::Gap && ticket->begin <= at && stop <= ticket->end) {
                    const auto it = AtOrAfter(at);
                    if (it == dir_entries.end() || it->first >= stop) {
                        COH_COUNT(InlineShortcut, inlined);
                        COH_COUNT(ShortcutBytes, inlined ? stop - at : 0);
                        COH_M(if (inlined) COH_EVENT(Page, at, stop, ticket->version, pending, 1);)
                        std::memmove(host + (at - page), data + (at - begin), stop - at);
                        total += stop - at;
                        if constexpr (Diagnostics) {
                            auto& sums = landing_counts[static_cast<size_t>(ticket->path)];
                            sums.bytes[static_cast<size_t>(Decision::Untracked)] += stop - at;
                        }
                        lock.unlock();
                        backing.reset();
                        if (superseded && stripe.owns_lock()) stripe.unlock();
                        NotifyWritten(*ticket, at, stop);
                        at = stop;
                        continue;
                    }
                }
                COH_COUNT(InlinePlanned, inlined);
                COH_M(if (inlined) COH_EVENT(Page, at, stop, ticket->version, pending, 0);)
                plan = PlanPage(*ticket, page, at, stop, pending, present, stored, certified,
                                nullptr, superseded);
                if (Diagnostics && ImagePath(ticket->path)) {
                    auto& sums = landing_counts[static_cast<size_t>(ticket->path)];
                    for (u64 mask : plan.upload) {
                        sums.upload += std::popcount(mask);
                    }
                }
                if (settle) {
                    if (CohCensus::on) {
                        for (auto& d : discarded) {
                            if (!d.sample && d.source == ticket->source && at <= d.begin && d.end <= stop &&
                                std::ranges::any_of(ticket->runs, [&](const auto& r) {
                                    return r.seq == d.seq && r.proof == Proof::Holder &&
                                           r.begin <= d.begin && r.end >= d.end;
                                })) {
                                d.sample = std::make_shared<DiscardSample>();
                                d.sample->base = d.begin;
                                d.sample->bytes.assign(data + (d.begin - begin), data + (d.end - begin));
                                captured_bytes += d.end - d.begin;
                            }
                        }
                    }
                    WrittenRuns(page, plan.written, [&](u64 lo, u64 hi) {
                        std::memmove(host + (lo - page), data + (lo - begin), hi - lo);
                        Credit(*ticket, lo, hi);
                        total += hi - lo;
                    });
                }
            }
            backing.reset();
            if (superseded && stripe.owns_lock()) stripe.unlock();
            if (settle) {
                WrittenRuns(page, plan.written, [&](u64 lo, u64 hi) { NotifyWritten(*ticket, lo, hi); });
            }
            at = stop;
        }
    } catch (...) {
        Dropped(Drop::Exception);
    }
    if (settle && ImagePath(ticket->path)) {
        ticket->landed |= total != 0;
        ticket->complete &= total == end - begin;
    }
    return total;
}

bool FinishImage(const Ticket& t, bool mapped) noexcept {
    if (t && !selftest_running) {
        CohCensus::NoteImageRun(t->source.Handle(), 0, 0);
    }
    if (!mapped || !t || !t->landed || !t->complete) {
        return false;
    }
    std::scoped_lock lock{view_mutex};
    const auto it = view_images.by_handle.find(t->source.Handle());
    if (it == view_images.by_handle.end() || it->second->second.birth != t->birth) {
        return false;
    }
    auto& rec = it->second->second;
    rec.RefreshCuts();
    if ((rec.slot.stamp.load() >> 1) > t->version || rec.cpu_whole || !rec.superseded.empty()) {
        return false;
    }
    rec.settled = (std::max)(rec.settled, rec.slot.stamp.load() >> 1);
    return true;
}

bool TransferLive(u64 begin, u64 size, u64* differ, const u8* seen, const u8* gpu,
                  u8* guest, u8* predicted) noexcept {
    if ((begin & 4095) != 0 || !size || size > 4096) return false;
    // TransferGpuOwnership holds both caches and the store stripe across the CAS.
    // An image overlap still performs demand linking before the admission decision.
    Nx2Perf::CountCohSite<Nx2Perf::CohSite::Live>();
    FlushBinds(COH_M(CohMeasure::Key::DrainLanding));
    const bool simple = !active_writes.load() && !ImageNear(begin, begin + size);
    Ticket captured;
    Snapshot local;
    if (!simple) {
        captured = CaptureTicket(Path::Transfer, 0, begin, begin + size);
        if (!captured) return false;
    }
    auto* t = simple ? &local : &*captured;
    const bool certified = CohHold::Certified(begin);
    std::array<u64, 64> landed{};
    try {
        {
            std::scoped_lock lock{dir_mutex};
            if (simple) {
                local.path = Path::Transfer;
                local.source = BufView;
                local.begin = begin;
                local.end = begin + size;
                local.version = Coh::seq.load();
                if constexpr (Diagnostics) ++landing_counts[static_cast<size_t>(Path::Transfer)].tickets;
            }
            const auto current = AtOrAfter(begin);
            const bool gap = simple && (current == dir_entries.end() || current->first >= begin + size);
            if (!gap) {
                Nx2Perf::CountCohSite<Nx2Perf::CohSite::Planned>();
                if (simple) Freeze(local, {});
                const auto plan = PlanPage(*t, begin, begin, begin + size, 0, 0, {}, certified, differ);
                // Refuse the fast path before the first CAS if it cannot serve this read.
                // The ordered cache flush can supply an image where the buffer was stale.
                for (u64 chunk = 0; chunk < 64; ++chunk) {
                    if (differ[chunk] & ~plan.written[chunk]) {
                        return false;
                    }
                }
            } else {
                Nx2Perf::CountCohSite<Nx2Perf::CohSite::Gap>();
                if constexpr (Diagnostics) {
                    auto& sums = landing_counts[static_cast<size_t>(Path::Transfer)];
                    for (u64 i = 0; i < (size + 63) / 64; ++i)
                        sums.bytes[static_cast<size_t>(Decision::Untracked)] += std::popcount(differ[i]);
                }
            }
            Nx2Perf::CountCohSite<Nx2Perf::CohSite::Scan>(size / 8);
            for (u64 word = 0; word < size / 8; ++word) {
                const u64 shift = (word % 8) * 8;
                const u64 bytes = (differ[word / 8] >> shift) & 255;
                if (!bytes) {
                    continue;
                }
                Nx2Perf::CountCohSite<Nx2Perf::CohSite::Nonempty>(std::popcount(bytes));
                auto* target = reinterpret_cast<u64*>(guest + word * 8);
                u64 current = __atomic_load_n(target, __ATOMIC_RELAXED);
                u64 desired, won;
                do {
                    desired = current;
                    won = 0;
                    for (u64 bits = bytes; bits; bits &= bits - 1) {
                        const u64 byte = std::countr_zero(bits);
                        const u64 at = word * 8 + byte;
                        if (predicted) {
                            predicted[at] = gpu[at];
                        } else if (static_cast<u8>(current >> (8 * byte)) == seen[at]) {
                            desired = (desired & ~(u64{255} << (8 * byte))) |
                                      (u64{gpu[at]} << (8 * byte));
                            won |= u64{1} << byte;
                        }
                    }
                } while (desired != current &&
                         !__atomic_compare_exchange_n(target, &current, desired, true,
                                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED));
                landed[word / 8] |= won << shift;
            }
            if (!gap) WrittenRuns(begin, landed, [&](u64 lo, u64 hi) { Credit(*t, lo, hi); });
        }
        if (CohCensus::on) {
            WrittenRuns(begin, landed, [&](u64 lo, u64 hi) { NotifyWritten(*t, lo, hi); });
        }
        return true;
    } catch (...) {
        Dropped(Drop::Exception);
        return false;
    }
}
