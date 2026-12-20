// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside CohDir's private namespace. All state below is protected by log_mutex.
using LogRuns = boost::container::small_vector<LogPiece, 8>;
#ifdef NX2_COH_LEGACY_REACH
using LogCell = Slot;
u64 Indexed(const Slot& slot) { return slot.seq; }
#else
// A cached reach *is* a current map node, never a second history. All access
// is under log_mutex. A split changes the checked limit. Removal forgets the
// pointer before allowing address reuse. No pointer escapes into a held bind.
struct LogCell : Slot {
    explicit LogCell(const Slot& value) : Slot{value}, indexed{value.seq} {}
    u64 indexed; // lower bound in by_age; update only on eviction pressure
    bool reindex{}; // pressure closed this cell and retired its boundary hint
};
u64 Indexed(const LogCell& cell) { return cell.indexed; }
std::array<LogCell*, 16384> reaches{};
LogCell*& ReachAt(u64 begin) {
    return reaches[((begin >> 2) * 0x9e3779b97f4a7c15ULL) >> 50];
}
void Forget(LogCell& cell) {
    auto& cached = ReachAt(cell.begin);
    if (cached == &cell) cached = nullptr;
}
u64 newest_log{};
void HandoffLease(u64 id, const LogCell& cell);
// Under log_mutex. A demand or structural change takes back the committed
// payload. The exchange linearizes against pin, publication and final ack.
// A pinned writer that loses the exchange joins this lock before fallback.
void CloseLease(LogCell& cell) {
    auto& lease = Lease::cells[Lease::Index(cell.begin)];
    if (lease.begin.load() != cell.begin) return;
    const u64 word = lease.word.exchange(0);
    if (word & Lease::Dirty) {
        cell.seq = word >> 3;
        newest_log = (std::max)(newest_log, cell.seq);
    }
    if (word & Lease::Pin) HandoffLease(lease.token.load(), cell);
}
void OpenLease(const LogCell& cell) {
    if (cell.voided || !cell.may || !cell.seq || ((cell.limit - 1) >> 16) >= Granules ||
        (cell.kind != Kind::BufCopy && cell.kind != Kind::Direct)) return;
    auto& lease = Lease::cells[Lease::Index(cell.begin)];
    if (lease.word.load()) return; // a collision stays on the exact path
    lease.begin.store(cell.begin);
    lease.end.store(cell.limit);
    lease.word.store((cell.seq << 3) | (cell.kind == Kind::Direct ? Lease::Direct : 0));
}
#endif
using LogMap = std::pmr::map<u64, LogCell>;
std::pmr::unsynchronized_pool_resource log_pool{&index_memory};
LogMap log_map{&log_pool};
std::pmr::set<std::pair<u64, u64>> by_age{&log_pool}; // sequence, address
#ifndef NX2_COH_LEGACY_REACH
// Potentially mergeable sibling edges, by right-hand start. At most one
// record per map cell. Only cold structural changes edit this set.
std::pmr::set<u64> sibling_edges{&log_pool};
#endif
#ifdef NX2_COH_LEGACY_REACH
std::array<Slot, 256> combining{};
std::array<u8, 256> dirty_slots{};
size_t dirty_count{};
#endif
std::atomic<u64> log_diff{}, log_queries{};
#ifdef NX2_COH_DIAG
const bool verify_log = [] {
    const char* value = std::getenv("EDEN_NX2_COH_DIR_LOG");
    return value && std::string_view{value} == "verify";
}();
// Independent history. Index by 64 KiB to avoid a million-slot walk per verification.
// A later write with identical bounds dominates its predecessor even across a partial cut.
constexpr size_t HistorySize = 1U << 20;
using Bounds = std::pair<u64, u64>;
std::vector<Slot> history_ring(verify_log ? HistorySize : 0);
std::unordered_map<u64, std::map<Bounds, u64>> history_index;
u64 history_next{}, history_floor{};
void Remember(const Slot& slot) {
    const auto index = history_next++ % HistorySize;
    auto& old = history_ring[index];
    if (old.seq) {
        history_floor = (std::max)(history_floor, old.seq);
        for (u64 g = old.begin >> 16; g <= (old.limit - 1) >> 16; ++g) {
            auto& m = history_index[g];
            auto it = m.find({old.begin, old.limit});
            if (it != m.end() && it->second == index)
                m.erase(it);
        }
    }
    old = slot;
    for (u64 g = slot.begin >> 16; g <= (slot.limit - 1) >> 16; ++g) {
        auto [it, added] = history_index[g].try_emplace({slot.begin, slot.limit}, index);
        if (!added && history_ring[it->second].seq <= slot.seq)
            it->second = index;
    }
}
LogRuns Reference(u64 begin, u64 end) {
    LogRuns out;
    std::vector<Slot> over;
    for (u64 g = begin >> 16; g <= (end - 1) >> 16; ++g) {
        auto group = history_index.find(g);
        if (group == history_index.end())
            continue;
        for (const auto& [bounds, index] : group->second) {
            const Slot& slot = history_ring[index];
            if (slot.begin < end && begin < slot.limit &&
                g == ((std::max)(slot.begin, begin) >> 16))
                over.push_back(slot);
        }
    }
    std::ranges::sort(over, [](const Slot& a, const Slot& b) { return a.seq > b.seq; });
    // Newest first: each record takes what is still open of the range
    std::vector<std::pair<u64, u64>> open{{begin, end}};
    std::vector<std::pair<u64, u64>> next;
    for (const Slot& slot : over) {
        if (open.empty()) {
            break;
        }
        next.clear();
        for (const auto& [lo, hi] : open) {
            const u64 cut_lo = (std::max)(lo, slot.begin);
            const u64 cut_hi = (std::min)(hi, slot.limit);
            if (cut_lo >= cut_hi) {
                next.emplace_back(lo, hi);
                continue;
            }
            out.push_back({cut_lo, cut_hi, {slot.seq, slot.may, slot.voided, slot.kind}});
            if (lo < cut_lo) {
                next.emplace_back(lo, cut_lo);
            }
            if (cut_hi < hi) {
                next.emplace_back(cut_hi, hi);
            }
        }
        open.swap(next);
    }
    for (const auto& [lo, hi] : open) {
        out.push_back({lo, hi, {}});
    }
    std::ranges::sort(out, [](const LogPiece& a, const LogPiece& b) { return a.begin < b.begin; });
    return out;
}
#else
constexpr bool verify_log = false;
#endif

LogMap::iterator LogAt(u64 at) {
    auto it = log_map.lower_bound(at);
    if (it != log_map.begin() && std::prev(it)->second.limit > at)
        --it;
    return it;
}

#ifndef NX2_COH_LEGACY_REACH
void CloseLeases(u64 begin, u64 end) {
    for (auto it = LogAt(begin); it != log_map.end() && it->first < end; ++it)
        CloseLease(it->second);
}
#endif

template <class Fn>
void VisitLog(u64 begin, u64 end, Fn&& fn) {
    u64 at = begin;
#ifndef NX2_COH_LEGACY_REACH
    // Consumers see the maximal exact runs, not the physical lease layout.
    LogPiece prior{};
    const auto emit = [&](const LogPiece& piece) {
        const auto& a = prior.newest;
        const auto& b = piece.newest;
        if (prior.begin < prior.end && prior.end == piece.begin && a.seq == b.seq &&
            a.kind == b.kind && a.may == b.may && a.voided == b.voided) {
            prior.end = piece.end;
            return;
        }
        if (prior.begin < prior.end) fn(prior);
        prior = piece;
    };
#else
    auto& emit = fn;
#endif
    for (auto it = LogAt(at); it != log_map.end() && it->first < end; ++it) {
#ifndef NX2_COH_LEGACY_REACH
        CloseLease(it->second);
#endif
        const Slot& s = it->second;
        if (at < s.begin)
            emit(LogPiece{at, s.begin, {}});
        u64 stop = (std::min)(s.limit, end);
        emit(LogPiece{(std::max)(at, s.begin), stop, {s.seq, s.may, s.voided, s.kind}});
        at = stop;
    }
    if (at < end)
        emit(LogPiece{at, end, {}});
#ifndef NX2_COH_LEGACY_REACH
    if (prior.begin < prior.end) fn(prior);
#endif
}

void VerifyLog(u64 begin, u64 end) {
#ifdef NX2_COH_DIAG
    ++log_queries;
    auto expected = Reference(begin, end);
    auto it = expected.begin();
    const auto floor = (std::max)(history_floor, log_floor.load());
    VisitLog(begin, end, [&](const LogPiece& run) {
        for (; it != expected.end() && it->begin < run.end; ++it) {
            const auto& a = it->newest;
            const auto& b = run.newest;
            if ((a.seq > floor || b.seq > floor) &&
                (a.seq != b.seq || a.kind != b.kind || a.may != b.may || a.voided != b.voided))
                ++log_diff;
            if (it->end > run.end)
                break;
        }
    });
#endif
}

void LogInterest(u64 begin, u64 end, int delta) {
    if (delta > 0)
        Interest(begin, end, delta);
    for (u64 g = begin >> 16; g < Granules && g <= (end - 1) >> 16; ++g)
        interest[g].logged.fetch_add(delta);
    if (delta < 0)
        Interest(begin, end, delta);
}
void LogInsert(LogMap::iterator hint, Slot value) {
    if (!value.voided)
        LogInterest(value.begin, value.limit, +1);
    const auto it = log_map.emplace_hint(hint, value.begin, value);
#ifndef NX2_COH_LEGACY_REACH
    ReachAt(value.begin) = &it->second;
#else
    (void)it;
#endif
    by_age.emplace(value.seq, value.begin);
}
void LogErase(LogMap::iterator it) {
    if (!it->second.voided)
        LogInterest(it->first, it->second.limit, -1);
#ifndef NX2_COH_LEGACY_REACH
    sibling_edges.erase(it->first);
    Forget(it->second);
#endif
    by_age.erase({Indexed(it->second), it->first});
    log_map.erase(it);
}
LogMap::iterator LogSplit(LogMap::iterator it, u64 at) {
    if (it == log_map.end() || it->first >= at) return it;
#ifndef NX2_COH_LEGACY_REACH
    CloseLease(it->second);
#endif
    Slot tail = it->second;
    tail.begin = at;
    const auto inserted = log_map.emplace_hint(std::next(it), at, tail);
    by_age.emplace(tail.seq, at);
    if (!tail.voided && (at & 65535))
        LogInterest(at, at + 1, +1);
    it->second.limit = at;
    return inserted;
}

// Do not confuse a retained lease boundary with a content boundary. Only
// merge after both payloads have been frozen under the log leaf.
bool MergeLog(LogMap::iterator left, LogMap::iterator right) {
    auto& a = left->second;
    auto& b = right->second;
    if (a.limit != b.begin || a.seq != b.seq || a.kind != b.kind ||
        a.may != b.may || a.voided != b.voided) return false;
    if (!b.voided && (b.begin & 65535)) LogInterest(b.begin, b.begin + 1, -1);
    a.limit = b.limit;
#ifndef NX2_COH_LEGACY_REACH
    sibling_edges.erase(b.begin);
    Forget(b);
#endif
    by_age.erase({Indexed(b), b.begin});
    log_map.erase(right);
    return true;
}
#ifndef NX2_COH_LEGACY_REACH
void CompactSiblings() {
    // Revisit only possible lease boundaries, never the entire capacity.
    // On a miss both cells are closed: a future cold edit tracks the edge
    // again before either lease can be reopened.
    while (log_map.size() > log_depth && !sibling_edges.empty()) {
        const u64 edge = *sibling_edges.begin();
        sibling_edges.erase(sibling_edges.begin());
        auto right = log_map.find(edge);
        if (right == log_map.end() || right == log_map.begin()) continue;
        auto left = std::prev(right);
        if (left->second.limit != edge) continue;
        CloseLease(left->second);
        CloseLease(right->second);
        left->second.reindex = right->second.reindex = true;
        MergeLog(left, right);
    }
}
#endif

void ModifyLog(const Slot& write, bool existing = false) {
    const auto begin = write.begin, end = write.limit;
    COH_SCOPE(Modify);
    auto it = LogAt(begin);
#ifdef NX2_COH_MEASURE
    const bool repeat = it != log_map.end() && it->first == begin && it->second.limit == end &&
                        it->second.kind == write.kind && it->second.voided == write.voided &&
                        it->second.may == write.may;
    COH_COUNT(MapRepeat, repeat);
    COH_COUNT(MapSameSeq, repeat && it->second.seq == write.seq);
    COH_EVENT(Modify, begin, end, write.seq, static_cast<u64>(write.kind),
              existing | (write.voided << 1) | (write.may << 2) | (repeat << 3));
#endif
    if (existing && (it == log_map.end() || it->first >= end))
        return;
    it = LogSplit(it, begin);
    if (it != log_map.end() && it->first < end) {
        if (it->second.limit > end) LogSplit(it, end);
        else if (it->second.limit < end) LogSplit(LogAt(end), end);
    }
    // Insertion preserves map iterators. Remember the coalescing predecessor
    // before filling a leading gap; the first node itself might change.
    const auto prior = it == log_map.begin() ? log_map.end() : std::prev(it);
    for (u64 at = begin; at < end;) {
        if (it == log_map.end() || at < it->first) {
            const auto stop = it == log_map.end() ? end : (std::min)(end, it->first);
            if (!existing) {
                Slot gap = write;
                gap.begin = at;
                gap.limit = stop;
                LogInsert(it, gap);
            }
            at = stop;
            continue;
        }
#ifndef NX2_COH_LEGACY_REACH
        CloseLease(it->second);
#endif
        Slot& s = it->second;
        if (write.seq >= s.seq && (!existing || !s.voided)) {
#ifdef NX2_COH_LEGACY_REACH
            by_age.erase({s.seq, at});
            by_age.emplace(write.seq, at);
#else
            ReachAt(at) = &it->second;
            it->second.reindex = false;
#endif
            if (s.voided != write.voided)
                LogInterest(at, s.limit, write.voided ? -1 : +1);
            s = {write.seq, at, s.limit, write.may, write.voided, write.kind};
        }
        at = s.limit;
        ++it;
    }
    it = prior == log_map.end() ? log_map.begin() : prior;
    while (it != log_map.end() && it->first < end) {
        auto next = std::next(it);
        if (next == log_map.end())
            break;
#ifndef NX2_COH_LEGACY_REACH
        auto& a = it->second;
        auto& b = next->second;
        if (a.limit == b.begin && a.may && b.may && !a.voided && !b.voided &&
            a.kind == b.kind && (a.begin < begin || b.limit > end)) {
            // Preserve a sibling address even when both share one operation
            // stamp. Internal edges of a single wider write still collapse.
            sibling_edges.insert(b.begin);
            it = next;
            continue;
        }
        if (a.limit == b.begin && a.seq == b.seq) {
            CloseLease(a);
            CloseLease(b);
        }
#endif
        if (!MergeLog(it, next)) it = next;
    }
#ifndef NX2_COH_LEGACY_REACH
    if (log_map.size() > log_depth) CompactSiblings();
#endif
    while (log_map.size() > log_depth) {
        const auto [seq, key] = *by_age.begin();
        auto it = log_map.find(key);
#ifndef NX2_COH_LEGACY_REACH
        CloseLease(it->second);
        // The smallest lower bound is the true oldest iff it is current.
        if (it->second.seq != seq) {
            auto node = by_age.extract(by_age.begin());
            node.value().first = it->second.indexed = it->second.seq;
            by_age.insert(std::move(node));
            continue;
        }
#endif
        log_floor.store((std::max)(seq, log_floor.load()));
        LogErase(it);
    }
}
void DrainLog() {
#ifdef NX2_COH_LEGACY_REACH
    COH_COUNT(DrainCalls);
    COH_COUNT(DrainedSlots, dirty_count);
    while (dirty_count) {
        auto& slot = combining[dirty_slots[--dirty_count]];
        ModifyLog(slot);
        LogInterest(slot.begin, slot.limit, -1);
        slot = {};
    }
#endif
}
// A registration is an interest reference, never a readable version. Its cut list
// spans deferred dispatch reads as well as both consumers of the accepted write.
struct PendingWrite {
#ifndef NX2_COH_LEGACY_REACH
    u64 generation{};
#endif
    u64 begin, end, baseline;
#ifndef NX2_COH_LEGACY_IMAGES
    ImageLinks* claim{};
#endif
    boost::container::small_vector<Slot, 1> cuts;
};
std::pmr::map<u64, PendingWrite> pending_writes{&log_pool};
u64 next_write{};
#ifdef NX2_COH_LEGACY_REACH
std::atomic<size_t> active_writes{};
#else
auto& active_writes = Lease::active;
#endif
#ifndef NX2_COH_LEGACY_REACH
// Registration identity is the entire monotonically increasing token, not
// the low six bits. A delayed or reentrant operation pins its exact interval;
// collisions spill rather than overwriting a live generation or its cuts.
std::array<PendingWrite, 64> installers{};
u64 pinned{};
#endif
PendingWrite& Pending(u64 id) {
#ifndef NX2_COH_LEGACY_REACH
    auto& slot = installers[id & 63];
    if (slot.generation == id && id) return slot;
#endif
    return pending_writes.at(id);
}
template <class Fn>
void ForPending(Fn&& fn) {
#ifndef NX2_COH_LEGACY_REACH
    for (u64 bits = pinned; bits; bits &= bits - 1) {
        auto& slot = installers[std::countr_zero(bits)];
        fn(slot.generation, slot);
    }
#endif
    for (auto& [id, arm] : pending_writes) fn(id, arm);
}
#ifndef NX2_COH_LEGACY_REACH
void HandoffLease(u64 id, const LogCell& cell) {
    // The pinned cell still owns its reference. Take an independent one
    // before allowing split/erase. The active count follows the same token.
    auto& arm = pending_writes[id];
    arm.begin = cell.begin;
    arm.end = cell.limit;
    arm.baseline = cell.seq;
    LogInterest(arm.begin, arm.end, +1);
#ifndef NX2_COH_LEGACY_IMAGES
    if (ImageNear(arm.begin, arm.end))
        arm.claim = Scalar::Attach(Scalar::Type::Claim, arm.begin, arm.end, id);
#endif
}
#endif
u64 ArmLocked(u64 begin, u64 end) {
#ifdef NX2_COH_FUSED_INLINE
    Lease::Enroll(active_writes);
    struct Enrollment {
        bool published{};
        ~Enrollment() {
#ifdef NX2_COH_DIAG
            if (!published) Lease::CheckParticipant(active_writes.fetch_sub(1));
#else
            if (!published) active_writes.fetch_sub(1);
#endif
        }
    } enrollment;
#endif
#ifdef NX2_COH_LEGACY_REACH
    auto& arm = pending_writes[++next_write];
#else
    const u64 id = ++next_write;
    auto& slot = installers[id & 63];
    auto& arm = slot.generation ? pending_writes[id] : slot;
    if (&arm == &slot) {
        pinned |= u64{1} << (id & 63);
        slot.generation = id;
    }
#endif
    arm.begin = begin;
    arm.end = end;
#ifndef NX2_COH_LEGACY_IMAGES
    if (ImageNear(begin, end)) arm.claim = Scalar::Attach(Scalar::Type::Claim, begin, end, next_write);
#endif
    LogInterest(begin, end, +1);
#ifdef NX2_COH_LEGACY_REACH
    active_writes.store(pending_writes.size());
#elif defined(NX2_COH_FUSED_INLINE)
    enrollment.published = true;
#else
    active_writes.fetch_add(1);
#endif
    arm.baseline = Coh::seq.load(std::memory_order_seq_cst);
    COH_M(Signal::Attach({Signal::Type::Claim,next_write},begin,end);)
    COH_EVENT(Arm, begin, end, arm.baseline, next_write);
    return next_write;
}
void ReleaseWrite(u64 id) {
    if (!id)
        return;
    COH_SCOPE(Release);
    std::scoped_lock lock{log_mutex};
#ifndef NX2_COH_LEGACY_REACH
    auto& slot = installers[id & 63];
    if (slot.generation == id) {
#ifndef NX2_COH_LEGACY_IMAGES
        if (slot.claim) Scalar::Detach(std::exchange(slot.claim, nullptr));
#endif
        COH_M(Signal::Detach({Signal::Type::Claim,id});)
        COH_EVENT(Release, slot.begin, slot.end, slot.baseline, id);
        LogInterest(slot.begin, slot.end, -1);
        slot.cuts.clear();
        slot.generation = 0;
        pinned &= ~(u64{1} << (id & 63));
#if defined(NX2_COH_DIAG) && defined(NX2_COH_FUSED_INLINE)
        Lease::CheckParticipant(active_writes.fetch_sub(1));
#else
        active_writes.fetch_sub(1);
#endif
        return;
    }
#endif
    const auto it = pending_writes.find(id);
    if (it == pending_writes.end())
        return;
#ifndef NX2_COH_LEGACY_IMAGES
    Scalar::Detach(it->second.claim);
#endif
    COH_M(Signal::Detach({Signal::Type::Claim,id});)
    COH_EVENT(Release, it->second.begin, it->second.end, it->second.baseline, id);
    LogInterest(it->second.begin, it->second.end, -1);
    pending_writes.erase(it);
#ifdef NX2_COH_LEGACY_REACH
    active_writes.store(pending_writes.size());
#else
#if defined(NX2_COH_DIAG) && defined(NX2_COH_FUSED_INLINE)
    Lease::CheckParticipant(active_writes.fetch_sub(1));
#else
    active_writes.fetch_sub(1);
#endif
#endif
}

void AppendLocked(Kind kind, u64 begin, u64 end, u64 seq, bool may, bool voided,
                  bool existing = false) {
    COH_COUNT(Append);
    COH_EVENT(Log, begin, end, seq, static_cast<u64>(kind), existing | (voided << 1) | (may << 2));
    const Slot write{seq, begin, end, may, voided, kind};
#ifdef NX2_COH_DIAG
    if (verify_log) {
        if (!existing) {
            Remember(write);
        } else {
            // Reconstruct CPU cuts from the independent history, never from the
            // production map's chosen boundaries or its current writer.
            for (const auto& piece : Reference(begin, end)) {
                if (!piece.newest.voided && piece.newest.seq && piece.newest.seq <= seq &&
                    piece.newest.seq > log_floor.load()) {
                    Remember({seq, piece.begin, piece.end, false, true, kind});
                }
            }
        }
    }
#endif
#ifndef NX2_COH_LEGACY_REACH
    // Only a strictly fresh version cannot coalesce with either neighbor.
    // Equal, split, clipped, void and out-of-order events take the exact path.
    auto* cell = ReachAt(begin);
    if (cell && cell->begin == begin) CloseLease(*cell);
    if (!voided && seq > newest_log && cell && cell->begin == begin &&
        cell->limit == end && !cell->voided && !cell->reindex &&
        cell->may == may && cell->kind == kind) {
        static_cast<Slot&>(*cell) = write;
        COH_COUNT(CombinedRepeat);
    } else {
        ModifyLog(write, existing);
    }
    newest_log = (std::max)(newest_log, seq);
    cell = ReachAt(begin);
    if (!voided && cell && cell->begin == begin && cell->limit == end) OpenLease(*cell);
#else
    if (voided) {
        DrainLog();
        ModifyLog(write, existing);
    } else {
        const u8 key = static_cast<u8>(((begin >> 4) ^ (end >> 9) ^ (begin >> 16)) * 137);
        auto& slot = combining[key];
        if (!slot.seq) {
            dirty_slots[dirty_count++] = key;
        } else if (slot.begin != begin || slot.limit != end || slot.kind != kind ||
                   slot.may != may) {
            ModifyLog(slot);
            LogInterest(slot.begin, slot.limit, -1);
            slot = {};
        }
        COH_COUNT(CombinedRepeat, slot.seq != 0);
        if (!slot.seq)
            LogInterest(begin, end, +1);
        if (seq >= slot.seq)
            slot = write;
    }
#endif
    Tally(Nx2Perf::Counter::CohDirLog);
}
void LogAppend(Kind kind, u64 begin, u64 end, u64 seq, bool may, bool voided,
               bool existing = false) noexcept {
    if (!on || !seq || begin >= end)
        return;
    try {
        std::scoped_lock lock{log_mutex};
        if (voided) {
#ifndef NX2_COH_LEGACY_REACH
            CloseLeases(begin, end); // transfer pins before enumerating cuts
#endif
            ForPending([&]([[maybe_unused]] u64 id, PendingWrite& arm) {
                const u64 lo = (std::max)(begin, arm.begin), hi = (std::min)(end, arm.end);
#ifdef NX2_COH_MEASURE
                if (lo < hi && seq > arm.baseline) {
                    if (kind == Kind::Ram)
                        Signal::Require(Signal::Type::Claim,id,lo,hi,&Signal::Counts::cuts);
                    else Signal::Uncompared(&Signal::Counts::uncompared_void);
                }
#endif
                if (lo < hi && seq > arm.baseline)
                    arm.cuts.push_back({seq, lo, hi, false, true, kind});
            });
        }
        AppendLocked(kind, begin, end, seq, may, voided, existing);
    } catch (...) {
        Dropped(Drop::Exception);
    }
}
// Query metrics are serialized by log_mutex, not a second hot atomic counter.
struct QueryCounts {
    u64 calls{}, peak{}, wide{}, growth{}, max_thread_growth{}, heap{};
    u64 warm_calls{}, warm_heap{}, warm_growth{};
} query_counts;
// Append only under log_mutex. Do not allocate or log on the measured path.
struct WideQuery { u64 bytes, map_pieces, returned; bool warm; };
std::array<WideQuery, 16384> wide_queries{};
void DumpQueries() {
    QueryCounts counts;
    {
        std::scoped_lock lock{log_mutex};
        counts = query_counts;
    }
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR log_spills={} query_peak={} over_eight={} queries={} "
             "growth={} max_thread_growth={} warm_queries={} warm_spills={} warm_growth={}",
             counts.heap, counts.peak, counts.wide, counts.calls, counts.growth,
             counts.max_thread_growth, counts.warm_calls, counts.warm_heap, counts.warm_growth);
    if (!Nx2Perf::enabled) return;
    // Published rows cannot move or change while the shutdown snapshot is logged.
    const u64 n = (std::min<u64>)(counts.wide, wide_queries.size());
    for (u64 i = 0; i < n; ++i) {
        const auto& q = wide_queries[i];
        LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR wide_query id={} bytes={} map={} returned={} warm={}",
                 i, q.bytes, q.map_pieces, q.returned, u32{q.warm});
    }
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR wide_queries rows={} dropped={}", n, counts.wide - n);
}

// A query keeps its snapshot across calls into other leaves, which may issue
// another query on this thread. Lease a stable slot until consumption ends.
// A new high-water mark doubles that slot's capacity; clear never releases it.
// Only a third simultaneous result needs disposable storage. Never truncate.
class LogPieces {
    struct Buffer {
        boost::container::small_vector<LogPiece, 512> runs;
        bool busy{};
    };
    Buffer* buffer{};
    std::unique_ptr<Buffer> fallback;

public:
    struct Pool {
        std::array<Buffer, 2> slots;
        u64 growth{};
    };
    static Pool& Scratch() {
        thread_local Pool pool;
        return pool;
    }
    LogPieces() = default;
    LogPieces(u64 begin, u64 end, Pool& pool = Scratch()) : LogPieces{} { Read(begin, end, pool); }
    LogPieces(const LogPieces&) = delete;
    LogPieces& operator=(const LogPieces&) = delete;
    ~LogPieces() { if (buffer) buffer->busy = false; }

    void Read(u64 begin, u64 end, Pool& pool = Scratch()) {
        view = {};
        spills = growth = 0;
        if (begin >= end) return;
        if (!buffer) {
            for (auto& slot : pool.slots) {
                if (slot.busy) continue;
                buffer = &slot;
                break;
            }
        }
        if (!buffer) [[unlikely]] {
            fallback = std::make_unique<Buffer>();
            buffer = fallback.get();
            ++spills;
        }
        buffer->busy = true;
        auto& runs = buffer->runs;
        runs.clear();
        std::scoped_lock lock{log_mutex};
        DrainLog();
        VisitLog(begin, end, [&](const LogPiece& piece) {
            if (runs.size() == runs.capacity()) [[unlikely]] {
                runs.reserve(runs.capacity() * 2);
                if (fallback) ++spills;
                else ++growth;
            }
            runs.push_back(piece);
        });
        view = {runs.data(), runs.size()};
        if (verify_log) VerifyLog(begin, end);
        pool.growth += growth;
        if (!selftest_running) {
            auto& c = query_counts;
            ++c.calls;
            c.heap += spills;
            c.growth += growth;
            c.max_thread_growth = (std::max)(c.max_thread_growth, pool.growth);
            const bool warm = Nx2Perf::enabled && Nx2Perf::window_begin_ns.load(std::memory_order_acquire);
            if (runs.size() > 8) {
                if (Nx2Perf::enabled && c.wide < wide_queries.size())
                    wide_queries[c.wide] = {end - begin, log_map.size(), runs.size(), warm};
                ++c.wide;
            }
            c.peak = (std::max<u64>)(c.peak, runs.size());
            if (warm) {
                ++c.warm_calls;
                c.warm_heap += spills;
                c.warm_growth += growth;
            }
        }
    }
    auto begin() const { return view.begin(); }
    auto end() const { return view.end(); }
    std::span<const LogPiece> view{};
    u32 spills{}, growth{};
};
void ResetLog() {
    DrainLog();
    for (const auto& [key, s] : log_map)
        if (!s.voided)
            LogInterest(key, s.limit, -1);
#ifndef NX2_COH_LEGACY_REACH
    CloseLeases(0, ~u64{0});
    sibling_edges.clear();
    reaches.fill(nullptr);
    newest_log = 0;
#endif
    log_map.clear();
    by_age.clear();
    log_floor.store(0);
#ifdef NX2_COH_DIAG
    if (verify_log) {
        history_index.clear();
        std::ranges::fill(history_ring, Slot{});
        history_next = history_floor = 0;
    }
#endif
}
