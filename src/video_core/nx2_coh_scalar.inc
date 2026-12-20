// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside CohDir. This is the terminal leaf: callers may own a view,
// directory, log or hold lock. Never call back into those domains from here.
#ifndef NX2_COH_LEGACY_IMAGES
#ifdef NX2_COH_DIAG
namespace {
std::atomic<u64> overflow_installs{}, overflow_revocations{}, overflow_publications{};
struct FiveStats {
    u64 installs{}, publications{}, demand{}, coverage{}, partial{}, attach{}, detach{},
        retirement{}, changed_class{}, retry{};
};
FiveStats five;
#define COH_CAUSE(x) x
}
#else
#define COH_CAUSE(x)
#endif
struct ImageLinks {
    enum class Type : u8 { Image, Buffer, Ticket, Hold, Claim };
    struct Edge {
        ImageLinks* target;
        u64 begin, end;
    };
    struct Input {
        ImageLinks* source;
        u64 birth, generation, stamp;
    };
    Type type;
    u64 begin, end, birth;
    ImageSlot* slot{};
    Snapshot* ticket{};
    // Alias cohorts normally fit without allocating and growing two vectors
    // on every birth. Wider cohorts still have unbounded exact storage.
    boost::container::small_vector<Input, 4> sources;
    boost::container::small_vector<Edge, 4> edges;
    u64 generation{}, accepted{}, pending{}, covered{}, claims{}, tickets{}, non_images{}, holds{};
    bool partial{}, following{};
    u64 frozen{};
#ifdef NX2_COH_LEGACY_PIECES
    std::array<Entry*, 2> followers{};
#else
    boost::container::small_vector<Entry*, 2> followers;
#endif
    size_t count{};

    // Close the CAS path first, then sample. The directory materializes
    // this frozen value under dir_mutex before inspecting or mutating it.
    void Disable(COH_CAUSE(u64& cause)) {
        auto& word = slot->stamp.word;
        const auto old = word.fetch_or(ImageSlot::Committed::Busy);
        if (following) {
#ifdef NX2_COH_DIAG
            if (count > 2) ++overflow_revocations;
            if (count == 5) ++cause;
#endif
            frozen = old >> 3;
            following = false;
        }
        word.fetch_and(~(ImageSlot::Committed::Armed | ImageSlot::Committed::Follower));
    }
    void Flags() const {
        const bool busy = pending || claims || partial || tickets ||
                          ((covered || non_images || count) && !following);
        auto& word = slot->stamp.word;
        auto old = word.load();
        for (;;) {
            const u64 low = busy ? 2 : (old & 1) | (following ? 4 : 0);
            if ((old & 7) == low || word.compare_exchange_weak(old, (old & ~u64{7}) | low)) return;
        }
    }
};

namespace {
namespace Scalar {
using Type = ImageLinks::Type;
std::mutex leaf;
u64 acquisition{};
std::atomic<u64> hold_epoch{};
// Accessed under dir_mutex. Pins keep the detached producer's frozen value
// alive until every attached directory entry has been materialized.
std::unordered_map<Entry*, ImageLinks*> followers;
void Materialize(Entry& entry) {
    if (followers.empty()) return;
    auto it = followers.find(&entry);
    if (it == followers.end()) return;
    std::scoped_lock lock{leaf};
    auto* node = it->second;
    if (node->following) node->Disable(COH_CAUSE(five.demand));
    for (size_t i = 0; i < node->count; ++i) {
        auto* e = node->followers[i];
        e->seq = node->frozen >> 1;
        followers.erase(e);
    }
    node->count = 0;
#ifndef NX2_COH_LEGACY_PIECES
    node->followers.clear(); // retain overflow capacity, not stale entry pointers
#endif
    if (node->slot) node->Flags();
    else if (!node->pending) delete node;
}
void Veto(Snapshot* ticket, u64 begin, u64 end) noexcept; // dir_mutex and leaf held

// Discovery only at lifecycle edges. Separate indices keep unrelated large
// buffer registrations out of ticket, claim and directory-cover churn.
struct Index {
    std::multimap<u64, ImageLinks*> nodes;
    u64 width{};
    template <class Fn>
    void Visit(u64 begin, u64 end, Fn fn) const {
        auto it = nodes.lower_bound(begin > width ? begin - width : 0);
        for (; it != nodes.end() && it->first < end; ++it)
            if (it->second->end > begin) fn(*it->second);
    }
    void Insert(ImageLinks& node) {
        nodes.emplace(node.begin, &node);
        width = (std::max)(width, node.end - node.begin);
    }
    void Erase(ImageLinks& node) {
        auto it = nodes.lower_bound(node.begin);
        while (it->second != &node) ++it;
        nodes.erase(it);
    }
};
Index images, observers;
// Exact occupied intervals, independent of splits/merges in the directory.
std::map<u64, u64> coverage;
std::map<u64, ImageLinks*> holds;

auto First(u64 begin) {
    auto it = coverage.lower_bound(begin);
    if (it != coverage.begin() && std::prev(it)->second > begin) --it;
    return it;
}
void Cover(u64 begin, u64 end, bool add) noexcept {
    std::scoped_lock lock{leaf};
    if (add) {
        coverage.emplace(begin, end);
    } else {
        auto it = First(begin);
        while (it != coverage.end() && it->first < end) {
            const auto [lo, hi] = *it;
            it = coverage.erase(it);
            if (lo < begin) coverage.emplace(lo, begin);
            if (hi > end) coverage.emplace(end, hi);
        }
    }
    images.Visit(begin, end, [&](ImageLinks& source) {
        const u64 bytes = (std::min)(source.end, end) - (std::max)(source.begin, begin);
        source.Disable(COH_CAUSE(five.coverage));
        if (add) source.covered += bytes;
        else source.covered -= bytes;
        source.Flags();
    });
}
void Partial(ImageSlot& slot, bool partial) noexcept {
    if (!slot.links) return;
    std::scoped_lock lock{leaf};
    if (partial) slot.links->Disable(COH_CAUSE(five.partial));
    slot.links->partial = partial;
    slot.links->Flags();
}
void Connect(ImageLinks& source, ImageLinks& target) {
    if (target.type != Type::Image) source.Disable(COH_CAUSE(five.attach));
    target.sources.push_back({&source, source.birth, ~u64{0}, 0});
    if (target.slot) target.slot->has_inputs.store(true);
    if (target.type == Type::Claim) {
        ++source.claims;
        source.Flags();
        return;
    }
    // Initial observation is dirty. No cached sample is eligible until
    // the reader has rearmed every source under the leaf.
    const u64 lo = (std::max)(source.begin, target.begin);
    const u64 hi = (std::min)(source.end, target.end);
    source.edges.push_back({&target, lo, hi});
    source.non_images += target.type != Type::Image;
    source.holds += target.type == Type::Hold;
    if (target.type != Type::Image) source.Flags();
    if (target.ticket) {
        ++source.tickets;
        if (source.pending) Veto(target.ticket, lo, hi);
    }
}
ImageLinks* Insert(Type type, u64 begin, u64 end, u64 birth, ImageSlot* slot, Snapshot* ticket) {
    auto* node = new ImageLinks{type, begin, end, birth, slot, ticket};
    images.Visit(begin, end, [&](ImageLinks& other) {
        Connect(other, *node);
        if (slot) Connect(*node, other);
    });
    if (slot) {
        observers.Visit(begin, end, [&](ImageLinks& other) { Connect(*node, other); });
        for (auto it = First(begin); it != coverage.end() && it->first < end; ++it)
            node->covered += (std::min)(it->second, end) - (std::max)(it->first, begin);
        node->Flags();
        images.Insert(*node);
    } else {
        observers.Insert(*node);
    }
    return node;
}
ImageLinks* Attach(Type type, u64 begin, u64 end, u64 birth, ImageSlot* slot = nullptr,
                   Snapshot* ticket = nullptr) noexcept {
    std::scoped_lock lock{leaf};
    if (type == Type::Ticket || type == Type::Claim) {
        bool overlap = false;
        images.Visit(begin, end, [&](auto&) { overlap = true; });
        if (!overlap) return nullptr;
    }
    return Insert(type, begin, end, birth, slot, ticket);
}
// Exact reciprocal membership is unique; order is immaterial to pull.
template <typename List, typename Test>
void Unlink(List& list, Test matches) {
    auto it = std::find_if(list.begin(), list.end(), matches);
    if (it != list.end()) {
        *it = list.back();
        list.pop_back();
    }
}
void Remove(ImageLinks* node) {
    if (node->slot) {
        node->Disable(COH_CAUSE(five.retirement));
        images.Erase(*node);
        for (auto& edge : node->edges) {
            auto& target = *edge.target;
            Unlink(target.sources, [node](auto& input) { return input.source == node; });
            if (target.slot) target.slot->has_inputs.store(!target.sources.empty());
        }
        // Claims are inhibitors, not content edges.
        if (node->claims) observers.Visit(node->begin, node->end, [&](ImageLinks& other) {
            if (other.type == Type::Claim)
                Unlink(other.sources, [node](auto& input) { return input.source == node; });
        });
        node->slot = nullptr;
    } else {
        observers.Erase(*node);
    }
    for (auto& input : node->sources) {
        auto* source = input.source;
        if (node->type != Type::Image) source->Disable(COH_CAUSE(five.detach));
        if (node->type == Type::Claim) {
            --source->claims;
        } else {
            Unlink(source->edges, [&](auto& edge) { return edge.target == node; });
            source->non_images -= node->type != Type::Image;
            source->holds -= node->type == Type::Hold;
            source->tickets -= node->ticket != nullptr;
        }
        if (node->type != Type::Image) source->Flags();
    }
    // Held records pin the identity only. A retired pin cannot reach a new
    // slot, even when both the address and the public handle are recycled.
    if (!node->pending && !node->count) delete node;
}
void Detach(ImageLinks* node) noexcept {
    if (!node) return;
    std::scoped_lock lock{leaf};
    Remove(node);
}
void HoldRange(u64 begin, u64 end, bool add) noexcept {
    std::scoped_lock lock{leaf};
    ++hold_epoch;
    const auto retain = [](u64 lo, u64 hi, u64 birth) {
        holds.emplace(lo, Insert(Type::Hold, lo, hi, birth, nullptr, nullptr));
    };
    if (add) {
        retain(begin, end, ++acquisition);
        return;
    }
    auto it = holds.lower_bound(begin);
    if (it != holds.begin() && std::prev(it)->second->end > begin) --it;
    while (it != holds.end() && it->first < end) {
        auto* node = it->second;
        it = holds.erase(it);
        if (node->begin < begin) retain(node->begin, begin, node->birth);
        if (node->end > end) retain(end, node->end, node->birth);
        Remove(node);
    }
}
// May need ticket exclusion. Drop the graph before acquiring dir_mutex, then
// sample membership anew. No callbacks, map lookups or allocation for views.
ImageLinks* Accept(ImageSlot& slot, u64 begin, u64 end, u64 stamp, std::mutex& directory) noexcept {
    auto& source = *slot.links;
    std::unique_lock dir{directory, std::defer_lock};
    std::unique_lock lock{leaf};
    if (source.tickets) {
        lock.unlock();
        dir.lock();
        lock.lock();
    }
    source.Disable(COH_CAUSE(((slot.stamp.load() ^ stamp) & 1) ? five.changed_class : five.retry));
    const u64 committed = slot.stamp.load();
    const auto previous = source.pending ? source.accepted : committed;
    source.accepted = (std::max)(previous, stamp);
    ++source.pending;
    if (source.tickets) for (auto& edge : source.edges) {
        const auto lo = (std::max)(edge.begin, begin), hi = (std::min)(edge.end, end);
        if (lo >= hi) continue;
        auto& target = *edge.target;
        // An older late set notifies but cannot revoke a newer snapshot.
        if (target.ticket && stamp >= previous) Veto(target.ticket, lo, hi);
    }
    return &source;
}
void Drain(ImageLinks* source) noexcept {
    if (!source) return;
    std::scoped_lock lock{leaf};
    --source->pending;
    if (source->slot) source->Flags();
    else if (!source->pending && !source->count) delete source;
}
// Revalidate on application, not acceptance. Late directory coverage, cuts,
// tickets, holds or buffer views require full settlement. Pure image receivers
// have already been notified; no directory traversal or replay is needed.
bool Commit(ImageLinks* source, u64 stamp) noexcept {
    std::scoped_lock lock{leaf};
    if (!source->slot) {
        if (!--source->pending && !source->count) delete source;
        return true;
    }
    if (source->covered || source->non_images || source->claims || source->partial) return false;
    auto& word = source->slot->stamp.word;
    const u64 value = (std::max)(word.load() >> 3, stamp);
    --source->pending;
    word.store((value << 3) | (u64{source->pending != 0} << 1));
    return true;
}
// Caller owns the leaf. Re-arming consumes a dirty generation once for all
// observers. A publisher can race the scan, so validate the whole set again
// before authorizing a shortcut. On failure the normal exact path runs.
bool Pull(ImageLinks& target) {
    bool clean = true;
    for (auto& input : target.sources) {
        auto& source = *input.source;
        const auto old = source.slot->stamp.word.fetch_or(1);
        if (!(old & 1)) ++source.generation;
        if ((old & 2) || input.birth != source.birth || input.generation != source.generation) {
            clean = false;
            input.birth = source.birth;
            input.generation = source.generation;
            input.stamp = old >> 3;
        }
    }
    for (auto& input : target.sources) {
        const auto word = input.source->slot->stamp.word.load();
        if ((word & 3) != 1 || (word >> 3) != input.stamp) return false;
    }
    return clean;
}
} // namespace Scalar
#undef COH_CAUSE
} // Anonymous namespace

bool PullImages(const ImageSlot& slot) noexcept {
    std::scoped_lock lock{Scalar::leaf};
    return Scalar::Pull(*slot.links);
}
void ImageObligationChanged(u64 begin, u64 end) noexcept {
    CohHold::Changed(begin, end);
}
void ImageHoldRange(u64 begin, u64 end, bool add) noexcept {
    Scalar::HoldRange(begin, end, add);
}
#endif
