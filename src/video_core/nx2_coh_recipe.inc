// SPDX-License-Identifier: GPL-3.0-or-later
// Included next to ProofOverlay. A retained input contains values and immutable proof roots
// only. The view and the host image may both disappear before a single byte is demanded.

// Read source changes in physical order. Slices can move backwards: start a new walk
// then, and let ProofOverlay preserve the original copy order on ties.
template <class Fn>
void JoinRecipe::Visit(u64 lo, u64 hi, Fn fn) const {
    lo = (std::max)(base, lo);
    hi = (std::min)(limit, hi);
    if (lo >= hi) return;
    const auto spans = CohCopySpans(info, base, lo, hi, {copies.data(), copies.size()}, blocks, trim);
    if (spans.empty()) return;
    const auto emit = [&](u64 begin, u64 end, u64 stamp) {
        const u64 seq = stamp >> 1;
        fn(begin, end, seq <= settled ? 0 : stamp | u64{partial}, seq);
    };
    if (!source) {
        for (auto [begin, end] : spans) emit(begin, end, from);
        return;
    }
    ProofRuns input{&index_memory};
    source->Project(lo, hi, input);
    size_t cursor = 0;
    for (auto [begin, end] : spans) {
        if (input[cursor].first > begin) cursor = 0;
        while (begin < end) {
            while (cursor + 1 < input.size() && input[cursor + 1].first <= begin) ++cursor;
            const u64 stop = cursor + 1 < input.size() ? (std::min)(end, input[cursor + 1].first) : end;
            emit(begin, stop, input[cursor].second);
            begin = stop;
        }
    }
}

// Produce a canonical partition of the requested window. Holes, including a hole that
// replaces an older byte because the source settled, are explicit zero changes.
void JoinProof::Project(u64 lo, u64 hi, ProofRuns& out) const {
    if (!recipe) {
        VisitRuns(flat, lo, hi, [&](u64 a, u64, u64 stamp) { out.emplace_back(a, stamp); });
        return;
    }
    const auto& r = *recipe;
    if (r.prior) r.prior->Project(lo, hi, out);
    else out.emplace_back(lo, r.before);
    ProofOverlay overlay{out, lo, hi};
    r.Visit(lo, hi, [&](u64 a, u64 b, u64 stamp, u64 seq) {
        overlay.Inherit(a, b, stamp, seq);
    });
    overlay.Finish();
}

enum class JoinPath : u8 { Deferred, Unsupported, Prefix, Cut, Geometry, Witness, Live, Pressure, Count };
std::array<std::atomic<u64>, static_cast<size_t>(JoinPath::Count)> join_paths{};
std::atomic<u64> join_rechecks{};

// A level-zero, layer-zero box at the origin includes byte zero under either sector
// permutation. This is a witness for the maximum only, not for a contiguous interval.
JoinPath CaptureJoin(const CopyNote& note, const ViewRec* src, ViewRec& dst, bool valid, bool whole,
                     std::shared_ptr<const JoinProof>& retained) {
    if (!valid || !src || !note.info || !note.descriptors || !note.count ||
        !dst.slot.links ||
        dst.slot.begin != note.to_begin || dst.end != note.to_end || dst.invalidated ||
        dst.superseded_unknown) return JoinPath::Unsupported;
    // Coverage-only sources have no registered replica. Keep their clipped proofs and
    // any unsupported remainder on the exact path, including the prefix-byte census.
    if (src->slot.coverage_only) return JoinPath::Prefix;
    if (!src->cuts.empty() || !src->superseded.empty() || src->cpu_whole ||
        !dst.cuts.empty() || !dst.superseded.empty() || dst.cpu_whole) return JoinPath::Cut;
    const auto& first = *note.descriptors;
    const auto& sub = first.src_subresource;
    const auto& info = *note.info;
    const u64 limit = (std::min)(note.from_end, note.to_end);
    if (note.from_begin < note.to_begin || note.from_begin >= limit || limit > src->end ||
        note.trim || sub.base_level || sub.base_layer || sub.num_layers <= 0 ||
        first.src_offset.x || first.src_offset.y || first.src_offset.z ||
        !first.extent.width || !first.extent.height || !first.extent.depth ||
        !info.size.width || !info.size.height || !info.size.depth || info.resources.levels <= 0 ||
        info.type == ImageType::Buffer || info.format == VideoCore::Surface::PixelFormat::Invalid)
        return JoinPath::Geometry;
    if (src->FirstStamp() != note.from_stamp || (note.from_stamp >> 1) <= src->settled)
        return JoinPath::Witness;
    // Bound the whole expansion tree, not just its longest path. Shared subtrees count
    // twice when both inputs demand them. The eager path folds this prefix on pressure.
    constexpr size_t MaxWork = 24;
    const size_t work = note.count + src->Work() + dst.Work();
    if (work > MaxWork) return JoinPath::Pressure;
    {
        std::scoped_lock lock{Scalar::leaf};
        const auto exceptional = [](const ImageLinks* links) {
            return !links || links->covered || links->pending || links->claims ||
                   links->tickets || links->non_images;
        };
        if (exceptional(dst.slot.links) || exceptional(src->slot.links)) return JoinPath::Live;
    }
    auto node = NewJoinProof();
    auto& r = node->recipe.emplace();
    r.info = info;
    r.copies.assign(note.descriptors, note.descriptors + note.count);
    r.base = note.from_begin;
    r.limit = limit;
    r.blocks = note.block_units;
    r.trim = note.trim;
    r.partial = !whole;
    r.birth = note.source_birth;
    r.settled = src->settled;
    r.from = note.from_stamp;
    r.before = dst.slot.stamp.load();
    r.work = work;
    r.first = dst.FirstStamp();
    if (r.base == note.to_begin && (r.first >> 1) <= (r.from >> 1))
        r.first = r.from | u64{r.partial};
    if (src->HasProof()) r.source = src->proof;
    if (dst.HasProof()) r.prior = dst.proof;
    retained = node;
    dst.proof = std::move(node);
    dst.superseded_stamp = (std::max)(r.before, r.from | u64{r.partial});
    dst.slot.stamp.store(dst.superseded_stamp);
    return JoinPath::Deferred;
}

// Check the directory itself after dropping view_mutex. In particular do not rely on a
// relaxed hull or epoch from an installer between its insertion and its final publication.
bool JoinCoverage(u64 lo, u64 hi) {
    std::scoped_lock lock{dir_mutex};
    auto it = dir_entries.lower_bound(lo);
    return (it != dir_entries.end() && it->first < hi) ||
           (it != dir_entries.begin() && std::prev(it)->second.end > lo);
}
