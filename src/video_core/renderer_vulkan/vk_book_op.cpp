// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/renderer_vulkan/vk_book_op.h"

#include <string_view>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <algorithm>
#include <cstring>
#include <optional>
#include <tuple>
#include <numeric>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/alignment.h"
#include "common/nx2_direct_hook.h"
#ifdef NX2_COH_DIAG
#include "core/core.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#endif
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh_book.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/util.h"

namespace Vulkan {
namespace Feed = VideoCommon::CohBook::Feed;
namespace Move = VideoCommon::Move;
using Kind = Feed::OpSide::Kind;

namespace {
constexpr u64 Atom = 16; ///< Bytes that lie side by side in every GOB: a run starts at the same place of 16 on both sides

struct Batch {
    std::vector<MoveView> views;
    std::vector<Buffer*> buffers; ///< Of each view that is a buffer copy
    std::vector<Move::Run> runs;
    std::vector<size_t> of; ///< Of each run: the one asked for
    std::vector<u64> at;    ///< ... from where on in it
    std::vector<bool> whole; ///< ... and all of it

    /// A view stands in a batch once, whatever is taken from it.
    u32 View(const MoveView& wanted, Buffer* buffer) {
        const auto same = [&](const MoveView& v) { return wanted.image ? v.image == wanted.image : !v.image && v.buffer == wanted.buffer && v.offset == wanted.offset; };
        const auto it = std::ranges::find_if(views, same);
        if (it != views.end()) return static_cast<u32>(it - views.begin());
        views.push_back(wanted);
        buffers.push_back(buffer);
        return static_cast<u32>(views.size() - 1);
    }
};

class Carrier final : public Feed::OpCarrier {
public:
    /// `used`: what the operation binds. `ends_pass`: it ends an open pass itself (a dispatch).
    /// `work`: "draw", "clear", "dispatch" or "copy", for the diagnosis; `pipeline`: a draw's.
    Carrier(TextureCache& texture_cache_, BufferCache& buffer_cache_, std::span<const Feed::OpView> used_ = {}, bool ends_pass = false, const char* work_ = "none", const void* pipeline_ = nullptr)
        : texture_cache{texture_cache_}, buffer_cache{buffer_cache_}, used{used_}, work{work_}, pipeline{pipeline_}, door{ends_pass ? BufferCacheRuntime::BookDoor{} : buffer_cache.BookRuntime().BookAtDoor()} {}
    Feed::OpCarried Carry(std::span<const Feed::OpRun> asked, std::span<const char*> refused) override;
    bool AllClosed(std::span<const u64> pages) override {
        return texture_cache.BookAllClosed(pages);
    }
    bool Unused(const Feed::OpSide& to, u64 size) override {
        Buffer* const buffer = to.kind == Kind::Buffer ? buffer_cache.BookBuffer(to.handle, to.device) : nullptr;
        return buffer && !buffer->HasPendingTransfer(to.offset, size) && !buffer->UsedBefore(to.offset, size);
    }
    bool Before(const Feed::OpSide& target, u64 begin, u64 end) override;
    bool Idle() override {
        return texture_cache.BookRuntime().book_op_looks->Idle();
    }
    bool After(std::span<const Feed::OpRun> expected) override;
    void Count(u64 device, u64 size, s32 delta) override {
        texture_cache.BookCount(device, size, delta);
    }
    bool Keep(std::span<const Feed::OpMerge> pieces) override {
        std::vector<MoveView> views;
        std::vector<u32> elements;
        return Outputs(pieces, views, elements) && texture_cache.BookRuntime().book_merge->Keep(pieces, views, elements);
    }
    bool Merge(std::span<const Feed::OpMerge> pieces) override {
        std::vector<MoveView> views;
        std::vector<u32> elements;
        return Outputs(pieces, views, elements) && texture_cache.BookRuntime().book_merge->Merge(pieces, views);
    }

private:
    Feed::OpCarried CarryRuns(std::span<const Feed::OpRun> asked, std::span<const char*> refused);
    /// Whether a plain copy of the image is the guest's bytes: MOVE knows it (24-bit depth without stencil is floats in the host image).
    bool Readable(const Image* image) const {
        return !image || texture_cache.BookRuntime().mover.ShapeOf(*image).refusal == Move::Refusal::None;
    }
    /// The view and the texel of every output. False: one is gone.
    bool Outputs(std::span<const Feed::OpMerge> pieces, std::vector<MoveView>& views, std::vector<u32>& elements) {
        for (const Feed::OpMerge& piece : pieces) {
            for (const auto& [s, counts, covers] : piece.outputs) {
                if (s.kind == Kind::Image) {
                    Image* const image = texture_cache.BookImage(s.handle, s.device, piece.size);
                    if (!image) return false;
                    views.push_back({.image = image});
                    elements.push_back(VideoCore::Surface::BytesPerBlock(image->info.format));
                    continue;
                }
                Buffer* const buffer = buffer_cache.BookBuffer(s.handle, s.device);
                if (!buffer) return false;
                buffer->MarkUsage(s.offset, piece.size, true);
                views.push_back({.buffer = buffer->Handle(), .offset = 0, .size = buffer->SizeBytes()});
                // A store of a program: a word. LIMIT: one that stores 1 or 2 bytes counts as a hit of the whole word, so an earlier output's
                // write to its neighbours in that word is overwritten by what stood there before.
                elements.push_back(4);
            }
        }
        return true;
    }
    /// Diagnosis: the operation that wanted a run, both device addresses, and what the target is to it. Of a draw: how large its pass is.
    std::string Wanted(const Feed::OpRun& run, u64 at) const {
        if constexpr (!VideoCommon::CohBook::Counting) return {};
        bool read = false, written = false, covered = false;
        for (const Feed::OpView& v : used) {
            if (v.handle != run.to.handle) continue;
            (v.writes ? written : read) = true;
            covered |= v.writes && v.covers;
        }
        const char* const side = read && written ? "input+output" : written ? "output" : read ? "input" : "unnamed";
        std::string text = fmt::format("op={} target={}{} from={:#x} to={:#x}", work, side, covered ? " (written whole)" : "", run.from.device + at, run.to.device + at);
        const Image* const image = pipeline && run.to.kind == Kind::Image ? texture_cache.BookImage(run.to.handle, run.to.device, run.size) : nullptr;
        if (image) {
            const Feed::Coverage& proof = Feed::Proofs(pipeline, true);
            text += fmt::format(" area={}x{} of {}x{}", proof.area_width, proof.area_height, image->info.size.width, image->info.size.height);
        }
        return text;
    }
    /// Run r of the batch was made, or refused for good.
    static void Made(const Batch& batch, size_t r, const Move::Result& result, std::span<const char*> refused, Feed::OpCarried& done);
    /// Memory's bytes into buffer copies, by the buffer cache's own upload ways (BookWayOf). `which`: runs of `asked`.
    void Upload(std::span<const Feed::OpRun> asked, std::span<const size_t> which, std::span<const char*> refused, Feed::OpCarried& done);
    TextureCache& texture_cache;
    BufferCache& buffer_cache;
    std::span<const Feed::OpView> used;
    const char* work;
    const void* pipeline;
    const BufferCacheRuntime::BookDoor door;
};

void Carrier::Upload(std::span<const Feed::OpRun> asked, std::span<const size_t> which, std::span<const char*> refused, Feed::OpCarried& done) {
    using Way = BufferCacheRuntime::BookWay;
    BufferCacheRuntime& runtime = buffer_cache.BookRuntime();
    const u64 pass = runtime.BookPass();
    auto& pool = texture_cache.BookRuntime().staging_buffer_pool;
    struct Copy {
        Buffer* buffer;
        Way way;
        u64 offset, size, place;
        std::vector<size_t> of; ///< Runs that hang together
    };
    std::vector<Copy> copies;
    for (const size_t i : which) {
        const Feed::OpRun& run = asked[i];
        if (Buffer* const buffer = buffer_cache.BookBuffer(run.to.handle, run.to.device)) copies.push_back({buffer, Way::Direct, run.to.offset, run.size, run.place, {i}});
        else refused[i] = "gone";
    }
    std::ranges::sort(copies, {}, [](const Copy& c) { return std::tuple{c.buffer, c.offset}; });
    size_t kept = 0;
    for (size_t i = 0; i < copies.size(); ++i) {
        if (Copy& last = copies[kept ? kept - 1 : 0]; kept && last.buffer == copies[i].buffer && last.offset + last.size == copies[i].offset && last.place + last.size == copies[i].place) {
            last.size += copies[i].size;
            last.of.insert(last.of.end(), copies[i].of.begin(), copies[i].of.end());
        } else {
            if (kept != i) copies[kept] = std::move(copies[i]);
            ++kept;
        }
    }
    copies.resize(kept);
    for (Copy& c : copies) {
        const DAddr device = asked[c.of.front()].to.device;
        const bool noted = std::ranges::any_of(used, [&](const Feed::OpView& v) { return v.noted && v.handle == asked[c.of.front()].to.handle && v.begin <= device && device + c.size <= v.end; });
        c.way = runtime.BookWayOf(*c.buffer, c.offset, c.size, noted, door);
        if (c.way == Way::WouldEnd) { // (nobody else brings them: the pass ends, and that is counted)
            c.way = Way::Main;
            done.ended_pass = true;
        }
    }
    std::vector<Feed::OpStaged> staged;
    const auto stage = [&](const Copy& c, u8* bytes) {
        const Feed::OpRun& first = asked[c.of.front()];
        staged.push_back({{first.from, first.to, c.place, c.size}, bytes});
    };
    const auto say = [&](const Copy& c, const char* why) {
        for (const size_t i : c.of) refused[i] = why;
    };
    const auto count = [&](const Copy& c) {
        auto& [calls, bytes] = done.uploads[static_cast<size_t>(c.way)];
        ++calls;
        bytes += c.size;
    };
    std::ranges::stable_sort(copies, {}, [](const Copy& c) { return std::tuple{c.buffer, c.way}; });
    for (size_t first = 0, last; first < copies.size(); first = last) {
        const auto [buffer, way] = std::pair{copies[first].buffer, copies[first].way};
        u64 room = 0;
        for (last = first; last < copies.size() && copies[last].buffer == buffer && copies[last].way == way; ++last) room += Common::AlignUp(copies[last].size, Atom);
        const std::span<const Copy> group{copies.data() + first, last - first};
        if (way == Way::WouldEnd) {
            for (const Copy& c : group) {
                say(c, Feed::WouldEndPass);
                const Feed::OpSide& to = asked[c.of.front()].to;
                const auto reader = std::ranges::find_if(used, [&](const Feed::OpView& v) { return v.handle == to.handle && !v.writes && v.begin < to.device + c.size && to.device < v.end; });
                Feed::OpLeft(reader == used.end() ? Feed::Demand::Count : reader->kind, buffer_cache.BookToday(to.device, c.size), c.size);
            }
            continue;
        }
        if (way == Way::Direct) {
            u8* const mapped = buffer->HostWriteMemory().data();
            for (const Copy& c : group) {
                const u8* const from = Feed::OpMemory(c.place);
                for (u64 at = 0; at < c.size; ++at) done.upload_differed += mapped[c.offset + at] != from[at];
                std::memcpy(mapped + c.offset, from, c.size);
                stage(c, mapped + c.offset);
                count(c);
            }
            continue;
        }
        const StagingBufferRef memory = pool.RequestForOperation(room);
        std::vector<VideoCommon::BufferCopy> parts;
        u64 cursor = 0;
        for (const Copy& c : group) {
            std::memcpy(memory.mapped_span.data() + cursor, Feed::OpMemory(c.place), c.size);
            stage(c, memory.mapped_span.data() + cursor);
            parts.push_back({.src_offset = memory.offset + cursor, .dst_offset = c.offset, .size = c.size});
            cursor += Common::AlignUp(c.size, Atom);
        }
        bool made = runtime.BookCopy(*buffer, memory, parts, way, way == Way::Main ? BufferCacheRuntime::BookDoor{} : door);
        if (!made) {
            done.ended_pass = true;
            made = runtime.BookCopy(*buffer, memory, parts, Way::Main, {});
        }
        for (const Copy& c : group) made ? count(c) : say(c, Feed::WouldEndPass);
    }
    Feed::BufferUpload(false, pass, runtime.BookPass());
    Feed::OpPermit(staged); // (behind the last copy: none of them is submitted before the operation is recorded)
}

/// Whether some of these bytes of an image in layers, all in one of them, have no memory.
static bool Missing(const Image& image, u64 offset, u64 size) {
    const u32 layer = static_cast<u32>(offset / image.info.layer_stride);
    if (image.SparseLayerWhole(layer)) return false;
    if (!image.UsesSparseTiles() || !image.SparseLayerBound(layer)) return true;
    const std::array range{std::pair{offset, offset + size}};
    const auto rects = VideoCommon::ImageRowRects(image.info, range);
    return rects.empty() || image.MissingTiles(rects) != 0;
}

Feed::OpCarried Carrier::Carry(std::span<const Feed::OpRun> asked, std::span<const char*> refused) {
    auto done = CarryRuns(asked, refused);
#ifdef NX2_COH_DIAG
    static u32 logged{}; // recorder only, as for uncovered targets below
    if (logged < 16) {
        const auto report = [&](size_t i, u64 at, u64 size, const char* why) {
            if (!why || why == Feed::NoMemory || logged >= 16) return;
            ++logged;
            const auto& run = asked[i];
            const char* site = run.from.kind != Kind::Memory ? "move" :
                               run.to.kind == Kind::Buffer ? "buffer-upload" : "image-upload";
            constexpr std::array kinds{"memory", "image", "buffer", "save"};
            u64 program{}, fragment{};
            if (pipeline) {
                const auto& hashes = static_cast<const GraphicsPipeline*>(pipeline)->CacheKey().unique_hashes;
                program = hashes[1];
                fragment = hashes[5];
            } else if (std::string_view{work} == "dispatch") {
                program = Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed);
            }
            LOG_WARNING(Render_Vulkan, "coh_op refused picture={} site={} reason={} from={} target={:#x} device={:#x} bytes={} op={} program={:016x} fragment={:016x}",
                        Core::g_nx2_present_count.load(std::memory_order_relaxed), site, why,
                        kinds[static_cast<size_t>(run.from.kind)], run.to.handle, run.to.device + at,
                        size, work, program, fragment);
        };
        for (size_t i = 0; i < asked.size(); ++i) report(i, 0, asked[i].size, refused[i]);
        for (const auto& part : done.parts) report(part.run, part.from, part.size, part.why);
    }
#endif
    return done;
}

Feed::OpCarried Carrier::CarryRuns(std::span<const Feed::OpRun> asked, std::span<const char*> refused) {
    TextureCacheRuntime& runtime = texture_cache.BookRuntime();
    // Memory's bytes stand in a buffer of the staging pool and are a source like any other.
    u64 room = 0;
    for (const Feed::OpRun& run : asked) {
        if (run.from.kind == Kind::Memory && run.to.kind != Kind::Buffer) room += Common::AlignUp(run.size + Atom, Atom);
    }
    StagingBufferRef memory{};
    if (room) memory = runtime.staging_buffer_pool.RequestForOperation(room);
    Batch batch;
    std::vector<size_t> uploads;
    Feed::OpCarried done{};
    u64 cursor = 0;
    boost::container::small_vector<std::pair<u64, u32>, 8> found; ///< Images of this batch by handle: hundreds of runs are of one pair of them
    const auto side = [&](const Feed::OpSide& s, u64 size, u32& view) -> const char* {
        if (s.kind == Kind::Image) {
            const auto it = std::ranges::find(found, s.handle, &std::pair<u64, u32>::first);
            if (it != found.end()) return view = it->second, nullptr;
            Image* const image = texture_cache.BookImage(s.handle, s.device, size);
            if (!image) return "gone";
            view = batch.View({.image = image, .tiles_asked = true}, nullptr); // (below)
            found.emplace_back(s.handle, view);
            return nullptr;
        }
        Buffer* const buffer = buffer_cache.BookBuffer(s.handle, s.device);
        if (!buffer) return "gone";
        view = batch.View({.buffer = buffer->Handle(), .offset = 0, .size = buffer->SizeBytes()}, buffer);
        return nullptr;
    };
    for (size_t i = 0; i < asked.size(); ++i) {
        const Feed::OpRun& run = asked[i];
        Move::Run now{.from = run.from.offset, .to = run.to.offset, .size = run.size};
        if (run.from.kind == Kind::Memory) {
            // B. Both the image staging below and Upload read raw backing. No stripe
            // or book lock here. As in a pre-bind upload, let an older window finish.
            Common::Nx2Direct::BeforeGuestRead(run.to.device, run.size);
            if (buffer_cache.IsDirectWritePending(run.to.device, run.size)) {
                refused[i] = "window";
                continue;
            }
        }
        if (run.from.kind == Kind::Memory && run.to.kind == Kind::Buffer) {
            uploads.push_back(i);
            continue;
        }
        if ((refused[i] = side(run.to, run.size, now.target))) continue;
        if (run.from.kind == Kind::Memory) {
            now.from = cursor + run.to.offset % Atom;
            cursor += Common::AlignUp(run.size + Atom, Atom);
            // (the view is entered already: a store from now on strikes it)
            std::memcpy(memory.mapped_span.data() + now.from, Feed::OpMemory(run.place), run.size);
            now.source = batch.View({.buffer = memory.buffer, .offset = memory.offset, .size = room}, nullptr);
        } else if (run.from.kind == Kind::Save) {
            const auto save = runtime.book_saves->View(run.from.handle);
            if (!save) {
                refused[i] = "save";
                continue;
            }
            now.source = batch.View(*save, nullptr);
        } else if ((refused[i] = side(run.from, run.size, now.source))) {
            continue;
        }
        // An image of which only some layers have memory: each layer by itself, so that those that are there can be moved.
        const auto stride_of = [&](u32 view) { return batch.views[view].image && True(batch.views[view].image->flags & VideoCommon::ImageFlagBits::SparseLayers) ? u64{batch.views[view].image->info.layer_stride} : u64{0}; };
        const u64 from_stride = stride_of(now.source), to_stride = stride_of(now.target);
        for (u64 at = 0; at < run.size;) {
            u64 size = run.size - at;
            if (from_stride) size = (std::min)(size, from_stride - (now.from + at) % from_stride);
            if (to_stride) size = (std::min)(size, to_stride - (now.to + at) % to_stride);
            const bool from_missing = from_stride && Missing(*batch.views[now.source].image, now.from + at, size);
            const bool to_missing = to_stride && Missing(*batch.views[now.target].image, now.to + at, size);
            if (from_missing || to_missing) {
                done.parts.push_back({i, at, size, to_missing ? Feed::NoMemory : Move::Name(Move::Refusal::Partial)});
                at += size;
                continue;
            }
            Move::Run part = now;
            part.from += at;
            part.to += at;
            part.size = size;
            batch.runs.push_back(part);
            batch.of.push_back(i);
            batch.at.push_back(at);
            batch.whole.push_back(size == run.size);
            at += size;
        }
    }
    if (batch.runs.empty() && uploads.empty()) return done;
    // First: they can go ahead of what is recorded, and MOVE reads none of the bytes they bring (the plan names first sources).
    Upload(asked, uploads, refused, done);
    if (batch.runs.empty()) return done;
    // MOVE takes a limited batch. What it refuses for that comes in the next one: no run is the source of another (the plan names first
    // sources), so the order of the batches says nothing.
    constexpr u64 SmallestPart = Atom * (std::min)(Move::Plan::MaxPieces, Move::Plan::MaxSegments); // (so little is never too much: a rectangle or a dispatch for each atom)
    std::vector<std::vector<size_t>> batches{std::vector<size_t>(batch.runs.size())};
    std::iota(batches.front().begin(), batches.front().end(), size_t{0});
    bool first = true;
    while (!batches.empty()) {
        const bool whole = std::exchange(first, false);
        const std::vector<size_t> which = std::move(batches.back());
        batches.pop_back();
        if (which.size() > Move::Plan::MaxRuns) {
            for (size_t at = 0; at < which.size(); at += Move::Plan::MaxRuns) batches.emplace_back(which.begin() + at, which.begin() + (std::min)(which.size(), at + Move::Plan::MaxRuns));
            continue;
        }
        // Only retries or split batches need a selection. The original runs stay
        // alive through Go; the worker gets commands, not a span into this batch.
        std::vector<Move::Run> selected;
        if (!whole) {
            selected.reserve(which.size());
            for (const size_t r : which) selected.push_back(batch.runs[r]);
        }
        const auto& runs = whole ? batch.runs : selected;
        // OpPermit refreshes staged memory. Only the diagnostic checks also
        // look at runs from other views. Keep the final permit after pass end.
        std::vector<Feed::OpStaged> bytes;
        if (room || VideoCommon::CohBook::Counting) {
            for (const size_t r : which) {
                Feed::OpRun of = asked[batch.of[r]];
                if (!VideoCommon::CohBook::Counting && of.from.kind != Kind::Memory) continue;
                of.place += batch.at[r];
                of.size = batch.runs[r].size;
                bytes.push_back({of, of.from.kind == Kind::Memory ? memory.mapped_span.data() + batch.runs[r].from : nullptr});
            }
        }
        runtime.mover.permit = [&] {
            done.ended_pass |= door.in_pass;
            if (!bytes.empty()) Feed::OpPermit(bytes);
            return true;
        };
        const Mover::Receipt receipt = runtime.mover.Go(batch.views, runs, true);
        runtime.mover.permit = nullptr;
        ++done.batches;
        std::vector<size_t> again;
        for (size_t i = 0; i < which.size(); ++i) {
            const Move::Result& result = receipt.runs[i];
            if (result.why == Move::Refusal::Layout || result.why == Move::Refusal::Format) {
                // A pitch transfer needs compute; an image may also have been
                // refused before a transfer was chosen. Keep these cases apart.
                const auto describe = [&](u32 index, Kind kind) -> std::string {
                    if (kind == Kind::Memory) return "memory";
                    if (kind == Kind::Buffer) return "buffer";
                    const MoveView& v = batch.views[index];
                    if (!v.image && !v.save) return "saved-buffer";
                    const auto& info = v.image ? v.image->info : *v.save;
                    const auto shape = runtime.mover.ShapeOf(v);
                    return fmt::format("{}({} t={} f={} {}x{}x{} levels={} layers={} scale={} pitch={} bpp={})",
                                       v.image ? "image" : "save", Move::Name(shape.refusal),
                                       static_cast<u32>(info.type), static_cast<u32>(info.format),
                                       info.size.width, info.size.height, info.size.depth,
                                       info.resources.levels, info.resources.layers, shape.scaled,
                                       info.type == VideoCommon::ImageType::Linear ? info.pitch : 0, shape.bytes);
                };
                const Feed::OpRun& original = asked[batch.of[which[i]]];
                Feed::OpLayout(describe(runs[i].source, original.from.kind) + ">" +
                               describe(runs[i].target, original.to.kind), result.refused, original.place + batch.at[which[i]], Wanted(original, batch.at[which[i]]));
            }
            const bool full = result.refused != 0 && (result.why == Move::Refusal::Cost || result.why == Move::Refusal::Room);
            if (full && which.size() > 1) again.push_back(which[i]);
            else if (full && batch.runs[which[i]].size > SmallestPart) { // alone, and still too much for one batch: in halves. Refused here its bytes would come from nowhere
                const size_t r = which[i];
                const u64 half = Common::AlignDown(batch.runs[r].size / 2, SmallestPart / 2);
                for (const auto& [from, size] : {std::pair{u64{0}, half}, std::pair{half, batch.runs[r].size - half}}) {
                    Move::Run part = batch.runs[r];
                    part.from += from;
                    part.to += from;
                    part.size = size;
                    batches.push_back({batch.runs.size()});
                    batch.runs.push_back(part);
                    batch.of.push_back(batch.of[r]);
                    batch.at.push_back(batch.at[r] + from);
                    batch.whole.push_back(false);
                }
            }
            else {
                if (full && result.why == Move::Refusal::Room) {
                    LOG_ERROR(Render_Vulkan, "MOVE refused a single operation copy of {} bytes for room", runs[i].size);
                }
                Made(batch, which[i], result, refused, done);
            }
        }
        if (again.size() == which.size()) { // (none of them: half as many)
            batches.emplace_back(again.begin() + again.size() / 2, again.end());
            again.resize(again.size() / 2);
        }
        if (!again.empty()) batches.push_back(std::move(again));
    }
    std::ranges::sort(done.parts, {}, [](const auto& p) { return std::pair{p.run, p.from}; });
    return done;
}

void Carrier::Made(const Batch& batch, size_t r, const Move::Result& result, std::span<const char*> refused, Feed::OpCarried& done) {
    const Move::Run& run = batch.runs[r];
    if (result.refused != 0) {
        if (batch.whole[r]) refused[batch.of[r]] = Move::Name(result.why);
        else done.parts.push_back({batch.of[r], batch.at[r], run.size, Move::Name(result.why)});
        return;
    }
    if (result.no_memory != 0) { // (a run is in one layer there: all of it)
        if (batch.whole[r]) refused[batch.of[r]] = Feed::NoMemory;
        else done.parts.push_back({batch.of[r], batch.at[r], run.size, Feed::NoMemory});
        return;
    }
    done.not_held += result.not_held;
    done.coarse += result.coarse ? result.moved : 0;
    // (MOVE gets a bare handle: without this a later upload could be put ahead of the batch)
    if (Buffer* const from = batch.buffers[run.source]) from->MarkUsage(run.from, run.size, false);
    if (Buffer* const to = batch.buffers[run.target]) to->MarkUsage(run.to, run.size, true);
}

namespace {
constexpr u64 MostOfBuffer = 4ULL << 20; ///< The check's cut-out
/// The layers of an image that bytes [begin, end) are in, as its guest bytes: from the first on as many as have memory (a missing tile reads
/// as zeros each time) and are not too much.
/// Size 0: all of the image. None: its first layer is not there.
std::optional<std::pair<u64, u64>> LayersOf(const Image& image, u64 begin, u64 end) {
    constexpr u64 Most = 24ULL << 20;
    const VideoCommon::ImageInfo& info = image.info;
    const u64 stride = info.layer_stride;
    const bool sparse = True(image.flags & VideoCommon::ImageFlagBits::SparseLayers);
    if (stride == 0 || info.type != VideoCommon::ImageType::e2D || (!sparse && (info.resources.layers <= 1 || image.guest_size_bytes <= Most))) return std::pair{u64{0}, u64{0}};
    const u32 first = static_cast<u32>(begin / stride), last = static_cast<u32>((std::min)(u64(info.resources.layers), Common::DivCeil(end, stride)));
    u32 stop = first;
    while (stop < last && (!sparse || image.SparseLayerBound(stop)) && (stop == first || (stop + 1 - first) * stride <= Most)) ++stop;
    if (stop == first) return std::nullopt;
    return std::pair{first * stride, (std::min)((stop - first) * stride, image.guest_size_bytes - first * stride)}; // (the last one can end before its stride)
}
}

bool Carrier::Before(const Feed::OpSide& target, u64 begin, u64 end) {
    BookOpLooks& looks = *texture_cache.BookRuntime().book_op_looks;
    looks.Frame();
    Image* const image = target.kind == Kind::Image ? texture_cache.BookImage(target.handle, target.device, 1) : nullptr;
    Buffer* const buffer = target.kind == Kind::Buffer ? buffer_cache.BookBuffer(target.handle, target.device) : nullptr;
    if (looks.now) looks.Free(*looks.now); // (the last operation was left before its second half)
    looks.now.reset();
    BookOpLooks::Look look{.target = target.handle};
    if (buffer) {
        end = (std::min)({end, u64{buffer->SizeBytes()}, begin + MostOfBuffer});
        if (begin >= end) return false;
        end -= begin;
    } else if (image) {
        const auto layers = LayersOf(*image, begin, end);
        if (!layers) return false;
        std::tie(begin, end) = *layers;
    }
    if ((!image && !buffer) || !Readable(image) || !looks.Copy(look, image, buffer, begin, end, 0)) {
        looks.Free(look);
        return false;
    }
    looks.now = std::move(look);
    return true;
}

bool Carrier::After(std::span<const Feed::OpRun> all) {
    BookOpLooks& looks = *texture_cache.BookRuntime().book_op_looks;
    if (!looks.now || all.empty()) return false;
    BookOpLooks::Look look = std::move(*looks.now);
    looks.now.reset();
    look.planted = Feed::OpPlanted();
    const auto give_up = [&] {
        looks.Free(look);
        return false;
    };
    // The target again, then each view the bytes should have come from: an image whole, a buffer copy where they lie.
    const u64 first = look.views.front().begin, last = first + (look.views.front().info ? look.views.front().dumped.guest_size : look.views.front().size);
    std::vector<Feed::OpRun> inside;
    for (Feed::OpRun run : all) { // (cut to the part of a buffer that was pictured)
        const u64 lo = (std::max)(run.to.offset, first), hi = (std::min)(run.to.offset + run.size, last);
        if (lo >= hi) continue;
        const u64 skip = lo - run.to.offset;
        run.place += skip;
        run.to.offset = lo;
        run.to.device += skip;
        run.from.offset += skip;
        run.from.device += skip;
        run.size = hi - lo;
        inside.push_back(run);
    }
    const std::span<const Feed::OpRun> expected{inside};
    if (expected.empty()) return give_up();
    const auto part_of = [&](u64 handle, Image* image, Buffer* buffer) -> std::pair<u64, u64> {
        u64 lo = ~u64{0}, hi = 0;
        for (const Feed::OpRun& run : expected) if (run.from.kind != Kind::Memory && run.from.handle == handle) lo = (std::min)(lo, run.from.offset), hi = (std::max)(hi, run.from.offset + run.size);
        if (buffer) return {lo, hi - lo};
        const auto layers = LayersOf(*image, lo, hi);
        return layers && (layers->second == 0 || layers->first + layers->second >= hi) ? *layers : std::pair{u64{0}, ~u64{0}}; // (else: too much, refused by its size)
    };
    std::vector<std::pair<u64, u32>> seen{{expected.front().to.handle, 0}};
    u64 memory = 0;
    for (const Feed::OpRun& run : expected) if (run.from.kind == Kind::Memory) memory += run.size;
    const BookOpLooks::View target = look.views.front();
    const u64 target_part = target.image ? target.part : target.size; // (as it was asked for the first time)
    Image* const target_image = target.image ? texture_cache.BookImage(expected.front().to.handle, expected.front().to.device, 1) : nullptr;
    Buffer* const target_buffer = target.image ? nullptr : buffer_cache.BookBuffer(expected.front().to.handle, expected.front().to.device);
    if ((!target_image && !target_buffer) || !looks.Copy(look, target_image, target_buffer, target.begin, target_part, 1)) return give_up();
    if (memory != 0) {
        if (memory > (8ULL << 20) || !texture_cache.BookRuntime().staging_buffer_pool.HasRoom(memory)) return give_up();
        BookOpLooks::View view{};
        view.ref = texture_cache.BookRuntime().staging_buffer_pool.Request(memory, MemoryUsage::Download, true);
        view.size = memory;
        view.dumped = {nullptr, memory, false};
        look.views.push_back(std::move(view));
    }
    const u32 memory_view = 1;
    u64 cursor = 0;
    for (const Feed::OpRun& run : expected) {
        Move::Run now{.target = 0, .from = run.from.offset, .to = run.to.offset - first, .size = run.size};
        if (run.from.kind == Kind::Memory) {
            // Optional diagnosis cannot ask for a wait or sample an unfinished window.
            if (buffer_cache.IsDirectWritePending(run.to.device, run.size) ||
                !Feed::OpReadMemory(run, look.views[memory_view].ref.mapped_span.data() + cursor)) return give_up();
            now.source = memory_view;
            now.from = cursor;
            cursor += run.size;
        } else {
            auto it = std::ranges::find(seen, run.from.handle, &std::pair<u64, u32>::first);
            if (it == seen.end()) {
                Image* const image = run.from.kind == Kind::Image ? texture_cache.BookImage(run.from.handle, run.from.device, run.size) : nullptr;
                Buffer* const buffer = run.from.kind == Kind::Buffer ? buffer_cache.BookBuffer(run.from.handle, run.from.device) : nullptr;
                if ((!image && !buffer) || !Readable(image) || !looks.Copy(look, image, buffer, part_of(run.from.handle, image, buffer).first, part_of(run.from.handle, image, buffer).second, 0)) return give_up();
                it = seen.insert(seen.end(), {run.from.handle, static_cast<u32>(look.views.size() - 1)});
            }
            now.source = it->second;
            now.from -= look.views[it->second].begin;
        }
        look.runs.push_back(now);
        look.places.push_back(run.place);
    }
    if (look.planted == Feed::OpAgreed && !looks.Copy(look, target_image, target_buffer, target.begin, target_part, 2)) return give_up();
    looks.Send(std::move(look));
    return true;
}
} // Anonymous namespace

void OperateForBook(TextureCache& texture_cache, BufferCache& buffer_cache,
                    std::span<const VideoCommon::ImageViewInOut> views, bool draw, bool indexed, bool ends_pass, const void* pipeline,
                    std::span<const Feed::OpView> more, bool own) {
    if (!Feed::OpWanted()) return;
    // All binding Takes are over. A hit makes neither a binding list nor a list of physical rows.
    const bool probe = !own && more.empty();
    if (probe) {
        Feed::OpGather look;
        texture_cache.GatherForBook(views, draw, look, pipeline != nullptr);
        // A quiet write needs no coverage proof. A clear has no buffer bindings of its own.
        if (pipeline) buffer_cache.GatherForBook(draw, indexed, look, false);
        else if (!VideoCommon::Coh::Reserved().empty()) look.why = Feed::LongWay::Other;
        if (Feed::OpQuiet(look.why)) return;
    } else {
        (void)Feed::OpQuiet(Feed::LongWay::Copy);
    }
    std::vector<Feed::OpView> used{more.begin(), more.end()};
    Feed::OpGather collect{&used, probe};
    texture_cache.GatherForBook(views, draw, collect, pipeline != nullptr);
    if (pipeline) {
        const Feed::Coverage& proof = Feed::Proofs(pipeline, draw);
#ifdef NX2_COH_DIAG
        Feed::OpPrograms(proof.vertex, proof.fragment);
#endif
        // A clear reads no buffer, nor does DrawTexture: those of the last draw are still bound.
        const bool runs = proof.dispatch_runs;
        buffer_cache.GatherForBook(draw, indexed, collect, runs);
        texture_cache.PaperOutputs(draw, [&](Image& image, u32 slot, u32 format) {
            const u64 handle = reinterpret_cast<u64>(image.Handle());
            const auto own = std::ranges::find_if(used, [&](const Feed::OpView& v) { return v.handle == handle && v.writes; });
            if (own == used.end()) return;
            // (else it is written twice, or read in the very part that is written)
            const bool one = std::ranges::none_of(used, [&](const Feed::OpView& v) { return v.handle == handle && &v != &*own && (v.writes || Feed::Meet(v.part, own->part)); });
            const auto shape = texture_cache.BookRuntime().mover.ShapeOf(image);
            const char* why = one ? Feed::Covers(proof, shape, draw, slot, format) : "read_too";
            // (if one output finds no want, none is taken, and what was not brought is lost: so not beside a write the list may lack)
            if (why && one && draw && !texture_cache.StorageWritesPending() && Feed::CoversPart(proof, shape, own->part, slot, format)) {
                own->covers = own->in_part = true;
                own->part.slot = slot; // (as the acceptance names it: then both find the same list)
                why = own->part.level == 0 && own->part.layer == 0 ? nullptr : "other_level"; // (the marker check looks at the first one of each)
            } else {
                own->covers = why == nullptr;
            }
            Feed::OpCovered(handle, why);
            if (!draw) Feed::CountStorageTarget(why == nullptr);
#ifdef NX2_COH_DIAG
            // The first few of two refusals by name: which program, which target, both formats.
            if (const std::string_view reason{why ? why : ""}; draw && (reason == "view_format" || reason == "position_ir")) {
                static boost::container::static_vector<std::tuple<u64, u64, u32>, 16> named;
                const std::tuple key{proof.vertex, static_cast<u64>(image.cpu_addr), format};
                if (named.size() < named.capacity() && std::ranges::find(named, key) == named.end()) {
                    named.push_back(key);
                    LOG_INFO(Render_Vulkan, "coh_op uncovered {} vertex={:016x} fragment={:016x} target={:#x} {}x{} view_format={} image_format={} topology={} count={} indexed={} source={}", reason,
                             proof.vertex, proof.fragment, image.cpu_addr, image.info.size.width, image.info.size.height, format, static_cast<u32>(image.info.format), proof.topology,
                             proof.count, proof.indexed, proof.source ? proof.source : "none");
                }
            }
#endif
        });
    }
    Carrier carrier{texture_cache, buffer_cache, used, ends_pass, own ? "copy" : !draw ? "dispatch" : pipeline ? "draw" : "clear", draw ? pipeline : nullptr};
    Feed::Operate(used, carrier, own);
}

void ClearForBook(TextureCache& texture_cache, u32 targets) {
    if (!Feed::OpWanted()) return;
    Feed::OpGather look;
    texture_cache.GatherClearForBook(targets, look);
    if (!VideoCommon::Coh::Reserved().empty()) look.why = Feed::LongWay::Other;
    Feed::OpQuietClear(look.why);
}

void OperateCopyForBook(TextureCache& texture_cache, BufferCache& buffer_cache, std::span<const Feed::OpView> views) {
    if (!Feed::OpWanted()) return;
    (void)Feed::OpQuiet(Feed::LongWay::Copy);
    Carrier carrier{texture_cache, buffer_cache, views, true, "copy"};
    Feed::Operate(views, carrier, true);
}

void FinishForBook(TextureCache& texture_cache, BufferCache& buffer_cache) {
    if (!Feed::OpHasMerge()) return;
    Carrier carrier{texture_cache, buffer_cache};
    Feed::OpRecorded(carrier);
}

} // namespace Vulkan

