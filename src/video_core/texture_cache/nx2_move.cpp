// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <map>
#include <numeric>

#include "common/alignment.h"
#include "common/div_ceil.h"
#include "video_core/texture_cache/nx2_move.h"

namespace VideoCommon::Move {
namespace {
constexpr u64 GOB = 512;
constexpr u32 GOB_WIDTH = 64;
constexpr u32 GOB_ROWS = 8;
constexpr u32 ATOM = 16; ///< bytes that lie side by side in every GOB

/// Where an offset of an image lies. Without a level: between two of them, or in their padding.
struct Spot {
    const LevelBands* level{};
    bool bytes{}; ///< in a buffer: everything is there
    u32 index{};
    u32 layer{};
    u64 inside{}; ///< from the level's start; in a buffer: from the view's
    u64 left{};   ///< to the end of the level, the gap or the view
};

/// What the image has of a strip: bytes of a row and rows, from its first corner.
struct Side {
    u32 x{};
    u32 y{};
    u32 width{};
    u32 height{};
};

Spot Find(const Shape& shape, u64 offset) {
    Spot spot;
    if (shape.kind == Kind::Bytes) {
        spot.bytes = true;
        spot.inside = offset;
        spot.left = shape.total - offset;
        return spot;
    }
    if (shape.layers > 1) {
        spot.layer = (std::min)(static_cast<u32>(offset / shape.layer_stride), shape.layers - 1);
    }
    const u64 in_layer = offset - spot.layer * shape.layer_stride;
    const u64 layer_end = spot.layer + 1 < shape.layers ? shape.layer_stride
                                                        : shape.total - spot.layer * shape.layer_stride;
    for (spot.index = 0; spot.index < shape.levels.size(); ++spot.index) {
        const LevelBands& level = shape.levels[spot.index];
        const u64 bands =
            Common::DivCeil(LevelRows(shape, spot.index), level.band_px / shape.tile.height);
        const u64 end = level.offset + bands * level.band_bytes;
        if (in_layer < level.offset) {
            spot.left = level.offset - in_layer;
            return spot;
        }
        if (!shape.block_depth.empty()) {
            // A row of blocks after the other for each 1 << log2 slices; in a block the GOBs of one slice after the other's.
            const u32 log2 = shape.block_depth[spot.index];
            const u64 slab = (end - level.offset) << log2;
            const u64 at = in_layer - level.offset;
            if (at >= slab * Common::DivCeilLog2(shape.depth != 0 ? LevelLayers(shape, spot.index) : 1, log2)) {
                continue;
            }
            const u64 in_slab = at % slab;
            const u64 block = u64{level.block_bytes} << log2;
            const u64 in_block = in_slab % block;
            const u32 slice = static_cast<u32>((at / slab << log2) + in_block / level.block_bytes);
            spot.inside = in_slab / block * level.block_bytes + in_block % level.block_bytes;
            spot.left = log2 == 0 ? slab - in_slab : level.block_bytes - in_block % level.block_bytes;
            if (slice < (shape.depth != 0 ? LevelLayers(shape, spot.index) : 1)) { // (else no texel: GOBs of the last block)
                spot.level = &level;
                spot.layer = shape.depth != 0 ? slice : spot.layer;
            }
            return spot;
        }
        if (in_layer < end) {
            spot.level = &level;
            spot.inside = in_layer - level.offset;
            spot.left = end - in_layer;
            return spot;
        }
    }
    spot.left = layer_end - in_layer;
    return spot;
}

/// Of whole GOBs (`dx`, `dy` 0) or of up to 16 bytes in one.
Side Place(const Shape& shape, const Spot& spot, u32 dx, u32 dy, u32 width, u32 rows) {
    Side side;
    if (spot.bytes) {
        return {0, 0, width, rows};
    }
    if (spot.level == nullptr) {
        return side;
    }
    const LevelBands& level = *spot.level;
    const u64 block = level.block_bytes;
    const u64 blocks_a_band = level.band_bytes / block;
    const u64 at = spot.inside / block;
    const u64 gob = spot.inside % block / GOB;
    side.x = static_cast<u32>(at % blocks_a_band) * GOB_WIDTH + dx;
    side.y = static_cast<u32>(at / blocks_a_band * (block / GOB) + gob) * GOB_ROWS + dy;
    const u32 bytes = LevelBytes(shape, spot.index);
    const u32 all_rows = LevelRows(shape, spot.index);
    side.width = bytes > side.x ? (std::min)(width, bytes - side.x) : 0;
    side.height = all_rows > side.y ? (std::min)(rows, all_rows - side.y) : 0;
    return side;
}

/// Each host texel of the target can have the bytes of its counterpart: as many for both texels
bool KeepsDetail(const Shape& from, const Shape& to) {
    return from.scaled && to.scaled && !from.shrunk && (from.whole || from.bytes == to.bytes);
}

/// ... of `size` bytes that lie in one group of 16
Side PlaceAtom(const Shape& shape, const Spot& spot, u32 size) {
    if (shape.pitch != 0 && spot.level != nullptr) {
        Side side{static_cast<u32>(spot.inside % shape.pitch), static_cast<u32>(spot.inside / shape.pitch)};
        const u32 bytes = LevelBytes(shape, 0);
        side.width = bytes > side.x ? (std::min)(size, bytes - side.x) : 0;
        side.height = 1;
        return side;
    }
    const u32 in_gob = static_cast<u32>(spot.inside % GOB);
    u32 bit5 = (in_gob >> 5) & 1;
    u32 bit6 = (in_gob >> 6) & 1;
    if (shape.native) {
        std::swap(bit5, bit6);
    }
    return Place(shape, spot, in_gob % ATOM + bit5 * 16 + ((in_gob >> 8) & 1) * 32,
                 ((in_gob >> 4) & 1) + bit6 * 2 + ((in_gob >> 7) & 1) * 4, size, 1);
}
/// Blocks with a depth, or a volume (ImageRowBands knows neither). The swizzle's own numbers (FullUploadSwizzles).
void ShapeOfBlocks(Shape& shape, const ImageInfo& info) {
    const auto swizzles = FullUploadSwizzles(info);
    for (const SwizzleParameters& level : swizzles) {
        const u32 stride = Common::AlignUpLog2(level.num_tiles.width, CalculateSwizzleStrideAlignment(info, level.level)) * shape.bytes;
        const u32 block_bytes = static_cast<u32>(GOB) << level.block.height;
        shape.levels.push_back({
            .offset = level.buffer_offset,
            .band_bytes = u64{Common::DivCeil(stride, GOB_WIDTH)} * block_bytes,
            .block_bytes = block_bytes,
            .band_px = (GOB_ROWS << level.block.height) * shape.tile.height,
            .block_px = GOB_WIDTH / shape.bytes * shape.tile.width,
        });
        shape.block_depth.push_back(level.block.depth);
    }
    shape.depth = info.type == ImageType::e3D ? info.size.depth : 0;
}
} // Anonymous namespace

u32 LevelLayers(const Shape& shape, u32 level) {
    return shape.depth != 0 ? (std::max)(shape.depth >> level, 1U) : shape.layers;
}
u32 LevelBytes(const Shape& shape, u32 level) {
    return Common::DivCeil((std::max)(shape.size.width >> level, 1U), shape.tile.width) * shape.bytes;
}
u32 LevelRows(const Shape& shape, u32 level) {
    return Common::DivCeil((std::max)(shape.size.height >> level, 1U), shape.tile.height);
}

const char* Name(Refusal refusal) noexcept {
    static constexpr std::array names{"none",   "range",     "twice", "same",   "pass",    "layout",
                                      "samples", "converted", "format", "partial", "empty", "place",
                                      "compute", "shrunk",    "room",   "cost",    "scale", "order",
                                      "cut",     "many",      "kind",  "planes"};
    static_assert(names.size() == static_cast<size_t>(Refusal::Count));
    return names[static_cast<size_t>(refusal)];
}

Shape ShapeOf(const ImageInfo& info, u64 guest_size, const Settings::ResolutionScalingInfo* scale) {
    using namespace VideoCore::Surface;
    Shape shape;
    shape.size = info.size;
    shape.tile = {DefaultBlockWidth(info.format), DefaultBlockHeight(info.format)};
    shape.bytes = BytesPerBlock(info.format);
    shape.layers = static_cast<u32>(info.resources.layers);
    shape.layer_stride = info.layer_stride != 0 ? info.layer_stride : guest_size / shape.layers;
    shape.total = guest_size;
    shape.format = info.format;
    shape.native = info.native_tiling;
    shape.scaled = scale != nullptr;
    shape.scale = scale;
    shape.shrunk = scale != nullptr && scale->up_scale < 1U << scale->down_shift;
    shape.whole = scale != nullptr && scale->up_scale % (1U << scale->down_shift) == 0;
    shape.planes = GetFormatType(info.format) == SurfaceType::DepthStencil;
    if (info.num_samples != 1) {
        shape.refusal = Refusal::Samples;
    } else if (!std::has_single_bit(shape.bytes) || shape.bytes > ATOM ||
               (shape.scaled && (info.resources.levels != 1 || shape.tile.width != 1))) {
        shape.refusal = Refusal::Layout;
    } else if (info.type == ImageType::Linear) {
        if (shape.scaled || shape.tile.height != 1 || info.pitch == 0 || info.pitch % ATOM != 0) {
            shape.refusal = Refusal::Layout;
        } else {
            shape.pitch = info.pitch;
            shape.levels.push_back({.offset = 0, .band_bytes = info.pitch, .block_bytes = ATOM, .band_px = 1, .block_px = ATOM / shape.bytes});
        }
    } else if (info.type == ImageType::e3D || (info.type == ImageType::e2D && info.block.depth != 0)) {
        if (shape.scaled) {
            shape.refusal = Refusal::Layout;
        } else {
            ShapeOfBlocks(shape, info);
        }
    } else {
        shape.levels = ImageRowBands(info);
        shape.refusal = shape.levels.empty() ? Refusal::Layout : Refusal::None;
    }
    return shape;
}

bool TexelBytes(const Shape& from, const Shape& to, const Run& run) {
    return (from.planes || to.planes) &&
           (from.kind != Kind::Image || from.format != to.format || from.scaled != to.scaled || to.shrunk ||
            (run.from | run.to | run.size) % to.bytes != 0);
}

Refusal Plan::Walk(const Shape& from, const Shape& to, const Run& run, u32 index, Result& result,
                   bool compute) {
    const u32 element = (std::max)(from.bytes, to.bytes);
    // Of eight bytes of depth with stencil the last three are nothing
    const auto meant = [](const Shape& shape, u32 x, u32 bytes) {
        const auto up_to = [](u32 end) { return end / 8 * 5 + (std::min)(end % 8, 5U); };
        return shape.planes && shape.bytes == 8 ? up_to(x + bytes) - up_to(x) : bytes;
    };
    const bool detail = KeepsDetail(from, to);
    const size_t first = pieces.size();
    bool stored = !to.shrunk;
    const bool same_order = from.kind == Kind::Bytes || to.kind == Kind::Bytes || from.pitch != 0 || to.pitch != 0 || from.native == to.native;
    for (u64 done = 0; done < run.size;) {
        const Spot a = Find(from, run.from + done);
        const Spot b = Find(to, run.to + done);
        const u64 part = (std::min)({run.size - done, a.left, b.left});
        const bool has_a = a.bytes || a.level != nullptr;
        const auto memory = [](const Shape& shape, const Spot& spot) {
            return shape.memory.empty() || spot.level == nullptr ? Shape::LayerMemory::Whole : shape.memory[spot.layer];
        };
        const auto to_memory = memory(to, b);
        if ((!b.bytes && b.level == nullptr) || to_memory == Shape::LayerMemory::None) {
            result.not_needed += part;
            result.no_memory += to_memory == Shape::LayerMemory::None ? part : 0;
            done += part;
            continue;
        }
        if (to_memory != Shape::LayerMemory::Whole || memory(from, a) != Shape::LayerMemory::Whole) {
            return Refusal::Partial;
        }
        if (has_a && (a.inside - b.inside) % ATOM != 0) {
            return Refusal::Place;
        }
        const bool pitch = from.pitch != 0 || to.pitch != 0;
        if (!compute && has_a && !pitch && (a.inside - b.inside) % GOB != 0) {
            return Refusal::Order;
        }
        if (compute && has_a) {
            if (segments.size() == MaxSegments) {
                return Refusal::Cost;
            }
            segments.push_back({
                .run = index,
                .from_level = static_cast<u16>(a.index),
                .to_level = static_cast<u16>(b.index),
                .from_layer = static_cast<u16>(a.layer),
                .to_layer = static_cast<u16>(b.layer),
                .from_at = a.inside,
                .to_at = b.inside,
                .size = part,
                .detail = detail,
            });
        }
        const u64 moved = result.moved;
        const bool aligned = !has_a || a.bytes || b.bytes || (a.inside - b.inside) % GOB == 0;
        for (u64 gone = 0; gone < part;) {
            if (++steps > MaxSteps) {
                return Refusal::Cost;
            }
            Spot s = a;
            Spot t = b;
            s.inside = has_a ? a.inside + gone : 0;
            t.inside += gone;
            // Whole GOBs count from where an image has them
            const u64 at = t.level != nullptr ? t.inside : has_a ? s.inside : 0;
            u64 size = part - gone;
            Side source, target;
            bool strip = at % GOB == 0 && size >= GOB && aligned && !pitch;
            if (strip) {
                // The largest unit that is whole in both, and as many whole blocks as go on in both
                const u64 block_b = t.level != nullptr ? t.level->block_bytes : 0;
                const u64 block_a = s.level != nullptr ? s.level->block_bytes : block_b;
                const u64 block = block_b != 0 ? block_b : block_a;
                const u64 most = (std::min)({block, block_a != 0 ? block_a : block, size});
                u64 unit = GOB;
                while (unit * 2 <= most && at % (unit * 2) == 0 &&
                       (s.level == nullptr || s.inside % (unit * 2) == 0)) {
                    unit *= 2;
                }
                u64 count = block == 0 ? size / GOB : 1;
                if (unit == block && (block_a == 0 || unit == block_a)) {
                    const auto to_band_end = [unit](const LevelBands& level, u64 place) {
                        return (level.band_bytes - place % level.band_bytes) / unit;
                    };
                    count = size / unit;
                    if (t.level != nullptr) {
                        count = (std::min)(count, to_band_end(*t.level, t.inside));
                    }
                    if (s.level != nullptr) {
                        count = (std::min)(count, to_band_end(*s.level, s.inside));
                    }
                }
                const u32 width = static_cast<u32>(count) * GOB_WIDTH;
                const u32 rows = static_cast<u32>(unit / GOB) * GOB_ROWS;
                source = Place(from, s, 0, 0, width, rows);
                target = Place(to, t, 0, 0, width, rows);
                // With another order in the GOB a part of the strip is another part in each
                const auto whole = [&](const Side& side) {
                    return (side.width == width && side.height == rows) || side.width * side.height == 0;
                };
                strip = same_order || (whole(source) && whole(target));
                size = strip ? unit * count : size;
            }
            if (!strip) {
                size = (std::min)(size, u64{ATOM - at % ATOM});
                source = PlaceAtom(from, s, static_cast<u32>(size));
                source.x = s.bytes ? static_cast<u32>(s.inside) : source.x; // (of bytes that lie in a row: where)
                target = PlaceAtom(to, t, static_cast<u32>(size));
            }
            gone += size;
            const u32 width = (std::min)(source.width, target.width);
            const u32 height = (std::min)(source.height, target.height);
            const u64 texels = u64{meant(to, target.x, target.width)} * target.height;
            const u64 both = u64{(std::min)(meant(to, target.x, width), meant(from, source.x, width))} * height;
            result.not_needed += size - texels;
            result.not_held += texels - both;
            result.moved += both;
            if (!stored && both != 0) {
                const auto any = [&to](u32 begin, u32 end) {
                    return to.scale->ScaleUp(begin) != to.scale->ScaleUp(end);
                };
                stored = any(target.x / to.bytes, (target.x + width - 1) / to.bytes + 1) &&
                         any(target.y, target.y + height);
            }
            if (width == 0 || height == 0 || compute) {
                continue;
            }
            if (!same_order) {
                return Refusal::Order;
            }
            if ((source.x | target.x | width) % element != 0) {
                return Refusal::Cut;
            }
            const Piece piece{
                .run = index,
                .width = width,
                .height = height,
                .from_level = static_cast<u16>(a.index),
                .to_level = static_cast<u16>(b.index),
                .from_layer = static_cast<u16>(a.layer),
                .to_layer = static_cast<u16>(b.layer),
                .from_x = source.x,
                .from_y = source.y,
                .to_x = target.x,
                .to_y = target.y,
            };
            if (pieces.size() != first) {
                Piece& last = pieces.back();
                if (last.from_level == piece.from_level && last.to_level == piece.to_level &&
                    last.from_layer == piece.from_layer && last.to_layer == piece.to_layer) {
                    if (last.height == height && last.from_y == piece.from_y &&
                        last.to_y == piece.to_y && last.from_x + last.width == piece.from_x &&
                        last.to_x + last.width == piece.to_x) {
                        last.width += width;
                        continue;
                    }
                    if (last.width == width && last.from_x == piece.from_x &&
                        last.to_x == piece.to_x && last.from_y + last.height == piece.from_y &&
                        last.to_y + last.height == piece.to_y) {
                        last.height += height;
                        continue;
                    }
                }
            }
            if (pieces.size() == MaxPieces) {
                return from.pitch != 0 || to.pitch != 0 ? Refusal::Cost : Refusal::Many; // (a pitch image has no compute way: in smaller parts)
            }
            pieces.push_back(piece);
        }
        if (compute && has_a && result.moved == moved) {
            segments.pop_back(); // (padding of one of them: nothing to read or write)
        }
        done += part;
    }
    if (!stored && result.moved != 0) {
        return Refusal::Shrunk;
    }
    const u64 copies = (pieces.size() - first) * (from.format == to.format ? 1 : 2);
    if (from.pitch != 0 || to.pitch != 0) { // (there is no other way)
        return Refusal::None;
    }
    if (to.planes) {
        return pieces.size() - first > PlanesPieces + (result.moved * MegabytePieces >> 20)
                   ? Refusal::Many
                   : Refusal::None;
    }
    if (copies * CopyCost > ComputeCost + (result.moved * MegabyteCost >> 20)) {
        return Refusal::Many;
    }
    return Refusal::None;
}

Refusal Plan::One(std::span<const Shape> shapes, const Run& run, u32 index, Result& result,
                  bool compute) {
    // (an image to itself: all of it is read before any of it is written. One layer often stands for the same place many times)
    if (run.source >= shapes.size() || run.target >= shapes.size() ||
        (run.source == run.target && (shapes[run.source].kind != Kind::Image || run.from == run.to))) {
        return Refusal::Range;
    }
    const Shape& from = shapes[run.source];
    const Shape& to = shapes[run.target];
    if (from.refusal != Refusal::None || to.refusal != Refusal::None) {
        return from.refusal != Refusal::None ? from.refusal : to.refusal;
    }
    if (from.empty) {
        return Refusal::Empty;
    }
    if (compute && (from.pitch != 0 || to.pitch != 0)) {
        return Refusal::Layout;
    }
    if (run.size > from.total || run.from > from.total - run.size || run.size > to.total ||
        run.to > to.total - run.size || to.kind == Kind::Rows) {
        return Refusal::Range;
    }
    if (from.planes || to.planes) {
        // One texel is in two planes: only the image copies know both
        if (from.kind == Kind::Rows && from.planes) {
            return Refusal::Format; // (plane behind plane, no rows of texels)
        }
        const bool texels = TexelBytes(from, to, run);
        if (texels && !compute) {
            return Refusal::Planes;
        }
        result.compute = compute;
        result.coarse = texels && from.scaled && !KeepsDetail(from, to);
        return Walk(from, to, run, index, result, compute);
    }
    if (compute) {
        result.compute = true;
        result.coarse = from.scaled && !KeepsDetail(from, to);
        return Walk(from, to, run, index, result, true);
    }
    // The compute way knows no pitch image: its rows go through the temporary buffer, out of guest bytes or out of a save.
    if (to.kind == Kind::Image && !to.scaled &&
        ((from.kind == Kind::Bytes && to.pitch != 0 && from.total >> 32 == 0) ||
         (from.kind == Kind::Rows && (from.pitch != 0 || to.pitch != 0)))) {
        return Walk(from, to, run, index, result, false);
    }
    if (from.kind != Kind::Image || to.kind != Kind::Image) {
        return Refusal::Kind;
    }
    if (from.scaled != to.scaled || (to.scaled && (from.bytes != to.bytes || to.shrunk))) {
        return Refusal::Scale;
    }
    return Walk(from, to, run, index, result, false);
}

void Plan::Make(std::span<const Shape> shapes, std::span<const Run> runs, bool compute) {
    results.assign(runs.size(), {});
    pieces.clear();
    segments.clear();
    steps = 0;
    // One image under two numbers would be read and written as if it were two; so would bytes of a
    // buffer. Side by side in this order, whatever shares memory
    doubled.assign(shapes.size(), 0);
    order.resize(shapes.size());
    std::iota(order.begin(), order.end(), 0U);
    std::ranges::sort(order, {}, [&](u32 k) { return std::pair{shapes[k].identity, shapes[k].start}; });
    for (size_t i = 0; i < order.size(); ++i) {
        const Shape& a = shapes[order[i]];
        for (size_t k = i + 1; a.identity != 0 && k < order.size(); ++k) {
            const Shape& b = shapes[order[k]];
            if (b.identity != a.identity || (a.kind != Kind::Image && b.start >= a.start + a.held)) {
                break;
            }
            if (a.kind != Kind::Rows || b.kind != Kind::Rows) {
                doubled[order[i]] = doubled[order[k]] = 1;
            }
        }
    }
    const auto is_doubled = [&](u32 view) { return view < shapes.size() && doubled[view] != 0; };
    // An image that gets anything through the compute way gets all of it so: its rows are read,
    // changed and written back once
    by_compute.assign(shapes.size(), 0);
    const auto make = [&](u32 i, bool with_compute) {
        Result& result = results[i];
        const size_t first = pieces.size();
        const size_t first_segment = segments.size();
        result = {};
        result.why = One(shapes, runs[i], i, result, with_compute);
        if (result.why != Refusal::None) {
            pieces.resize(first);
            segments.resize(first_segment);
            result = {.refused = runs[i].size, .why = result.why};
        }
    };
    // Runs that come apart and in order of their targets, as nearly always: none can stand in another's way. Asked of the request as it is; it is never reordered (the first
    // request for a byte wins).
    const auto checked = runs.first((std::min)(runs.size(), MaxRuns));
    const bool ordered = std::ranges::adjacent_find(checked, [](const Run& a, const Run& b) {
        return a.target != b.target ? a.target > b.target : b.to <= a.to || b.to - a.to < a.size;
    }) == checked.end();
    std::map<std::pair<u32, u64>, u64> taken; // the runs that count: target and place in it, size. Only if they do not come in order
    struct Load {
        u64 copies, bytes;
    };
    std::vector<Load> loads(shapes.size()); // of a target by rectangles
    for (u32 i = 0; i < runs.size(); ++i) {
        const Run& run = runs[i];
        if (i >= MaxRuns) {
            results[i].why = Refusal::Cost;
        } else if (is_doubled(run.source) || is_doubled(run.target)) {
            results[i].why = Refusal::Same;
        } else {
            // Two runs that bring one byte of a target have no order: the first of the request wins
            const auto next = ordered ? taken.end() : taken.lower_bound({run.target, run.to});
            const auto last = next != taken.begin() ? std::prev(next) : taken.end();
            if ((next != taken.end() && next->first.first == run.target &&
                 next->first.second - run.to < run.size) ||
                (last != taken.end() && last->first.first == run.target &&
                 run.to - last->first.second < last->second)) {
                results[i].why = Refusal::Twice;
            } else if (ordered && compute && run.target < shapes.size() && by_compute[run.target] != 0) {
                results[i].why = Refusal::Many; // (its target goes the compute way already: planned once, below. Whether it is refused there matters to no other run)
            } else {
                const size_t first = pieces.size();
                make(i, false);
                if (!ordered && (results[i].why == Refusal::None || results[i].why > Refusal::Cost)) {
                    taken.emplace_hint(next, std::pair{run.target, run.to}, run.size);
                }
                if (compute && results[i].why == Refusal::None && !shapes[run.target].planes && shapes[run.source].pitch == 0 && shapes[run.target].pitch == 0) {
                    // Many runs of few rectangles each: the compute way may be cheaper for all of
                    // them together, even if it reads the whole of both images
                    const Shape& from = shapes[run.source];
                    const Shape& to = shapes[run.target];
                    Load& load = loads[run.target];
                    load.copies += (pieces.size() - first) * (from.format == to.format ? 1 : 2);
                    load.bytes = (std::max)(load.bytes, from.total + to.total);
                    if (load.copies * CopyCost > ComputeCost + (load.bytes * MegabyteCost >> 20)) {
                        by_compute[run.target] = 1;
                    }
                }
            }
        }
        if (results[i].why > Refusal::Cost) {
            by_compute[run.target] = 1;
        } else if (results[i].why != Refusal::None) {
            results[i] = {.refused = run.size, .why = results[i].why};
        }
    }
    if (std::ranges::find(by_compute, u8{1}) == by_compute.end()) {
        return;
    }
    std::erase_if(pieces, [&](const Piece& piece) { return by_compute[runs[piece.run].target] != 0; });
    for (u32 i = 0; i < runs.size(); ++i) {
        if (runs[i].target >= shapes.size() || by_compute[runs[i].target] == 0 ||
            (results[i].why != Refusal::None && results[i].why <= Refusal::Cost)) {
            continue;
        }
        if (compute) {
            make(i, true);
        } else if (results[i].why != Refusal::None) {
            results[i].why = Refusal::Compute;
        } else {
            make(i, false);
        }
    }
}

} // namespace VideoCommon::Move
