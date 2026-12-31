// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/settings.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/util.h"

/// Which way bytes of guest memory go from one view to another.
///
/// A block-linear image is a row of blocks, 64 bytes wide and 8 << n rows tall. The order of the
/// bytes in a block does not depend on the image. So a piece of memory that is whole in both
/// images is one rectangle in both, whatever their formats, widths and heights are. What is none
/// (a cut element, too many rectangles, a buffer, unlike scales) goes 16 bytes at a time through
/// host_shaders/nx2_move.comp, for those lie side by side in every block.
///
/// Nothing here records, waits, emits or asks who is newest: the caller names the runs.
namespace VideoCommon::Move {

enum class Refusal : u8 {
    None,
    Range,     ///< the run leaves its view, names no view, or a buffer to itself, or bytes to where they are
    Twice,     ///< a run before it in the request brings some of the same target bytes
    Same,      ///< the view's image or buffer bytes are in the batch under another number too
    Pass,      ///< a render pass is open, and the caller did not say that it may end
    Layout,    ///< 1D, a scaled volume, an element that is no power of two bytes, or a pitch image that needs the compute way
    Samples,   ///< multisampled
    Converted, ///< the host image does not hold the guest's bytes
    Format,    ///< ... nor in this format on this host (24-bit depth without stencil), or a save of depth with stencil
    Partial,   ///< only some levels or layers have host memory
    Empty,     ///< the source was never filled
    Place,     ///< the two do not start at the same place in 16 bytes
    Compute,   ///< it needs the compute way, and that is not there
    Shrunk,    ///< scaled below 1x, and no host texel stands for any texel the run would bring
    Room,      ///< more temporary memory than a batch may take, or than is free now
    Cost,      ///< more work than a batch may be: rectangles without another way, parts, steps
    // Why rectangles do not do; with the compute way these refuse nothing
    Scale,     ///< one is scaled and the other is not, or scaled elements differ in size
    Order,     ///< the two have another order of bytes in a GOB
    Cut,       ///< the run or an edge cuts an element of the other image
    Many,      ///< so many rectangles that the compute way is cheaper
    Kind,      ///< a buffer or a save, and no pitch image
    Planes,    ///< depth with stencil from or to anything that has not the same two planes texel by texel
    Count,
};
/// ShapeOf refuses the image for what it is made as, which never changes: its format and samples, or that its bytes were converted at the load.
/// Every reason is decided here by name: a new one does not compile without an answer (-Wswitch).
[[nodiscard]] constexpr bool LastsForGood(Refusal refusal) noexcept {
    switch (refusal) {
    case Refusal::Layout:
    case Refusal::Samples:
    case Refusal::Converted:
    case Refusal::Format:
        return true;
    case Refusal::None:
    case Refusal::Partial: // (its memory can come)
    case Refusal::Range:
    case Refusal::Twice:
    case Refusal::Same:
    case Refusal::Pass:
    case Refusal::Empty:
    case Refusal::Place:
    case Refusal::Compute:
    case Refusal::Shrunk:
    case Refusal::Room:
    case Refusal::Cost:
    case Refusal::Scale:
    case Refusal::Order:
    case Refusal::Cut:
    case Refusal::Many:
    case Refusal::Kind:
    case Refusal::Planes:
    case Refusal::Count:
        return false;
    }
    return false;
}
[[nodiscard]] const char* Name(Refusal refusal) noexcept;

/// `size` bytes at `from` of view `source` go to `to` of view `target`; offsets are in each view's
/// own guest bytes, so the caller resolves addresses and scattered memory.
struct Run {
    u32 source;
    u32 target;
    u64 from;
    u64 to;
    u64 size;
};

/// What became of a run: the four add up to its size. A run goes whole or is refused whole.
struct Result {
    u64 moved{};
    u64 not_held{};   ///< the target has a texel there, the source has none
    u64 not_needed{}; ///< the target has no texel there
    u64 no_memory{};  ///< ... of these: in a layer without memory, so the target does not have the bytes
    u64 refused{};
    Refusal why{};
    bool compute{};
    bool coarse{}; ///< the target holds the guest's bytes now, but not the scaled source's detail
};

enum class Kind : u8 {
    Image,
    Rows,  ///< an image's bytes as a download lays them down (FullDownloadCopies): a save under way
    Bytes, ///< guest bytes: a buffer copy
};
struct RowsOf {
    u64 offset;
    u32 pitch;
    u64 layer;
};

struct Shape {
    Kind kind{};
    bool planes{}; ///< depth with stencil: the host has floats and stencils apart
    std::vector<RowsOf> rows; ///< Kind::Rows, by level
    u64 start{};              ///< Kind::Rows and Bytes: offset 0 in the view's own buffer
    u64 held{};               ///< ... and how much of it the view takes there
    std::vector<LevelBands> levels; ///< Of a volume: as of one slice alone, each block without the other slices' GOBs
    /// Not empty: blocks with GOBs of several slices, by level how many (log2). A volume's slices count as layers; a 2D image
    /// with such blocks is one slice of a volume, its first.
    std::vector<u32> block_depth;
    u32 depth{}; ///< Slices of level 0 of a volume; 0: not one
    u32 pitch{}; ///< Of a pitch image: its bytes lie row by row, a band is one row. Rectangles only, 16 bytes at a time
    Extent3D size{};
    Extent2D tile{1, 1};
    u32 bytes{}; ///< an element (a texel, or a block of a compressed format)
    u32 layers{};
    u64 layer_stride{};
    u64 total{};
    VideoCore::Surface::PixelFormat format{};
    bool native{}; ///< order of the bytes in a GOB
    bool scaled{};
    bool shrunk{}; ///< scaled below 1x: guest texels share a host texel, so rectangles do not fit
    bool whole{};  ///< scaled by a whole number: every guest texel has as many host texels
    const Settings::ResolutionScalingInfo* scale{}; ///< of a scaled image
    u64 identity{}; ///< the image or buffer behind it; 0: another one than all others
    bool empty{};      ///< never filled: a target, but no source
    /// Of an image in layers that get memory one by one; none: all have it. A layer without memory shows nothing, so it needs nothing.
    /// From one that has a part of it nothing can be taken, and nothing can go there.
    enum class LayerMemory : u8 { None, Some, Whole };
    std::vector<LayerMemory> memory;
    Refusal refusal{}; ///< the view can take part in nothing
};
/// `scale`: null for an image that is not scaled now.
[[nodiscard]] Shape ShapeOf(const ImageInfo& info, u64 guest_size,
                            const Settings::ResolutionScalingInfo* scale);
/// Layers of a level, or slices.
[[nodiscard]] u32 LevelLayers(const Shape& shape, u32 level);
/// Bytes of a level's row and its rows of elements.
[[nodiscard]] u32 LevelBytes(const Shape& shape, u32 level);
[[nodiscard]] u32 LevelRows(const Shape& shape, u32 level);
/// Whether depth with stencil cannot go plane by plane: each plane then gives or takes its own bytes of the guest's texel.
[[nodiscard]] bool TexelBytes(const Shape& from, const Shape& to, const Run& run);

/// A rectangle of one level and layer in both, x and width in bytes, y and height in rows of
/// elements, at guest size.
struct Piece {
    u32 run;
    u32 width;
    u32 height;
    u16 from_level, to_level;
    u16 from_layer, to_layer;
    u32 from_x, from_y; ///< Of Kind::Bytes: x is the offset in the view
    u32 to_x, to_y;
};

/// A part of a run in one level and layer of each view, for the compute way.
struct Segment {
    u32 run;
    u16 from_level, to_level;
    u16 from_layer, to_layer;
    u64 from_at, to_at; ///< in the level; in a buffer: in the view
    u64 size;
    bool detail; ///< both scaled: each host texel of the target from its counterpart
};

/// One batch. All sources are read as they were before it: a view may be source and target.
struct Plan {
    /// Of a batch: rectangles, parts of runs (a dispatch each), runs (what comes after them is
    /// refused unread) and steps through them. 512 rectangles cost 1.1 ms on an M5. The most
    /// known from games: 80 in a batch of colour (Odyssey); one pair of depth with stencil in
    /// Mario Kart (1280x720 from 2560x1440, half a block apart) needs 960: it goes the compute way.
    static constexpr size_t MaxPieces = 512;
    static constexpr size_t MaxSegments = 512;
    static constexpr size_t MaxRuns = MaxPieces + MaxSegments;
    static constexpr u32 MaxSteps = 32768;
    /// Rectangles of a run of depth with stencil before it goes the compute way (two dispatches and four copies, a
    /// plane each), and what a megabyte adds
    static constexpr u64 PlanesPieces = 32;
    static constexpr u64 MegabytePieces = 4;
    /// Measured on an M5, in half microseconds: a copy of a rectangle (two over a buffer), and the
    /// compute way with what a megabyte costs more there
    static constexpr u64 CopyCost = 5;
    static constexpr u64 ComputeCost = 26;
    static constexpr u64 MegabyteCost = 12;

    void Make(std::span<const Shape> shapes, std::span<const Run> runs, bool compute);

    std::vector<Result> results;   ///< by run
    std::vector<Piece> pieces;
    std::vector<Segment> segments; ///< runs of the compute way

private:
    /// Rectangles only fails for a reason after Refusal::Cost; with `compute` it makes segments.
    [[nodiscard]] Refusal Walk(const Shape& from, const Shape& to, const Run& run, u32 index,
                               Result& result, bool compute);
    [[nodiscard]] Refusal One(std::span<const Shape> shapes, const Run& run, u32 index,
                              Result& result, bool compute);
    std::vector<u8> by_compute; ///< targets
    std::vector<u8> doubled;    ///< views whose memory is in the batch under another number too
    std::vector<u32> order;
    u32 steps{};
};

} // namespace VideoCommon::Move
