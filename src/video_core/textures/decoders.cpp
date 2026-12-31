// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/div_ceil.h"
#include "video_core/gpu.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Texture {
void CopyInside(std::span<u8> output, std::size_t to, std::span<const u8> input, std::size_t from, std::size_t bytes) {
    const auto room = [bytes](std::size_t size, std::size_t at) { return at < size ? (std::min)(bytes, size - at) : 0; };
    const std::size_t writes = room(output.size(), to), reads = (std::min)(writes, room(input.size(), from));
    if (reads != 0) {
        std::memcpy(output.data() + to, input.data() + from, reads);
    }
    if (reads != writes) {
        std::memset(output.data() + to + reads, 0, writes - reads);
    }
}

namespace {
constexpr u32 NativeGobOffset(u32 offset, bool native_tiling) {
    if (!native_tiling) return offset;
    const u32 difference = ((offset >> 5) ^ (offset >> 6)) & 1;
    return offset ^ (difference << 5) ^ (difference << 6);
}
template <u32 mask>
constexpr u32 pdep(u32 value) {
    u32 result = 0;
    u32 m = mask;
    for (u32 bit = 1; m; bit += bit) {
        if (value & bit)
            result |= m & (~m + 1);
        m &= m - 1;
    }
    return result;
}

template <u32 mask, u32 incr_amount>
void incrpdep(u32& value) {
    static constexpr u32 swizzled_incr = pdep<mask>(incr_amount);
    value = ((value | ~mask) + swizzled_incr) & mask;
}

template <bool TO_LINEAR, u32 BYTES_PER_PIXEL>
void SwizzleImpl(std::span<u8> output, std::span<const u8> input, u32 width, u32 height, u32 depth,
                 u32 block_height, u32 block_depth, u32 stride, bool native_tiling) {
    // The origin of the transformation can be configured here, leave it as zero as the current API
    // doesn't expose it.
    static constexpr u32 origin_x = 0;
    static constexpr u32 origin_y = 0;
    static constexpr u32 origin_z = 0;

    // We can configure here a custom pitch
    // As it's not exposed 'width * BYTES_PER_PIXEL' will be the expected pitch.
    const u32 pitch = width * BYTES_PER_PIXEL;

    const u32 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u32 block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 slice_size =
        Common::DivCeilLog2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    const u32 block_height_mask = (1U << block_height) - 1;
    const u32 block_depth_mask = (1U << block_depth) - 1;
    const u32 x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    for (u32 slice = 0; slice < depth; ++slice) {
        const u32 z = slice + origin_z;
        const u32 offset_z = (z >> block_depth) * slice_size +
                             ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        for (u32 line = 0; line < height; ++line) {
            const u32 y = line + origin_y;
            const u32 swizzled_y = pdep<SWIZZLE_Y_BITS>(y);

            const u32 block_y = y >> GOB_SIZE_Y_SHIFT;
            const u32 offset_y = (block_y >> block_height) * block_size +
                                 ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            u32 swizzled_x = pdep<SWIZZLE_X_BITS>(origin_x * BYTES_PER_PIXEL);
            for (u32 column = 0; column < width;
                 ++column, incrpdep<SWIZZLE_X_BITS, BYTES_PER_PIXEL>(swizzled_x)) {
                const u32 x = (column + origin_x) * BYTES_PER_PIXEL;
                const u32 offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                const u32 base_swizzled_offset = offset_z + offset_y + offset_x;
                const u32 swizzled_offset = NativeGobOffset(base_swizzled_offset + (swizzled_x | swizzled_y), native_tiling);

                const u32 unswizzled_offset =
                    slice * pitch * height + line * pitch + column * BYTES_PER_PIXEL;

                u8* const dst = &output[TO_LINEAR ? swizzled_offset : unswizzled_offset];
                const u8* const src = &input[TO_LINEAR ? unswizzled_offset : swizzled_offset];

                std::memcpy(dst, src, BYTES_PER_PIXEL);
            }
        }
    }
}

template <bool TO_LINEAR, u32 BYTES_PER_PIXEL>
void SwizzleSubrectImpl(std::span<u8> output, std::span<const u8> input, u32 width, u32 height,
                        u32 depth, u32 origin_x, u32 origin_y, u32 extent_x, u32 num_lines,
                        u32 block_height, u32 block_depth, s64 pitch_linear, bool native_tiling,
                        u32 origin_z) {
    // With a negative pitch the first line is the highest one of the linear side.
    const u64 pitch = static_cast<u64>(pitch_linear < 0 ? -pitch_linear : pitch_linear);
    const s64 first_line = pitch_linear < 0 && num_lines != 0 ? -pitch_linear * (num_lines - 1) : 0;
    const u32 stride = Common::AlignUpLog2(width * BYTES_PER_PIXEL, GOB_SIZE_X_SHIFT);

    const u32 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u32 block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 slice_size =
        Common::DivCeilLog2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    const u32 block_height_mask = (1U << block_height) - 1;
    const u32 block_depth_mask = (1U << block_depth) - 1;
    const u32 x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    u32 unprocessed_lines = num_lines;
    const u32 extent_y = origin_y < height ? (std::min)(num_lines, height - origin_y) : 0;
    // Such a copy stays in both spans. Else nothing is written outside, and nothing read there.
    const std::size_t tiled = (TO_LINEAR ? output : std::span<const u8>{input}).size(), linear = (TO_LINEAR ? input : std::span<const u8>{output}).size();
    const bool inside = u64{origin_x} + extent_x <= width &&
                        u64{slice_size} * Common::DivCeilLog2(depth, block_depth) <= tiled &&
                        (num_lines == 0 || pitch * (num_lines - 1) + u64{extent_x} * BYTES_PER_PIXEL <= linear);

    for (u32 z = origin_z; z < depth; ++z) {
        const u32 offset_z = (z >> block_depth) * slice_size +
                             ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        const u32 lines_in_y = (std::min)(unprocessed_lines, extent_y);
        for (u32 line = 0; line < lines_in_y; ++line) {
            const u32 y = line + origin_y;
            const u32 swizzled_y = pdep<SWIZZLE_Y_BITS>(y);

            const u32 block_y = y >> GOB_SIZE_Y_SHIFT;
            const u32 offset_y = (block_y >> block_height) * block_size +
                                 ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            // (line after line, also on into the next slice)
            const std::size_t line_start = static_cast<std::size_t>(first_line + s64{num_lines - unprocessed_lines + line} * pitch_linear);

            u32 swizzled_x = pdep<SWIZZLE_X_BITS>(origin_x * BYTES_PER_PIXEL);
            for (u32 column = 0; column < extent_x;
                 ++column, incrpdep<SWIZZLE_X_BITS, BYTES_PER_PIXEL>(swizzled_x)) {
                const u32 x = (column + origin_x) * BYTES_PER_PIXEL;
                const u32 offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                const u32 base_swizzled_offset = offset_z + offset_y + offset_x;
                const u32 swizzled_offset = NativeGobOffset(base_swizzled_offset + (swizzled_x | swizzled_y), native_tiling);

                const std::size_t unswizzled_offset = line_start + column * BYTES_PER_PIXEL;

                const std::size_t to = TO_LINEAR ? swizzled_offset : unswizzled_offset;
                const std::size_t from = TO_LINEAR ? unswizzled_offset : swizzled_offset;
                if (inside) [[likely]] {
                    std::memcpy(output.data() + to, input.data() + from, BYTES_PER_PIXEL);
                } else {
                    CopyInside(output, to, input, from, BYTES_PER_PIXEL);
                }
            }
        }
        unprocessed_lines -= lines_in_y;
        if (unprocessed_lines == 0) {
            return;
        }
    }
}

template <bool TO_LINEAR>
void Swizzle(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
             u32 height, u32 depth, u32 block_height, u32 block_depth, u32 stride_alignment, bool native_tiling) {
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleImpl<TO_LINEAR, x>(output, input, width, height, depth, block_height,        \
                                         block_depth, stride_alignment, native_tiling);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(3)
        BPP_CASE(4)
        BPP_CASE(6)
        BPP_CASE(8)
        BPP_CASE(12)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

/// The swizzle holds for 16 bytes of a row. A pixel of 3, 6, 9 or 12 bytes that reaches over their end goes on in another place: such pixels are copied as
/// several of 1, 2 or 4 bytes side by side. (After Lichii 8a89f30bee.)
void SplitPixels(u32& bytes_per_pixel, u32& width, u32& origin_x, u32& extent_x) {
    if (bytes_per_pixel == 0) {
        return;
    }
    const u32 count = bytes_per_pixel >> std::countr_zero(bytes_per_pixel);
    bytes_per_pixel /= count;
    width *= count;
    origin_x *= count;
    extent_x *= count;
}

} // Anonymous namespace

void UnswizzleTexture(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel,
                      u32 width, u32 height, u32 depth, u32 block_height, u32 block_depth,
                      u32 stride_alignment, bool native_tiling) {
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * bytes_per_pixel;
    const u32 new_bpp = (std::min)(4U, static_cast<u32>(std::countr_zero(width * bytes_per_pixel)));
    width = (width * bytes_per_pixel) >> new_bpp;
    bytes_per_pixel = 1U << new_bpp;
    Swizzle<false>(output, input, bytes_per_pixel, width, height, depth, block_height, block_depth,
                   stride, native_tiling);
}

void SwizzleTexture(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
                    u32 height, u32 depth, u32 block_height, u32 block_depth,
                    u32 stride_alignment, bool native_tiling) {
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * bytes_per_pixel;
    const u32 new_bpp = (std::min)(4U, static_cast<u32>(std::countr_zero(width * bytes_per_pixel)));
    width = (width * bytes_per_pixel) >> new_bpp;
    bytes_per_pixel = 1U << new_bpp;
    Swizzle<true>(output, input, bytes_per_pixel, width, height, depth, block_height, block_depth,
                  stride, native_tiling);
}

void SwizzleSubrect(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
                    u32 height, u32 depth, u32 origin_x, u32 origin_y, u32 extent_x, u32 extent_y,
                    u32 block_height, u32 block_depth, s64 pitch_linear, bool native_tiling, u32 origin_z) {
    SplitPixels(bytes_per_pixel, width, origin_x, extent_x);
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleSubrectImpl<true, x>(output, input, width, height, depth, origin_x,          \
                                           origin_y, extent_x, extent_y, block_height,             \
                                           block_depth, pitch_linear, native_tiling, origin_z);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(4)
        BPP_CASE(8)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

void SwizzledRuns(std::vector<std::pair<u32, u32>>& runs, u32 bytes_per_pixel, u32 width, u32 height, u32 depth, u32 origin_x, u32 origin_y,
                  u32 extent_x, u32 extent_y, u32 block_height, u32 block_depth, bool native_tiling, u32 origin_z) {
    // As in SwizzleSubrectImpl, by GOB. A GOB is 32 pieces of 16 bytes of one row each; which ones, by their place in it.
    struct Piece {
        u32 x, y;
    };
    static constexpr auto pieces = [] {
        std::array<std::array<Piece, 32>, 2> all{};
        for (u32 native = 0; native < 2; ++native) {
            for (u32 y = 0; y < GOB_SIZE_Y; ++y) {
                for (u32 x = 0; x < GOB_SIZE_X; x += 16) {
                    all[native][NativeGobOffset(pdep<SWIZZLE_X_BITS>(x) | pdep<SWIZZLE_Y_BITS>(y), native != 0) / 16] = {x, y};
                }
            }
        }
        return all;
    }();
    const auto add = [&runs](u32 offset, u32 size) {
        if (!runs.empty() && runs.back().first + runs.back().second == offset) {
            runs.back().second += size;
        } else {
            runs.emplace_back(offset, size);
        }
    };
    const u32 gobs_in_x = Common::DivCeilLog2(Common::AlignUpLog2(width * bytes_per_pixel, GOB_SIZE_X_SHIFT), GOB_SIZE_X_SHIFT);
    const u32 block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 slice_size = Common::DivCeilLog2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;
    const u32 x_shift = GOB_SIZE_SHIFT + block_height + block_depth;
    const auto gob_at = [&](u32 z, u32 gob_x, u32 gob_y) {
        return (z >> block_depth) * slice_size + ((z & ((1U << block_depth) - 1)) << (GOB_SIZE_SHIFT + block_height)) +
               (gob_y >> block_height) * block_size + ((gob_y & ((1U << block_height) - 1)) << GOB_SIZE_SHIFT) + (gob_x << x_shift);
    };
    const u32 x0 = origin_x * bytes_per_pixel, x1 = x0 + extent_x * bytes_per_pixel;
    u32 unprocessed_lines = extent_y;
    const u32 lines_a_slice = origin_y < height ? (std::min)(extent_y, height - origin_y) : 0;
    for (u32 z = origin_z; z < depth && unprocessed_lines != 0 && x0 != x1; ++z) {
        const u32 y0 = origin_y, y1 = origin_y + (std::min)(unprocessed_lines, lines_a_slice);
        unprocessed_lines -= y1 - y0;
        if (y0 == y1) {
            continue;
        }
        const u32 first_gob = y0 >> GOB_SIZE_Y_SHIFT, last_gob = (y1 - 1) >> GOB_SIZE_Y_SHIFT;
        for (u32 block = first_gob >> block_height; block <= last_gob >> block_height; ++block) {
            for (u32 gob_x = x0 >> GOB_SIZE_X_SHIFT; gob_x <= (x1 - 1) >> GOB_SIZE_X_SHIFT; ++gob_x) {
                for (u32 gob_y = (std::max)(first_gob, block << block_height); gob_y <= (std::min)(last_gob, ((block + 1) << block_height) - 1); ++gob_y) {
                    const u32 at = gob_at(z, gob_x, gob_y), left = gob_x * GOB_SIZE_X, top = gob_y * GOB_SIZE_Y;
                    if (x0 <= left && x1 >= left + GOB_SIZE_X && y0 <= top && y1 >= top + GOB_SIZE_Y) {
                        add(at, GOB_SIZE);
                        continue;
                    }
                    for (u32 i = 0; i < 32; ++i) {
                        const auto [piece_x, piece_y] = pieces[native_tiling][i];
                        const u32 x = left + piece_x, y = top + piece_y;
                        const u32 begin = (std::max)(x, x0), end = (std::min)(x + 16, x1);
                        if (y >= y0 && y < y1 && begin < end) {
                            add(at + i * 16 + (begin - x), end - begin);
                        }
                    }
                }
            }
        }
    }
}

void UnswizzleSubrect(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel,
                      u32 width, u32 height, u32 depth, u32 origin_x, u32 origin_y, u32 extent_x,
                      u32 extent_y, u32 block_height, u32 block_depth, s64 pitch_linear, bool native_tiling, u32 origin_z) {
    SplitPixels(bytes_per_pixel, width, origin_x, extent_x);
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleSubrectImpl<false, x>(output, input, width, height, depth, origin_x,         \
                                            origin_y, extent_x, extent_y, block_height,            \
                                            block_depth, pitch_linear, native_tiling, origin_z);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(4)
        BPP_CASE(8)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

std::size_t CalculateSize(bool tiled, u32 bytes_per_pixel, u32 width, u32 height, u32 depth,
                          u32 block_height, u32 block_depth) {
    if (tiled) {
        const u32 aligned_width = Common::AlignUpLog2(width * bytes_per_pixel, GOB_SIZE_X_SHIFT);
        const u32 aligned_height = Common::AlignUpLog2(height, GOB_SIZE_Y_SHIFT + block_height);
        const u32 aligned_depth = Common::AlignUpLog2(depth, GOB_SIZE_Z_SHIFT + block_depth);
        return aligned_width * aligned_height * aligned_depth;
    } else {
        return width * height * depth * bytes_per_pixel;
    }
}

u64 GetGOBOffset(u32 width, u32 height, u32 dst_x, u32 dst_y, u32 block_height,
                 u32 bytes_per_pixel) {
    auto div_ceil = [](const u32 x, const u32 y) { return ((x + y - 1) / y); };
    const u32 gobs_in_block = 1 << block_height;
    const u32 y_blocks = GOB_SIZE_Y << block_height;
    const u32 x_per_gob = GOB_SIZE_X / bytes_per_pixel;
    const u32 x_blocks = div_ceil(width, x_per_gob);
    const u32 block_size = GOB_SIZE * gobs_in_block;
    const u32 stride = block_size * x_blocks;
    const u32 base = (dst_y / y_blocks) * stride + (dst_x / x_per_gob) * block_size;
    const u32 relative_y = dst_y % y_blocks;
    return base + (relative_y / GOB_SIZE_Y) * GOB_SIZE;
}

} // namespace Tegra::Texture
