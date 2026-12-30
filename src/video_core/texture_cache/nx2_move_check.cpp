// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "video_core/texture_cache/nx2_move_check.h"

namespace VideoCommon::Move {
namespace {
constexpr u32 None = (std::numeric_limits<u32>::max)();

/// For each guest byte of a view the byte of its unscaled texels, or None for padding.
std::vector<u32> MapOf(const Dumped& view) {
    std::vector<u32> map(view.guest_size);
    if (view.info == nullptr) {
        for (u64 i = 0; i < map.size(); ++i) {
            map[i] = static_cast<u32>(i);
        }
        return map;
    }
    const auto copies = FullDownloadCopies(*view.info);
    const u64 size = copies.back().buffer_offset + copies.back().buffer_size;
    const bool native = view.info->native_tiling && !view.info->maxwell_order;
    std::vector<u8> plane(size);
    std::vector<u8> guest(view.guest_size);
    for (u32 byte = 0; byte < 4; ++byte) {
        for (u64 i = 0; i < size; ++i) {
            plane[i] = static_cast<u8>(i >> (8 * byte));
        }
        SwizzleImageToSpan(*view.info, copies, plane, guest, native);
        for (u64 i = 0; i < guest.size(); ++i) {
            map[i] |= u32{guest[i]} << (8 * byte);
        }
    }
    std::ranges::fill(plane, u8{1});
    std::ranges::fill(guest, u8{0});
    SwizzleImageToSpan(*view.info, copies, plane, guest, native);
    const bool wide = view.info->format == VideoCore::Surface::PixelFormat::D32_FLOAT_S8_UINT;
    for (u64 i = 0; i < guest.size(); ++i) {
        if (guest[i] == 0 || (wide && map[i] % 8 >= 5)) { // (three bytes of eight are nothing)
            map[i] = None;
        }
    }
    return map;
}

/// The elements of a dump, and the host elements that stand for one of the guest's.
struct Reader {
    explicit Reader(const Dumped& view_, const Settings::ResolutionScalingInfo& resolution_)
        : view{view_}, resolution{resolution_} {
        if (view.info == nullptr) {
            count = view.guest_size;
            return;
        }
        using VideoCore::Surface::PixelFormat;
        bytes = VideoCore::Surface::BytesPerBlock(view.info->format);
        low = view.info->format == PixelFormat::D24_UNORM_S8_UINT;
        wide = view.info->format == PixelFormat::D32_FLOAT_S8_UINT;
        depth = low || wide || view.info->format == PixelFormat::S8_UINT_D24_UNORM;
        if (view.scaled) {
            width = view.info->size.width;
            height = view.info->size.height;
            count = u64{resolution.ScaleUp(width)} * resolution.ScaleUp(height) *
                    static_cast<u32>(view.info->resources.layers);
        } else {
            const auto copies = FullDownloadCopies(*view.info);
            count = (copies.back().buffer_offset + copies.back().buffer_size) / bytes;
        }
    }
    [[nodiscard]] u64 Size() const {
        return count * (depth ? 5 : bytes);
    }
    /// func(host element) for each that stands for guest element `element`
    template <typename Func>
    void ForEach(u64 element, Func&& func) const {
        if (!view.scaled) {
            func(element);
            return;
        }
        const u32 x = static_cast<u32>(element % width);
        const u32 y = static_cast<u32>(element / width % height);
        for (u32 v = resolution.ScaleUp(y); v < resolution.ScaleUp(y + 1); ++v) {
            for (u32 u = resolution.ScaleUp(x); u < resolution.ScaleUp(x + 1); ++u) {
                func(Index(element, u, v));
            }
        }
    }
    /// The one whose value counts when a scaled image is asked for a guest texel: at its middle
    [[nodiscard]] u64 Middle(u64 element) const {
        if (!view.scaled) {
            return element;
        }
        const auto middle = [this](u64 at, u32 size) {
            const u32 begin = resolution.ScaleUp(static_cast<u32>(at));
            const u32 end = resolution.ScaleUp(static_cast<u32>(at) + 1);
            return (std::min)(begin + (end - begin) / 2, resolution.ScaleUp(size) - 1);
        };
        return Index(element, middle(element % width, width), middle(element / width % height, height));
    }
    /// Byte k of a host element, as the guest has it
    [[nodiscard]] u8 Guest(std::span<const u8> dump, u64 element, u32 k) const {
        if (!depth) {
            return dump[element * bytes + k];
        }
        if (wide) { // (a float, the stencil, three bytes that are nothing in the host image)
            return k < 4 ? dump[element * 4 + k] : k == 4 ? dump[count * 4 + element] : u8{0};
        }
        if (k == (low ? 3U : 0U)) {
            return dump[count * 4 + element];
        }
        float value;
        std::memcpy(&value, dump.data() + element * 4, sizeof(value));
        const u32 bits = static_cast<u32>(std::llround(static_cast<double>(value) * 16777215.0));
        return static_cast<u8>(bits >> (8 * (low ? k : k - 1)));
    }
    [[nodiscard]] bool SameDepth(std::span<const u8> a, std::span<const u8> b, u64 at) const {
        return !depth || std::memcmp(a.data() + at * 4, b.data() + at * 4, 4) == 0;
    }
    [[nodiscard]] bool Same(std::span<const u8> a, std::span<const u8> b, u64 at) const {
        return depth ? SameDepth(a, b, at) && a[count * 4 + at] == b[count * 4 + at]
                     : std::memcmp(a.data() + at * bytes, b.data() + at * bytes, bytes) == 0;
    }

    Dumped view;
    const Settings::ResolutionScalingInfo& resolution;
    u32 bytes{1};
    bool depth{};
    bool low{};
    bool wide{};
    u32 width{};
    u32 height{};
    u64 count{};

private:
    [[nodiscard]] u64 Index(u64 element, u32 x, u32 y) const {
        const u64 layer = element / width / height;
        return (layer * resolution.ScaleUp(height) + y) * resolution.ScaleUp(width) + x;
    }
};
} // Anonymous namespace

u64 DumpBytes(const Dumped& view, const Settings::ResolutionScalingInfo& resolution) {
    return Reader{view, resolution}.Size();
}

void ByValue(Verdict& verdict, std::span<const Dumped> views) noexcept {
    if (std::ranges::none_of(views, [](const Dumped& v) { return v.info && v.info->format == VideoCore::Surface::PixelFormat::B10G11R11_FLOAT; })) return;
    verdict.wrong -= verdict.same_numbers;
    verdict.differed -= verdict.same_before;
    verdict.other_form = verdict.same_numbers + verdict.same_before;
}

Verdict Judge(std::span<const Dumped> views, std::span<const Run> runs,
              std::span<const Result> results, std::span<const std::span<const u8>> before,
              u32 target, std::span<const u8> after,
              const Settings::ResolutionScalingInfo& resolution) {
    struct Asked {
        u8 value;
        bool asked;
        bool detail; ///< every host texel has to come from its own counterpart
        u32 source;
        u32 at;
        u32 run;
    };
    Verdict verdict;
    const Reader to{views[target], resolution};
    const std::vector<u32> to_map = MapOf(views[target]);
    std::vector<std::vector<u32>> maps(views.size());
    const u64 guest_elements = [&] {
        u64 last = 0;
        for (const u32 at : to_map) {
            last = at != None ? (std::max)(last, u64{at} + 1) : last;
        }
        return (last + to.bytes - 1) / to.bytes;
    }();
    // (between the rows of a pitch image lie bytes that no copy writes: a picture keeps there what its memory held before)
    std::vector<bool> named(guest_elements);
    for (const u32 at : to_map) {
        if (at != None) named[at / to.bytes] = true;
    }
    std::vector<Asked> asked(guest_elements * to.bytes);
    for (size_t r = 0; r < runs.size(); ++r) {
        const Run& run = runs[r];
        const Result& result = results[r];
        if (run.target != target) {
            continue;
        }
        if (result.why != Refusal::None) {
            verdict.accounts += result.refused != run.size || result.moved != 0 ||
                                result.not_held != 0 || result.not_needed != 0;
            continue;
        }
        const Reader from{views[run.source], resolution};
        std::vector<u32>& from_map = maps[run.source];
        if (from_map.empty()) {
            from_map = MapOf(views[run.source]);
        }
        // Two scaled images with as many host texels for each texel can keep them all
        const u32 whole = 1U << resolution.down_shift;
        const bool detail = from.view.scaled && to.view.scaled && resolution.up_scale >= whole &&
                            (resolution.up_scale % whole == 0 || from.bytes == to.bytes);
        Result real;
        bool stands = false; // (below 1x: any host texel for what arrives)
        for (u64 i = 0; i < run.size; ++i) {
            const u32 a = from_map[run.from + i];
            const u32 b = to_map[run.to + i];
            if (b == None) {
                ++real.not_needed;
            } else if (a == None) {
                ++real.not_held;
            } else {
                ++real.moved;
                if (!stands) {
                    to.ForEach(b / to.bytes, [&stands](u64) { stands = true; });
                }
                const u8 value = from.Guest(before[run.source], from.Middle(a / from.bytes), a % from.bytes);
                verdict.differed +=
                    value != to.Guest(before[target], to.Middle(b / to.bytes), b % to.bytes);
                asked[b] = {value, true, detail, run.source, a, static_cast<u32>(r)};
            }
        }
        // Detail may only go where the two cannot share it
        const bool may_lose = from.view.scaled && !detail;
        verdict.carried += real.moved;
        verdict.accounts += real.moved != 0 && !stands; // (nothing can have kept it)
        verdict.accounts += real.moved != result.moved || real.not_held != result.not_held ||
                            real.not_needed != result.not_needed || result.refused != 0 ||
                            result.coarse != may_lose;
    }
    const auto wrong = [&](u64 element, u64 bytes, bool beside) {
        verdict.first = verdict.wrong == 0 ? element * to.bytes : verdict.first;
        verdict.wrong += bytes;
        verdict.neighbours += beside ? bytes : 0;
    };
    std::vector<u64> own;
    std::vector<u64> other;
    for (u64 element = 0; element < guest_elements; ++element) {
        const std::span<const Asked> bytes{asked.data() + element * to.bytes, to.bytes};
        if (!named[element]) continue;
        own.clear();
        to.ForEach(element, [&](u64 at) { own.push_back(at); });
        if (std::ranges::none_of(bytes, &Asked::asked)) {
            for (const u64 at : own) {
                if (!to.Same(before[target], after, at)) {
                    wrong(at, to.bytes, true);
                }
            }
            continue;
        }
        const u32 first_depth = to.depth && !to.low && !to.wide ? 1 : 0;
        const u32 depth_bytes = to.wide ? 4 : 3;
        if (to.depth && std::ranges::none_of(bytes.subspan(first_depth, depth_bytes), &Asked::asked)) {
            for (const u64 at : own) { // (only the stencil: the floats stay to the last bit)
                if (!to.SameDepth(before[target], after, at)) {
                    wrong(at, 4, true);
                }
            }
        }
        if (to.bytes == 4 && !to.depth && own.size() == 1) {
            u32 wanted = 0, got = 0, was = 0;
            for (u32 k = 0; k < 4; ++k) {
                was |= u32{to.Guest(before[target], own[0], k)} << 8 * k;
                wanted |= u32{bytes[k].asked ? bytes[k].value : to.Guest(before[target], own[0], k)} << 8 * k;
                got |= u32{to.Guest(after, own[0], k)} << 8 * k;
            }
            for (u32 k = 0; k < 4 && wanted != got; ++k) verdict.same_numbers += SameNumbers(wanted, got) && (wanted ^ got) >> 8 * k & 0xff ? 1 : 0;
            for (u32 k = 0; k < 4 && was != wanted; ++k) verdict.same_before += SameNumbers(was, wanted) && (was ^ wanted) >> 8 * k & 0xff ? 1 : 0;
            if (wanted != got && !SameNumbers(wanted, got) && verdict.first_at == ~u64{0}) {
                const auto at = std::ranges::find(to_map, static_cast<u32>(element * 4));
                const auto of = std::ranges::find_if(bytes, &Asked::asked);
                verdict.first_at = static_cast<u64>(at - to_map.begin());
                verdict.first_run = of->run;
                verdict.wanted = wanted;
                verdict.got = got;
            }
        }
        for (u32 k = 0; k < to.bytes; ++k) {
            const Asked& byte = bytes[k];
            if (byte.asked && byte.detail) {
                const Reader from{views[byte.source], resolution};
                other.clear();
                from.ForEach(byte.at / from.bytes, [&](u64 at) { other.push_back(at); });
                for (size_t i = 0; i < own.size(); ++i) {
                    if (i >= other.size() ||
                        to.Guest(after, own[i], k) !=
                            from.Guest(before[byte.source], other[i], byte.at % from.bytes)) {
                        wrong(own[i], 1, false);
                    }
                }
                continue;
            }
            for (const u64 at : own) { // (what was not asked for stays in every host texel)
                if (to.Guest(after, at, k) !=
                    (byte.asked ? byte.value : to.Guest(before[target], at, k))) {
                    wrong(at, 1, !byte.asked);
                }
            }
        }
    }
    return verdict;
}

} // namespace VideoCommon::Move
