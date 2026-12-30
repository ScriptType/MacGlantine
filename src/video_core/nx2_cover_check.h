// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>

#include "common/common_types.h"

/// What decides in the check of the proofs "this operation covers its whole target" (renderer_vulkan/vk_cover_check.h).
/// No Vulkan, no cache: a host test runs all of it.
namespace VideoCommon::CoverCheck {

enum class Kind : u8 { Triangle, Strip, Quad, Compute2D, Compute3D, Count };
inline constexpr std::array KindNames{"triangle", "strip", "quad", "compute2d", "compute3d"};

/// EDEN_NX2_BOOK=paper[:rule]+cover=N[.plant]: each program's first proved operation and every Nth after it.
struct Option {
    u32 every{};
    bool plant{}; ///< Two samples of four get an operation that falls short, at its edge or in one channel: they have to be found
};
inline Option ReadOption(std::string_view book) {
    constexpr std::string_view Name{"+cover="};
    const size_t at = book.find(Name);
    if (at == book.npos) return {};
    const std::string_view text = book.substr(at + Name.size());
    Option option;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), option.every);
    const std::string_view rest = text.substr(static_cast<size_t>(end - text.data()));
    option.plant = rest == ".plant";
    return error == std::errc{} && (rest.empty() || option.plant) ? option : Option{};
}

/// Bytes that depend on the place, so that a program meets them only by chance, whatever it draws. The other marker is
/// the complement. Kept away from what a tile may rewrite when it loads and stores a texel nobody drew: NaN, infinity,
/// denormals, and the second -1 of SNORM.
class Marker {
public:
    static std::optional<Marker> For(std::string_view format, u32 texel) {
        const auto has = [&](std::string_view part) { return format.find(part) != format.npos; };
        if (texel == 0 || texel > 16 || (texel & (texel - 1)) != 0 || has("E5B9G9R9")) return {};
        Marker m;
        m.texel = texel;
        for (u32 bit = 0; bit < 128; ++bit) m.speaks[bit] = static_cast<u8>(bit);
        const auto tame = [&](u32 size, u32 clear, u32 set) { // of each `size` bytes
            const u32 fixed = clear | set;
            for (u32 bit = 0; bit < 128; ++bit) { // (SNORM: the bit above; else the next one below: of the same channel)
                u32 own = bit % (8 * size);
                while ((fixed >> own) & 1) (fixed & 1) != 0 ? ++own : --own;
                m.speaks[bit] = static_cast<u8>(bit - bit % (8 * size) + own);
            }
            for (u32 at = 0; at < 16; at += size) {
                for (u32 i = 0; i < size; ++i) {
                    m.keep[at + i] = static_cast<u8>(~(fixed >> (8 * i)));
                    m.set[at + i] = static_cast<u8>(set >> (8 * i));
                }
            }
        };
        if (has("SNORM")) has("16") ? tame(2, 0, 1) : tame(1, 0, 1);
        else if (has("B10G11R11")) tame(4, 1U << 10 | 1U << 21 | 1U << 31, 1U << 9 | 1U << 20 | 1U << 30);
        else if (has("FLOAT")) has("32") ? tame(4, 1U << 30, 1U << 29) : tame(2, 1U << 14, 1U << 13);
        for (u32 i = 0; i < texel; ++i) m.bits += static_cast<u32>(std::popcount(m.keep[i]));
        return m;
    }
    void Fill(std::span<u8> bytes, bool other) const {
        for (size_t at = 0; at < bytes.size(); at += 8) {
            u64 x = (at / 8 + 1) * 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x ^= x >> 31;
            for (size_t i = 0; i < 8 && at + i < bytes.size(); ++i) {
                const u8 byte = static_cast<u8>((other ? ~x : x) >> (8 * i));
                bytes[at + i] = (byte & keep[(at + i) % 16]) | set[(at + i) % 16];
            }
        }
    }
    u32 texel{}, bits{}; ///< Bytes; bits of a texel that are the marker's own
    /// Per bit of a texel the bit that tells whether its channel was written: itself, or for a bit every marker has alike a
    /// neighbour that depends on the place.
    std::array<u8, 128> speaks{};
private:
    std::array<u8, 16> keep = [] { std::array<u8, 16> all; all.fill(0xFF); return all; }();
    std::array<u8, 16> set{};
};

struct Found {
    u64 texels{}, left{}; ///< ... that still are the marker, all their bytes
    std::array<u32, 3> lo{~0U, ~0U, ~0U}, hi{};
    double over{}, limit{}; ///< `left` beyond what chance gives, and how much of that is still taken for chance
    std::array<u8, 16> unwritten{}; ///< Bits of a texel that are the marker's in nearly all the other texels: a channel nobody wrote
    bool hole{}; ///< `over` is above `limit`, or there are such bits
};

/// A written bit meets the marker's in every second texel; with fewer texels than this that says too little.
inline constexpr u64 FewestTexels = 32;

inline Found Look(std::span<const u8> marker, std::span<const u8> after, const Marker& m, std::array<u32, 3> size) {
    Found f{.texels = u64{size[0]} * size[1] * size[2]};
    std::array<std::array<u32, 256>, 16> seen{}; // per byte of a texel: how often just these bits were the marker's
    for (u64 t = 0; t < f.texels; ++t) {
        std::array<u8, 16> same;
        bool all = true;
        for (u32 b = 0; b < m.texel; ++b) {
            same[b] = static_cast<u8>(~(marker[t * m.texel + b] ^ after[t * m.texel + b]));
            all &= same[b] == 0xFF;
        }
        if (!all) {
            for (u32 b = 0; b < m.texel; ++b) ++seen[b][same[b]];
            continue;
        }
        ++f.left;
        const std::array<u32, 3> at{static_cast<u32>(t % size[0]), static_cast<u32>(t / size[0] % size[1]), static_cast<u32>(t / size[0] / size[1])};
        for (u32 i = 0; i < 3; ++i) {
            f.lo[i] = (std::min)(f.lo[i], at[i]);
            f.hi[i] = (std::max)(f.hi[i], at[i]);
        }
    }
    const double chance = std::ldexp(static_cast<double>(f.texels), -static_cast<int>(m.bits)); // each texel meets the marker with 2^-bits
    f.over = static_cast<double>(f.left) - chance;
    f.limit = 8 * std::sqrt(chance);
    f.hole = f.over > f.limit;
    const u64 others = f.texels - f.left;
    if (others < FewestTexels) return f;
    std::array<u64, 128> held{};
    for (u32 bit = 0; bit < 8 * m.texel; ++bit) {
        for (u32 bits = 0; bits < 256; ++bits) held[bit] += (bits >> (bit % 8)) & 1 ? seen[bit / 8][bits] : 0;
    }
    for (u32 bit = 0; bit < 8 * m.texel; ++bit) {
        if (held[m.speaks[bit]] * 16 < others * 15) continue;
        f.unwritten[bit / 8] |= static_cast<u8>(1U << (bit % 8));
        f.hole = true;
    }
    return f;
}

/// For a hole Look has found: puts the old bytes back in every texel that still is the marker, and in the others the old bits
/// of a channel nobody wrote. A drawn texel that met the marker by chance looks undrawn and gets its old bytes as well: one in
/// 2^bits, so in R8 one of 256. A hole Look takes for chance never comes here: there the marker's bytes stay in the image.
inline void Heal(std::span<const u8> marker, std::span<const u8> before, std::span<u8> after, u32 texel, const std::array<u8, 16>& unwritten) {
    for (size_t t = 0; t + texel <= after.size(); t += texel) {
        const bool all = std::memcmp(&marker[t], &after[t], texel) == 0;
        for (u32 b = 0; b < texel; ++b) {
            const u32 back = all ? 0xFF : unwritten[b] & ~(marker[t + b] ^ after[t + b]);
            after[t + b] = static_cast<u8>((after[t + b] & ~back) | (before[t + b] & back));
        }
    }
}

/// When a program is looked at, and what its two markers have shown.
class Programs {
public:
    struct Turn {
        bool other{}; ///< Marker
        bool plant{};
        std::optional<u32> channel{}; ///< The control leaves out this channel (counted round those the target has); none: the edge
    };
    /// Why a program was not sampled the last time it could have been.
    enum class Miss : u8 { Unasked, NoProof, Cap, Skipped, Count };
    static constexpr std::array MissNames{"unasked", "no_proof", "cap", "skip"};
    /// Asked before the operation. One never seen is due: whether it has a proof is not known yet.
    bool Due(u64 key) const {
        const auto it = programs.find(key);
        return it == programs.end() || it->second.proved >= it->second.next;
    }
    void Proved(u64 key) { ++programs[key].proved; }
    /// Not again before `n` more proved operations.
    void Wait(u64 key, u64 n, Miss why) {
        Program& p = programs[key];
        p.next = p.proved + n;
        p.miss = why;
    }
    /// It was due, and stays so.
    void Capped(u64 key) { programs[key].miss = Miss::Cap; }
    /// Programs with a proved operation of which none was ever sampled: RIGHT does not speak for them.
    std::array<u64, static_cast<size_t>(Miss::Count)> Unsampled() const {
        std::array<u64, static_cast<size_t>(Miss::Count)> count{};
        for (const auto& [key, p] : programs) count[static_cast<size_t>(p.miss)] += p.proved != 0 && p.samples == 0;
        return count;
    }
    Turn Next(u64 key, bool plants) const {
        const auto it = programs.find(key);
        if (it == programs.end()) return {};
        const Program& p = it->second;
        Turn turn{.other = (p.samples & 1) != 0, .plant = plants && (p.samples & 2) != 0 && !Doubtful(p)};
        // Of the samples 2, 3, 6, 7 the middle two: either marker meets both controls.
        if (turn.plant && ((p.samples ^ (p.samples >> 2)) & 1) != 0) turn.channel = static_cast<u32>(key % 4) + p.samples / 4;
        return turn;
    }
    /// After the operation, which Proved has counted. True when the second marker, too, now showed a hole.
    bool Sampled(u64 key, u32 every, Turn turn, bool hole) {
        Program& p = programs[key];
        ++p.samples;
        const u8 before = p.holes;
        if (!turn.plant) {
            const u8 bit = turn.other ? 2 : 1;
            hole ? p.holes |= bit : p.holes &= static_cast<u8>(~bit);
            if (before == 3) p.holes = 3; // (wrong once is wrong)
        }
        p.next = p.proved + (!turn.plant && hole && Doubtful(p) ? 0 : every - 1);
        return before != 3 && p.holes == 3;
    }
    size_t Count() const { return programs.size(); }

private:
    struct Program {
        u64 proved{}, next{};
        u32 samples{};
        u8 holes{}; ///< Bit by marker
        Miss miss{};
    };
    static bool Doubtful(const Program& p) { return p.holes == 1 || p.holes == 2; }
    std::unordered_map<u64, Program> programs;
};

struct Tally {
    u64 met{}, sampled{}, clean{}, holes{}, wrong{}, changed{}, lost{}, planted{}, caught{};
    u64 channels{}, channels_caught{}, packed{}; ///< Controls that left out a channel; caught where it shares a byte with another
    double over{}, limit{};                      ///< Of the clean sample that came nearest to its limit
    void Clean(const Found& f) {
        ++clean;
        if (f.over > 0 && f.over * limit >= over * f.limit) over = f.over, limit = f.limit;
    }
};
/// RIGHT needs controls of the same kind: without one, a marker that never lay under the draw looks the same. A draw needs both
/// (a dispatch stores whole texels: there is no channel to leave out). A sample that proved nothing (`lost`, `changed`) forbids it.
inline const char* Verdict(const Tally& t, bool draw) {
    return t.wrong ? "WRONG" : t.caught != t.planted || t.channels_caught != t.channels ? "BLIND" : t.holes ? "ONE_MARKER" :
        t.lost || t.changed ? "DISTURBED" : !t.clean ? "NOT_EXERCISED" : !t.planted || (draw && !t.channels) ? "CLEAN_NO_CONTROL" : "RIGHT";
}

} // namespace VideoCommon::CoverCheck

