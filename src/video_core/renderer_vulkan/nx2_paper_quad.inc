// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Clip xy in exact small integers, w=1. One triangle containing all four corners
// suffices. For two halves insist on all four corners and a shared diagonal:
// counting vertices or summing areas would also accept the same half twice.
using PaperPoints = std::array<std::array<float, 4>, 6>;
static bool PaperFull(const PaperPoints& p, u32 count, bool strip, bool quad) {
    if (count != 3 && count != 4 && count != 6) return false;
    for (u32 i = 0; i < count; ++i) {
        if (p[i][3] != 1 || !(p[i][2] >= 0 && p[i][2] <= 1)) return false;
        for (u32 j : {0U, 1U}) {
            const float x = p[i][j];
            if (!(x >= -8 && x <= 8 && x == static_cast<int>(x))) return false;
        }
    }
    const auto contains = [&](u32 a, u32 b, u32 c) {
        int winding = 0;
        const u32 ids[]{a,b,c,a};
        for (size_t i = 0; i < 3; ++i) {
            const auto& u = p[ids[i]];
            const auto& v = p[ids[i+1]];
            if (u[0] == v[0] && u[1] == v[1]) return false;
            for (float x : {-1.f,1.f}) for (float y : {-1.f,1.f}) {
                const float cross = (v[0]-u[0])*(y-u[1]) - (v[1]-u[1])*(x-u[0]);
                if (cross == 0) continue;
                const int sign = cross < 0 ? -1 : 1;
                if (winding && winding != sign) return false;
                winding = sign;
            }
        }
        return winding != 0;
    };
    if (!quad && contains(0,1,2)) return true;
    if (count == 3) return false;
    const auto corners = [&](u32 a, u32 b, u32 c) {
        u32 bits = 0;
        for (u32 i : {a,b,c}) {
            if (std::abs(p[i][0]) != 1 || std::abs(p[i][1]) != 1) return 0U;
            bits |= 1U << ((p[i][0] > 0) + 2 * (p[i][1] > 0));
        }
        return bits;
    };
    const u32 first = corners(0,1,2);
    if (quad) {
        // Both possible triangulations: require cyclic vertex order.
        return count == 4 && (first | corners(0,2,3)) == 15 &&
               p[0][0] == -p[2][0] && p[0][1] == -p[2][1] &&
               p[1][0] == -p[3][0] && p[1][1] == -p[3][1];
    }
    const u32 second = strip ? corners(1,2,3) : corners(3,4,5);
    const u32 common = first & second;
    return (first | second) == 15 && (common == 0b1001 || common == 0b0110);
}

// Inputs in [-8,8] quantized to 1/128. Any order of these four products
// and sums is exact in binary32 (even without FMA): numerator <= 4*1024^2.
static bool PaperTransform(const std::array<float, 16>& matrix, std::array<float, 4>& point) {
    const auto exact = [](float x) { return x >= -8 && x <= 8 && x * 128 == static_cast<int>(x * 128); };
    const auto input = point;
    for (u32 j = 0; j < 3; ++j) if (!exact(input[j])) return false;
    for (u32 i = 0; i < 4; ++i) {
        point[i] = 0;
        for (u32 j = 0; j < 4; ++j) {
            const float coefficient = matrix[4*i+j];
            if (!exact(coefficient)) return false;
            point[i] += coefficient * (j == 3 ? 1.f : input[j]);
        }
    }
    return true;
}

// Keep denominator and reciprocal normal, all intermediates far below
// overflow. A rounded or flushed numerator cannot change the Z clamp bound.
static bool PaperDepthWord(float value, bool denominator) {
    return std::abs(value) <= 0x1p16f && (!denominator || std::abs(value) >= 0x1p-16f);
}

static bool PaperSign(float& value) {
    if (!std::isfinite(value) || (value != 0 && std::abs(value) < 0x1p-126f)) return false;
    value = value < 0 ? -1.f : value > 0 ? 1.f : 0.f;
    return true;
}

static bool PaperViewport(float x, float y, float width, float height, u32 clip_w, u32 clip_h) {
    return x == 0 && width == clip_w && (height > 0 ? y == 0 && height == clip_h :
                                         y == clip_h && -height == clip_h);
}

// The first triangle can suffice even for a longer draw. Never touch later
// vertices just because count is larger: the binding can end at this prefix.
// A successful proof depends only on the exact position results, not any other
// uniforms. Comparing all bits also keeps negative results safe across aliases.
template <class Read>
static const char* PaperPrefix(std::map<std::array<u32, 27>, bool>& memo, u64 program,
                               u32 count, bool strip, bool quad, Read read, int winding = 0) {
    if (count < 3 || (quad && count < 4)) return "count";
    PaperPoints points{};
    const u32 limit = quad ? 4 : (std::min)(count, strip ? 4U : 6U);
    for (u32 i = 0; i < limit; ++i) {
        if (const char* failure = read(i, points[i])) return failure;
        if (!((i == 2 && !quad) || (i == 3 && (strip || quad)) || i == 5)) continue;
        // Re-evaluate the active face on every draw, before any geometry hit.
        // A Vulkan strip reverses vertices 1 and 2 in the second triangle.
        if (winding) {
            const auto& a = points[i == 2 ? 0 : strip ? 2 : 3];
            const auto& b = points[i == 2 ? 1 : strip ? 1 : 4];
            const auto& c = points[i];
            const float area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
            if (!(winding * area > 0)) return "culled_face";
        }
        std::array<u32, 27> key{static_cast<u32>(program), static_cast<u32>(program >> 32),
                                (i + 1) | (strip ? 8U : 0U) | (quad ? 16U : 0U)};
        const auto values = std::bit_cast<std::array<u32, 24>>(points);
        std::copy(values.begin(), values.end(), key.begin() + 3);
        if (auto hit = memo.find(key); hit != memo.end()) {
            if (hit->second) return nullptr;
        } else {
            const bool full = PaperFull(points, i + 1, strip, quad);
            if (memo.size() < 4096) memo.emplace(key, full);
            if (full) return nullptr;
        }
        if (!strip && !quad && count < 6) break;
    }
    return "geometry";
}
