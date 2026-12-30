// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "common/common_types.h"

namespace VideoCommon {

// Only equality matters here. Compare every byte, including untagged stores;
// do not cache the answer, and never read beyond a possibly page-ending span.
inline bool SameSnapshot(const u8* a, const u8* b, size_t size) {
#if defined(__aarch64__)
    while (size >= 256) {
        uint8x16_t changed = vdupq_n_u8(0);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (size_t i = 0; i < 256; i += 16) {
            changed = vorrq_u8(changed, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
        }
        if (vmaxvq_u8(changed) != 0) return false;
        a += 256;
        b += 256;
        size -= 256;
    }
#endif
    return size == 0 || std::memcmp(a, b, size) == 0;
}

} // namespace VideoCommon
