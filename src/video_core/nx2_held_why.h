// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <string>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nx2_report_words.h"

/// Diagnosis only, decides nothing: why each held "done" was held and for how long, from the recorder reaching it to its being told.
/// Own reasons: what the done itself owes and still has to wait for (window writes only if they are not forgiven). Without one it is held
/// only behind an earlier one: then what that one owes.
namespace VideoCommon::HeldWhy {

enum Reason : u32 { SaveHot, SaveAlias, SaveOther, Image, Query, Report, Window, Word, Passed, Count };
inline constexpr std::array<const char*, Count> names{"save_hot", "save_alias", "save_other", "image", "query", "report", "window", "word_over_gpu_work", "passed_since"};

/// The buffer writes queued for the next fence: why they got no window. Recording thread.
inline u32 saves = 0;

struct Times {
    std::atomic<u64> n{}, us{}, longest{};
    void Add(u64 held) {
        n.fetch_add(1, std::memory_order_relaxed);
        us.fetch_add(held, std::memory_order_relaxed);
        for (u64 old = longest.load(); old < held && !longest.compare_exchange_weak(old, held);) {
        }
    }
    [[nodiscard]] std::string Text() {
        return fmt::format("{}/{}/{}", n.exchange(0), us.exchange(0), longest.exchange(0));
    }
};
struct Row {
    Times any, alone; ///< With this reason among others; with this one only
};
inline std::array<Row, Count> own, behind;
inline Times all, all_own, all_behind;

inline void Told(u32 own_reasons, u32 earlier, std::chrono::steady_clock::time_point reached) {
    const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - reached).count());
    all.Add(us);
    (own_reasons != 0 ? all_own : all_behind).Add(us);
    const u32 mask = own_reasons != 0 ? own_reasons : earlier;
    for (u32 i = 0; i < Count; ++i) {
        if ((mask >> i & 1) != 0) {
            Row& row = (own_reasons != 0 ? own : behind)[i];
            row.any.Add(us);
            if (mask == u32{1} << i) {
                row.alone.Add(us);
            }
        }
    }
}

inline void Print(u64 picture) {
    ReportWords::Print(picture);
    std::string text;
    for (auto* const rows : {&own, &behind}) {
        text += rows == &own ? " | own:" : " | only behind an earlier one that owes:";
        for (u32 i = 0; i < Count; ++i) {
            text += fmt::format(" {}={}({})", names[i], (*rows)[i].any.Text(), (*rows)[i].alone.Text());
        }
    }
    LOG_INFO(HW_GPU, "nx2held 600 pictures to {}: n/us/longest_us (this reason alone): all={} own={} behind={}{}", picture, all.Text(),
             all_own.Text(), all_behind.Text(), text);
}

} // namespace VideoCommon::HeldWhy

#endif
