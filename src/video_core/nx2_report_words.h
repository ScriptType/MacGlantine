// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>

#include "common/common_types.h"
#include "common/logging.h"

/// Diagnosis only, decides nothing: how often the GPU writes a word that the game waits for (a release or a reduction in a semaphore region)
/// into a page where a query's report is, or a save is owed. Were such a page closed until the landing, whoever looks at the word would wait
/// for that, and to tell the word early would bring nothing. Pages by device address: the same memory at another one counts apart.
namespace VideoCommon::ReportWords {

struct Page {
    u32 seq{};          ///< The fence of its newest report
    u64 reports{};      ///< In this span of pictures
    u64 words{}, due{}; ///< Words written into it / while that report was not there yet
};
inline std::mutex mutex;
inline std::unordered_map<u64, Page> pages; ///< With a report at any time
inline std::function<bool(u32)> released;
inline u64 words{}, words_of_reductions{}, words_with_save_due{};

inline void Report(u64 device, u32 seq, const std::function<bool(u32)>& is_released) {
    std::scoped_lock lock{mutex};
    if (!released) {
        released = is_released;
    }
    Page& page = pages[device >> 12];
    page.seq = seq;
    ++page.reports;
}

/// `reduction`: one that is told at once.
inline void Word(u64 device, bool save_due, bool reduction) {
    std::scoped_lock lock{mutex};
    ++words;
    words_of_reductions += reduction;
    words_with_save_due += save_due;
    if (const auto it = pages.find(device >> 12); it != pages.end()) {
        ++it->second.words;
        it->second.due += !released(it->second.seq);
    }
}

inline void Print(u64 picture) {
    std::scoped_lock lock{mutex};
    u64 reports = 0, with_report = 0, shared = 0, on_report = 0, due = 0;
    std::string most;
    u64 most_due = 0;
    for (auto& [at, page] : pages) {
        reports += page.reports;
        with_report += page.reports != 0;
        shared += page.reports != 0 && page.words != 0;
        on_report += page.words;
        due += page.due;
        if (page.due > most_due) {
            most_due = page.due;
            most = fmt::format(" most at {:#x}: reports={} words={} due={}", at << 12, page.reports, page.words, page.due);
        }
        page.reports = page.words = page.due = 0;
    }
    LOG_INFO(HW_GPU, "nx2reportwords 600 pictures to {}: reports={} on pages={} of_them_with_words={} | words={} (reductions told at once={}) on_a_report_page={} while_its_report_is_due={} "
             "with_a_save_due (without those reductions)={}{}", picture, reports, with_report, shared, words, words_of_reductions, on_report, due, words_with_save_due, most);
    words = words_of_reductions = words_with_save_due = 0;
}

/// The renderer goes: `released` asks its query cache.
inline void Forget() {
    std::scoped_lock lock{mutex};
    pages.clear();
    released = {};
}

} // namespace VideoCommon::ReportWords

#endif
