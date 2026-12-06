// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

#include "common/common_types.h"

namespace Kernel {

/// EDEN_NX2_KTEST (test runs only, comma separated, read once at startup; default off):
/// - unregsleep:<us>: KProcess::UnregisterThread sleeps that long with the process list lock
///   held (widens the window of the quit-time KLightLock race).
/// - oldfinish: KThread::FinishTermination closes the thread inside the scheduler lock again
///   (the order before the quit-crash fix, to reproduce it in the same build).
struct KTestConfig {
    u32 unregsleep_us{};
    bool oldfinish{};
};

[[nodiscard]] inline KTestConfig ParseKTest() {
    KTestConfig config{};
    const char* const value = std::getenv("EDEN_NX2_KTEST");
    std::string_view rest = value != nullptr ? std::string_view{value} : std::string_view{};
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string_view token = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        if (token == "oldfinish") {
            config.oldfinish = true;
        } else if (token.starts_with("unregsleep:")) {
            config.unregsleep_us =
                static_cast<u32>(std::strtoul(std::string{token.substr(11)}.c_str(), nullptr, 10));
        }
    }
    return config;
}

/// Read once at static initialisation: the users test a plain field (no guard).
inline const KTestConfig g_ktest = ParseKTest();

} // namespace Kernel
