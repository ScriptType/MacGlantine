// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/logging.h"
#include "core/frontend/applets/error.h"

namespace Core::Frontend {

namespace {

/// The first half of an error code as the console shows it: 2321 for module 321.
u32 ModuleNumber(Result error) {
    return 2000 + static_cast<u32>(error.GetModule());
}

} // namespace

ErrorApplet::~ErrorApplet() = default;

void DefaultErrorApplet::Close() const {}

void DefaultErrorApplet::ShowError(Result error, FinishedCallback finished) const {
    LOG_CRITICAL(Service_Fatal, "Application requested error display: {:04}-{:04} (raw={:08X})",
                 ModuleNumber(error), error.GetDescription(), error.raw);
    finished(); // The game waits for it.
}

void DefaultErrorApplet::ShowErrorWithTimestamp(Result error, std::chrono::seconds time,
                                                FinishedCallback finished) const {
    LOG_CRITICAL(
        Service_Fatal,
        "Application requested error display: {:04}-{:04} (raw={:08X}) with timestamp={:016X}",
        ModuleNumber(error), error.GetDescription(), error.raw, time.count());
    finished();
}

void DefaultErrorApplet::ShowCustomErrorText(Result error, std::string main_text,
                                             std::string detail_text,
                                             FinishedCallback finished) const {
    LOG_CRITICAL(Service_Fatal,
                 "Application requested custom error with error_code={:04}-{:04} (raw={:08X})",
                 ModuleNumber(error), error.GetDescription(), error.raw);
    LOG_CRITICAL(Service_Fatal, "    Main Text: {}", main_text);
    LOG_CRITICAL(Service_Fatal, "    Detail Text: {}", detail_text);
    finished();
}

} // namespace Core::Frontend
