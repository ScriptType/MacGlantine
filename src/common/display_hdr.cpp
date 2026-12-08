// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>

#include "common/display_hdr.h"

namespace Common {

DisplayHdrMonitor::DisplayHdrMonitor() = default;

DisplayHdrMonitor::~DisplayHdrMonitor() = default;

DisplayHdrMonitor& DisplayHdrMonitor::Instance() {
    static DisplayHdrMonitor monitor;
    return monitor;
}

std::optional<DisplayHdrInfo> DisplayHdrMonitor::Current() const {
    std::scoped_lock lock{mutex};
    return current;
}

bool DisplayHdrMonitor::Update(const std::optional<DisplayHdrInfo>& info) {
    std::scoped_lock lock{mutex};
    if (info == current) {
        return false;
    }
    current = info;
    generation.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

void DisplayHdrMonitor::SetPresentingHdr(bool hdr) {
    std::scoped_lock lock{mutex};
    if (presenting_hdr.exchange(hdr, std::memory_order_acq_rel) != hdr) {
        generation.fetch_add(1, std::memory_order_acq_rel);
    }
}

HdrOutput ResolveHdrOutput(const std::optional<DisplayHdrInfo>& display, Settings::HdrMode mode,
                           u16 peak_setting, u16 reference_white_setting) {
    constexpr u32 DefaultPeak = 300; // the Switch 2 HDR calibration's starting value
    const auto nits = [](float value) { return static_cast<u32>(std::lround(value)); };
    HdrOutput output{};
    output.enabled = mode == Settings::HdrMode::On ||
                     (mode == Settings::HdrMode::Auto && display && display->hdr_enabled);
    u32 peak = peak_setting;
    if (peak == 0) {
        peak =
            display && display->max_luminance > 0.0f ? nits(display->max_luminance) : DefaultPeak;
    }
    peak = std::clamp<u32>(peak, 80, 10000);
    u32 white = reference_white_setting;
    if (white == 0 && display && display->sdr_white_level > 0.0f) {
        // The guest's paper white is the brightness its SDR-referred content (HUD, menus) takes;
        // the desktop's SDR white keeps it at the brightness of everything else on screen.
        white = nits(display->sdr_white_level);
    } else if (white == 0) {
        // Switch 2 calibration starts at ceil(peak / 1.5), clamped to 50..300 nits.
        white = std::clamp<u32>((peak * 2 + 2) / 3, 50, 300);
    }
    output.peak_luminance = static_cast<u16>(peak);
    output.reference_white = static_cast<u16>(std::min(white, peak));
    return output;
}

HdrOutput ResolveGuestHdrOutput(const std::optional<DisplayHdrInfo>& display,
                                Settings::HdrMode mode, u16 peak_setting,
                                u16 reference_white_setting, bool presenting_hdr) {
    HdrOutput output = ResolveHdrOutput(display, mode, peak_setting, reference_white_setting);
    output.enabled = output.enabled && presenting_hdr;
    return output;
}

} // namespace Common
