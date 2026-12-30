// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <mutex>
#include <optional>

#include "common/common_types.h"
#include "common/settings_enums.h"

namespace Common {

/// What the host reports for the screen showing the game window.
struct DisplayHdrInfo {
    bool hdr_enabled{};      ///< An HDR screen with HDR on (macOS: enough potential EDR headroom).
    float max_luminance{};   ///< Peak in nits: sdr_white_level x the screen's potential headroom.
    float sdr_white_level{}; ///< Nits the guest's paper white is placed at (EDR 1.0).
    bool operator==(const DisplayHdrInfo&) const = default;
};

/// The HDR state of the screen showing the game window. The native host pushes it from the main
/// thread (window shown, moved to another screen, screen parameters changed, a periodic re-read
/// for headroom changes); readers only load the cached state.
class DisplayHdrMonitor {
public:
    DisplayHdrMonitor();
    ~DisplayHdrMonitor();

    DisplayHdrMonitor(const DisplayHdrMonitor&) = delete;
    DisplayHdrMonitor& operator=(const DisplayHdrMonitor&) = delete;

    /// The process-wide monitor, shared by the display service, the presenter and the host.
    static DisplayHdrMonitor& Instance();

    /// The last reading; nullopt before the host pushed one or off any screen.
    [[nodiscard]] std::optional<DisplayHdrInfo> Current() const;

    /// Counts the changes of Current() and PresentingHdr(), so callers can compare it each frame
    /// for free.
    [[nodiscard]] u64 Generation() const {
        return generation.load(std::memory_order_acquire);
    }

    /// Stores a reading; returns true, and bumps the generation, when it differs from the last.
    bool Update(const std::optional<DisplayHdrInfo>& info);

    /// Whether the host swapchain currently presents HDR. Set by the presenter whenever it creates
    /// a swapchain; a change bumps the generation.
    void SetPresentingHdr(bool hdr);

    [[nodiscard]] bool PresentingHdr() const {
        return presenting_hdr.load(std::memory_order_acquire);
    }

private:
    mutable std::mutex mutex;
    std::optional<DisplayHdrInfo> current;
    std::atomic<u64> generation{};
    std::atomic<bool> presenting_hdr{};
};

/// HDR output as reported to a guest that asks for the display's HDR status.
struct HdrOutput {
    bool enabled{};
    u16 peak_luminance{};  ///< nits
    u16 reference_white{}; ///< nits, at most peak_luminance
};

/// Combines the HDR settings with the screen state. Off and On decide alone; Auto turns HDR on
/// only while the host reports the screen in HDR. Luminance settings of 0 follow the screen.
HdrOutput ResolveHdrOutput(const std::optional<DisplayHdrInfo>& display, Settings::HdrMode mode,
                           u16 peak_setting, u16 reference_white_setting);

/// What the guest is told: ResolveHdrOutput, but HDR only while the host swapchain really
/// presents HDR, so a game never renders PQ into an SDR swapchain.
HdrOutput ResolveGuestHdrOutput(const std::optional<DisplayHdrInfo>& display,
                                Settings::HdrMode mode, u16 peak_setting,
                                u16 reference_white_setting, bool presenting_hdr);

} // namespace Common
