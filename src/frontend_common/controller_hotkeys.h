// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Controller hotkeys: sets of buttons held together on one emulated controller ("Home+Plus").
// The matching is that of the earlier Qt ControllerShortcut, one object for all hotkeys.

#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "hid_core/hid_types.h"

namespace Core::HID {
class EmulatedController;
class HIDCore;
enum class ControllerTriggerType;
} // namespace Core::HID

namespace FrontendCommon {

class ControllerHotkeys {
public:
    /// Called on the input thread with the hotkey's name each time its chord is completed.
    /// `taken`: the pads were in configuration mode (see SetWhileTaken).
    using Handler = std::function<void(const std::string& name, bool taken)>;

    /// Listens to player 1's seat (HIDCore::GetPlayerOneSeat: the handheld controller while it
    /// is connected, else Player 1).
    ControllerHotkeys(Core::HID::HIDCore& hid, Handler handler);
    ~ControllerHotkeys();

    /// Replaces the hotkeys (name, chord). A chord is button names joined by "+": A, B, X, Y, L,
    /// R, ZL, ZR, Dpad_Left, Dpad_Right, Dpad_Up, Dpad_Down, Left_Stick, Right_Stick, Minus,
    /// Plus, Home, Screenshot. "" = none.
    void Set(const std::vector<std::pair<std::string, std::string>>& hotkeys);

    /// While the pads are in configuration mode (the app steers something with them, the game
    /// reads neutral pads) no hotkey fires, except `name` while `allowed` (called on the input
    /// thread) says so: the chord that paused the game also resumes it from the pause card.
    void SetWhileTaken(std::string name, std::function<bool()> allowed);

private:
    struct Entry {
        std::string name;
        Core::HID::CaptureButtonState capture{};
        Core::HID::HomeButtonState home{};
        Core::HID::NpadButtonState npad{};
        u32 buttons{}; ///< The same chord as bits of Settings::NativeButton
        bool active{};
    };

    void Changed(Core::HID::ControllerTriggerType type);

    Core::HID::HIDCore& hid;
    Handler handler;
    /// Callbacks on Player 1 and on the handheld controller.
    std::vector<std::pair<Core::HID::EmulatedController*, int>> callbacks;
    std::mutex mutex;
    std::vector<Entry> entries;
    std::string while_taken;
    std::function<bool()> while_taken_allowed;
};

} // namespace FrontendCommon
