// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <sstream>

#include "common/settings_input.h"
#include "frontend_common/controller_hotkeys.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"

namespace FrontendCommon {

ControllerHotkeys::ControllerHotkeys(Core::HID::HIDCore& hid_, Handler handler_)
    : hid{hid_}, handler{std::move(handler_)} {
    const Core::HID::ControllerUpdateCallback callback{
        .on_change = [this](Core::HID::ControllerTriggerType type) { Changed(type); },
        .is_npad_service = false,
    };
    for (const auto id : {Core::HID::NpadIdType::Player1, Core::HID::NpadIdType::Handheld}) {
        auto* controller = hid.GetEmulatedController(id);
        callbacks.emplace_back(controller, controller->SetCallback(callback));
    }
}

ControllerHotkeys::~ControllerHotkeys() {
    // DeleteCallback waits for a callback that is running.
    for (const auto& [controller, key] : callbacks) {
        controller->DeleteCallback(key);
    }
}

void ControllerHotkeys::Set(const std::vector<std::pair<std::string, std::string>>& hotkeys) {
    std::vector<Entry> next;
    for (const auto& [name, chord] : hotkeys) {
        Entry entry;
        entry.name = name;
        std::istringstream buttons{chord};
        std::string button;
        while (std::getline(buttons, button, '+')) {
            if (button == "A") {
                entry.npad.a.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::A;
            } else if (button == "B") {
                entry.npad.b.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::B;
            } else if (button == "X") {
                entry.npad.x.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::X;
            } else if (button == "Y") {
                entry.npad.y.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::Y;
            } else if (button == "L") {
                entry.npad.l.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::L;
            } else if (button == "R") {
                entry.npad.r.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::R;
            } else if (button == "ZL") {
                entry.npad.zl.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::ZL;
            } else if (button == "ZR") {
                entry.npad.zr.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::ZR;
            } else if (button == "Dpad_Left") {
                entry.npad.left.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::DLeft;
            } else if (button == "Dpad_Right") {
                entry.npad.right.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::DRight;
            } else if (button == "Dpad_Up") {
                entry.npad.up.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::DUp;
            } else if (button == "Dpad_Down") {
                entry.npad.down.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::DDown;
            } else if (button == "Left_Stick") {
                entry.npad.stick_l.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::LStick;
            } else if (button == "Right_Stick") {
                entry.npad.stick_r.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::RStick;
            } else if (button == "Minus") {
                entry.npad.minus.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::Minus;
            } else if (button == "Plus") {
                entry.npad.plus.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::Plus;
            } else if (button == "Home") {
                entry.home.home.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::Home;
            } else if (button == "Screenshot") {
                entry.capture.capture.Assign(1);
                entry.buttons |= 1U << Settings::NativeButton::Screenshot;
            }
        }
        next.push_back(std::move(entry));
    }
    std::scoped_lock lock{mutex};
    entries = std::move(next);
}

void ControllerHotkeys::SetWhileTaken(std::string name, std::function<bool()> allowed) {
    std::scoped_lock lock{mutex};
    while_taken = std::move(name);
    while_taken_allowed = std::move(allowed);
}

void ControllerHotkeys::Changed(Core::HID::ControllerTriggerType type) {
    if (type != Core::HID::ControllerTriggerType::Button) {
        return;
    }
    // Whichever of the two changed, the seat's own buttons count (the latch keeps a change of
    // the other one from firing again).
    const Core::HID::EmulatedController* controller = hid.GetPlayerOneSeat();
    if (controller->IsConfiguring()) {
        // The pads are taken: the state the game reads is neutral. The one hotkey that may
        // fire is matched on the buttons as they are.
        bool fire = false;
        bool allowed = false;
        std::string name;
        {
            std::scoped_lock lock{mutex};
            allowed = !while_taken.empty() && while_taken_allowed && while_taken_allowed();
            u32 down = 0;
            const auto values = controller->GetButtonsValues();
            for (std::size_t i = 0; i < values.size(); ++i) {
                down |= values[i].value ? 1U << i : 0U;
            }
            // Every latch follows the buttons (one let go while taken re-arms), only the one
            // hotkey fires.
            for (Entry& entry : entries) {
                if (entry.buttons == 0) {
                    continue;
                }
                const bool held = (down & entry.buttons) == entry.buttons;
                if (entry.name == while_taken) {
                    fire = held && !entry.active;
                    name = entry.name;
                }
                entry.active = held;
            }
        }
        if (fire && allowed) {
            handler(name, true);
        }
        return;
    }
    const auto npad = controller->GetNpadButtons().raw;
    const u64 capture = controller->GetCaptureButtons().raw;
    const u64 home = controller->GetHomeButtons().raw;
    std::vector<std::string> fired;
    {
        std::scoped_lock lock{mutex};
        for (Entry& entry : entries) {
            if (entry.npad.raw == Core::HID::NpadButton::None && entry.capture.raw == 0 &&
                entry.home.raw == 0) {
                continue;
            }
            const bool held = (npad & entry.npad.raw) == entry.npad.raw &&
                              (capture & entry.capture.raw) == entry.capture.raw &&
                              (home & entry.home.raw) == entry.home.raw;
            // Latched: it fires once and again only after its buttons came up (other buttons
            // pressed or let go meanwhile do not re-arm it).
            if (held && !entry.active) {
                fired.push_back(entry.name);
            }
            entry.active = held;
        }
    }
    for (const auto& name : fired) {
        handler(name, false);
    }
}

} // namespace FrontendCommon
