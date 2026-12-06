// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2016 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "frontend_common/shell_settings.h"

namespace ShellSettings {

Values values;

// The names and the group are the config file's (they were the Qt app's); what the user reads
// is the shell's own wording (Settings > Shortcuts).
const std::array<Hotkey, 18> default_hotkeys{{
    {"Audio Mute/Unmute", "Main Window", "Home+Dpad_Right", false},
    {"Audio Volume Down", "Main Window", "Home+Dpad_Down", true},
    {"Audio Volume Up", "Main Window", "Home+Dpad_Up", true},
    {"Capture Screenshot", "Main Window", "Screenshot", false},
    {"Change Adapting Filter", "Main Window", "Home+L", false},
    {"Change Docked Mode", "Main Window", "Home+X", false},
    {"Change GPU Mode", "Main Window", "Home+R", false},
    {"Continue/Pause Emulation", "Main Window", "Home+Plus", false},
    {"Exit Glantine", "Main Window", "Home+Minus", false},
    {"Fullscreen", "Main Window", "Home+B", false},
    {"Game Bar", "Main Window", "Left_Stick+Right_Stick", false},
    {"Load/Remove Amiibo", "Main Window", "Home+A", false},
    {"Restart Emulation", "Main Window", "R+Plus+Minus", false},
    {"Stop Emulation", "Main Window", "L+Plus+Minus", false},
    {"Toggle Framerate Limit", "Main Window", "Home+Y", false},
    {"Toggle Turbo Speed", "Main Window", "", false},
    {"Toggle Slow Speed", "Main Window", "", false},
    {"Toggle Mouse Panning", "Main Window", "", false},
}};

u32 CalculateWidth(u32 height, Settings::AspectRatio ratio) {
    switch (ratio) {
    case Settings::AspectRatio::R4_3:
        return height * 4 / 3;
    case Settings::AspectRatio::R21_9:
        return height * 21 / 9;
    case Settings::AspectRatio::R16_10:
        return height * 16 / 10;
    case Settings::AspectRatio::R16_9:
    case Settings::AspectRatio::Stretch:
        break;
    }
    return height * 16 / 9;
}

} // namespace ShellSettings
