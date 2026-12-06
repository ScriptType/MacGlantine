// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <fmt/format.h>

#include "frontend_common/key_codes.h"

namespace KeyCodes {

namespace {

// macOS virtual key codes (Carbon HIToolbox/Events.h, kVK_*) of the keys that are not named by
// the character they type.
struct Special {
    unsigned short virtual_key;
    int code;
    const char* name;
};

constexpr Special specials[] = {
    {0x24, Return, "Return"},
    {0x30, Tab, "Tab"},
    {0x31, Space, "Space"},
    {0x33, Backspace, "Delete"},
    {0x35, Escape, "Esc"},
    {0x37, Command, "Command"},
    {0x36, Command, "Command"},
    {0x38, Shift, "Shift"},
    {0x3C, Shift, "Shift"},
    {0x39, CapsLock, "Caps Lock"},
    {0x3A, Option, "Option"},
    {0x3D, Option, "Option"},
    {0x3B, Control, "Control"},
    {0x3E, Control, "Control"},
    {0x4C, Enter, "Enter"},
    {0x72, Insert, "Help"},
    {0x73, Home, "Home"},
    {0x74, PageUp, "Page Up"},
    {0x75, ForwardDelete, "Forward Delete"},
    {0x77, End, "End"},
    {0x79, PageDown, "Page Down"},
    {0x7B, Left, "Left Arrow"},
    {0x7C, Right, "Right Arrow"},
    {0x7D, Down, "Down Arrow"},
    {0x7E, Up, "Up Arrow"},
    {0x7A, F1 + 0, "F1"},
    {0x78, F1 + 1, "F2"},
    {0x63, F1 + 2, "F3"},
    {0x76, F1 + 3, "F4"},
    {0x60, F1 + 4, "F5"},
    {0x61, F1 + 5, "F6"},
    {0x62, F1 + 6, "F7"},
    {0x64, F1 + 7, "F8"},
    {0x65, F1 + 8, "F9"},
    {0x6D, F1 + 9, "F10"},
    {0x67, F1 + 10, "F11"},
    {0x6F, F1 + 11, "F12"},
    {0x69, F1 + 12, "F13"},
    {0x6B, F1 + 13, "F14"},
    {0x71, F1 + 14, "F15"},
    {0x6A, F1 + 15, "F16"},
    {0x40, F1 + 16, "F17"},
    {0x4F, F1 + 17, "F18"},
    {0x50, F1 + 18, "F19"},
    {0x5A, F1 + 19, "F20"},
};

} // namespace

int FromMacKey(unsigned short virtual_key, char16_t character) {
    for (const Special& key : specials) {
        if (key.virtual_key == virtual_key) {
            return key.code;
        }
    }
    if (character >= 'a' && character <= 'z') {
        return character - 'a' + 'A';
    }
    // Latin-1 letters: the upper-case form (the multiplication sign's lower-case twin is the
    // division sign, which is no letter; sharp s and y-diaeresis have no upper-case form there).
    if (character >= 0xE0 && character <= 0xFE && character != 0xF7) {
        return character - 0x20;
    }
    if (character > 0x20 && character != 0x7F && character < 0xF700) {
        return character; // Below AppKit's function-key range
    }
    return 0;
}

std::string Name(int code) {
    for (const Special& key : specials) {
        if (key.code == code) {
            return key.name;
        }
    }
    if (code > 0x20 && code < 0x7F) {
        return std::string(1, static_cast<char>(code));
    }
    if (code >= 0xA0 && code <= 0xFF) {
        // Latin-1 as UTF-8.
        return {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 0x3F))};
    }
    return code == 0 ? std::string{} : fmt::format("Key {:X}", code);
}

const std::array<int, Settings::NativeButton::NumButtons> default_buttons = {
    'C',  'X', 'V',  'Z', 'F', 'G', 'Q', 'E', 'R', 'T', 'M',
    'N',  Left, Up, Right, Down, 'Q', 'E', 0,   0,   'Q', 'E',
};

const std::array<std::array<int, 4>, Settings::NativeAnalog::NumAnalogs> default_analogs{{
    {'W', 'S', 'A', 'D'},
    {'I', 'K', 'J', 'L'},
}};

const std::array<int, 2> default_stick_mod = {Shift, 0};

const std::array<int, Settings::NativeMotion::NumMotions> default_motions = {'7', '8'};

} // namespace KeyCodes
