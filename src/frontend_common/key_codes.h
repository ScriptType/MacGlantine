// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Keyboard key codes as the settings store them ("engine:keyboard,code:<n>").
//
// The numbering is the one the settings files have always used: a printable key is the upper-case
// character it types on the current keyboard layout (Latin-1), every other key has a number at or
// above 0x01000000. Existing mappings keep their meaning; nothing else depends on the numbers.
// Command is `Command` and the Control key is `Control` below; in that numbering they are the
// values 0x01000021 and 0x01000022.

#pragma once

#include <array>
#include <string>

#include "common/settings_input.h"

namespace KeyCodes {

enum : int {
    Escape = 0x01000000,
    Tab = 0x01000001,
    Backspace = 0x01000003,
    Return = 0x01000004,
    Enter = 0x01000005, ///< Keypad Enter
    Insert = 0x01000006,
    ForwardDelete = 0x01000007,
    Home = 0x01000010,
    End = 0x01000011,
    Left = 0x01000012,
    Up = 0x01000013,
    Right = 0x01000014,
    Down = 0x01000015,
    PageUp = 0x01000016,
    PageDown = 0x01000017,
    Shift = 0x01000020,
    Command = 0x01000021,
    Control = 0x01000022,
    Option = 0x01000023,
    CapsLock = 0x01000024,
    F1 = 0x01000030, ///< F1-F20 are consecutive
    Space = 0x20,
};

/// The code of a key press. `virtual_key` is the macOS virtual key code (NSEvent.keyCode),
/// `character` the first UTF-16 unit of the characters it types without Command, Control and
/// Option (NSEvent.charactersIgnoringModifiers; 0 when there is none). 0: the key has no code.
int FromMacKey(unsigned short virtual_key, char16_t character);

/// The key's name for the user ("C", "Left Arrow", "Shift"); "" for a code without one.
std::string Name(int code);

/// The keyboard mapping a player starts with (buttons, the four directions of both sticks, the
/// sticks' modifier keys, motion).
extern const std::array<int, Settings::NativeButton::NumButtons> default_buttons;
extern const std::array<std::array<int, 4>, Settings::NativeAnalog::NumAnalogs> default_analogs;
extern const std::array<int, 2> default_stick_mod;
extern const std::array<int, Settings::NativeMotion::NumMotions> default_motions;

} // namespace KeyCodes
