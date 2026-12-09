// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2016 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Settings of the app around the emulator (the shell): what its windows do, the HUD, the game
// folders, the added games, favourites, recent files and controller hotkeys. No UI toolkit.
// The keys and sections are those the config file (qt-config.ini) has always used for them, so
// the file is the same whichever host app writes it.

#pragma once

#include <array>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "common/settings.h"
#include "common/settings_enums.h"

namespace ShellSettings {

using Settings::Category;
using Settings::ConfirmStop;
using Settings::Setting;
using Settings::SwitchableSetting;

struct GameDir {
    std::string path;
    bool deep_scan = false;
    bool expanded = true; ///< Kept for the file's sake (the tree view that used it is gone)

    bool operator==(const GameDir& rhs) const {
        return path == rhs.path;
    }
};

/// A controller hotkey: a set of buttons held together on player 1's controller.
struct Hotkey {
    std::string name;
    std::string group;
    std::string controller_keyseq; ///< "Home+Plus"; "" = none
    bool repeat = false;           ///< Fires again while held (volume)
};

struct Values {
    Settings::Linkage linkage{1000};

    Setting<bool> fullscreen{linkage, false, "fullscreen", Category::Ui};
    Setting<bool> keep_library_open{linkage, false, "keepLibraryOpen", Category::Ui};
    Setting<bool> show_developer_features{linkage, false, "showDeveloperFeatures", Category::Ui};
    Setting<bool> show_game_bar{linkage, true, "showGameBar", Category::Ui};
    Setting<bool> auto_hide_interface{linkage, true, "autoHideInterface", Category::Ui};
    Setting<Settings::GameBarPosition> game_bar_position{linkage, Settings::GameBarPosition::Top,
                                                         "gameBarPosition", Category::Ui};
    // HUD over the game (performance, shader activity, notices): what each piece shows and where.
    Setting<Settings::HudPerformance> hud_performance{linkage, Settings::HudPerformance::Off,
                                                      "hudPerformance", Category::Ui};
    Setting<Settings::HudPosition> hud_performance_position{
        linkage, Settings::HudPosition::TopLeft, "hudPerformancePosition", Category::Ui};
    Setting<Settings::HudShaders> hud_shaders{linkage, Settings::HudShaders::Pill, "hudShaders",
                                              Category::Ui};
    Setting<Settings::HudPosition> hud_shaders_position{
        linkage, Settings::HudPosition::BottomRight, "hudShadersPosition", Category::Ui};
    Setting<bool> hud_notices{linkage, true, "hudNotices", Category::Ui};
    Setting<Settings::HudPosition> hud_notices_position{linkage, Settings::HudPosition::Bottom,
                                                        "hudNoticesPosition", Category::Ui};
    Setting<Settings::HudSize> hud_size{linkage, Settings::HudSize::Medium, "hudSize",
                                        Category::Ui};

    SwitchableSetting<ConfirmStop> confirm_before_stopping{linkage,
                                                           ConfirmStop::Ask_Always,
                                                           "confirmStop",
                                                           Category::UiGeneral,
                                                           Settings::Specialization::Default,
                                                           true,
                                                           true};
    Setting<bool> pause_when_in_background{linkage,
                                           false,
                                           "pauseWhenInBackground",
                                           Category::UiGeneral,
                                           Settings::Specialization::Default,
                                           true,
                                           true};
    Setting<bool> mute_when_in_background{linkage,
                                          false,
                                          "muteWhenInBackground",
                                          Category::UiAudio,
                                          Settings::Specialization::Default,
                                          true,
                                          true};
    Setting<bool> hide_mouse{
        linkage, true, "hideInactiveMouse", Category::UiGeneral, Settings::Specialization::Default,
        true,    true};
    // Auto-pause: Mac sleep, display sleep, screen saver, screen lock, user switch; controller
    // disconnect while a game runs.
    Setting<bool> pause_on_sleep{linkage, true, "pauseOnSleep", Category::UiGeneral};
    Setting<bool> pause_on_controller_loss{linkage, true, "pauseOnControllerLoss",
                                           Category::UiGeneral};
    // A newly connected controller takes the next free player; its layout is kept per controller.
    Setting<bool> auto_seat{linkage, true, "autoSeat", Category::Ui};
    Setting<bool> select_user_on_boot{linkage,
                                      false,
                                      "select_user_on_boot",
                                      Category::UiGeneral,
                                      Settings::Specialization::Default,
                                      true,
                                      true};

    // Screenshots
    Setting<bool> enable_screenshot_save_as{linkage, true, "enable_screenshot_save_as",
                                            Category::Screenshots};
    Setting<u32> screenshot_height{linkage, 0, "screenshot_height", Category::Screenshots};

    // Library
    Setting<bool> cache_game_list{linkage, true, "cache_game_list", Category::UiGameList};
    // Save history (a copy of the save at each clean stop) and its last-frame pictures.
    Setting<bool> save_history{linkage, true, "saveHistory", Category::Ui};
    Setting<bool> save_history_pictures{linkage, true, "saveHistoryPictures", Category::Ui};
    Setting<bool> spotlight{linkage, true, "spotlight", Category::Ui};

    std::vector<GameDir> game_dirs;
    /// Games added one by one (files, or the game folder of a loose dump), beside game_dirs.
    std::vector<std::string> added_games;
    bool added_games_seeded = false; ///< added_games was seeded from recent_files once
    std::vector<std::string> recent_files;
    std::vector<u64> favorited_ids;
    std::vector<Hotkey> hotkeys;

    /// The startup check found no usable graphics driver: no game is started.
    bool has_broken_vulkan = false;
};

extern Values values;

/// The controller hotkeys the app has, with the chords they start with.
extern const std::array<Hotkey, 18> default_hotkeys;

/// Width of a screenshot of `height` at the given aspect ratio.
u32 CalculateWidth(u32 height, Settings::AspectRatio ratio);

} // namespace ShellSettings
