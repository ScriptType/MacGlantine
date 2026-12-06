// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <optional>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/settings_input.h"
#include "common/string_util.h"
#include "frontend_common/key_codes.h"
#include "frontend_common/shell_config.h"
#include "frontend_common/shell_settings.h"
#include "input_common/main.h"

namespace {

std::string DefaultButton(int index) {
    return InputCommon::GenerateKeyboardParam(KeyCodes::default_buttons[index]);
}

std::string DefaultAnalog(int index) {
    const auto& keys = KeyCodes::default_analogs[index];
    return InputCommon::GenerateAnalogParamFromKeys(keys[0], keys[1], keys[2], keys[3],
                                                    KeyCodes::default_stick_mod[index], 0.5f);
}

std::string DefaultMotion(int index) {
    return InputCommon::GenerateKeyboardParam(KeyCodes::default_motions[index]);
}

/// The recent files are one value, separated by ", " (as the file has always had them).
std::vector<std::string> SplitList(const std::string& joined) {
    std::vector<std::string> items;
    std::size_t begin = 0;
    while (begin <= joined.size()) {
        const std::size_t end = joined.find(", ", begin);
        const std::string item =
            joined.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        if (!item.empty()) {
            items.push_back(item);
        }
        if (end == std::string::npos) {
            break;
        }
        begin = end + 2;
    }
    return items;
}

std::string JoinList(const std::vector<std::string>& items) {
    std::string joined;
    for (const auto& item : items) {
        if (!joined.empty()) {
            joined += ", ";
        }
        joined += item;
    }
    return joined;
}

} // namespace

ShellConfig::ShellConfig(const std::string& config_name, const ConfigType config_type)
    : Config(config_type) {
    Initialize(config_name);
    if (config_type != ConfigType::InputProfile) {
        ReadShellValues();
        SaveShellValues();
    }
}

ShellConfig::~ShellConfig() {
    if (global) {
        ShellConfig::SaveAllValues();
    }
}

void ShellConfig::ReloadAllValues() {
    Reload();
    ReadShellValues();
    SaveShellValues();
}

void ShellConfig::SaveAllValues() {
    // One atomic write per call: the generic values are written together with the shell's.
    {
        write_suppressed = true;
        SCOPE_EXIT {
            write_suppressed = false;
        };
        SaveValues();
    }
    SaveShellValues();
}

void ShellConfig::ReadShellValues() {
    if (global) {
        ReadUIValues();
    }
    ReadShellControlValues();
}

void ShellConfig::ReadShellPlayerValues(const std::size_t player_index) {
    std::string player_prefix;
    if (type != ConfigType::InputProfile) {
        player_prefix.append("player_").append(ToString(player_index)).append("_");
    }

    auto& player = Settings::values.players.GetValue()[player_index];
    if (IsCustomConfig()) {
        const auto profile_name =
            ReadStringSetting(std::string(player_prefix).append("profile_name"));
        if (profile_name.empty()) {
            // Use the global input config
            player = Settings::values.players.GetValue(true)[player_index];
            player.profile_name = "";
            return;
        }
    }

    for (int i = 0; i < Settings::NativeButton::NumButtons; ++i) {
        const std::string default_param = DefaultButton(i);
        auto& button = player.buttons[i];
        button = ReadStringSetting(
            std::string(player_prefix).append(Settings::NativeButton::mapping[i]), default_param);
        if (button.empty()) {
            button = default_param;
        }
    }
    for (int i = 0; i < Settings::NativeAnalog::NumAnalogs; ++i) {
        const std::string default_param = DefaultAnalog(i);
        auto& analog = player.analogs[i];
        analog = ReadStringSetting(
            std::string(player_prefix).append(Settings::NativeAnalog::mapping[i]), default_param);
        if (analog.empty()) {
            analog = default_param;
        }
    }
    for (int i = 0; i < Settings::NativeMotion::NumMotions; ++i) {
        const std::string default_param = DefaultMotion(i);
        auto& motion = player.motions[i];
        motion = ReadStringSetting(
            std::string(player_prefix).append(Settings::NativeMotion::mapping[i]), default_param);
        if (motion.empty()) {
            motion = default_param;
        }
    }
}

// The Ring-Con and the debug pad have no screen in the app; their mappings are neither read nor
// written, so what the file holds for them stays as it is.
void ShellConfig::ReadHidbusValues() {}
void ShellConfig::ReadDebugControlValues() {}

void ShellConfig::ReadShellControlValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Controls));

    Settings::values.players.SetGlobal(!IsCustomConfig());
    for (std::size_t p = 0; p < Settings::values.players.GetValue().size(); ++p) {
        ReadShellPlayerValues(p);
    }

    EndGroup();
}

void ShellConfig::ReadPathValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Paths));

    auto& values = ShellSettings::values;
    values.game_dirs.clear();
    const int gamedirs_size = BeginArray(std::string("gamedirs"));
    for (int i = 0; i < gamedirs_size; ++i) {
        SetArrayIndex(i);
        ShellSettings::GameDir game_dir;
        game_dir.path = ReadStringSetting(std::string("path"));
        game_dir.deep_scan =
            ReadBooleanSetting(std::string("deep_scan"), std::make_optional(false));
        game_dir.expanded = ReadBooleanSetting(std::string("expanded"), std::make_optional(true));
        values.game_dirs.push_back(game_dir);
    }
    EndArray();

    // The installed-content folders are always there (they are not removable in the app).
    if (values.game_dirs.empty()) {
        for (const char* path : {"SDMC", "UserNAND", "SysNAND"}) {
            values.game_dirs.push_back({path, false, true});
        }
    }
    values.recent_files = SplitList(ReadStringSetting(std::string("recentFiles")));

    values.added_games.clear();
    const int added_games_size = BeginArray(std::string("added_games"));
    for (int i = 0; i < added_games_size; ++i) {
        SetArrayIndex(i);
        const std::string path = ReadStringSetting(std::string("path"));
        if (!path.empty()) {
            values.added_games.push_back(path);
        }
    }
    EndArray();
    values.added_games_seeded =
        ReadBooleanSetting(std::string("added_games_seeded"), std::make_optional(false));

    Settings::values.external_content_dirs.clear();
    const int external_dirs_size = BeginArray(std::string("external_content_dirs"));
    for (int i = 0; i < external_dirs_size; ++i) {
        SetArrayIndex(i);
        std::string dir_path = ReadStringSetting(std::string("path"));
        if (!dir_path.empty()) {
            Settings::values.external_content_dirs.push_back(dir_path);
        }
    }
    EndArray();

    ReadCategory(Settings::Category::Paths);

    EndGroup();
}

void ShellConfig::ReadShortcutValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Shortcuts));

    ShellSettings::values.hotkeys.clear();
    for (const auto& hotkey : ShellSettings::default_hotkeys) {
        BeginGroup(hotkey.group);
        BeginGroup(hotkey.name);
        ShellSettings::values.hotkeys.push_back(
            {hotkey.name, hotkey.group,
             ReadStringSetting(std::string("Controller_KeySeq"), hotkey.controller_keyseq),
             ReadBooleanSetting(std::string("Repeat"), std::optional(hotkey.repeat))});
        EndGroup(); // name
        EndGroup(); // group
    }

    EndGroup();
}

void ShellConfig::ReadUIValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Ui));

    ReadUIGamelistValues();
    ReadPathValues();
    ReadScreenshotValues();
    ReadShortcutValues();

    ReadCategory(Settings::Category::Ui);
    ReadCategory(Settings::Category::UiGeneral);

    EndGroup();
}

void ShellConfig::ReadUIGamelistValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::UiGameList));

    ReadCategory(Settings::Category::UiGameList);

    ShellSettings::values.favorited_ids.clear();
    const int favorites_size = BeginArray("favorites");
    for (int i = 0; i < favorites_size; i++) {
        SetArrayIndex(i);
        ShellSettings::values.favorited_ids.push_back(
            ReadUnsignedIntegerSetting(std::string("program_id")));
    }
    EndArray();

    EndGroup();
}

// Window layout is AppKit's (frame autosave); rooms are not part of the app.
void ShellConfig::ReadUILayoutValues() {}
void ShellConfig::ReadMultiplayerValues() {}

void ShellConfig::SaveShellValues() {
    if (global) {
        LOG_DEBUG(Config, "Saving global shell configuration values");
        SaveUIValues();
    }
    SaveShellControlValues();

    WriteToIni();
}

void ShellConfig::SaveShellPlayerValues(const std::size_t player_index) {
    std::string player_prefix;
    if (type != ConfigType::InputProfile) {
        player_prefix = std::string("player_").append(ToString(player_index)).append("_");
    }

    const auto& player = Settings::values.players.GetValue()[player_index];
    if (IsCustomConfig() && player.profile_name.empty()) {
        // No custom profile selected
        return;
    }

    for (int i = 0; i < Settings::NativeButton::NumButtons; ++i) {
        WriteStringSetting(std::string(player_prefix).append(Settings::NativeButton::mapping[i]),
                           player.buttons[i], std::make_optional(DefaultButton(i)));
    }
    for (int i = 0; i < Settings::NativeAnalog::NumAnalogs; ++i) {
        WriteStringSetting(std::string(player_prefix).append(Settings::NativeAnalog::mapping[i]),
                           player.analogs[i], std::make_optional(DefaultAnalog(i)));
    }
    for (int i = 0; i < Settings::NativeMotion::NumMotions; ++i) {
        WriteStringSetting(std::string(player_prefix).append(Settings::NativeMotion::mapping[i]),
                           player.motions[i], std::make_optional(DefaultMotion(i)));
    }
}

void ShellConfig::SaveHidbusValues() {}
void ShellConfig::SaveDebugControlValues() {}

void ShellConfig::SaveShellControlValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Controls));

    Settings::values.players.SetGlobal(!IsCustomConfig());
    for (std::size_t p = 0; p < Settings::values.players.GetValue().size(); ++p) {
        SaveShellPlayerValues(p);
    }

    EndGroup();
}

void ShellConfig::SavePathValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Paths));

    WriteCategory(Settings::Category::Paths);

    const auto& values = ShellSettings::values;
    BeginArray(std::string("gamedirs"));
    for (int i = 0; i < static_cast<int>(values.game_dirs.size()); ++i) {
        SetArrayIndex(i);
        const auto& game_dir = values.game_dirs[static_cast<std::size_t>(i)];
        WriteStringSetting(std::string("path"), game_dir.path);
        WriteBooleanSetting(std::string("deep_scan"), game_dir.deep_scan,
                            std::make_optional(false));
        WriteBooleanSetting(std::string("expanded"), game_dir.expanded, std::make_optional(true));
    }
    EndArray();

    WriteStringSetting(std::string("recentFiles"), JoinList(values.recent_files));

    BeginArray(std::string("added_games"));
    for (int i = 0; i < static_cast<int>(values.added_games.size()); ++i) {
        SetArrayIndex(i);
        WriteStringSetting(std::string("path"), values.added_games[static_cast<std::size_t>(i)]);
    }
    EndArray();
    WriteBooleanSetting(std::string("added_games_seeded"), values.added_games_seeded,
                        std::make_optional(false));

    BeginArray(std::string("external_content_dirs"));
    for (int i = 0; i < static_cast<int>(Settings::values.external_content_dirs.size()); ++i) {
        SetArrayIndex(i);
        WriteStringSetting(std::string("path"),
                           Settings::values.external_content_dirs[static_cast<std::size_t>(i)]);
    }
    EndArray();

    EndGroup();
}

void ShellConfig::SaveShortcutValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Shortcuts));

    for (const auto& hotkey : ShellSettings::values.hotkeys) {
        const auto found = std::ranges::find_if(ShellSettings::default_hotkeys, [&](const auto& known) {
            return known.name == hotkey.name && known.group == hotkey.group;
        });
        if (found == ShellSettings::default_hotkeys.end()) {
            continue;
        }
        BeginGroup(hotkey.group);
        BeginGroup(hotkey.name);
        WriteStringSetting(std::string("Controller_KeySeq"), hotkey.controller_keyseq,
                           std::make_optional(found->controller_keyseq));
        WriteBooleanSetting(std::string("Repeat"), hotkey.repeat,
                            std::make_optional(found->repeat));
        EndGroup(); // name
        EndGroup(); // group
    }

    EndGroup();
}

void ShellConfig::SaveUIValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::Ui));

    WriteCategory(Settings::Category::Ui);
    WriteCategory(Settings::Category::UiGeneral);

    SaveUIGamelistValues();
    SavePathValues();
    SaveScreenshotValues();
    SaveShortcutValues();

    EndGroup();
}

void ShellConfig::SaveUIGamelistValues() {
    BeginGroup(Settings::TranslateCategory(Settings::Category::UiGameList));

    WriteCategory(Settings::Category::UiGameList);

    BeginArray(std::string("favorites"));
    for (int i = 0; i < static_cast<int>(ShellSettings::values.favorited_ids.size()); i++) {
        SetArrayIndex(i);
        WriteIntegerSetting(std::string("program_id"),
                            ShellSettings::values.favorited_ids[static_cast<std::size_t>(i)]);
    }
    EndArray(); // favorites

    EndGroup();
}

void ShellConfig::SaveUILayoutValues() {}
void ShellConfig::SaveMultiplayerValues() {}

std::vector<Settings::BasicSetting*>& ShellConfig::FindRelevantList(Settings::Category category) {
    auto& list = Settings::values.linkage.by_category[category];
    if (!list.empty()) {
        return list;
    }
    return ShellSettings::values.linkage.by_category[category];
}
