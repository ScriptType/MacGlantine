// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// The app's config file without a UI toolkit: the emulator's settings (Config) plus the shell's
// (ShellSettings) and the keyboard mapping of the players, in the layout qt-config.ini has
// always had. Keys the shell does not know (left by the Qt app) stay in the file untouched.

#pragma once

#include <string>
#include <vector>

#include "frontend_common/config.h"

class ShellConfig final : public Config {
public:
    explicit ShellConfig(const std::string& config_name = "qt-config",
                         ConfigType config_type = ConfigType::GlobalConfig);
    ~ShellConfig() override;

    void ReloadAllValues() override;
    void SaveAllValues() override;

protected:
    void ReadShellValues();
    void ReadShellPlayerValues(std::size_t player_index);
    void ReadShellControlValues();
    void ReadHidbusValues() override;
    void ReadDebugControlValues() override;
    void ReadPathValues() override;
    void ReadShortcutValues() override;
    void ReadUIValues() override;
    void ReadUIGamelistValues() override;
    void ReadUILayoutValues() override;
    void ReadMultiplayerValues() override;

    void SaveShellValues();
    void SaveShellPlayerValues(std::size_t player_index);
    void SaveShellControlValues();
    void SaveHidbusValues() override;
    void SaveDebugControlValues() override;
    void SavePathValues() override;
    void SaveShortcutValues() override;
    void SaveUIValues() override;
    void SaveUIGamelistValues() override;
    void SaveUILayoutValues() override;
    void SaveMultiplayerValues() override;

    std::vector<Settings::BasicSetting*>& FindRelevantList(Settings::Category category) override;
};
