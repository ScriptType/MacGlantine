// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import Observation

/// The shell's own settings, stored as UISettings rows of the switch registry (qt-config.ini),
/// read and written through the settings bridge like every other setting.
@MainActor @Observable
final class Preferences {
    static let keepLibraryOpenId = "ui.keep_library_open"
    static let showDeveloperFeaturesId = "ui.show_developer_features"

    private(set) var keepLibraryOpen = false
    private(set) var showDeveloperFeatures = false
    /// Game window (General > Game window): the game bar on pointer moves, its auto-hide, and
    /// macOS full screen at game start.
    private(set) var showGameBar = true
    private(set) var autoHideInterface = true
    private(set) var launchFullScreen = false

    func refresh() {
        keepLibraryOpen = SettingsBridge.bool(Self.keepLibraryOpenId)
        showDeveloperFeatures = SettingsBridge.bool(Self.showDeveloperFeaturesId)
        showGameBar = SettingsBridge.bool("ui.show_game_bar")
        autoHideInterface = SettingsBridge.bool("ui.auto_hide_interface")
        launchFullScreen = SettingsBridge.bool("ui.fullscreen")
    }

    func setKeepLibraryOpen(_ on: Bool) {
        SettingsBridge.change(Self.keepLibraryOpenId, on ? "true" : "false")
    }

    func setShowDeveloperFeatures(_ on: Bool) {
        SettingsBridge.change(Self.showDeveloperFeaturesId, on ? "true" : "false")
    }
}
