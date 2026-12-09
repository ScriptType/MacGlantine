// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// What the Settings window tells a user about a row beyond its one-sentence description (which
// comes from the switch registry): when one would change it, what it costs, and which qualities
// it moves. Keyed by registry id; rows without an entry show their description only.

import SwiftUI

/// A quality a setting moves, and in which direction when it is turned up / on.
struct Impact: Hashable {
    enum Kind: String {
        case speed = "Speed"
        case sharpness = "Sharpness"
        case smoothness = "Smoothness"
        case accuracy = "Accuracy"
        case latency = "Response"
        case compatibility = "Compatibility"
    }

    var kind: Kind
    /// true: turning the setting up improves it.
    var up: Bool

    static let faster = Impact(kind: .speed, up: true)
    static let slower = Impact(kind: .speed, up: false)
    static let sharper = Impact(kind: .sharpness, up: true)
    static let smoother = Impact(kind: .smoothness, up: true)
    static let accurate = Impact(kind: .accuracy, up: true)
    static let lessAccurate = Impact(kind: .accuracy, up: false)
    static let responsive = Impact(kind: .latency, up: true)
    static let lessResponsive = Impact(kind: .latency, up: false)

    var symbol: String {
        switch kind {
        case .speed: "gauge.with.needle"
        case .sharpness: "sparkle.magnifyingglass"
        case .smoothness: "wind"
        case .accuracy: "checkmark.seal"
        case .latency: "bolt"
        case .compatibility: "puzzlepiece"
        }
    }
}

struct SettingGuide {
    /// "Change it when …"
    var when: String
    /// "Trade-off: …" ("" = none worth naming)
    var tradeoff = ""
    var impacts: [Impact] = []
}

/// One user-facing setting that stands for several registry rows (the rows themselves stay in
/// Advanced). A choice names the value of each member; nil puts that member back to its default.
struct CombinedSetting: Identifiable {
    struct Choice: Identifiable {
        var id: String
        var label: String
        var values: [String: String?]
    }

    var id: String
    var label: String
    var description: String
    var pane: SettingsPane
    var section: String
    /// The console whose view lists it.
    var console: GameConsole
    var members: [String]
    var choices: [Choice]
    /// What the first choice (the shipped behaviour) means, shown under the control while it is chosen.
    var automaticNote: String
    var guide: SettingGuide

    func matches(_ query: String) -> Bool {
        label.localizedCaseInsensitiveContains(query) || description.localizedCaseInsensitiveContains(query)
    }
}

/// The console a game is for. Settings shows one console's view at a time (Switch 2 first: it
/// is what the app is built for), because a few rows mean something else, or nothing, on the
/// other console.
enum GameConsole: String, CaseIterable, Identifiable {
    case switch2, switch1

    var id: String { rawValue }
    var name: String { self == .switch2 ? "Switch 2" : "Switch 1" }
}

/// What a row is on one console when it is not simply the same setting on both.
struct ConsoleRule {
    /// The row only acts on this console's games: it is listed in that view alone.
    var only: GameConsole?
    /// On this console the emulator uses a value of its own, whatever is chosen. The view states
    /// that value and the reason as plain text: nothing to choose, nothing to reset. Checked
    /// against the code, see design.md §15.
    var fixed: [GameConsole: (value: String, note: String)] = [:]
    /// On this console the values are multiples of whatever the game renders, so the pixel
    /// sizes in brackets ("1X (720p/1080p)") are left out of the value names.
    var plainValues: GameConsole?
}

enum SettingsGuide {
    static func guide(_ id: String) -> SettingGuide? { table[id] }

    static func rule(_ id: String) -> ConsoleRule? { consoleRules[id] }

    /// The row is listed in this console's view.
    static func listed(_ id: String, on console: GameConsole) -> Bool {
        guard let only = consoleRules[id]?.only else { return true }
        return only == console
    }

    /// Readers in the code decide these (core/core.cpp, vk_pipeline_cache.cpp, vk_texture_cache.cpp,
    /// hle/service/service.cpp, vi/conductor.cpp).
    private static let consoleRules: [String: ConsoleRule] = [
        "async_shader_building": ConsoleRule(only: .switch2),
        "EDEN_NS2_FULL_TEXTURES": ConsoleRule(only: .switch2),
        "EDEN_NX2_KEEP_ASTC": ConsoleRule(only: .switch2),
        "EDEN_NX2_PACE_SLEEP": ConsoleRule(only: .switch2),
        "use_video_framerate": ConsoleRule(only: .switch1),
        // core/core.cpp:398: the 12 GiB layout is forced for Switch 2 programs (it is the console's).
        "memory_layout_mode": ConsoleRule(fixed: [.switch2: (
            "12 GB", "Switch 2 games always get the console's 12 GB.")]),
        // core/core_timing.cpp:237: Boost and Overclock do not scale the Switch 2 counter.
        "cpu_clock": ConsoleRule(fixed: [.switch2: (
            "Normal", "Switch 2 games always run on the console's own clock.")]),
        // core/hle/service/service.cpp:72
        "use_auto_stub": ConsoleRule(fixed: [.switch2: ("On", "Always on for Switch 2 games.")]),
        // nx2_gsv.h:2120: the Switch 2 picture is scaled from what the game renders.
        "resolution_setup": ConsoleRule(plainValues: .switch2),
    ]

    /// Rows that a combined setting stands for: listed on their own only with developer features.
    static let combinedMembers: Set<String> = Set(combined.flatMap(\.members))

    /// Building shaders in the background is two switches in the emulator, one per rendering
    /// path, with different defaults. Each console's view has it as one plain On/Off.
    static let combined: [CombinedSetting] = [
        CombinedSetting(
            id: "shaders_in_background", label: "Build shaders in the background",
            description: "While a new shader is built the game keeps running and the object it belongs to appears a moment later, instead of the whole game waiting.",
            pane: .graphics, section: "Shaders", console: .switch2,
            members: ["async_shader_building"],
            // The one place where the user's choice becomes switch values. Kept thin on purpose: the
            // compile order and skip rules are being reworked, and their switches go in here.
            // "On" is what ships (decided 2026-12-04): Switch 2 games skip, and nothing else is
            // turned on with it. A choice that adds the skip for Switch 1 games needs a switch of
            // its own first: use_asynchronous_shaders also starts the translation threads for
            // Switch 2 pipelines (vk_pipeline_cache.cpp), which this setting must not touch.
            choices: [
                .init(id: "on", label: "On", values: ["async_shader_building": nil]),
                .init(id: "off", label: "Off", values: ["async_shader_building": "false"]),
            ],
            automaticNote: "",
            guide: SettingGuide(
                when: "Choose Off when objects that appear a moment late bother you more than a short freeze.",
                tradeoff: "With it on, an object can pop in a moment late the first time it is drawn. The second time it is there at once.",
                impacts: [.smoother, .lessAccurate])),
        CombinedSetting(
            id: "shaders_in_background_switch1", label: "Build shaders in the background",
            description: "While a new shader is built the game keeps running and the object it belongs to appears a moment later, instead of the whole game waiting.",
            pane: .graphics, section: "Shaders", console: .switch1,
            members: ["use_asynchronous_shaders"],
            // The Switch 1 path's switch (draw skipping). The shader translation threads of Switch 2
            // games have a switch of their own, EDEN_NX2_ASYNC_TRANSLATION (developer level, on
            // by default), once that change is merged; until then this still starts them too.
            choices: [
                .init(id: "off", label: "Off", values: ["use_asynchronous_shaders": nil]),
                .init(id: "on", label: "On", values: ["use_asynchronous_shaders": "true"]),
            ],
            automaticNote: "",
            guide: SettingGuide(
                when: "Choose On when a game freezes for a moment each time something new appears.",
                tradeoff: "With it on, an object can pop in a moment late the first time it is drawn. The second time it is there at once.",
                impacts: [.smoother, .lessAccurate])),
    ]

    static func combined(for pane: SettingsPane, on console: GameConsole) -> [CombinedSetting] {
        combined.filter { $0.pane == pane && $0.console == console }
    }

    private static let table: [String: SettingGuide] = [
        // Graphics
        "resolution_setup": SettingGuide(
            when: "Raise it when the picture looks soft on a large or 4K display and the game holds its frame rate. Lower it when the frame rate drops.",
            tradeoff: "2X draws four times the pixels of 1X; it is the most expensive setting here.",
            impacts: [.sharper, .slower]),
        "scaling_filter": SettingGuide(
            when: "Change it when the picture looks blocky or soft after it is fitted to your window or screen.",
            tradeoff: "Nearest and Bilinear cost nothing. FSR and SGSR rebuild detail when the game renders below your screen's resolution, for a little GPU time.",
            impacts: [.sharper]),
        "fsr_sharpening_slider": SettingGuide(
            when: "Raise it when an FSR or SGSR picture looks soft; lower it when edges get bright outlines.",
            impacts: [.sharper]),
        "anti_aliasing": SettingGuide(
            when: "Turn it on when edges look like staircases, mostly at 1X resolution.",
            tradeoff: "FXAA softens fine detail slightly. SMAA keeps more detail for a bit more GPU time.",
            impacts: [.smoother, .slower]),
        "aspect_ratio": SettingGuide(
            when: "Leave it at Default unless a mod makes the game render for another screen shape.",
            tradeoff: "Without such a mod every other value stretches the picture."),
        "max_anisotropy": SettingGuide(
            when: "Raise it when ground and wall textures blur in the distance.",
            tradeoff: "16x costs little on Apple Silicon. Automatic lets the game decide.",
            impacts: [.sharper]),
        "vsync_mode": SettingGuide(
            when: "Keep Smooth for a steady picture. Try Newest frame or Fastest when the controls feel delayed; Relaxed when a game that cannot hold its frame rate judders.",
            tradeoff: "Smooth waits for your display, which adds a little delay. Fastest can tear (a visible horizontal break) while the picture moves.",
            impacts: [.responsive]),
        "gpu_accuracy": SettingGuide(
            when: "Switch to Accurate when a game shows flicker, missing effects or wrong colours.",
            tradeoff: "Accurate is slower in every game; go back to Fast when it changes nothing.",
            impacts: [.accurate, .slower]),
        "use_asynchronous_shaders": SettingGuide(
            when: "Turn it on when a Switch 1 game freezes for a moment each time something new appears.",
            tradeoff: "In Switch 1 games an object can appear a moment late the first time it is drawn.",
            impacts: [.smoother, .lessAccurate]),
        "async_shader_building": SettingGuide(
            when: "Change it here only to set it apart from \u{201C}Build shaders in the background\u{201D}, which sets it for you.",
            tradeoff: "An object can pop in a moment late the first time it is drawn. The second time it is instant.",
            impacts: [.smoother, .lessAccurate]),
        "frame_gen": SettingGuide(
            when: "Try it with games that run at 30 frames per second when you want smoother motion.",
            tradeoff: "Generated frames add a little delay to your input and can smear fast, small objects.",
            impacts: [.smoother, .lessResponsive]),
        "frame_gen_multiplier": SettingGuide(
            when: "2x suits most games. Raise it only on a display that refreshes fast enough to show the extra frames.",
            impacts: [.smoother]),
        "frame_gen_type": SettingGuide(
            when: "Change it when the other method shows fewer artefacts in your game."),
        "post_shader_enabled": SettingGuide(
            when: "Turn it off when you want the game's picture untouched, or to rule the effects out as the cause of a problem.",
            impacts: [.slower]),
        // System
        "use_docked_mode": SettingGuide(
            when: "Docked is what most games look best in. Choose Handheld when a game runs too slowly, or to see its handheld layout.",
            tradeoff: "Handheld makes games render at a lower resolution.",
            impacts: [.sharper, .slower]),
        "language_index": SettingGuide(
            when: "Change it when a game shows text or plays voices in the wrong language."),
        "region_index": SettingGuide(
            when: "Change it when a game does not offer your language, or expects another region."),
        "time_zone_index": SettingGuide(
            when: "Change it when the clock inside a game is wrong."),
        "airplane_mode": SettingGuide(
            when: "Turn it on when a game waits for a network connection that it cannot get."),
        // Audio
        "volume": SettingGuide(
            when: "Change it when games are louder or quieter than the rest of your Mac."),
        "audio_muted": SettingGuide(when: "Turn it on to play without sound."),
        "audio_output_device_id": SettingGuide(
            when: "Change it when sound comes out of the wrong speakers or headphones."),
        "audio_input_device_id": SettingGuide(
            when: "Change it when a game that listens does not hear you."),
        "sink_id": SettingGuide(
            when: "Leave it on Auto. Try another engine only when sound crackles or is missing.",
            tradeoff: "Null plays nothing at all."),
        // Input
        "ui.auto_seat": SettingGuide(
            when: "Turn it off when you want to choose each controller's player yourself."),
        "motion_enabled": SettingGuide(
            when: "Turn it off when the camera or pointer drifts in a game that aims with motion."),
        "vibration_enabled": SettingGuide(when: "Turn it off when you do not want the controller to rumble."),
        "keyboard_enabled": SettingGuide(
            when: "Turn it on for games that accept typing on a USB keyboard."),
        "mouse_enabled": SettingGuide(when: "Turn it on for games that accept a USB mouse."),
        // General
        "ui.confirm_before_stopping": SettingGuide(
            when: "Turn it off when the question gets in your way and you save often."),
        "ui.keep_library_open": SettingGuide(
            when: "Turn it on when you want to browse your games while one runs."),
        "ui.fullscreen": SettingGuide(when: "Turn it on when you always play in full screen."),
        "ui.show_game_bar": SettingGuide(
            when: "Turn it off when the bar appears while you only meant to move the pointer away."),
        "ui.auto_hide_interface": SettingGuide(
            when: "Turn it off to keep the bar in view, for example while you try settings.",
            tradeoff: "A bar that stays is drawn over the game the whole time."),
        "ui.hide_mouse": SettingGuide(when: "Turn it off when a game is played with the pointer."),
        "ui.pause_when_in_background": SettingGuide(
            when: "Turn it on when you switch to other apps often and do not want the game to run on."),
        "ui.mute_when_in_background": SettingGuide(
            when: "Turn it on when game sound should stop as soon as you use another app."),
        "ui.pause_on_sleep": SettingGuide(
            when: "Turn it off when a game should keep running while the screen is locked or asleep."),
        "ui.pause_on_controller_loss": SettingGuide(
            when: "Turn it off when a controller often drops out for a moment and the game should run on."),
        "ui.enable_screenshot_save_as": SettingGuide(
            when: "Turn it on when you want to name each screenshot yourself."),
        // Overlays
        "ui.hud_performance": SettingGuide(
            when: "Turn it on to see how a setting changes the frame rate, then off again to keep the picture clean.",
            tradeoff: "Anything shown over the game is composited with every frame; Off costs nothing."),
        "ui.hud_shaders": SettingGuide(
            when: "Choose Dot or Off when the pill is in your way. Choose Detailed to see how much is being built.",
            tradeoff: "It only appears while shaders are built."),
        "ui.hud_notices": SettingGuide(when: "Turn it off when you record or stream the game."),
        // Profiles, library, advanced
        "current_user": SettingGuide(when: "Change it to play with another user's save data."),
        "ui.select_user_on_boot": SettingGuide(
            when: "Turn it on when several people play on this Mac."),
        "ext_content_from_game_dirs": SettingGuide(
            when: "Turn it off when an update or DLC lying in a game folder should not be used."),
        "ui.save_history": SettingGuide(
            when: "Turn it off when a game's saves are very large and disk space is short.",
            tradeoff: "Without it, a save you overwrote cannot be brought back."),
        "ui.save_history_pictures": SettingGuide(
            when: "Turn it off when you do not want pictures of your games kept on this Mac."),
        "ui.spotlight": SettingGuide(
            when: "Turn it off when your games should not appear in Spotlight search."),
        "censor_username": SettingGuide(when: "Leave it on when you share logs with others."),
        "ui.show_developer_features": SettingGuide(
            when: "Turn it on only to work on MacGlantine itself.",
            tradeoff: "Developer switches can make games slow, wrong or unstable."),
    ]
}
