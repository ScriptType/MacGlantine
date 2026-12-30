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
        // nx2_gsv.h, PresentClientBuffer: only Switch 2 games report their pictures.
        "pause_sound_for_shaders": ConsoleRule(only: .switch2),
        // core/core.cpp:398: the 12 GiB layout is forced for Switch 2 programs (it is the console's).
        "memory_layout_mode": ConsoleRule(fixed: [.switch2: (
            "12 GB", "Switch 2 games always use 12 GB of memory.")]),
        // core/core_timing.cpp:237: Boost and Overclock do not scale the Switch 2 counter.
        "cpu_clock": ConsoleRule(fixed: [.switch2: (
            "Normal", "Switch 2 games always use the console's standard clock.")]),
        // core/hle/service/service.cpp:72
        "use_auto_stub": ConsoleRule(fixed: [.switch2: ("On", "Always enabled for Switch 2 games.")]),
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
            description: "Compiles new shaders without pausing the game. New effects may briefly pop in the first time they appear.",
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
                when: "Turn off if brief pop-in bothers you more than short freezes.",
                tradeoff: "Objects can appear a moment late the first time they are drawn, then load instantly after that.",
                impacts: [.smoother, .lessAccurate])),
        CombinedSetting(
            id: "shaders_in_background_switch1", label: "Build shaders in the background",
            description: "Compiles new shaders without pausing the game. New effects may briefly pop in the first time they appear.",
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
                when: "Turn on if a Switch 1 game freezes briefly whenever new effects appear.",
                tradeoff: "Objects can appear a moment late the first time they are drawn, then load instantly after that.",
                impacts: [.smoother, .lessAccurate])),
    ]

    static func combined(for pane: SettingsPane, on console: GameConsole) -> [CombinedSetting] {
        combined.filter { $0.pane == pane && $0.console == console }
    }

    private static let table: [String: SettingGuide] = [
        // Graphics
        "resolution_setup": SettingGuide(
            when: "Raise it if the image looks soft on a large or 4K display and performance has headroom. Lower it if frame rates drop.",
            tradeoff: "2X renders four times as many pixels as 1X, so it has the biggest impact on speed.",
            impacts: [.sharper, .slower]),
        "scaling_filter": SettingGuide(
            when: "Change it if the image looks blocky or soft when scaled up to your screen.",
            tradeoff: "Nearest and Bilinear are practically free. FSR and SGSR sharpen upscaled images for a small GPU cost.",
            impacts: [.sharper]),
        "fsr_sharpening_slider": SettingGuide(
            when: "Raise it if FSR or SGSR looks soft; lower it if edges look overly sharp or haloed.",
            impacts: [.sharper]),
        "anti_aliasing": SettingGuide(
            when: "Turn on if diagonal edges look jagged, especially at 1X resolution.",
            tradeoff: "FXAA slightly softens fine detail. SMAA keeps edges sharper for a bit more GPU work.",
            impacts: [.smoother, .slower]),
        "aspect_ratio": SettingGuide(
            when: "Keep at Default unless you installed a widescreen or ultrawide mod.",
            tradeoff: "Without a matching mod, other options stretch the image."),
        "max_anisotropy": SettingGuide(
            when: "Raise it if floors and walls look blurry in the distance.",
            tradeoff: "16x has almost no speed cost on Apple Silicon. Automatic lets the game decide.",
            impacts: [.sharper]),
        "vsync_mode": SettingGuide(
            when: "Keep Smooth for a steady image. Try Newest frame or Fastest if controls feel sluggish, or Relaxed if a slow game stutters.",
            tradeoff: "Smooth adds slight input delay. Fastest can cause screen tearing during camera movement.",
            impacts: [.responsive]),
        "gpu_accuracy": SettingGuide(
            when: "Switch to Accurate if a game has flicker, missing effects, or wrong colors.",
            tradeoff: "Accurate lowers performance in every game, so switch back to Fast if it doesn't help.",
            impacts: [.accurate, .slower]),
        "use_asynchronous_shaders": SettingGuide(
            when: "Turn on if a Switch 1 game freezes briefly whenever new effects appear.",
            tradeoff: "Objects may appear a moment late the first time they are drawn.",
            impacts: [.smoother, .lessAccurate]),
        "async_shader_building": SettingGuide(
            when: "Normally managed by \u{201C}Build shaders in the background\u{201D}. Change here only to override it directly.",
            tradeoff: "Objects can pop in a moment late the first time they appear, then load instantly after that.",
            impacts: [.smoother, .lessAccurate]),
        "frame_gen": SettingGuide(
            when: "Try it on 30 FPS games if you want smoother motion.",
            tradeoff: "Adds slight input delay and can blur fast-moving small details.",
            impacts: [.smoother, .lessResponsive]),
        "frame_gen_multiplier": SettingGuide(
            when: "2x works best for most games. Higher values only help on high-refresh displays.",
            impacts: [.smoother]),
        "frame_gen_type": SettingGuide(
            when: "Switch methods if one produces cleaner motion with fewer artifacts in your game."),
        "post_shader_enabled": SettingGuide(
            when: "Turn off to see the game's original visuals or to check if an effect is causing a glitch.",
            impacts: [.slower]),
        // System
        "use_docked_mode": SettingGuide(
            when: "Docked looks sharpest in most games. Try Handheld if a game runs too slowly or you want portable UI scaling.",
            tradeoff: "Handheld runs games at a lower resolution.",
            impacts: [.sharper, .slower]),
        "language_index": SettingGuide(
            when: "Change it if games show text or play voices in the wrong language."),
        "region_index": SettingGuide(
            when: "Change it if a game doesn't offer your language or expects a different region."),
        "time_zone_index": SettingGuide(
            when: "Change it if in-game clocks show the wrong time."),
        "airplane_mode": SettingGuide(
            when: "Keep on so games don't stall waiting for an internet connection."),
        // Audio
        "volume": SettingGuide(
            when: "Adjust if games are louder or quieter than other apps on your Mac."),
        "audio_muted": SettingGuide(when: "Turn on to mute all game audio."),
        "pause_sound_for_shaders": SettingGuide(
            when: "Turn off if brief audio pauses bother you during your first playthrough.",
            tradeoff: "When off, audio and video can fall out of sync, and some cutscenes may hang."),
        "audio_output_device_id": SettingGuide(
            when: "Change it if audio plays through the wrong speakers or headphones."),
        "audio_input_device_id": SettingGuide(
            when: "Change it if a game can't hear your microphone."),
        "sink_id": SettingGuide(
            when: "Leave on Auto. Try another backend only if sound crackles or is missing.",
            tradeoff: "Null disables all audio output."),
        // Input
        "ui.auto_seat": SettingGuide(
            when: "Turn off if you want to manually assign each controller to a player."),
        "motion_enabled": SettingGuide(
            when: "Turn off if the camera or pointer drifts in games with motion aiming."),
        "vibration_enabled": SettingGuide(when: "Turn off to disable controller rumble."),
        "keyboard_enabled": SettingGuide(
            when: "Turn on for games that support typing on a USB keyboard."),
        "mouse_enabled": SettingGuide(when: "Turn on for games that support a USB mouse."),
        // General
        "ui.confirm_before_stopping": SettingGuide(
            when: "Turn off if you save often and don't want a prompt when closing games."),
        "ui.keep_library_open": SettingGuide(
            when: "Turn on if you want to browse your library while a game is running."),
        "ui.fullscreen": SettingGuide(when: "Turn on to launch every game in full screen."),
        "ui.show_game_bar": SettingGuide(
            when: "Turn off if moving the mouse accidentally brings up the game bar."),
        "ui.auto_hide_interface": SettingGuide(
            when: "Turn off to keep the game bar visible while testing settings.",
            tradeoff: "Stays on top of the game image."),
        "ui.hide_mouse": SettingGuide(when: "Turn off for games played with the mouse pointer."),
        "ui.pause_when_in_background": SettingGuide(
            when: "Turn on if you want games to pause automatically when you switch apps."),
        "ui.mute_when_in_background": SettingGuide(
            when: "Turn on to silence game audio when you switch to another app."),
        "ui.pause_on_sleep": SettingGuide(
            when: "Turn off if you want games to keep running when your screen locks."),
        "ui.pause_on_controller_loss": SettingGuide(
            when: "Turn off if a flaky controller disconnects briefly and you don't want the game paused."),
        "ui.enable_screenshot_save_as": SettingGuide(
            when: "Turn on to choose a filename and location for each screenshot."),
        // Overlays
        "ui.hud_performance": SettingGuide(
            when: "Turn on to check how settings affect FPS, then turn off when you're done.",
            tradeoff: "Overlays are drawn on top of every frame; Off has zero overhead."),
        "ui.hud_shaders": SettingGuide(
            when: "Switch to Dot or Off if the pill distracts you, or Detailed to see peak shader bursts.",
            tradeoff: "Only appears while shaders are compiling."),
        "ui.hud_notices": SettingGuide(when: "Turn off when recording or streaming."),
        // Profiles, library, advanced
        "current_user": SettingGuide(when: "Switch profiles to use a different player's save data."),
        "ui.select_user_on_boot": SettingGuide(
            when: "Turn on if multiple people play on this Mac."),
        "ext_content_from_game_dirs": SettingGuide(
            when: "Turn off to ignore updates and DLC stored in your game folders."),
        "ui.save_history": SettingGuide(
            when: "Turn off if save files are very large and disk space is tight.",
            tradeoff: "Without backups, you won't be able to restore an overwritten save."),
        "ui.save_history_pictures": SettingGuide(
            when: "Turn off if you don't want gameplay snapshots saved on your Mac."),
        "ui.spotlight": SettingGuide(
            when: "Turn off to hide your games from Spotlight search."),
        "censor_username": SettingGuide(when: "Keep on when sharing logs with others."),
        "ui.show_developer_features": SettingGuide(
            when: "Intended for MacGlantine development and debugging.",
            tradeoff: "Developer switches can hurt performance, visuals, or stability."),
    ]
}
