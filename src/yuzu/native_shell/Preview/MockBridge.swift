// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Preview tool only (not part of the app, see Preview/preview.sh): the functions of
// bridge/eg_bridge.h over an in-memory world, so the Swift shell can be built and drawn without
// the emulator. Games, settings and the session are made up; the registry is the real
// src/common/nx2_switch_registry.jsonl with picker options filled in for the common rows.

import AppKit
import GlantineBridge
import Foundation

struct MockGame {
    var title: String
    var publisher = ""
    var platform = "switch2"
    var format = "NSP"
    var status = "ok"
    var reason = ""
    var hours = 0.0
    var daysAgo = 0
    var favorite = false
    var art: [UInt32]? // artwork colours (nil: no embedded icon)
    var titleSource = "embedded"
    var update = ""
}

@MainActor
enum MockWorld {
    static var games: [MockGame] = defaultGames
    static var scanning = false
    static var keys = true
    static var firmware = true
    static var session = EgSessionState(phase: 0, program_id: 0, docked: true, uncapped: false,
                                        muted: false, volume: 100, perf_overlay: false,
                                        game_window: false, first_boot: false, orphaned: false,
                                        pause_reason: 0)
    static var sessionTitle = ""
    static var sessionPath = ""
    static var values: [String: String] = [:]
    static var locked: Set<String> = []
    static var pending: [String: String] = [:]
    /// A game's own values by boot path.
    static var gameValues: [String: [String: String]] = [:]
    static var artDir = NSTemporaryDirectory() + "glantine-preview-art"

    static let defaultGames: [MockGame] = [
        MockGame(title: "Lumen Drift", publisher: "Northlight Works", hours: 41.7, daysAgo: 0,
                 favorite: true, art: [0x1B2A6B, 0x3D7BFF, 0xFFB23E, 0xF2557F], update: "1.2.0"),
        MockGame(title: "Hollow Tide", publisher: "Saltmarsh", platform: "switch", hours: 12.2,
                 daysAgo: 2, art: [0x0E3B43, 0x1FA89A, 0xE8F5C8, 0x0B1F2A]),
        MockGame(title: "Paper Kingdoms", publisher: "Atelier Fold", format: "NUP", hours: 3.4,
                 daysAgo: 9, art: [0xF6E7C1, 0xE2574C, 0x2E4057, 0xF2A65A]),
        MockGame(title: "Kestrel Run 2", publisher: "", format: "Loose dump", hours: 0.6,
                 daysAgo: 30, art: nil, titleSource: "folder_name"),
        MockGame(title: "Verdant", publisher: "Mosswood", platform: "switch", hours: 27.0,
                 daysAgo: 4, favorite: true, art: [0x10321F, 0x4CC38A, 0xD9F99D, 0x14532D]),
        MockGame(title: "Ember Protocol", publisher: "Cinder", hours: 0, daysAgo: -1,
                 art: [0x2B0A0A, 0xFF5A1F, 0xFFD166, 0x7A1E1E]),
        MockGame(title: "Starling Atlas", publisher: "Far Meridian", status: "needs_keys",
                 reason: "Keys are needed to read this game.", daysAgo: -1, art: nil),
        MockGame(title: "0100ABCD00112000", publisher: "", format: "NCA", daysAgo: -1, art: nil,
                 titleSource: "file_name"),
        MockGame(title: "Glass Harbor", publisher: "Quay & Co", platform: "switch", hours: 8.5,
                 daysAgo: 14, art: [0x23395B, 0x8EA8C3, 0xCBF7ED, 0x406E8E]),
    ]

    static func programId(_ index: Int) -> String {
        String(format: "0100%04X0%03X8000", 0xA1C0 &+ index &* 0x1357 & 0xFFFF, index &* 37 & 0xFFF)
    }

    static func path(_ index: Int) -> String { "/Games/\(games[index].title).\(games[index].format.lowercased())" }

    /// A stand-in for an embedded icon: soft colour fields in the game's colours.
    static func artPath(_ index: Int) -> String {
        guard let colors = games[index].art else { return "" }
        try? FileManager.default.createDirectory(atPath: artDir, withIntermediateDirectories: true)
        let file = "\(artDir)/scene-\(index).png"
        if FileManager.default.fileExists(atPath: file) { return file }
        let side = 256
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: side, pixelsHigh: side,
                                         bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                                         isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0,
                                         bitsPerPixel: 0),
              let context = NSGraphicsContext(bitmapImageRep: rep) else { return "" }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        func color(_ hex: UInt32) -> NSColor {
            NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                    blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
        }
        // A quiet landscape in the game's four colours: sky, a sun, two ranges of hills.
        NSGradient(colors: [color(colors[0]), color(colors[1])])?
            .draw(in: NSRect(x: 0, y: 0, width: side, height: side), angle: 90)
        var seed = UInt64(index + 1) &* 0x9E37_79B9_7F4A_7C15
        func next() -> CGFloat {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17
            return CGFloat(seed % 1000) / 1000
        }
        let sun = 34 + next() * 26
        color(colors[2]).withAlphaComponent(0.9).setFill()
        NSBezierPath(ovalIn: NSRect(x: 40 + next() * 150, y: 120 + next() * 60, width: sun, height: sun)).fill()
        for layer in 0..<3 {
            let path = NSBezierPath()
            let base = 120 - CGFloat(layer) * 38
            let phase = next() * 6
            path.move(to: NSPoint(x: 0, y: 0))
            path.line(to: NSPoint(x: 0, y: base))
            for step in 0...32 {
                let x = CGFloat(step) * 8
                path.line(to: NSPoint(x: x, y: base + sin(CGFloat(step) * 0.32 + phase) * 16
                    + cos(CGFloat(step) * 0.13 + phase * 2) * 10))
            }
            path.line(to: NSPoint(x: CGFloat(side), y: 0))
            path.close()
            (color(colors[3]).blended(withFraction: CGFloat(layer) * 0.28, of: .black) ?? .black)
                .withAlphaComponent(0.92).setFill()
            path.fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: file))
        return file
    }

    static func gamesJSON() -> String {
        let now = Int(Date().timeIntervalSince1970)
        let list: [[String: Any]] = games.indices.map { i in
            let game = games[i]
            var addons: [[String: Any]] = []
            if !game.update.isEmpty {
                addons.append(["kind": "update", "name": "Update", "version": game.update,
                               "enabled": true, "included": false])
                addons.append(["kind": "dlc", "name": "Expansion Pass", "version": "1", "enabled": true,
                               "included": false])
            }
            let art = artPath(i)
            return ["path": path(i), "other_paths": [String](),
                    "program_id": game.format == "NCA" ? "" : programId(i), "title": game.title,
                    "title_source": game.titleSource, "user_title": "", "publisher": game.publisher,
                    "display_version": game.update.isEmpty ? "1.0.0" : game.update,
                    "platform": game.platform, "format": game.format,
                    "size": UInt64(2_400_000_000) + UInt64(i) * 913_000_000, "icon": art.isEmpty ? "" : "icon\(i)",
                    "icon_path": art, "icon_source": art.isEmpty ? "" : "game",
                    "cover_auto_allowed": art.isEmpty,
                    "status": game.status, "status_reason": game.reason,
                    "addons": addons, "play_time": Int(game.hours * 3600),
                    "last_played": game.daysAgo < 0 ? 0 : now - game.daysAgo * 86400 - 3600,
                    "launch_count": Int(game.hours * 2), "group": "/Games", "favorite": game.favorite,
                    "removable": i % 3 == 0,
                    "last_session": game.daysAgo < 0 ? 0 : now - game.daysAgo * 86400 - 3600,
                    "last_session_played": 42 * 60, "last_picture": ""]
        }
        return json(list)
    }

    static func json(_ value: Any) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed]) else { return "null" }
        return String(data: data, encoding: .utf8) ?? "null"
    }

    // MARK: registry

    struct Enum {
        var def: String
        var options: [String]
    }

    static let enums: [String: Enum] = [
        "resolution_setup": Enum(def: "3", options: ["0.25X (180p/270p) [EXPERIMENTAL]", "0.5X (360p/540p) [EXPERIMENTAL]", "0.75X (540p/810p) [EXPERIMENTAL]", "1X (720p/1080p)", "1.25X (900p/1350p) [EXPERIMENTAL]", "1.5X (1080p/1620p) [EXPERIMENTAL]", "2X (1440p/2160p)", "3X (2160p/3240p)", "4X (2880p/4320p)"]),
        "scaling_filter": Enum(def: "0", options: ["Nearest Neighbor", "Bilinear", "Bicubic", "Gaussian", "Lanczos", "ScaleForce", "AMD FidelityFX Super Resolution", "Area", "Zero-Tangent", "B-Spline", "Mitchell", "Spline-1", "MMPX", "Snapdragon Game Super Resolution", "Snapdragon Game Super Resolution EdgeDir", "AMD FidelityFX Super Resolution 3"]),
        "anti_aliasing": Enum(def: "0", options: ["None", "FXAA", "SMAA"]),
        "hdr_mode": Enum(def: "0", options: ["Off", "On", "Auto"]),
        "gpu_accuracy": Enum(def: "0", options: ["Fast", "Accurate"]),
        "vsync_mode": Enum(def: "2", options: ["Fastest, may tear (Immediate)", "Newest frame, no tearing (Mailbox)", "Smooth, no tearing (FIFO)", "Relaxed, tears when late (FIFO Relaxed)"]),
        "aspect_ratio": Enum(def: "0", options: ["Default (16:9)", "Force 4:3", "Force 21:9", "Force 16:10", "Stretch to Window"]),
        "max_anisotropy": Enum(def: "0", options: ["Automatic", "Default", "2x", "4x", "8x", "16x"]),
        "use_docked_mode": Enum(def: "1", options: ["Handheld", "Docked"]),
        "language_index": Enum(def: "1", options: ["Japanese", "American English", "French", "German", "Italian", "Spanish"]),
        "region_index": Enum(def: "1", options: ["Japan", "USA", "Europe", "Australia"]),
        "time_zone_index": Enum(def: "0", options: ["Auto", "Default", "CET", "UTC"]),
        "sink_id": Enum(def: "0", options: ["Auto", "cubeb", "SDL3", "Null"]),
        "audio_output_device_id": Enum(def: "0", options: ["auto", "MacBook Pro Speakers", "Studio Display Speakers"]),
        "audio_input_device_id": Enum(def: "0", options: ["auto", "MacBook Pro Microphone"]),
        "current_user": Enum(def: "0", options: ["MacGlantine"]),
        "frame_gen_type": Enum(def: "1", options: ["LSFG", "FSR 3"]),
        "ui.confirm_before_stopping": Enum(def: "0", options: ["Always", "When the game asks", "Never"]),
        "ui.hud_performance": Enum(def: "0", options: ["Off", "Frame rate", "Frame rate and frame time", "Detailed"]),
        "ui.hud_shaders": Enum(def: "2", options: ["Off", "Dot", "Pill with count", "Detailed"]),
        "ui.hud_performance_position": Enum(def: "0", options: ["Top left", "Top", "Top right", "Left", "Right", "Bottom left", "Bottom", "Bottom right"]),
        "ui.hud_shaders_position": Enum(def: "7", options: ["Top left", "Top", "Top right", "Left", "Right", "Bottom left", "Bottom", "Bottom right"]),
        "ui.hud_notices_position": Enum(def: "6", options: ["Top left", "Top", "Top right", "Left", "Right", "Bottom left", "Bottom", "Bottom right"]),
        "ui.hud_size": Enum(def: "1", options: ["Small", "Medium", "Large"]),
        "ui.game_bar_position": Enum(def: "0", options: ["Top", "Bottom"]),
    ]

    static let ranges: [String: (Int, Int, Int)] = [
        "volume": (0, 200, 100), "fsr_sharpening_slider": (0, 200, 25), "frame_gen_multiplier": (2, 4, 2),
    ]

    static var registryRows: [[String: Any]] = loadRegistry()

    static func loadRegistry() -> [[String: Any]] {
        let path = ProcessInfo.processInfo.environment["EG_PREVIEW_REGISTRY"] ?? ""
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
        var rows: [[String: Any]] = []
        for line in text.split(separator: "\n") {
            guard var row = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any],
                  row["status"] as? String == "active", let id = row["id"] as? String else { continue }
            row.removeValue(forKey: "reader")
            row.removeValue(forKey: "status")
            row.removeValue(forKey: "reason")
            var options: [[String: String]] = []
            let kind = row["kind"] as? String ?? ""
            if kind == "env" {
                for choice in row["choices"] as? [String] ?? [] {
                    options.append(["value": choice, "label": choice])
                }
                row["setting"] = NSNull()
            } else {
                let text = row["default_text"] as? String ?? ""
                var setting: [String: Any] = ["type_id": "other", "is_enum": false, "ranged": false,
                                              "integral": true, "floating": false, "min": "", "max": "",
                                              "default": text, "switchable": true]
                if text == "true" || text == "false" {
                    setting["type_id"] = "bool"
                } else if let known = enums[id] {
                    setting["is_enum"] = true
                    setting["default"] = known.def
                    options = known.options.enumerated().map { ["value": "\($0)", "label": $1] }
                } else if let (low, high, def) = ranges[id] {
                    setting["ranged"] = true
                    setting["min"] = "\(low)"
                    setting["max"] = "\(high)"
                    setting["default"] = "\(def)"
                } else if text.contains("::") {
                    setting["is_enum"] = true
                    setting["default"] = "0"
                    let name = String(text.split(separator: ":").last ?? "")
                    options = [["value": "0", "label": name], ["value": "1", "label": "Other"]]
                }
                row["setting"] = setting
            }
            row["options"] = options
            rows.append(row)
        }
        return rows
    }

    static func row(_ id: String) -> [String: Any]? {
        registryRows.first { $0["id"] as? String == id }
    }

    static func defaultValue(_ row: [String: Any]) -> String {
        if let setting = row["setting"] as? [String: Any] { return setting["default"] as? String ?? "" }
        return row["default"] as? String ?? ""
    }

    static func effective(_ id: String) -> [String: Any]? {
        guard let row = row(id) else { return nil }
        let def = defaultValue(row)
        let env = row["kind"] as? String == "env"
        let value = values[id] ?? def
        var result: [String: Any] = [
            "value": value, "set": values[id] != nil || (env && !def.isEmpty),
            "source": locked.contains(id) ? "environment"
                : (values[id] != nil ? (env ? "user_file" : "user_setting") : "code_default"),
            "locked": locked.contains(id), "default": def, "next_set": pending[id] != nil,
            "global": value,
        ]
        result["next"] = pending[id] ?? NSNull()
        return result
    }
}

private func out(_ text: String) -> UnsafeMutablePointer<CChar>? { strdup(text) }
private func str(_ pointer: UnsafePointer<CChar>?) -> String { pointer.map { String(cString: $0) } ?? "" }
private func world<T: Sendable>(_ body: @MainActor () -> T) -> T { MainActor.assumeIsolated(body) }

@_cdecl("eg_free") func mock_free(_ pointer: UnsafeMutableRawPointer?) { free(pointer) }
@_cdecl("eg_settings_ui_script_next") func mock_ui_script_next() -> UInt64 { 0 }
@_cdecl("eg_settings_set_ui_script_next") func mock_set_ui_script_next(_ step: UInt64) {}
@_cdecl("eg_app_quit") func mock_app_quit() {}
@_cdecl("eg_app_relaunch") func mock_app_relaunch() {}
@_cdecl("eg_app_update_relaunch") func mock_app_update_relaunch() {}
@_cdecl("eg_app_update_relaunch_cancelled") func mock_app_update_relaunch_cancelled() {}
@_cdecl("eg_app_next_answer") func mock_app_next_answer(_: Bool) {}
@_cdecl("eg_app_modal_active") func mock_app_modal_active() -> Bool { false }
@_cdecl("eg_app_chip_stands") func mock_app_chip_stands() -> Bool { false }
@_cdecl("eg_app_glass_at_start") func mock_app_glass_at_start() -> Bool { false }
@_cdecl("eg_app_bar_forced") func mock_app_bar_forced() -> Bool { false }
@_cdecl("eg_app_log_json") func mock_app_log_json() -> UnsafeMutablePointer<CChar>? {
    out(#"{"dir":"/tmp","file":"/tmp/glantine_log.txt","previous":""}"#)
}
@_cdecl("eg_app_crash_reports_json") func mock_app_crash_reports_json(_ limit: Int32) -> UnsafeMutablePointer<CChar>? { out("[]") }
@_cdecl("eg_app_previous_run_json") func mock_app_previous_run_json() -> UnsafeMutablePointer<CChar>? {
    out(#"{"crashed":false,"report":""}"#)
}
@_cdecl("eg_app_about_json") func mock_app_about_json() -> UnsafeMutablePointer<CChar>? {
    out(#"{"name":"MacGlantine","variant":"","version":"0.9","build":"38acec1d3f","build_full":"38acec1d3f","branch":"main","description":"","build_date":"2026-12-04","compiler":"clang","driver":"KosmicKrisp 0213","driver_detail":"","renderer":"","os":"macOS 27.0.1","machine":"Apple M5 Max","copy_text":"MacGlantine preview","licenses":"/tmp","source_url":"https://example.org/macglantine"}"#)
}
@_cdecl("eg_command_state") func mock_command_state(_ id: UnsafePointer<CChar>?) -> UInt32 { 3 }
@_cdecl("eg_command_perform") func mock_command_perform(_ id: UnsafePointer<CChar>?, _ argument: UnsafePointer<CChar>?) {}
@_cdecl("eg_command_list_json") func mock_command_list_json() -> UnsafeMutablePointer<CChar>? { out("[]") }

@_cdecl("eg_session_state") func mock_session_state() -> EgSessionState { world { MockWorld.session } }
@_cdecl("eg_session_title") func mock_session_title() -> UnsafeMutablePointer<CChar>? { out(world { MockWorld.sessionTitle }) }
@_cdecl("eg_session_path") func mock_session_path() -> UnsafeMutablePointer<CChar>? { out(world { MockWorld.sessionPath }) }
@_cdecl("eg_session_boot") func mock_session_boot(_ path: UnsafePointer<CChar>?, _ global: Bool) {}
@_cdecl("eg_session_set_paused") func mock_session_set_paused(_ paused: Bool) {}
@_cdecl("eg_session_stop") func mock_session_stop() {}
@_cdecl("eg_session_restart") func mock_session_restart() {}
@_cdecl("eg_session_screenshot") func mock_session_screenshot() {}
@_cdecl("eg_session_capture_cover") func mock_session_capture_cover() {}
@_cdecl("eg_session_take_pads") func mock_session_take_pads(_ taken: Bool) -> Bool { true }
@_cdecl("eg_session_rearm_pads") func mock_session_rearm_pads() {}
@_cdecl("eg_session_skip_precache") func mock_session_skip_precache() {}
@_cdecl("eg_session_take_launch_full_screen") func mock_session_take_launch_full_screen() -> Int32 { -1 }
@_cdecl("eg_session_game_window_frame") func mock_session_game_window_frame(_ frame: UnsafeMutablePointer<Double>?) -> Bool { false }
@_cdecl("eg_session_confirmed") func mock_session_confirmed(_ action: Int32) {}
@_cdecl("eg_session_force_stop") func mock_session_force_stop() {}
@_cdecl("eg_session_auto_pause") func mock_session_auto_pause(_ reason: Int32) -> Bool { false }
@_cdecl("eg_session_set_docked") func mock_session_set_docked(_ docked: Bool) { world { MockWorld.session.docked = docked } }
@_cdecl("eg_session_set_uncapped") func mock_session_set_uncapped(_ on: Bool) { world { MockWorld.session.uncapped = on } }
@_cdecl("eg_session_set_muted") func mock_session_set_muted(_ on: Bool) { world { MockWorld.session.muted = on } }
@_cdecl("eg_session_set_volume") func mock_session_set_volume(_ volume: Int32) { world { MockWorld.session.volume = volume } }
@_cdecl("eg_session_try_volume") func mock_session_try_volume(_ volume: Int32) { world { MockWorld.session.volume = volume } }
@_cdecl("eg_session_set_perf_overlay") func mock_session_set_perf_overlay(_ shown: Bool) {}

@_cdecl("eg_library_games_json") func mock_library_games_json() -> UnsafeMutablePointer<CChar>? { out(world { MockWorld.gamesJSON() }) }
@_cdecl("eg_library_scanning") func mock_library_scanning() -> Bool { world { MockWorld.scanning } }
@_cdecl("eg_library_refresh") func mock_library_refresh() {}
@_cdecl("eg_library_recent_json") func mock_library_recent_json() -> UnsafeMutablePointer<CChar>? { out("[]") }
@_cdecl("eg_library_add") func mock_library_add(_ paths: UnsafePointer<CChar>?) {}
@_cdecl("eg_library_remove") func mock_library_remove(_ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_library_set_favorite") func mock_library_set_favorite(_ id: UnsafePointer<CChar>?, _ on: Bool) {
    let id = id.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated {
        if let index = MockWorld.games.indices.first(where: { MockWorld.programId($0) == id }) {
            MockWorld.games[index].favorite = on
            Shell.shared?.libraryChanged()
        }
    }
}
@_cdecl("eg_library_set_user_title") func mock_library_set_user_title(_ path: UnsafePointer<CChar>?, _ id: UnsafePointer<CChar>?, _ title: UnsafePointer<CChar>?) {}
@_cdecl("eg_library_set_addon_enabled") func mock_library_set_addon_enabled(_ id: UnsafePointer<CChar>?, _ name: UnsafePointer<CChar>?, _ version: UnsafePointer<CChar>?, _ on: Bool) {}
@_cdecl("eg_library_open_save_data") func mock_library_open_save_data(_ id: UnsafePointer<CChar>?, _ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_library_open_mod_folder") func mock_library_open_mod_folder(_ id: UnsafePointer<CChar>?, _ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_library_shader_cache_path") func mock_library_shader_cache_path(_ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_library_set_cover") func mock_library_set_cover(_ id: UnsafePointer<CChar>?, _ path: UnsafePointer<CChar>?, _ automatic: Bool) -> Bool { false }

@_cdecl("eg_movein_scan_json") func mock_movein_scan_json() -> UnsafeMutablePointer<CChar>? { out("[]") }
@_cdecl("eg_movein_state_json") func mock_movein_state_json() -> UnsafeMutablePointer<CChar>? { out("{}") }
@_cdecl("eg_movein_run") func mock_movein_run(_ choice: UnsafePointer<CChar>?) {}
@_cdecl("eg_movein_undo") func mock_movein_undo() {}

@_cdecl("eg_history_json") func mock_history_json(_ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    out(#"{"sessions":[],"undo":"","bytes":0,"pending":false}"#)
}
@_cdecl("eg_history_restore") func mock_history_restore(_ id: UnsafePointer<CChar>?, _ copy: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_history_undo") func mock_history_undo(_ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_history_clear") func mock_history_clear(_ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_history_keep_as_is") func mock_history_keep_as_is() -> UnsafeMutablePointer<CChar>? { out("") }

@_cdecl("eg_settings_registry_json") func mock_settings_registry_json() -> UnsafeMutablePointer<CChar>? {
    out(world { MockWorld.json(MockWorld.registryRows) })
}
@_cdecl("eg_settings_query_json") func mock_settings_query_json(_ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    let id = str(id)
    return out(world { MockWorld.effective(id).map { MockWorld.json($0) } ?? "null" })
}
@_cdecl("eg_settings_query_many_json") func mock_settings_query_many_json(_ ids: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    let list = (try? JSONDecoder().decode([String].self, from: Data(str(ids).utf8))) ?? []
    return out(world {
        var result: [String: Any] = [:]
        for id in list { if let value = MockWorld.effective(id) { result[id] = value } }
        return MockWorld.json(result)
    })
}
@_cdecl("eg_settings_bool") func mock_settings_bool(_ id: UnsafePointer<CChar>?) -> Bool {
    let id = str(id)
    return world { MockWorld.effective(id)?["value"] as? String == "true" }
}
@_cdecl("eg_settings_change") func mock_settings_change(_ id: UnsafePointer<CChar>?, _ value: UnsafePointer<CChar>?) -> Int32 {
    let (id, value) = (str(id), str(value))
    return world {
        guard let row = MockWorld.row(id) else { return Int32(EG_CHANGE_REJECTED) }
        if MockWorld.session.phase != 0, row["apply"] as? String != "immediately" {
            MockWorld.pending[id] = value
            return Int32(EG_CHANGE_QUEUED)
        }
        MockWorld.values[id] = value == MockWorld.defaultValue(row) ? nil : value
        return Int32(EG_CHANGE_APPLIED)
    }
}
@_cdecl("eg_settings_reset") func mock_settings_reset(_ id: UnsafePointer<CChar>?) -> Int32 {
    let id = str(id)
    world { MockWorld.values[id] = nil }
    return 0
}
@_cdecl("eg_settings_reset_many") func mock_settings_reset_many(_ ids: UnsafePointer<CChar>?) -> Int32 {
    let list = (try? JSONDecoder().decode([String].self, from: Data(str(ids).utf8))) ?? []
    world { for id in list { MockWorld.values[id] = nil } }
    return 0
}
@_cdecl("eg_settings_pending_json") func mock_settings_pending_json() -> UnsafeMutablePointer<CChar>? { out("[]") }
@_cdecl("eg_settings_discard_pending") func mock_settings_discard_pending() { world { MockWorld.pending.removeAll() } }
@_cdecl("eg_settings_write_user_value") func mock_settings_write_user_value(_ id: UnsafePointer<CChar>?, _ value: UnsafePointer<CChar>?, _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> Bool {
    let (id, value) = (str(id), str(value))
    world { MockWorld.values[id] = value }
    return true
}
@_cdecl("eg_settings_remove_user_value") func mock_settings_remove_user_value(_ id: UnsafePointer<CChar>?, _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> Bool {
    let id = str(id)
    world { MockWorld.values[id] = nil }
    return true
}
@_cdecl("eg_settings_set_user_flag") func mock_settings_set_user_flag(_ id: UnsafePointer<CChar>?, _ on: Bool, _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> Bool {
    let id = str(id)
    world { MockWorld.values[id] = on ? "1" : "0" }
    return true
}
@_cdecl("eg_settings_relaunch_pending") func mock_settings_relaunch_pending() -> Bool { false }
@_cdecl("eg_settings_game_folders_json") func mock_settings_game_folders_json() -> UnsafeMutablePointer<CChar>? {
    out(#"[{"path":"/Volumes/Games/Switch","deep_scan":true},{"path":"/Users/you/Games","deep_scan":false}]"#)
}
@_cdecl("eg_settings_remove_game_folder") func mock_settings_remove_game_folder(_ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_settings_set_game_folder_deep") func mock_settings_set_game_folder_deep(_ path: UnsafePointer<CChar>?, _ deep: Bool) {}
@_cdecl("eg_settings_players_json") func mock_settings_players_json() -> UnsafeMutablePointer<CChar>? {
    out(#"[{"index":0,"name":"Player 1","connected":true,"type":"Pro Controller","devices":["DualSense Wireless Controller","Keyboard"]}]"#)
}
@_cdecl("eg_settings_hotkeys_json") func mock_settings_hotkeys_json() -> UnsafeMutablePointer<CChar>? {
    out(#"[{"group":"Main Window","name":"Pause/Continue Emulation","controller":"Home+Plus"},{"group":"Main Window","name":"Game Bar","controller":"Left_Stick+Right_Stick"},{"group":"Main Window","name":"Capture Screenshot","controller":"Screenshot"},{"group":"Main Window","name":"Fullscreen","controller":"Home+B"},{"group":"Main Window","name":"Toggle Framerate Limit","controller":""},{"group":"Main Window","name":"Exit Glantine","controller":""}]"#)
}
@_cdecl("eg_settings_set_controller_hotkey") func mock_settings_set_controller_hotkey(_ name: UnsafePointer<CChar>?, _ buttons: UnsafePointer<CChar>?) {}
@_cdecl("eg_settings_ui_script") func mock_settings_ui_script() -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_settings_build_info_json") func mock_settings_build_info_json() -> UnsafeMutablePointer<CChar>? {
    out(#"[{"group":"Build","name":"Branch","value":"main"}]"#)
}
@_cdecl("eg_setup_status_json") func mock_setup_status_json() -> UnsafeMutablePointer<CChar>? {
    out(world { #"{"keys":\#(MockWorld.keys),"firmware":\#(MockWorld.firmware),"firmware_version":"\#(MockWorld.firmware ? "21.0.0" : "")"}"# })
}
@_cdecl("eg_setup_install_keys") func mock_setup_install_keys(_ path: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_setup_install_firmware") func mock_setup_install_firmware(_ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_task_cancel") func mock_task_cancel() {}

@_cdecl("eg_game_settings_json") func mock_game_settings_json(_ path: UnsafePointer<CChar>?, _ id: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? {
    let path = str(path)
    return out(world {
        guard MockWorld.session.phase == 0 else { return "null" }
        var result: [String: Any] = [:]
        for row in MockWorld.registryRows where row["per_game"] as? Bool == true && row["kind"] as? String == "setting" {
            guard let id = row["id"] as? String else { continue }
            let global = MockWorld.values[id] ?? MockWorld.defaultValue(row)
            let own = MockWorld.gameValues[path]?[id]
            result[id] = ["custom": own != nil, "value": own ?? global, "global": global]
        }
        return MockWorld.json(result)
    })
}
@_cdecl("eg_game_settings_change") func mock_game_settings_change(_ path: UnsafePointer<CChar>?, _ program: UnsafePointer<CChar>?, _ id: UnsafePointer<CChar>?, _ value: UnsafePointer<CChar>?) -> Int32 {
    let (path, id) = (str(path), str(id))
    let value = value.map { String(cString: $0) }
    return world {
        guard MockWorld.session.phase == 0 else { return Int32(EG_CHANGE_BUSY) }
        MockWorld.gameValues[path, default: [:]][id] = value
        return Int32(EG_CHANGE_APPLIED)
    }
}

// MARK: controllers

@MainActor
enum MockInput {
    /// Player 1 on a controller, player 2 on the keyboard, the others off.
    static func state() -> String {
        func button(_ id: Int, _ name: String, _ group: String, _ binding: String) -> [String: Any] {
            ["id": id, "name": name, "group": group, "binding": binding, "element": ""]
        }
        func player(_ index: Int, connected: Bool, pad: Bool) -> [String: Any] {
            let keys = ["C", "X", "V", "Z", "Up Arrow", "Down Arrow", "Left Arrow", "Right Arrow", "Q", "E", "R", "T",
                        "M", "N", "", "", "Q", "E", "Q", "E"]
            let padNames = ["A", "B", "X", "Y", "Up", "Down", "Left", "Right", "L", "R", "ZL", "ZR",
                            "Plus", "Minus", "Home", "Capture", "", "", "", ""]
            let rows: [(Int, String, String)] = [
                (0, "A", "Face buttons"), (1, "B", "Face buttons"), (2, "X", "Face buttons"), (3, "Y", "Face buttons"),
                (13, "Up", "Direction pad"), (15, "Down", "Direction pad"), (12, "Left", "Direction pad"),
                (14, "Right", "Direction pad"),
                (6, "L", "Shoulder buttons"), (7, "R", "Shoulder buttons"), (8, "ZL", "Shoulder buttons"),
                (9, "ZR", "Shoulder buttons"),
                (10, "Plus", "System buttons"), (11, "Minus", "System buttons"), (18, "Home", "System buttons"),
                (19, "Capture", "System buttons"),
                (16, "SL (left Joy-Con)", "Joy-Con side buttons"), (17, "SR (left Joy-Con)", "Joy-Con side buttons"),
                (20, "SL (right Joy-Con)", "Joy-Con side buttons"), (21, "SR (right Joy-Con)", "Joy-Con side buttons"),
            ]
            let buttons = rows.enumerated().map { button($1.0, $1.1, $1.2, connected ? (pad ? padNames[$0] : keys[$0]) : "") }
            func stick(_ id: Int) -> [String: Any] {
                let keys = id == 0 ? ["W", "S", "A", "D"] : ["I", "K", "J", "L"]
                let axes = id == 0 ? ["Axis 1-", "Axis 1+", "Axis 0-", "Axis 0+"] : ["Axis 3-", "Axis 3+", "Axis 2-", "Axis 2+"]
                let parts = connected ? (pad ? axes : keys) : ["", "", "", ""]
                return ["id": id, "name": id == 0 ? "Left stick" : "Right stick", "axis": connected && pad,
                        "up": parts[0], "down": parts[1], "left": parts[2], "right": parts[3],
                        "press": connected ? (pad ? (id == 0 ? "L3" : "R3") : (id == 0 ? "F" : "G")) : "",
                        "press_element": "",
                        "modifier": connected && !pad && id == 0 ? "Shift" : "",
                        "deadzone": 15, "range": 95, "modifier_scale": 50]
            }
            return [
                "index": index, "name": "Player \(index + 1)", "connected": connected, "type": "pro",
                "types": [["value": "pro", "label": "Pro Controller"], ["value": "joycon_dual", "label": "Dual Joy-Cons"],
                          ["value": "joycon_left", "label": "Left Joy-Con"], ["value": "joycon_right", "label": "Right Joy-Con"],
                          ["value": "handheld", "label": "Handheld"]],
                "device": connected ? (pad ? "sdl/dualsense/0/" : "keyboard/0/0/") : "", "vibration": true, "vibration_strength": 100,
                "buttons": buttons, "sticks": [stick(0), stick(1)],
                "motions": [["id": 0, "name": "Motion (left)", "binding": connected && pad ? "Motion 0" : ""],
                            ["id": 1, "name": "Motion (right)", "binding": ""]],
            ]
        }
        let devices: [[String: Any]] = [
            ["index": 0, "token": "", "name": "Any device", "kind": "any"],
            ["index": 1, "token": "keyboard/0/0/", "name": "Keyboard Only", "kind": "keyboard"],
            ["index": 2, "token": "mouse/0/0/", "name": "Keyboard/Mouse", "kind": "keyboard"],
            ["index": 3, "token": "sdl/dualsense/0/", "name": "DualSense Wireless Controller", "kind": "controller"],
        ]
        let players = (0..<8).map { player($0, connected: $0 < 2, pad: $0 == 0) }
        return MockWorld.json(["editing": true, "devices": devices, "players": players])
    }
}

@_cdecl("eg_input_begin") func mock_input_begin() -> Bool { true }
@_cdecl("eg_input_end") func mock_input_end(_ keep: Bool) {}
@_cdecl("eg_input_revert") func mock_input_revert() {}
@_cdecl("eg_input_state_json") func mock_input_state_json() -> UnsafeMutablePointer<CChar>? { out(world { MockInput.state() }) }
@_cdecl("eg_input_set_connected") func mock_input_set_connected(_ player: Int32, _ on: Bool) {}
@_cdecl("eg_input_set_type") func mock_input_set_type(_ player: Int32, _ value: UnsafePointer<CChar>?) {}
@_cdecl("eg_input_use_device") func mock_input_use_device(_ player: Int32, _ token: UnsafePointer<CChar>?) {}
@_cdecl("eg_input_use_pressed") func mock_input_use_pressed(_ player: Int32, _ ago: Int32) -> Bool { false }
@_cdecl("eg_input_claim_player_one") func mock_input_claim_player_one() -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_input_clear") func mock_input_clear(_ player: Int32, _ target: UnsafePointer<CChar>?) {}
@_cdecl("eg_input_set_stick_value") func mock_input_set_stick_value(_ player: Int32, _ stick: Int32, _ name: UnsafePointer<CChar>?, _ percent: Int32) {}
@_cdecl("eg_input_invert_stick") func mock_input_invert_stick(_ player: Int32, _ stick: Int32, _ vertical: Bool) {}
@_cdecl("eg_input_set_vibration") func mock_input_set_vibration(_ player: Int32, _ on: Bool, _ strength: Int32) {}
@_cdecl("eg_input_capture_begin") func mock_input_capture_begin(_ player: Int32, _ target: UnsafePointer<CChar>?) -> Bool { true }
@_cdecl("eg_input_capture_poll") func mock_input_capture_poll() -> Int32 { 0 }
@_cdecl("eg_input_capture_key") func mock_input_capture_key(_ key: UInt16, _ character: UInt16) {}
@_cdecl("eg_input_capture_cancel") func mock_input_capture_cancel() {}
@_cdecl("eg_input_held_chord") func mock_input_held_chord() -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_input_hotkeys_suspend") func mock_input_hotkeys_suspend(_ suspended: Bool) {}

// MARK: users

@_cdecl("eg_users_json") func mock_users_json() -> UnsafeMutablePointer<CChar>? {
    out(#"{"current":0,"max":8,"locked":"","users":[{"index":0,"uuid":"8a1b2c3d-0000-4000-8000-000000000001","name":"Mira","image":""},{"index":1,"uuid":"8a1b2c3d-0000-4000-8000-000000000002","name":"Jonas","image":""},{"index":2,"uuid":"8a1b2c3d-0000-4000-8000-000000000003","name":"Guest","image":""}]}"#)
}
@_cdecl("eg_users_add") func mock_users_add(_ name: UnsafePointer<CChar>?, _ image: UnsafePointer<CChar>?, _ uuid: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_users_rename") func mock_users_rename(_ uuid: UnsafePointer<CChar>?, _ name: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_users_set_image") func mock_users_set_image(_ uuid: UnsafePointer<CChar>?, _ path: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_users_remove") func mock_users_remove(_ uuid: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_users_select") func mock_users_select(_ index: Int32) {}

// MARK: applets

@_cdecl("eg_applet_keyboard_submit") func mock_applet_keyboard_submit(_ ok: Bool, _ text: UnsafePointer<CChar>?, _ confirmed: Bool) {}
@_cdecl("eg_applet_keyboard_inline") func mock_applet_keyboard_inline(_ reply: Int32, _ text: UnsafePointer<CChar>?, _ cursor: Int32) {}
@_cdecl("eg_applet_error_finished") func mock_applet_error_finished() {}

// MARK: tools

@_cdecl("eg_app_folders_json") func mock_app_folders_json() -> UnsafeMutablePointer<CChar>? { out("{}") }
@_cdecl("eg_tools_verify_installed") func mock_tools_verify_installed() {}
@_cdecl("eg_tools_verify_game") func mock_tools_verify_game(_ path: UnsafePointer<CChar>?) {}
@_cdecl("eg_amiibo_state") func mock_amiibo_state() -> Int32 { 0 }
@_cdecl("eg_amiibo_load") func mock_amiibo_load(_ path: UnsafePointer<CChar>?) -> UnsafeMutablePointer<CChar>? { out("") }
@_cdecl("eg_amiibo_remove") func mock_amiibo_remove() {}
