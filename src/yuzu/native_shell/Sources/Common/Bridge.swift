// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Typed Swift wrappers over the C bridge (bridge/eg_bridge.h, module GlantineBridge). The rest of
// the Swift code uses these and never calls eg_* directly. All main thread.

import AppKit
import GlantineBridge
import Foundation

enum Bridge {
    /// Takes ownership of a bridge string (frees it).
    static func take(_ pointer: UnsafeMutablePointer<CChar>?) -> String {
        guard let pointer else { return "" }
        defer { eg_free(pointer) }
        return String(cString: pointer)
    }

    static func decode<T: Decodable>(_ type: T.Type, _ pointer: UnsafeMutablePointer<CChar>?) -> T? {
        let text = take(pointer)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            return try decoder.decode(T.self, from: Data(text.utf8))
        } catch {
            Log.write("bridge: cannot decode \(T.self): \(error)")
            return nil
        }
    }

    static func json(_ value: some Encodable) -> String {
        (try? String(data: JSONEncoder().encode(value), encoding: .utf8)) ?? "null"
    }
}

// MARK: - App

struct AboutInfo: Decodable {
    var name: String
    var variant: String
    var version: String
    var build: String
    var buildFull: String
    var branch: String
    var description: String
    var buildDate: String
    var compiler: String
    var driver: String
    var driverDetail: String
    var renderer: String
    var os: String
    var machine: String
    var copyText: String
    /// The package's folder of licence texts ("" in a build-tree app).
    var licenses: String
    /// Where the source of this build is published ("" when the build names none).
    var sourceUrl: String
}

struct LogFiles: Decodable {
    var dir: String
    var file: String
    var previous: String
}

struct CrashReport: Decodable {
    var path: String
    var time: Int64
}

struct PreviousRun: Decodable {
    var crashed: Bool
    var report: String
}

enum AppBridge {
    /// The single termination path (queued; the user may still decline it).
    static func quit() { eg_app_quit() }
    static func relaunch() { eg_app_relaunch() }
    static func answerNext(stop: Bool) { eg_app_next_answer(stop) }
    /// An update is being installed: no other instance is opened, for a game or for settings.
    static func updateRelaunch() { eg_app_update_relaunch() }
    /// The update session aborted: settings relaunches work again.
    static func updateRelaunchCancelled() { eg_app_update_relaunch_cancelled() }
    static var modalActive: Bool { eg_app_modal_active() }
    static var glassAtStart: Bool { eg_app_glass_at_start() }
    /// EDEN_NX2_NATIVE_SHELL_BAR=1: the game bar is always shown (frame-time A/B runs).
    static var barForced: Bool { eg_app_bar_forced() }
    /// EDEN_NX2_UI_SCRIPT runs: no activation, windows are never brought to the front.
    static let testMode = !Bridge.take(eg_settings_ui_script()).isEmpty
    /// A scripted run that must never take the focus: windows open at the back and the app does
    /// not activate. A script whose first step is "foreground" (someone watches the run) behaves
    /// like the app does for a user.
    static let quiet: Bool = {
        let path = Bridge.take(eg_settings_ui_script())
        guard !path.isEmpty else { return false }
        let first = (try? String(contentsOfFile: path, encoding: .utf8))?
            .split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
            .first { !$0.isEmpty && !$0.hasPrefix("#") }
        return first?.split(separator: " ").first != "foreground"
    }()
    static func about() -> AboutInfo? { Bridge.decode(AboutInfo.self, eg_app_about_json()) }
    static func logFiles() -> LogFiles? { Bridge.decode(LogFiles.self, eg_app_log_json()) }
    static func crashReports(limit: Int) -> [CrashReport] {
        Bridge.decode([CrashReport].self, eg_app_crash_reports_json(Int32(limit))) ?? []
    }
    static func previousRun() -> PreviousRun? {
        Bridge.decode(PreviousRun.self, eg_app_previous_run_json())
    }
}

/// The emulator's folders, shown in Finder.
enum Folders: String {
    case data, nand, sdmc, mods, logs, screenshots

    func show() {
        let paths = Bridge.decode([String: String].self, eg_app_folders_json()) ?? [:]
        guard let path = paths[rawValue], !path.isEmpty else { return }
        let url = URL(fileURLWithPath: path, isDirectory: true)
        // A folder nothing was written to yet (screenshots, mods) is made so it can be shown.
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }
}

/// Integrity checks (their progress and outcome are the task sheet's) and amiibo files.
enum ToolsBridge {
    static func verifyInstalled() { eg_tools_verify_installed() }
    static func verifyGame(_ path: String) { eg_tools_verify_game(path) }

    enum Amiibo: Int32 { case none = 0, wanted = 1, present = 2 }
    static var amiibo: Amiibo { Amiibo(rawValue: eg_amiibo_state()) ?? .none }
    /// Returns the reason when it failed.
    static func loadAmiibo(_ path: String) -> String? {
        let error = Bridge.take(eg_amiibo_load(path))
        return error.isEmpty ? nil : error
    }
    static func removeAmiibo() { eg_amiibo_remove() }
}

// MARK: - Commands

struct CommandState {
    var known = false
    var enabled = false
    var checked = false
}

/// Menu commands implemented by the host app, by stable id (see eg_command_list_json).
enum Commands {
    static func state(_ id: String) -> CommandState {
        let bits = eg_command_state(id)
        return CommandState(known: bits & UInt32(EG_COMMAND_KNOWN) != 0,
                            enabled: bits & UInt32(EG_COMMAND_ENABLED) != 0,
                            checked: bits & UInt32(EG_COMMAND_CHECKED) != 0)
    }

    static func perform(_ id: String, _ argument: String = "") {
        eg_command_perform(id, argument)
    }
}

// MARK: - Session

struct SessionState: Equatable {
    enum Phase: Int32 {
        case idle = 0, running = 1, paused = 2, stopping = 3
    }

    var phase: Phase = .idle
    var programId: UInt64 = 0
    var docked = false
    var uncapped = false
    var muted = false
    var volume = 100
    var perfOverlay = false
    var gameWindow = false
    var firstBoot = false
    var orphaned = false
    /// Why the game is paused (EG_PAUSE_*); .user while it is not.
    var pauseReason: PauseReason = .user

    enum PauseReason: Int32 {
        case user = 0, background = 1, sleep = 2, controller = 3, away = 4
    }

    var active: Bool { phase != .idle }
}

/// What eg_shell_confirm asks about (EG_CONFIRM_*).
enum ConfirmAction: Int32 {
    case stop = 0, restart = 1, quit = 2, relaunch = 3
}

/// eg_shell_load_failed.
struct LoadFailure: Decodable {
    var title: String
    var path: String
    var reason: String
    var code: String
    var detail: String
    /// Which help fits: "keys", "file", "format", "driver", "relaunch", "busy", "later" or "".
    var kind: String?
}

enum SessionBridge {
    static func state() -> SessionState {
        let raw = eg_session_state()
        return SessionState(phase: SessionState.Phase(rawValue: raw.phase) ?? .idle,
                            programId: raw.program_id, docked: raw.docked,
                            uncapped: raw.uncapped, muted: raw.muted, volume: Int(raw.volume),
                            perfOverlay: raw.perf_overlay, gameWindow: raw.game_window,
                            firstBoot: raw.first_boot, orphaned: raw.orphaned,
                            pauseReason: SessionState.PauseReason(rawValue: raw.pause_reason) ?? .user)
    }

    static var title: String { Bridge.take(eg_session_title()) }
    static var path: String { Bridge.take(eg_session_path()) }

    static func boot(_ path: String, globalConfig: Bool = false) { eg_session_boot(path, globalConfig) }
    static func setPaused(_ paused: Bool) { eg_session_set_paused(paused) }
    static func stop() { eg_session_stop() }
    static func restart() { eg_session_restart() }
    static func screenshot() { eg_session_screenshot() }
    /// Game bar "Use as Cover": the picture arrives as eg_shell_cover_captured.
    static func captureCover() { eg_session_capture_cover() }
    /// The game bar takes the controllers, or gives them back to the game.
    @discardableResult
    static func takePads(_ taken: Bool) -> Bool { eg_session_take_pads(taken) }
    /// The bar asked a question: accept and back count again after both were up once.
    static func rearmPads() { eg_session_rearm_pads() }
    /// Ends the first-start shader step early (loading stage 3); the game then starts.
    static func skipPrecache() { eg_session_skip_precache() }
    static func setDocked(_ docked: Bool) { eg_session_set_docked(docked) }
    static func setUncapped(_ uncapped: Bool) { eg_session_set_uncapped(uncapped) }
    static func setMuted(_ muted: Bool) { eg_session_set_muted(muted) }
    static func setVolume(_ volume: Int) { eg_session_set_volume(Int32(volume)) }
    /// Heard at once, not saved (a value on its way; setVolume saves the one it ends on).
    static func tryVolume(_ volume: Int) { eg_session_try_volume(Int32(volume)) }
    static func setPerfOverlay(_ shown: Bool) { eg_session_set_perf_overlay(shown) }
    /// The user agreed to an eg_shell_confirm request.
    static func confirmed(_ action: ConfirmAction) { eg_session_confirmed(action.rawValue) }
    static func forceStop() { eg_session_force_stop() }
    /// A pause only the player ends: .sleep / .away (what the Mac's notifications do; UI scripts)
    /// or .controller (pauseForLostSeat). True when the game is now held for that reason.
    @discardableResult
    static func autoPause(_ reason: SessionState.PauseReason) -> Bool { eg_session_auto_pause(reason.rawValue) }
    /// Where the game window will appear at the next start: its frame on screen and the height
    /// of its title bar. Nil: not known.
    static var gameWindowFrame: (frame: NSRect, titleBar: CGFloat)? {
        var values = [Double](repeating: 0, count: 5)
        guard eg_session_game_window_frame(&values) else { return nil }
        return (NSRect(x: values[0], y: values[1], width: values[2], height: values[3]), CGFloat(values[4]))
    }

    /// Command-line boot: true/false from its launch parameters, nil = the setting. Once.
    static func takeLaunchFullScreen() -> Bool? {
        let value = eg_session_take_launch_full_screen()
        return value < 0 ? nil : value == 1
    }
}

// MARK: - Library

struct LibraryAddOn: Decodable, Hashable {
    var kind: String // "update" | "dlc" | "mod" | "cheats"
    var name: String
    var version: String
    var enabled: Bool
    var included: Bool
}

/// One game of the library (eg_library_games_json). Display rules are in LibraryModel.swift.
struct LibraryGame: Decodable, Identifiable, Hashable {
    var path: String
    var otherPaths: [String]
    var programId: String
    var title: String
    var titleSource: String // "embedded" | "package_name" | "file_name" | "folder_name"
    var userTitle: String
    var publisher: String
    var displayVersion: String
    var platform: String // "unknown" | "switch" | "switch2"
    var format: String
    var size: UInt64
    var icon: String
    var iconPath: String
    var iconSource: String = "" // "user" | "game" | "auto" | "" (generated cover)
    var coverAutoAllowed: Bool = false
    var status: String // "ok" | "needs_keys" | "unreadable" | "missing"
    var statusReason: String
    var addons: [LibraryAddOn]
    var playTime: UInt64
    var lastPlayed: Int64
    var launchCount: UInt64
    var group: String
    var favorite: Bool
    var removable: Bool
    /// Save history: end of the newest kept session copy (unix, 0 = none), its play time, and
    /// the newest picture of where the player stopped ("" = none).
    var lastSession: Int64 = 0
    var lastSessionPlayed: Int64 = 0
    var lastPicture: String = ""

    var id: String { path }
}

enum LibraryBridge {
    static func games() -> [LibraryGame] {
        Bridge.decode([LibraryGame].self, eg_library_games_json()) ?? []
    }
    /// The same as text, as the bridge hands it over (UI-script "gamesjson").
    static func gamesJson() -> String { Bridge.take(eg_library_games_json()) }

    static var scanning: Bool { eg_library_scanning() }
    static func refresh() { eg_library_refresh() }
    /// Recently played files, newest first.
    static func recent() -> [String] { Bridge.decode([String].self, eg_library_recent_json()) ?? [] }
    /// Game files, loose dumps and folders of games; updates/DLC attach to their game. Queued.
    static func add(_ paths: [String]) { eg_library_add(Bridge.json(paths)) }
    static func remove(_ game: LibraryGame) { eg_library_remove(game.path) }
    static func setFavorite(_ game: LibraryGame, _ on: Bool) { eg_library_set_favorite(game.programId, on) }
    static func setUserTitle(_ game: LibraryGame, _ title: String) {
        eg_library_set_user_title(game.path, game.programId, title)
    }
    /// The game's cover from a square image file (Covers.swift); "" removes it. Thread-safe;
    /// the file is read before this returns.
    nonisolated static func setCover(programId: String, path: String, automatic: Bool) -> Bool {
        eg_library_set_cover(programId, path, automatic)
    }
    static func setAddOn(_ game: LibraryGame, _ addon: LibraryAddOn, enabled: Bool) {
        eg_library_set_addon_enabled(game.programId, addon.name, addon.version, enabled)
    }
    static func openSaveData(_ game: LibraryGame) { eg_library_open_save_data(game.programId, game.path) }
    static func openModFolder(_ game: LibraryGame) { eg_library_open_mod_folder(game.programId, game.path) }
    /// The game's own shader cache folder ("" without a title ID).
    static func shaderCachePath(_ game: LibraryGame) -> String {
        Bridge.take(eg_library_shader_cache_path(game.programId))
    }
}

// MARK: - Save history

/// A kept copy of a game's save (eg_history_json).
struct HistorySession: Decodable, Identifiable, Equatable {
    var id: String
    var kind: String
    var started: Int64
    var ended: Int64
    var playedSeconds: Int64
    var userName: String
    var picture: String
    var bytes: Int64
    var unclean: Bool
    var restorable: Bool
}

struct HistoryList: Decodable, Equatable {
    var sessions: [HistorySession]
    var undo: String
    var bytes: Int64
    /// An interrupted restore of this game could not be undone: the game does not start until
    /// HistoryBridge.keepAsIs.
    var pending: Bool
}

enum HistoryBridge {
    static func list(_ game: LibraryGame) -> HistoryList {
        Bridge.decode(HistoryList.self, eg_history_json(game.programId))
            ?? HistoryList(sessions: [], undo: "", bytes: 0, pending: false)
    }
    /// "" on success, else the reason. Idle only.
    static func restore(_ game: LibraryGame, _ id: String) -> String {
        Bridge.take(eg_history_restore(game.programId, id))
    }
    static func undo(_ game: LibraryGame) -> String { Bridge.take(eg_history_undo(game.programId)) }
    static func clear(_ game: LibraryGame) -> String { Bridge.take(eg_history_clear(game.programId)) }
    /// After an interrupted restore that could not be undone: the save stays as it is on disk.
    static func keepAsIs() -> String { Bridge.take(eg_history_keep_as_is()) }
}

// MARK: - Settings

struct RegistryRow: Decodable, Identifiable {
    struct SettingInfo: Decodable {
        var typeId: String
        var isEnum: Bool
        var ranged: Bool
        var integral: Bool
        var floating: Bool
        var min: String
        var max: String
        var `default`: String
        var switchable: Bool
    }

    struct Option: Decodable, Hashable {
        var value: String
        var label: String
    }

    var id: String
    var kind: String
    var name: String
    var label: String
    var description: String
    var type: String
    var choices: [String]
    var min: String
    var max: String
    var on: String
    var off: String
    var `default`: String
    var defaultText: String
    var shipped: String
    var tier: String
    var pane: String
    var section: String
    var order: Int
    var subsystem: String
    var apply: String
    var read: String
    var risk: String
    var perGame: Bool
    var quick: Bool
    var systemApply: Bool
    var options: [Option]
    var setting: SettingInfo?
}

struct EffectiveValue: Decodable {
    var value: String
    var set: Bool
    var source: String
    var locked: Bool
    var `default`: String
    var next: String?
    var nextSet: Bool
    /// Setting rows: the value for all games (what change() writes); differs from `value` while
    /// the running game has its own.
    var global: String?
}

/// One row's value for one game (eg_game_settings_json).
struct GameValue: Decodable {
    /// The game has its own value; otherwise it follows the value for all games.
    var custom: Bool
    var value: String
    var global: String
}

/// A game's own settings (its per-game config). Only while the app is idle.
enum GameSettingsBridge {
    /// nil: not now (a game runs, starts or stops).
    static func values(_ game: LibraryGame) -> [String: GameValue]? {
        Bridge.decode([String: GameValue]?.self, eg_game_settings_json(game.path, game.programId)) ?? nil
    }

    /// `value` nil: same as all games again.
    static func change(_ game: LibraryGame, _ id: String, _ value: String?) -> ChangeResult {
        ChangeResult(eg_game_settings_change(game.path, game.programId, id, value))
    }
}

struct GameFolder: Decodable, Hashable, Identifiable {
    var path: String
    var deepScan: Bool
    var id: String { path }
}

struct PlayerSlot: Decodable, Identifiable {
    var index: Int
    var name: String
    var connected: Bool
    var type: String
    var devices: [String]
    var id: Int { index }
}

struct ControllerHotkey: Decodable, Identifiable {
    var group: String
    var name: String
    var controller: String
    var id: String { group + "/" + name }
}

struct BuildInfoItem: Decodable, Identifiable {
    var group: String
    var name: String
    var value: String
    var id: String { group + "/" + name }
}

struct PendingSetting: Decodable {
    var id: String
    var value: String
}

enum ChangeResult {
    case applied, queued, rejected
    /// The last game had to be terminated: nothing changes until a relaunch.
    case busy

    init(_ code: Int32) {
        switch code {
        case Int32(EG_CHANGE_APPLIED): self = .applied
        case Int32(EG_CHANGE_QUEUED): self = .queued
        case Int32(EG_CHANGE_BUSY): self = .busy
        default: self = .rejected
        }
    }
}

struct BridgeError: Error, CustomStringConvertible {
    var description: String
}

enum SettingsBridge {
    static func registry() -> [RegistryRow] {
        Bridge.decode([RegistryRow].self, eg_settings_registry_json()) ?? []
    }

    static func query(_ id: String) -> EffectiveValue? {
        Bridge.decode(EffectiveValue?.self, eg_settings_query_json(id)) ?? nil
    }

    static func query(_ ids: [String]) -> [String: EffectiveValue] {
        Bridge.decode([String: EffectiveValue].self, eg_settings_query_many_json(Bridge.json(ids))) ?? [:]
    }

    static func bool(_ id: String) -> Bool { eg_settings_bool(id) }

    @discardableResult
    static func change(_ id: String, _ value: String) -> ChangeResult {
        ChangeResult(eg_settings_change(id, value))
    }

    @discardableResult
    static func reset(_ id: String) -> ChangeResult { ChangeResult(eg_settings_reset(id)) }

    /// Several Setting rows, one save.
    @discardableResult
    static func reset(_ ids: [String]) -> ChangeResult {
        ChangeResult(eg_settings_reset_many(Bridge.json(ids)))
    }

    static func pending() -> [PendingSetting] {
        Bridge.decode([PendingSetting].self, eg_settings_pending_json()) ?? []
    }

    static func discardPending() { eg_settings_discard_pending() }

    static func writeUserValue(_ id: String, _ value: String) throws {
        try check { eg_settings_write_user_value(id, value, $0) }
    }

    static func removeUserValue(_ id: String) throws {
        try check { eg_settings_remove_user_value(id, $0) }
    }

    static func setUserFlag(_ id: String, _ on: Bool) throws {
        try check { eg_settings_set_user_flag(id, on, $0) }
    }

    static var relaunchPending: Bool { eg_settings_relaunch_pending() }

    /// EDEN_NX2_UI_SCRIPT (Settings/UIScript.swift); "" when unset.
    static var uiScript: String { Bridge.take(eg_settings_ui_script()) }
    static var uiScriptNext: Int {
        get { Int(eg_settings_ui_script_next()) }
        set { eg_settings_set_ui_script_next(UInt64(newValue)) }
    }

    static func gameFolders() -> [GameFolder] {
        Bridge.decode([GameFolder].self, eg_settings_game_folders_json()) ?? []
    }

    /// Queued; the folders are saved and rescanned.
    static func removeGameFolder(_ path: String) { eg_settings_remove_game_folder(path) }
    static func setGameFolderDeep(_ path: String, _ deep: Bool) {
        eg_settings_set_game_folder_deep(path, deep)
    }

    static func players() -> [PlayerSlot] {
        Bridge.decode([PlayerSlot].self, eg_settings_players_json()) ?? []
    }

    static func hotkeys() -> [ControllerHotkey] {
        Bridge.decode([ControllerHotkey].self, eg_settings_hotkeys_json()) ?? []
    }

    static func setControllerHotkey(_ name: String, _ buttons: String) {
        eg_settings_set_controller_hotkey(name, buttons)
    }

    static func buildInfo() -> [BuildInfoItem] {
        Bridge.decode([BuildInfoItem].self, eg_settings_build_info_json()) ?? []
    }

    private static func check(_ call: (UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Bool) throws {
        var error: UnsafeMutablePointer<CChar>?
        if !withUnsafeMutablePointer(to: &error, call) {
            throw BridgeError(description: Bridge.take(error))
        }
    }
}

// MARK: - Setup

struct SetupStatus: Decodable {
    var keys = false
    var firmware = false
    var firmwareVersion = ""
}

enum SetupBridge {
    static func status() -> SetupStatus {
        Bridge.decode(SetupStatus.self, eg_setup_status_json()) ?? SetupStatus()
    }

    /// prod.keys (the file or its folder). Returns the reason when it failed.
    static func installKeys(_ path: String) -> String? {
        let error = Bridge.take(eg_setup_install_keys(path))
        return error.isEmpty ? nil : error
    }

    /// A firmware folder or .zip (queued). Progress and the result arrive as task events, which
    /// the shell shows as a sheet.
    static func installFirmware(_ path: String) { eg_setup_install_firmware(path) }

    /// Asks the running task to stop at its next step.
    static func cancelTask() { eg_task_cancel() }
}

// MARK: - Move-in

enum MoveInBridge {
    /// What the other emulators on this Mac have to bring over (eg_movein_scan_json), as JSON.
    static func scanJSON() -> String { Bridge.take(eg_movein_scan_json()) }
    /// Copies from one source (queued; progress and the outcome are task events of kind "movein").
    static func run(_ choiceJSON: String) { eg_movein_run(choiceJSON) }
    /// Undoes the newest move-in (queued; task events of kind "movein").
    static func undo() { eg_movein_undo() }
    /// The newest move-in's manifest (eg_movein_state_json), as JSON.
    static func stateJSON() -> String { Bridge.take(eg_movein_state_json()) }
}
