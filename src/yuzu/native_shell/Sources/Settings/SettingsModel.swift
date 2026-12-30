// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Model of the Settings window: the switch registry (labels, panes, tiers, apply classes come
// from src/common/nx2_switch_registry.jsonl) with the effective values, and the changes the
// window makes. Every change saves at once: Setting rows through eg_settings_change (queued
// while a game runs when they apply at the next start), env rows through the user switch file
// (they apply after a relaunch).

import AppKit
import Observation
import SwiftUI

/// Panes of the Settings window, in sidebar order. switches/buildInfo form the hidden
/// Developer group ("Show features for developers").
enum SettingsPane: String, CaseIterable, Identifiable {
    case overview, graphics, audio, input, overlays, system, firmware, profiles, library, general,
         shortcuts, advanced, help, switches, buildInfo

    var id: String { rawValue }

    /// Sidebar groups: start, play, console, app, help.
    static let groups: [[SettingsPane]] = [[.overview], [.graphics, .audio, .input, .overlays],
                                           [.system, .firmware, .profiles, .library],
                                           [.general, .shortcuts, .advanced], [.help]]
    static let standard: [SettingsPane] = groups.flatMap { $0 }
    /// Panes whose rows come from the registry (search covers these).
    static let registry: [SettingsPane] = [.graphics, .audio, .input, .overlays, .system, .firmware,
                                           .profiles, .library, .general, .shortcuts, .advanced]
    static let developer: [SettingsPane] = [.switches, .buildInfo]

    var title: String {
        switch self {
        case .overview: "Overview"
        case .overlays: "Overlays"
        case .help: "Help"
        case .general: "General"
        case .system: "System"
        case .graphics: "Graphics"
        case .input: "Input"
        case .audio: "Audio"
        case .firmware: "Firmware"
        case .profiles: "Users"
        case .library: "Library & Data"
        case .shortcuts: "Shortcuts"
        case .advanced: "Advanced"
        case .switches: "Switches"
        case .buildInfo: "Build Info"
        }
    }

    var symbol: String {
        switch self {
        case .overview: "glyph.rose"
        case .overlays: "glyph.overlay"
        case .help: "glyph.lifebuoy"
        case .general: "glyph.gear"
        case .system: "glyph.chip"
        case .graphics: "glyph.display"
        case .input: "glyph.controller"
        case .audio: "glyph.speaker"
        case .firmware: "glyph.key"
        case .profiles: "glyph.people"
        case .library: "glyph.shelf"
        case .shortcuts: "glyph.keycap"
        case .advanced: "glyph.sliders"
        case .switches: "switch.2"
        case .buildInfo: "hammer.fill"
        }
    }

    /// One line under the pane's title: what the pane is for.
    var subtitle: String {
        switch self {
        case .overview: "Setup status, graphics presets, and troubleshooting."
        case .graphics: "Visual quality, resolution, and performance."
        case .audio: "Volume, audio output, and microphone."
        case .input: "Controllers, motion, vibration, keyboard, and mouse."
        case .overlays: "On-screen FPS, shader activity, notices, and game bar."
        case .system: "Console mode, language, region, and hardware options."
        case .firmware: "Console keys and system firmware."
        case .profiles: "User profiles and save data."
        case .library: "Game folders, saves, caches, and mods."
        case .general: "Window behavior, auto-pause, and confirmations."
        case .shortcuts: "Keyboard shortcuts and controller hotkeys."
        case .advanced: "Reset settings, log privacy, and developer tools."
        case .help: "Fix common issues by choosing what you're seeing."
        case .switches: "All internal switches by raw name."
        case .buildInfo: "Version, graphics driver, and build details."
        }
    }

    /// Registry pane name ("developer" rows are the Switches table).
    var registryPane: String {
        switch self {
        case .switches: "developer"
        case .buildInfo, .overview, .help: ""
        default: rawValue
        }
    }
}

/// One registry row with its current state, as the window shows it.
struct SettingItem: Identifiable {
    var info: RegistryRow
    var effective: EffectiveValue?
    /// Editing one game's settings: the value for all games the row falls back to, and whether
    /// the game has its own. Both nil when the window edits the values for all games.
    var inherited: String?
    var custom: Bool?

    /// The row belongs to a game's own settings.
    var forGame: Bool { custom != nil }

    var id: String { info.id }
    var isEnv: Bool { info.kind == "env" }
    var isDeveloper: Bool { info.tier == "developer" || info.tier == "test" }
    var locked: Bool { effective?.locked ?? false }

    /// The value the control shows: env rows the value after a relaunch (nil = unset), setting
    /// rows the value for all games, or the queued one while a game runs.
    var shown: String? {
        guard let effective else { return nil }
        if forGame { return effective.value }
        if isEnv {
            if effective.next != nil {
                return effective.nextSet ? effective.next : nil
            }
            return effective.set ? effective.value : nil
        }
        if effective.nextSet, let next = effective.next {
            return next
        }
        return effective.global ?? effective.value
    }

    /// Default the row falls back to: the shipped bundle value or the code default.
    var defaultValue: String {
        if let inherited { return inherited }
        if let setting = info.setting { return setting.default }
        return effective?.default ?? info.default
    }

    var modified: Bool {
        if let custom { return custom }
        return locked || (shown ?? defaultValue) != defaultValue
    }

    /// A change waits for the next game start (queued) or a relaunch (env, user file edited).
    var pendingStart: Bool { !isEnv && !forGame && (effective?.nextSet ?? false) }
    var pendingRelaunch: Bool { isEnv && effective?.next != nil }

    /// The running game uses its own (per-game) value.
    var gameOverride: Bool { !forGame && effective?.source == "game_override" }

    enum Control {
        case toggle, picker, flags, slider(ClosedRange<Double>, Double), text
    }

    var control: Control {
        if isEnv {
            switch info.type {
            case "bool", "presence": return .toggle
            case "enum": return .picker
            case "flags": return .flags
            default: return .text
            }
        }
        guard let setting = info.setting else { return .text }
        if setting.typeId == "bool" { return .toggle }
        if !info.options.isEmpty { return .picker }
        if setting.ranged, let low = Double(setting.min), let high = Double(setting.max),
           high > low, high - low <= 1000 {
            return .slider(low...high, setting.integral ? 1 : (high - low) / 100)
        }
        return .text
    }

    var isOn: Bool {
        if isEnv {
            if info.type == "presence" { return shown != nil }
            guard let shown else { return defaultValue == info.on }
            return shown != info.off
        }
        return (shown ?? defaultValue) == "true"
    }

    /// Value names without their bracketed sizes (they do not hold on the console in view; set
    /// by the model, SettingsGuide.consoleRules).
    var plainValues = false

    func label(of value: String?) -> String {
        guard let value else { return "unset" }
        if let option = info.options.first(where: { $0.value == value }) {
            return plainValues ? (option.label.components(separatedBy: " (").first ?? option.label) : option.label
        }
        if value.isEmpty { return "(empty)" }
        switch info.setting?.typeId {
        case "bool": return value == "true" ? "On" : "Off"
        default: return value
        }
    }

    var applyText: String { SettingItem.applyText(info.apply) }

    static func applyText(_ apply: String) -> String {
        switch apply {
        case "immediately": "Immediately"
        case "next_game_start": "Next game start"
        default: "After relaunch"
        }
    }

    var sourceText: String {
        switch effective?.source {
        case "code_default": "Code default"
        case "bundle_template": "Bundle template"
        case "bundle_default": "Shipped default"
        case "user_file": "User switch file"
        case "environment": "Environment (locked)"
        case "user_setting": "Your setting"
        case "game_override": "Running game's own value"
        default: "-"
        }
    }

    func matches(_ query: String) -> Bool {
        info.label.localizedCaseInsensitiveContains(query) ||
            info.description.localizedCaseInsensitiveContains(query) ||
            info.id.localizedCaseInsensitiveContains(query) ||
            info.name.localizedCaseInsensitiveContains(query)
    }
}

/// Whose values a model edits: the values for all games (the Settings window), or one game's
/// own (the Library's "Settings for this game": only rows that can differ per game).
enum SettingsTarget: Equatable {
    case allGames
    case game(LibraryGame)
}

@MainActor @Observable
final class SettingsModel {
    private(set) var items: [SettingItem] = []
    private var index: [String: Int] = [:]
    private(set) var pendingCount = 0
    private(set) var relaunchCount = 0
    private(set) var environmentCount = 0
    private(set) var folders: [GameFolder] = []
    private(set) var players: [PlayerSlot] = []
    private(set) var hotkeys: [ControllerHotkey] = []
    private(set) var buildInfo: [BuildInfoItem] = []
    private(set) var about: AboutInfo?

    /// The HUD pieces as the Overlays pane previews them (real settings, sample values).
    let hudPreview = HUDModel()

    /// What the window changed, newest last: a name and the values the rows showed before
    /// (nil = they were at their default). Help offers the last one as Undo.
    struct Change {
        var name: String
        var before: [(id: String, value: String?)]
    }
    private(set) var changes: [Change] = []
    private var grouping: Change?
    private var undoing = false

    let target: SettingsTarget
    /// A game's settings cannot be read or changed now (a game runs, starts or stops).
    private(set) var gameBusy = false
    var pane: SettingsPane? = .overview {
        didSet {
            // Which way the new pane lies in the sidebar (it arrives from there).
            let order = SettingsPane.standard + SettingsPane.developer
            if let old = oldValue.flatMap(order.firstIndex(of:)), let new = pane.flatMap(order.firstIndex(of:)),
               old != new {
                paneStep = new > old ? 1 : -1
            }
            // A controller that was on a row is on the panes again.
            if pane != oldValue, padRow != nil { padLeavesRows() }
        }
    }
    private(set) var paneStep = 1

    init(target: SettingsTarget = .allGames) {
        self.target = target
        if case let .game(game) = target {
            // A game's sheet is its console's view.
            chosenConsole = game.platform == "switch" ? .switch1 : .switch2
        } else {
            chosenConsole = UserDefaults.standard.string(forKey: "SettingsConsole").flatMap(GameConsole.init) ?? .switch2
        }
    }

    /// The console whose view is shown: the running game's while one runs (what is on screen is
    /// what runs), else the one the user chose (Switch 2 unless they chose the other).
    var console: GameConsole { runningConsole ?? chosenConsole }

    /// The user's choice; remembered. A game's own sheet has the game's console instead.
    var chosenConsole: GameConsole {
        didSet {
            if target == .allGames { UserDefaults.standard.set(chosenConsole.rawValue, forKey: "SettingsConsole") }
            markPlainValues()
        }
    }

    /// Set while a game from the library runs (a game started from a file has no known console
    /// here, and the user's choice stays).
    var runningConsole: GameConsole? {
        didSet { markPlainValues() }
    }

    /// Follows the running game, if it is one the library knows.
    func follow(_ game: LibraryGame?) {
        let next: GameConsole? = game.map { $0.platform == "switch" ? .switch1 : .switch2 }
        if next != runningConsole { runningConsole = next }
    }

    private func markPlainValues() {
        for i in items.indices {
            let plain = SettingsGuide.rule(items[i].id)?.plainValues == console
            if items[i].plainValues != plain { items[i].plainValues = plain }
        }
    }

    /// Developer features are on: rows that a combined setting stands for are listed as well.
    private var showsMembers: Bool { Shell.shared?.preferences.showDeveloperFeatures ?? false }

    /// The row has a place of its own in this view (not only inside a combined setting).
    func standsAlone(_ item: SettingItem) -> Bool {
        showsMembers || !SettingsGuide.combinedMembers.contains(item.id)
    }
    var search = ""
    /// Counts requests to put the keyboard into the search field (Edit > Find).
    var searchFocus = 0
    /// While a game runs: show every row (true) or only rows that apply immediately.
    var showAll = false
    var expandedAdvanced: Set<SettingsPane> = []
    /// Text being edited per row (committed with Return).
    var drafts: [String: String] = [:]
    var errors: [String: String] = [:]
    /// Rows whose "Learn more" is open.
    var expandedRows: Set<String> = []
    /// The row a pane should bring into view (UI scripts: "scrollto <id>").
    var scrollTarget: String?
    /// Help: the symptom that is open.
    var openSymptom: String?
    /// Firmware pane: why the last key install failed ("" = none).
    var setupError = ""
    /// Advanced pane: what Reset All could not reset ("" = all done).
    var resetError = ""

    // Developer > Switches filters
    var switchesSearch = ""
    var switchesSubsystem = ""
    var switchesModifiedOnly = false

    /// Pulls the registry (its picker options include the audio devices and users) and the
    /// values. Called when the window opens.
    func reload() {
        var rows = SettingsBridge.registry()
        if case .game = target {
            // Rows that can differ per game, as far as they act on this game's console.
            rows = rows.filter { $0.perGame && $0.kind == "setting" && ($0.tier == "user" || $0.tier == "advanced")
                && SettingsGuide.listed($0.id, on: console) }
        }
        items = rows.map { SettingItem(info: $0, effective: nil) }
        index = Dictionary(uniqueKeysWithValues: items.enumerated().map { ($1.id, $0) })
        buildInfo = SettingsBridge.buildInfo()
        about = AppBridge.about()
        refresh()
    }

    /// Values only (after eg_shell_settings_changed).
    func refresh() {
        if items.isEmpty {
            // Not for a game: its rows can all be filtered away, and reload() ends here again.
            if case .game = target { return }
            return reload()
        }
        if case let .game(game) = target {
            return refreshGame(game)
        }
        let values = SettingsBridge.query(items.map(\.id))
        for i in items.indices {
            items[i].effective = values[items[i].id]
        }
        markPlainValues()
        pendingCount = items.filter(\.pendingStart).count
        relaunchCount = items.filter(\.pendingRelaunch).count
        environmentCount = items.filter(\.locked).count
        folders = SettingsBridge.gameFolders()
        players = SettingsBridge.players()
        hotkeys = SettingsBridge.hotkeys()
        if pane == .overlays {
            hudPreview.loadSample()
        }
    }

    /// One game's values: its own where it has one, else the value for all games.
    private func refreshGame(_ game: LibraryGame) {
        guard let values = GameSettingsBridge.values(game) else {
            gameBusy = true
            return
        }
        gameBusy = false
        for i in items.indices {
            guard let value = values[items[i].id] else { continue }
            items[i].inherited = value.global
            items[i].custom = value.custom
            items[i].effective = EffectiveValue(value: value.value, set: value.custom,
                                                source: value.custom ? "game_override" : "user_setting",
                                                locked: false, default: value.global, next: nil,
                                                nextSet: false, global: nil)
        }
        // Rows the bridge did not report cannot differ per game in this build.
        items.removeAll { $0.custom == nil }
        markPlainValues()
        index = Dictionary(uniqueKeysWithValues: items.enumerated().map { ($1.id, $0) })
    }

    /// Writes a game's own value (nil: same as all games again).
    private func changeGame(_ game: LibraryGame, _ item: SettingItem, _ value: String?) {
        switch GameSettingsBridge.change(game, item.id, value) {
        case .rejected: errors[item.id] = "Invalid value for this setting."
        case .busy: errors[item.id] = "Close any running game and wait for library scanning to finish."
        default: break
        }
        refresh()
    }

    func item(_ id: String) -> SettingItem? {
        index[id].map { items[$0] }
    }

    func rows(for pane: SettingsPane, developer: Bool) -> [SettingItem] {
        // Developer rows are listed whole (the Switches table is not a console's view).
        items.filter { $0.info.pane == pane.registryPane && (developer || !$0.isDeveloper)
            && ($0.isDeveloper || SettingsGuide.listed($0.id, on: console))
            // Who plays, and whether to ask, are part of the pane's users list.
            && !(pane == .profiles && !developer && UsersSection.ownRows.contains($0.id))
            // A combined setting stands for these; on their own only with developer features.
            && standsAlone($0) }
            .sorted(by: Self.order)
    }

    static func order(_ a: SettingItem, _ b: SettingItem) -> Bool {
        let (x, y) = (a.info.order == 0 ? Int.max : a.info.order,
                      b.info.order == 0 ? Int.max : b.info.order)
        if x != y { return x < y }
        return a.info.label.localizedStandardCompare(b.info.label) == .orderedAscending
    }

    func searchResults(developer: Bool) -> [(SettingsPane, [SettingItem])] {
        let query = search.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty else { return [] }
        var groups: [(SettingsPane, [SettingItem])] = []
        let panes = SettingsPane.registry + (developer ? [.switches] : [])
        for pane in panes {
            let found = rows(for: pane, developer: developer).filter { $0.matches(query) }
            if !found.isEmpty {
                groups.append((pane, found))
            }
        }
        return groups
    }

    // MARK: changes

    /// Several changes that one Undo takes back together (a preset).
    func group(_ name: String, _ body: () -> Void) {
        grouping = Change(name: name, before: [])
        body()
        if let change = grouping, !change.before.isEmpty {
            changes.append(change)
        }
        grouping = nil
    }

    private func remember(_ item: SettingItem) {
        guard !undoing else { return }
        let before = (id: item.id, value: item.modified ? item.shown : nil)
        if grouping != nil {
            grouping?.before.append(before)
        } else {
            changes.append(Change(name: item.info.label, before: [before]))
            if changes.count > 30 { changes.removeFirst() }
        }
    }

    /// Takes the last change back: its rows get the values they showed before.
    func undoLast() {
        guard let change = changes.popLast() else { return }
        undoing = true
        defer { undoing = false }
        for (id, value) in change.before {
            guard let item = item(id) else { continue }
            if let value { set(item, value) } else { reset(item) }
        }
    }

    func set(_ item: SettingItem, _ value: String?) {
        errors[item.id] = nil
        drafts[item.id] = nil
        guard !item.locked else { return }
        if case let .game(game) = target {
            return changeGame(game, item, value ?? item.defaultValue)
        }
        remember(item)
        if item.isEnv {
            if let value, !value.isEmpty, let problem = Self.check(item.info, value) {
                errors[item.id] = problem
                return
            }
            do {
                if let value, !value.isEmpty {
                    try SettingsBridge.writeUserValue(item.id, value)
                } else {
                    try SettingsBridge.removeUserValue(item.id)
                }
            } catch {
                errors[item.id] = "\(error)"
            }
        } else {
            switch SettingsBridge.change(item.id, value ?? item.defaultValue) {
            case .rejected: errors[item.id] = "Invalid value for this setting."
            case .busy: errors[item.id] = Self.busyText
            default: break
            }
        }
        refresh()
    }

    func setOn(_ item: SettingItem, _ on: Bool) {
        errors[item.id] = nil
        guard !item.locked else { return }
        if item.isEnv {
            remember(item)
            do {
                try SettingsBridge.setUserFlag(item.id, on)
            } catch {
                errors[item.id] = "\(error)"
            }
            refresh()
        } else {
            set(item, on ? "true" : "false")
        }
    }

    /// A step from the controller on a row (Quick Settings in a game): A turns a switch over or
    /// takes the next choice; left and right set a switch off and on, move through the choices
    /// or along a scale. Rows of other kinds stay as they are.
    func padChange(_ item: SettingItem, _ step: PadStep) {
        guard !item.locked else { return }
        switch item.control {
        case .toggle:
            setOn(item, step == .accept ? !item.isOn : step == .right)
        case .picker:
            let values = item.info.options.map(\.value)
            guard !values.isEmpty else { return }
            let index = values.firstIndex(of: item.shown ?? item.defaultValue) ?? -1
            let next: Int
            switch step {
            case .accept: next = (index + 1) % values.count
            case .left: next = max(index - 1, 0)
            default: next = min(index + 1, values.count - 1)
            }
            if next != index { set(item, values[next]) }
        case let .slider(range, width):
            guard step != .accept else { return }
            // A twentieth of the scale per step (a held direction repeats), or the row's own step.
            let stride = max(width, (range.upperBound - range.lowerBound) / 20)
            let now = Double(item.shown ?? item.defaultValue) ?? range.lowerBound
            let next = min(max(now + (step == .left ? -stride : stride), range.lowerBound), range.upperBound)
            let integral = item.info.setting?.integral ?? true
            set(item, integral ? String(Int(next.rounded())) : String(format: "%f", next))
        case .flags, .text:
            break
        }
    }

    // MARK: by controller (AppPad)

    /// A controller is used here: its hint line is shown.
    var padShown = false
    /// The row the controller is on (nil: on the panes; in a game's sheet, on no row yet).
    var padRow: String?

    /// A pane's rows as its page lists them: by section, in the order the sections first appear.
    static func sections(of rows: [SettingItem]) -> [(String, [SettingItem])] {
        var order: [String] = []
        var groups: [String: [SettingItem]] = [:]
        for row in rows {
            if groups[row.info.section] == nil { order.append(row.info.section) }
            groups[row.info.section, default: []].append(row)
        }
        return order.map { ($0, groups[$0] ?? []) }
    }

    /// A row the controller can change: a switch, a choice or a scale that is not locked and
    /// that this console does not fix.
    func padCanChange(_ item: SettingItem) -> Bool {
        guard !item.locked, SettingsGuide.rule(item.id)?.fixed[console] == nil else { return false }
        switch item.control {
        case .toggle, .picker, .slider: return true
        case .flags, .text: return false
        }
    }

    /// The page shown is the Input pane with its controller test: buttons pressed there are
    /// being tried, so they do not steer (the directions and Menu still do).
    var padIsTried: Bool {
        pane == .input && search.trimmingCharacters(in: .whitespaces).isEmpty
    }

    /// The rows of the Settings window's page as shown now that a controller can change, top to
    /// bottom: the search results, or the pane's standard rows and its opened Advanced ones.
    func padRows(developer: Bool) -> [SettingItem] {
        guard !padIsTried else { return [] }
        let listed: [SettingItem]
        if !search.trimmingCharacters(in: .whitespaces).isEmpty {
            listed = searchResults(developer: developer).flatMap(\.1)
        } else if let pane, SettingsPane.registry.contains(pane), pane != .overlays {
            // (Overlays lays its rows out in a form of its own: the pointer's for now.)
            let all = rows(for: pane, developer: false)
            let advanced = expandedAdvanced.contains(pane) ? all.filter { $0.info.tier == "advanced" } : []
            listed = Self.sections(of: all.filter { $0.info.tier == "user" }).flatMap(\.1)
                + Self.sections(of: advanced).flatMap(\.1)
        } else {
            listed = []
        }
        return listed.filter(padCanChange)
    }

    /// One step of a controller among `rows` (the rows on the page, in order): up and down walk
    /// them, the page follows; left, right and accept change the row the controller is on. A
    /// row it was on that is no longer on the page is let go of first.
    func padStep(_ step: PadStep, rows: [SettingItem]) {
        padShown = true
        let ids = padIDs(rows)
        let index = padRow.flatMap { ids.firstIndex(of: $0) }
        if index == nil, padRow != nil { padRow = nil }
        switch step {
        case .up, .down:
            let next = index.map { $0 + (step == .up ? -1 : 1) } ?? (step == .down ? 0 : -1)
            guard ids.indices.contains(next) else { return }
            padRow = ids[next]
            scrollTarget = padRow
        case .left, .right, .accept:
            guard let index else { return }
            if let action = padActions.first(where: { $0.id == ids[index] }) {
                if step == .accept { action.press() } else { action.change?(step == .right) }
            } else if let row = rows.first(where: { $0.id == ids[index] }) {
                padChange(row, step)
            }
        case .back, .rest, .lost:
            break
        }
    }

    // The page's other rows (PadActions.swift), in the order they stand on it.

    /// Buttons and form rows of the page shown that the controller can reach (not disabled).
    private(set) var padActions: [PadAction] = []

    func registerPadAction(_ action: PadAction) {
        padActions.removeAll { $0.id == action.id }
        padActions.append(action)
        padActions.sort { $0.order < $1.order }
    }

    func unregisterPadAction(_ id: String, owner: UUID) {
        padActions.removeAll { $0.id == id && $0.owner == owner }
    }

    /// The ids the controller walks on the page: the actions above the registry rows, the rows,
    /// the actions below them.
    func padIDs(_ rows: [SettingItem]) -> [String] {
        let enabled = padIsTried ? [] : padActions.filter(\.enabled)
        return enabled.filter { $0.order < 1000 }.map(\.id) + rows.map(\.id)
            + enabled.filter { $0.order >= 1000 }.map(\.id)
    }

    /// The action the controller is on, if it is on one.
    var padAction: PadAction? { padRow.flatMap { id in padActions.first { $0.id == id } } }

    /// Up and down on the panes: the next pane in the sidebar's order.
    func padWalksPanes(_ delta: Int, developer: Bool) {
        padShown = true
        let panes = SettingsPane.standard + (developer ? SettingsPane.developer : [])
        guard let current = pane, let index = panes.firstIndex(of: current),
              panes.indices.contains(index + delta) else { return }
        search = ""
        pane = panes[index + delta]
    }

    /// Back from the rows to the panes.
    func padLeavesRows() {
        padRow = nil
        scrollTarget = nil
    }

    func reset(_ item: SettingItem) {
        errors[item.id] = nil
        drafts[item.id] = nil
        guard !item.locked else { return }
        if case let .game(game) = target {
            return changeGame(game, item, nil)
        }
        remember(item)
        if item.isEnv {
            do {
                try SettingsBridge.removeUserValue(item.id)
            } catch {
                errors[item.id] = "\(error)"
            }
        } else if SettingsBridge.reset(item.id) == .busy {
            errors[item.id] = Self.busyText
        }
        refresh()
    }

    static let busyText = "Unavailable while a game is starting or stopping. If the last game had to be force-stopped, relaunch MacGlantine first."

    /// Env values are written as text; the reader parses them, so the type is checked here.
    static func check(_ row: RegistryRow, _ value: String) -> String? {
        switch row.type {
        case "int":
            guard let number = Int(value) else { return "Enter a whole number." }
            if let low = Int(row.min), number < low { return "The smallest value is \(low)." }
            if let high = Int(row.max), number > high { return "The largest value is \(high)." }
        case "float":
            guard let number = Double(value), number.isFinite else { return "Enter a number." }
            if let low = Double(row.min), number < low { return "The smallest value is \(row.min)." }
            if let high = Double(row.max), number > high { return "The largest value is \(row.max)." }
        case "enum":
            if !row.choices.isEmpty, !row.choices.contains(value) {
                return "Choose one of: \(row.choices.joined(separator: ", "))."
            }
        case "flags":
            let unknown = value.split(separator: ",").map(String.init).filter { !row.choices.contains($0) }
            if !row.choices.isEmpty, !unknown.isEmpty { return "Unknown: \(unknown.joined(separator: ", "))." }
        default:
            break
        }
        return nil
    }

    func commitDraft(_ item: SettingItem) {
        guard let draft = drafts[item.id] else { return }
        set(item, draft.trimmingCharacters(in: .whitespaces))
    }

    /// Resets every standard and advanced row to its default (env rows: their user-file line is
    /// removed). Developer rows, game folders, controllers, users and per-game settings are kept.
    func resetAll() {
        errors.removeAll()
        drafts.removeAll()
        let rows = items.filter { !$0.isDeveloper && $0.modified && !$0.locked }
        // Setting rows in one batch (one save); env rows one user-file edit each, failures shown.
        var problems: [String] = []
        if SettingsBridge.reset(rows.filter { !$0.isEnv }.map(\.id)) == .busy {
            problems.append(Self.busyText)
        }
        for item in rows where item.isEnv {
            do {
                try SettingsBridge.removeUserValue(item.id)
            } catch {
                errors[item.id] = "\(error)"
                problems.append("\(item.info.label): \(error)")
            }
        }
        resetError = problems.joined(separator: "\n")
        refresh()
    }

    // MARK: combined settings (one user setting over several rows)

    /// The choice the members' values make up now (nil only for a value that fits none).
    func choice(of combined: CombinedSetting) -> CombinedSetting.Choice? {
        combined.choices.first { choice in
            combined.members.allSatisfy { id in
                guard let item = item(id), let wanted = choice.values[id] else { return true }
                return (item.shown ?? item.defaultValue) == (wanted ?? item.defaultValue)
            }
        }
    }

    func locked(_ combined: CombinedSetting) -> Bool {
        combined.members.contains { item($0)?.locked ?? false }
    }

    /// Sets every member for all games; one Undo takes the whole choice back.
    func apply(_ choice: CombinedSetting.Choice, of combined: CombinedSetting) {
        group(combined.label) {
            for id in combined.members {
                guard let item = item(id), !item.locked, let wanted = choice.values[id] else { continue }
                let value = wanted ?? item.defaultValue
                if (item.shown ?? item.defaultValue) != value {
                    if wanted == nil { reset(item) } else { set(item, value) }
                }
            }
        }
    }

    func combinedResults() -> [CombinedSetting] {
        let query = search.trimmingCharacters(in: .whitespaces)
        return query.isEmpty ? [] : SettingsGuide.combined.filter { combined in
            combined.matches(query) && combined.console == console && combined.members.contains { item($0) != nil }
        }
    }

    /// Rows that match the search but belong to the other console's view.
    func searchResultsElsewhere(developer: Bool) -> Int {
        let query = search.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty else { return 0 }
        // What the other view would show for this search and this one does not.
        return items.filter { !$0.isDeveloper && !SettingsGuide.listed($0.id, on: console) && standsAlone($0)
            && $0.matches(query) }.count
            + SettingsGuide.combined.filter { $0.console != console && $0.matches(query) }.count
    }

    // MARK: Developer > Switches

    var switchesRows: [SettingItem] {
        let query = switchesSearch.trimmingCharacters(in: .whitespaces)
        return items.filter { item in
            item.isDeveloper &&
                (switchesSubsystem.isEmpty || item.info.subsystem == switchesSubsystem) &&
                (!switchesModifiedOnly || item.modified) &&
                (query.isEmpty || item.matches(query))
        }
        .sorted { $0.info.name < $1.info.name }
    }

    var subsystems: [String] {
        Array(Set(items.filter(\.isDeveloper).map(\.info.subsystem))).filter { !$0.isEmpty }.sorted()
    }

    func copyEnvironmentLines(_ rows: [SettingItem]) {
        let lines = rows.compactMap { item -> String? in
            guard item.isEnv, let value = item.shown else { return nil }
            return "\(item.info.name)=\(value)"
        }
        copy(lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n"))
    }

    func copyJSON(_ rows: [SettingItem]) {
        struct Entry: Encodable {
            var id, name, kind, value, `default`, source, applies, risk, subsystem: String
            var set: Bool
        }
        let entries = rows.map {
            Entry(id: $0.id, name: $0.info.name, kind: $0.info.kind, value: $0.shown ?? "",
                  default: $0.defaultValue, source: $0.effective?.source ?? "",
                  applies: $0.info.apply, risk: $0.info.risk, subsystem: $0.info.subsystem,
                  set: $0.shown != nil)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(entries), let text = String(data: data, encoding: .utf8) {
            copy(text + "\n")
        }
    }

    private func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}
