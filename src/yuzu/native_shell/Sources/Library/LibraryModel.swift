// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Library window's state: the games (GameLibrary entries from the bridge), how they are
// shown (grid/list, icon size, sort, filters, search), the inspector and the setup screens.
// View options are per user (UserDefaults); the games themselves live in the C++ library.

import AppKit
import Foundation
import Observation
import SwiftUI

// MARK: - Display rules of one game

extension LibraryGame {
    enum State: Equatable {
        case ok, needsKeys, unreadable, missing, offline(volume: String)
    }

    var hasGameTitle: Bool { titleSource == "embedded" || titleSource == "package_name" }

    /// Nothing named the game: the file name is its title ID.
    var isIdOnly: Bool {
        !hasGameTitle && userTitle.isEmpty && title.count == 16 && title.allSatisfy(\.isHexDigit)
    }

    /// Design chain: embedded title -> .nup name record -> user name -> file/folder name. A
    /// game whose only name is its title ID is shown as untitled, with the ID as a detail
    /// (`idLabel`), never as the headline.
    var displayTitle: String {
        if hasGameTitle { return title }
        if !userTitle.isEmpty { return userTitle }
        return isIdOnly ? "Untitled Game" : title
    }

    /// The title ID as a small detail: under "Untitled Game", and next to a name that is only
    /// the dump's folder name (a guess the user can replace with Rename).
    var idLabel: String? {
        if isIdOnly { return title.uppercased() }
        return titleSource == "folder_name" && userTitle.isEmpty && hasProgramId ? programId.uppercased() : nil
    }

    /// Only games without a name of their own can be renamed; a name given earlier can
    /// always be cleared.
    var canRename: Bool { !hasGameTitle || !userTitle.isEmpty }

    var hasProgramId: Bool { !programId.isEmpty && programId != "0000000000000000" }

    var platformName: String {
        switch platform {
        case "switch": "Switch"
        case "switch2": "Switch 2"
        default: ""
        }
    }

    var state: State {
        switch status {
        case "needs_keys": return .needsKeys
        case "unreadable": return .unreadable
        case "missing":
            // A game on an external drive that is not connected.
            let parts = path.split(separator: "/", omittingEmptySubsequences: true)
            if parts.count > 2, parts[0] == "Volumes",
               !FileManager.default.fileExists(atPath: "/Volumes/\(parts[1])") {
                return .offline(volume: String(parts[1]))
            }
            return .missing
        default: return .ok
        }
    }

    var canPlay: Bool { status == "ok" }

    /// Short state word for the tile caption ("" when fine).
    var stateText: String {
        switch state {
        case .ok: ""
        case .needsKeys: "Needs Keys"
        case .unreadable: "Unreadable"
        case .missing: "Missing"
        case .offline: "Drive Offline"
        }
    }

    /// The update the game runs with (enabled, or included in the file).
    var activeUpdate: LibraryAddOn? {
        addons.first { $0.kind == "update" && ($0.enabled || $0.included) && !$0.version.isEmpty }
    }

    var version: String { activeUpdate?.version ?? displayVersion }

    var fileName: String { (path as NSString).lastPathComponent }

    var isLooseDump: Bool { format.hasPrefix("Loose") }

    /// What Show in Finder selects: the file, or a loose dump's game folder.
    var finderURL: URL {
        let url = URL(fileURLWithPath: path)
        if isLooseDump, url.lastPathComponent == "main" {
            let parent = url.deletingLastPathComponent()
            return parent.lastPathComponent == "exefs" ? parent.deletingLastPathComponent() : parent
        }
        return url
    }

    /// Search: titles, publisher, title ID and file names, any script, digits included.
    func matches(_ query: String) -> Bool {
        let fields = [displayTitle, title, userTitle, publisher, programId, fileName,
                      finderURL.lastPathComponent] + otherPaths.map { ($0 as NSString).lastPathComponent }
        return fields.contains { !$0.isEmpty && $0.localizedStandardContains(query) }
    }
}

enum Format {
    static func bytes(_ value: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: value), countStyle: .file)
    }

    static func playTime(_ seconds: UInt64) -> String {
        if seconds == 0 { return "Never played" }
        let hours = seconds / 3600
        let minutes = (seconds % 3600) / 60
        if hours == 0 { return minutes <= 1 ? "1 minute" : "\(minutes) minutes" }
        return minutes == 0 ? "\(hours) h" : "\(hours) h \(minutes) min"
    }

    static func lastPlayed(_ unix: Int64) -> String {
        guard unix > 0 else { return "Never" }
        let date = Date(timeIntervalSince1970: TimeInterval(unix))
        return date.formatted(date: .abbreviated, time: .shortened)
    }
}

// MARK: - Model

/// The cover under the pointer (hover lift and tilt). Its own object so a pointer move redraws
/// one tile: the others only read `game`.
@MainActor @Observable
final class TileHover {
    var game: LibraryGame.ID?
    var point = UnitPoint.center
}

@MainActor @Observable
final class LibraryModel {
    /// showcase: the focused game as a hero over the grid (the default).
    enum ViewMode: String { case showcase, grid, list }
    enum SortKey: String, CaseIterable {
        case title, lastPlayed, playTime, size, publisher

        var label: String {
            switch self {
            case .title: "Title"
            case .lastPlayed: "Last Played"
            case .playTime: "Time Played"
            case .size: "File Size"
            case .publisher: "Publisher"
            }
        }

        /// Most recent / most played / biggest first by default.
        var defaultAscending: Bool { self == .title || self == .publisher }
    }

    enum IconSize: Int, CaseIterable {
        case small = 0, medium = 1, large = 2

        var label: String { ["Small", "Medium", "Large"][rawValue] }
        var points: CGFloat { [124, 164, 212][rawValue] }
    }

    enum SetupTask { case keys, firmware }

    /// Steps of the welcome flow a fresh install starts with (WelcomeFlow.swift).
    /// moveIn shows only when another emulator's data was found (MoveIn.swift).
    enum WelcomeStep: Int, CaseIterable { case hello, moveIn, keys, firmware, games, controller, picture, ready }

    private(set) var games: [LibraryGame] = []
    private(set) var scanning = false
    /// At least one refresh happened (the first scan may still be running).
    private(set) var loaded = false

    var searchText = ""
    var selection: LibraryGame.ID?
    /// Tile under a drag (drop of an update/DLC onto a game).
    var dropTarget: LibraryGame.ID?
    /// Files are dragged over the window (drop adds them).
    var windowDropTargeted = false
    var showInspector = false { didSet { save() } }
    var viewMode = ViewMode.showcase { didSet { save() } }
    var iconSize = IconSize.medium { didSet { save() } }
    var sortKey = SortKey.title { didSet { save() } }
    var sortAscending = true { didSet { save() } }
    var platformFilter: Set<String> = [] { didSet { save() } }
    var formatFilter: Set<String> = [] { didSet { save() } }
    var favoritesOnly = false { didSet { save() } }

    /// The welcome flow's current step (nil: not in the flow).
    var welcomeStep: WelcomeStep?
    /// The flow was finished or skipped once; it never starts by itself again.
    private(set) var welcomeDone = false
    /// Keys and firmware as of now (set by the shell; read when a refresh has been applied).
    @ObservationIgnored var setupStatus: () -> SetupStatus = { SetupStatus(keys: true, firmware: true) }
    /// The first scan has settled and the flow was decided for this run (once: a library that
    /// is emptied later does not bring it up).
    @ObservationIgnored private var welcomeDecided = false

    /// Setup screens the user put off ("Not Now"); a task asked for explicitly shows anyway.
    private(set) var dismissedSetup: Set<String> = []
    var requestedSetup: SetupTask?
    /// Why the last key installation failed (shown on the setup screen).
    var setupError = ""

    /// Shader cache size per title ID (nil: not measured yet, -1: none).
    private(set) var shaderCacheBytes: [String: Int64] = [:]
    let artwork = ArtworkCache()
    let hover = TileHover()

    /// Columns of the grid as it is laid out now (1 in the list); set by the grid.
    @ObservationIgnored var gridColumns = 1
    @ObservationIgnored private var typed = ""
    @ObservationIgnored private var typedAt = Date.distantPast

    /// Moves the selection through the games on screen (arrow keys, a controller). The first
    /// move selects the first game.
    func moveSelection(dx: Int, dy: Int) {
        let shown = visibleGames
        guard !shown.isEmpty, dx != 0 || dy != 0 else { return }
        let columns = viewMode == .list ? 1 : max(1, gridColumns)
        guard let current = shown.firstIndex(where: { $0.id == selection }) else {
            selection = shown[0].id
            return
        }
        let next = min(max(current + dx + dy * columns, 0), shown.count - 1)
        selection = shown[next].id
    }

    /// Typing selects the first game whose name starts with what was typed (letters within a
    /// second belong together), as in a Finder window.
    /// A name is being typed (the last letter is less than a second old).
    var typing: Bool { Date().timeIntervalSince(typedAt) < 1 }

    func typeSelect(_ characters: String) {
        let now = Date()
        typed = typing ? typed + characters : characters
        typedAt = now
        let prefix = typed
        if let game = visibleGames.first(where: {
            $0.displayTitle.range(of: prefix, options: [.anchored, .caseInsensitive, .diacriticInsensitive]) != nil
        }) {
            selection = game.id
        }
    }

    /// The Library is on its way back after a game (its content comes up out of the game's light).
    var returning = false

    /// Path of the game whose start was just asked for: the Library turns into its loading
    /// picture until the game window takes over (or the start is refused).
    var launching: String?
    /// The game that is starting, while it is still in the library (the stage and the window's
    /// controls both go by this).
    var launchingGame: LibraryGame? {
        launching.flatMap { path in games.first { $0.path == path } }
    }
    /// The Library window is taking the starting game window's place: the height of that
    /// window's title bar, so the loading picture stands where the game window will draw it
    /// (0: the Library keeps its own frame).
    var launchTitleBar: CGFloat = 0
    /// Called once when the launch stage has drawn its first picture.
    @ObservationIgnored var launchShown: (() -> Void)?
    /// Called after a refresh has applied the library's state (also a deferred one).
    @ObservationIgnored var refreshed: (() -> Void)?
    /// The launch stage has its cover in place (the cover it started from hides).
    var launchCoverUp = false
    /// Where a game's cover is on screen now, in the Library view's space: the hero's, and the
    /// selected tile's when there is no hero. The launch stage starts its cover there.
    @ObservationIgnored var coverFrames: [LibraryGame.ID: CGRect] = [:]

    private var lastRefresh = Date.distantPast
    private var refreshScheduled = false
    private var restoring = false

    init() {
        restore()
    }

    // MARK: refresh (throttled: a scan reports rows many times a second)

    func refresh() {
        let wait = 0.15 - Date().timeIntervalSince(lastRefresh)
        guard wait <= 0 else {
            if !refreshScheduled {
                refreshScheduled = true
                DispatchQueue.main.asyncAfter(deadline: .now() + wait) {
                    MainActor.assumeIsolated {
                        self.refreshScheduled = false
                        self.refresh()
                    }
                }
            }
            return
        }
        lastRefresh = Date()
        let next = LibraryBridge.games()
        if next != games {
            games = next
            Covers.makeAutomatic(next)
        }
        let nextScanning = LibraryBridge.scanning
        if nextScanning != scanning {
            scanning = nextScanning
        }
        if !loaded {
            loaded = true
        }
        if let selection, !games.contains(where: { $0.id == selection }) {
            self.selection = nil
        }
        // Decided here, on the state that was just applied (this pass may be the deferred one).
        considerWelcome(setupStatus())
        refreshed?()
    }

    func refreshScanning() {
        let next = LibraryBridge.scanning
        if next != scanning {
            scanning = next
        }
    }

    var selectedGame: LibraryGame? {
        games.first { $0.id == selection }
    }

    func game(_ id: LibraryGame.ID?) -> LibraryGame? {
        games.first { $0.id == id }
    }

    /// The game the showcase puts on stage: the selected one, else the running one, else the
    /// one played last, else the first shown.
    func focusGame(among shown: [LibraryGame], runningPath: String) -> LibraryGame? {
        if let selection, let game = shown.first(where: { $0.id == selection }) { return game }
        if !runningPath.isEmpty, let game = shown.first(where: { $0.path == runningPath }) { return game }
        if let recent = shown.max(by: { $0.lastPlayed < $1.lastPlayed }), recent.lastPlayed > 0 { return recent }
        return shown.first
    }

    // MARK: sorting, filtering, search

    var formats: [String] {
        Array(Set(games.map(\.format)).filter { !$0.isEmpty }).sorted()
    }

    var filtersActive: Bool { !platformFilter.isEmpty || !formatFilter.isEmpty || favoritesOnly }

    func clearFilters() {
        platformFilter = []
        formatFilter = []
        favoritesOnly = false
    }

    var visibleGames: [LibraryGame] {
        let query = searchText.trimmingCharacters(in: .whitespaces)
        let filtered = games.filter { game in
            (platformFilter.isEmpty || platformFilter.contains(game.platform)) &&
                (formatFilter.isEmpty || formatFilter.contains(game.format)) &&
                (!favoritesOnly || game.favorite) &&
                (query.isEmpty || game.matches(query))
        }
        return filtered.sorted(by: areInOrder)
    }

    private func areInOrder(_ a: LibraryGame, _ b: LibraryGame) -> Bool {
        let byTitle = a.displayTitle.localizedStandardCompare(b.displayTitle)
        let ordered: ComparisonResult
        switch sortKey {
        case .title: ordered = byTitle
        case .publisher:
            // Games without a publisher go last either way.
            if a.publisher.isEmpty != b.publisher.isEmpty { return !a.publisher.isEmpty }
            ordered = a.publisher.localizedStandardCompare(b.publisher)
        case .lastPlayed: ordered = compare(a.lastPlayed, b.lastPlayed)
        case .playTime: ordered = compare(a.playTime, b.playTime)
        case .size: ordered = compare(a.size, b.size)
        }
        if ordered == .orderedSame {
            return byTitle == .orderedAscending || (byTitle == .orderedSame && a.path < b.path)
        }
        return sortAscending ? ordered == .orderedAscending : ordered == .orderedDescending
    }

    private func compare<T: Comparable>(_ a: T, _ b: T) -> ComparisonResult {
        a < b ? .orderedAscending : (a > b ? .orderedDescending : .orderedSame)
    }

    func sort(by key: SortKey) {
        if sortKey == key {
            sortAscending.toggle()
        } else {
            sortKey = key
            sortAscending = key.defaultAscending
        }
    }

    // MARK: welcome flow (a fresh install only: no keys and no games)

    /// Once per run, when the first scan has settled: starts the flow if there is nothing yet
    /// (no keys and no games).
    func considerWelcome(_ status: SetupStatus) {
        guard !welcomeDecided, loaded, !scanning else { return }
        welcomeDecided = true
        if welcomeStep == nil, !welcomeDone, games.isEmpty, !status.keys {
            welcomeStep = .hello
        }
    }

    /// A controller steers the Library: its button legend is shown.
    var padShown = false

    /// The welcome flow's controller step has a player 1 whose buttons answered: the controller
    /// may go on from it.
    var welcomePadReady = false

    /// The picture step's preset card the controller stands on (an index into
    /// PicturePreset.all, the cards' order: Low memory, Balanced, Sharp), nil until it moves.
    var welcomePresetFocus: Int?

    /// Left or right on a controller in the picture step: to the next card that can be chosen,
    /// starting from the chosen one.
    func padWelcomePreset(dx: Int) -> Bool {
        guard welcomeStep == .picture, dx != 0, let shell = Shell.shared else { return false }
        let cards = PicturePreset.all
        let model = shell.presetModel
        var index = welcomePresetFocus
            ?? cards.firstIndex { $0.id == model.currentPreset?.id } ?? (dx > 0 ? -1 : cards.count)
        repeat {
            index += dx > 0 ? 1 : -1
        } while cards.indices.contains(index) && !model.available(cards[index])
        guard cards.indices.contains(index) else {
            // (At the end: the focus shows where it is, on the first press too.)
            if welcomePresetFocus == nil {
                welcomePresetFocus = cards.firstIndex { $0.id == model.currentPreset?.id }
            }
            return false
        }
        welcomePresetFocus = index
        return true
    }

    /// A click on a preset card in the picture step: the card's own action, and the controller
    /// no longer stands on a card (A then goes on instead of choosing the card it was on).
    func clickWelcomePreset(_ preset: PicturePreset, in settings: SettingsModel) {
        welcomePresetFocus = nil
        settings.requestApply(preset)
    }

    /// A (forward) or B (back) on a controller in the welcome flow: the step's own Continue or Not
    /// Now, or Back; the last step opens the Library. The controller step goes on only once its
    /// player 1 answered (its first press gives the controller to player 1).
    func padWelcome(forward: Bool) {
        guard let step = welcomeStep else { return }
        if forward, step == .picture, let shell = Shell.shared, let focus = welcomePresetFocus,
           PicturePreset.all.indices.contains(focus) {
            // A on a card the controller stands on chooses it (through its warning, as a
            // click does); on the card that is chosen already it goes on.
            let preset = PicturePreset.all[focus]
            shell.presetModel.reload()
            if shell.presetModel.currentPreset?.id != preset.id, shell.presetModel.available(preset) {
                shell.presetModel.requestApply(preset)
                return
            }
        }
        if forward {
            if step == .ready { return finishWelcome() }
            if step == .controller && !welcomePadReady { return }
            setupError = ""
            welcomeStep = welcomeAfter(step)
        } else if step != .hello {
            setupError = ""
            welcomeStep = welcomeBefore(step)
        }
    }

    /// Steps the flow leaves out now (set by the shell): Move-in when nothing was found, keys and
    /// firmware a move-in has just installed.
    @ObservationIgnored var welcomeSkips: (WelcomeStep) -> Bool = { _ in false }

    /// The steps between Hello and Ready the flow shows (`current` always).
    func welcomeMiddle(_ current: WelcomeStep) -> [WelcomeStep] {
        WelcomeStep.allCases.filter { $0 != .hello && $0 != .ready && ($0 == current || !welcomeSkips($0)) }
    }

    func welcomeAfter(_ step: WelcomeStep) -> WelcomeStep {
        welcomeMiddle(step).first { $0.rawValue > step.rawValue } ?? .ready
    }

    func welcomeBefore(_ step: WelcomeStep) -> WelcomeStep {
        welcomeMiddle(step).last { $0.rawValue < step.rawValue } ?? .hello
    }

    func finishWelcome() {
        welcomeStep = nil
        welcomeDone = true
        setupError = ""
        // The single setup screens do not follow straight after a flow that was skipped.
        dismissedSetup.formUnion(["keys", "firmware"])
        save()
    }

    // MARK: setup screens (Astris: one task per screen, never a gate)

    func setupTask(_ status: SetupStatus) -> SetupTask? {
        if let requestedSetup {
            switch requestedSetup {
            case .keys where !status.keys: return .keys
            case .firmware where !status.firmware: return .firmware
            default: break
            }
        }
        if !status.keys && !dismissedSetup.contains("keys") { return .keys }
        if status.keys && !status.firmware && !dismissedSetup.contains("firmware") { return .firmware }
        return nil
    }

    func dismissSetup(_ task: SetupTask) {
        dismissedSetup.insert(task == .keys ? "keys" : "firmware")
        if requestedSetup == task {
            requestedSetup = nil
        }
        save()
    }

    // MARK: shader cache sizes (measured off the main thread)

    func measureShaderCache(_ game: LibraryGame) {
        guard game.hasProgramId else { return }
        let path = LibraryBridge.shaderCachePath(game)
        let id = game.programId
        Task.detached(priority: .utility) {
            let bytes = Self.folderSize(path)
            await MainActor.run { self.shaderCacheBytes[id] = bytes }
        }
    }

    func forgetShaderCache(_ id: String) {
        shaderCacheBytes[id] = -1
    }

    nonisolated private static func folderSize(_ path: String) -> Int64 {
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: path),
              let items = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.totalFileAllocatedSizeKey])
        else { return -1 }
        var total: Int64 = 0
        for case let item as URL in items {
            total += Int64((try? item.resourceValues(forKeys: [.totalFileAllocatedSizeKey]))?.totalFileAllocatedSize ?? 0)
        }
        return total
    }

    // MARK: view options (UserDefaults)

    private static let defaultsKey = "LibraryViewOptions"

    private func save() {
        guard !restoring else { return }
        let options: [String: Any] = [
            "view": viewMode.rawValue, "iconSize": iconSize.rawValue, "sort": sortKey.rawValue,
            "ascending": sortAscending, "inspector": showInspector,
            "platforms": Array(platformFilter), "formats": Array(formatFilter),
            "favorites": favoritesOnly, "setupDismissed": Array(dismissedSetup),
            "welcomeDone": welcomeDone,
        ]
        UserDefaults.standard.set(options, forKey: Self.defaultsKey)
    }

    private func restore() {
        guard let options = UserDefaults.standard.dictionary(forKey: Self.defaultsKey) else { return }
        restoring = true
        defer { restoring = false }
        viewMode = (options["view"] as? String).flatMap(ViewMode.init(rawValue:)) ?? .showcase
        iconSize = (options["iconSize"] as? Int).flatMap(IconSize.init(rawValue:)) ?? .medium
        sortKey = (options["sort"] as? String).flatMap(SortKey.init(rawValue:)) ?? .title
        sortAscending = options["ascending"] as? Bool ?? true
        showInspector = options["inspector"] as? Bool ?? false
        platformFilter = Set(options["platforms"] as? [String] ?? [])
        formatFilter = Set(options["formats"] as? [String] ?? [])
        favoritesOnly = options["favorites"] as? Bool ?? false
        dismissedSetup = Set(options["setupDismissed"] as? [String] ?? [])
        welcomeDone = options["welcomeDone"] as? Bool ?? false
    }
}

// MARK: - Artwork

/// Embedded icons, decoded once per icon key, with the ambient colours taken from them. Files are
/// read off the main thread; views re-render when an image arrives.
@MainActor @Observable
final class ArtworkCache {
    private var images: [String: NSImage] = [:]
    private var palettes: [String: AmbientPalette] = [:]
    @ObservationIgnored private var loading: Set<String> = []

    func image(for game: LibraryGame) -> NSImage? {
        guard !game.icon.isEmpty, !game.iconPath.isEmpty else { return nil }
        if let image = images[game.icon] {
            return image
        }
        load(key: game.icon, path: game.iconPath)
        return nil
    }

    /// The colours the game gives the window: from its artwork once that is decoded, from its
    /// generated cover otherwise.
    func palette(for game: LibraryGame) -> AmbientPalette {
        if image(for: game) != nil, let palette = palettes[game.icon] {
            return palette
        }
        return GeneratedCover.ambient(game)
    }

    private func load(key: String, path: String) {
        guard !loading.contains(key) else { return }
        loading.insert(key)
        Task.detached(priority: .userInitiated) {
            let data = try? Data(contentsOf: URL(fileURLWithPath: path))
            var palette: AmbientPalette?
            if let data, let source = CGImageSourceCreateWithData(data as CFData, nil),
               let image = CGImageSourceCreateImageAtIndex(source, 0, nil) {
                palette = AmbientPalette.from(image)
            }
            await MainActor.run { [palette] in
                // Full pixel size: SwiftUI scales the image to the tile, Retina screens get
                // every pixel of the original.
                if let data, let image = NSImage(data: data) {
                    self.palettes[key] = palette
                    self.images[key] = image
                }
            }
        }
    }
}
