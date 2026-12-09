// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The library's games in Spotlight (ui.spotlight). Each game with a title ID is one searchable
// item: its title, "Switch 2 game · 12 h played", its icon, and publisher and title ID as
// keywords. Library changes are compared by a fingerprint per game (title, platform, publisher,
// whole hours played, icon) kept in <data>/spotlight.hash, so only what changed is indexed again.
// Choosing a result starts the game through the same guarded path as Play (Shell.play); while
// another game runs or is paused the app only comes forward.
//
// Scripted runs (EDEN_NX2_UI_SCRIPT) never touch the system's index: every variant app shares the
// bundle ID, so a test run would change the user's own entries. They compute and log what would
// be indexed instead (UI-script steps "spotlight" and "spotlightopen").

import AppKit
import CoreSpotlight
import GlantineBridge
import UniformTypeIdentifiers

@MainActor
enum Spotlight {
    /// What one game gives Spotlight.
    struct Entry {
        var id: String
        var title: String
        var description: String
        var keywords: [String]
        var iconPath: String
        /// FNV-1a of every field above (hex): equal means "nothing to index again".
        var fingerprint: String
    }

    // MARK: indexing

    /// ui.spotlight as last seen (nil before the first look): only a change from on to off
    /// clears the index, so an app that starts with the setting off never writes to it.
    private static var wasOn: Bool?
    private static var syncScheduled = false
    /// Index operations not finished yet: a sync waits for them (one at a time, so the hash file
    /// always describes what the index holds).
    private static var inFlight = 0
    /// Asks the app to index again after macOS rebuilt its Spotlight index (set once).
    private static var reindexer: Reindexer?
    /// Counts clears and reindex requests: an operation that started before one neither goes on
    /// to its next stage nor writes its fingerprints.
    private static var generation = 0
    /// Counts clears only: the clear marker goes with the newest one.
    private static var clearGeneration = 0
    /// A clear waits for the operation on its way (its writes are already submitted).
    private static var clearWaiting = false

    /// Library or settings changed: index what changed, a little later (a scan reports many
    /// changes in a row). Turning the setting off takes effect at once (a quit may follow).
    static func changed(_ shell: Shell, after delay: Double = 2) {
        drainPending(shell)
        let on = SettingsBridge.bool("ui.spotlight")
        if wasOn == nil, !AppBridge.testMode {
            let reindexer = Reindexer()
            CSSearchableIndex.default().indexDelegate = reindexer
            Spotlight.reindexer = reindexer
            // A clear that did not finish last time (the app quit, or the index refused it).
            if let marker = clearMarker, FileManager.default.fileExists(atPath: marker.path) {
                Log.write("spotlight: finishing an earlier removal")
                clear()
            }
        }
        if wasOn == true, !on {
            clear()
        }
        wasOn = on
        guard on, !syncScheduled else { return }
        syncScheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            MainActor.assumeIsolated {
                syncScheduled = false
                guard let shell = Shell.shared else { return }
                sync(shell)
            }
        }
    }

    private static func sync(_ shell: Shell) {
        guard SettingsBridge.bool("ui.spotlight") else { return }
        // Not while a scan runs (it would report games as missing that are only not found
        // yet), nor during play (the icons are read here; looked at again every 30 s), nor
        // over an unfinished operation.
        guard shell.library.loaded, !shell.library.scanning, !shell.session.state.active, inFlight == 0 else {
            changed(shell, after: shell.session.state.active ? 30 : 2)
            return
        }
        let entries = entries(shell.library.games)
        // No (readable) ledger: what the index holds is unknown, so it is rebuilt from scratch.
        let ledger = storedFingerprints()
        let stored = ledger ?? [:]
        let changedEntries = entries.filter { stored[$0.id] != $0.fingerprint }
        let present = Set(entries.map(\.id))
        let gone = Array(Set(stored.keys).subtracting(present))
        guard ledger == nil || !changedEntries.isEmpty || !gone.isEmpty else { return }
        if AppBridge.testMode {
            Log.write("spotlight: dry run (UI script): \(changedEntries.count) to index, \(gone.count) to remove\(ledger == nil ? ", full rebuild" : "")")
            return
        }
        let fingerprints = Dictionary(entries.map { ($0.id, $0.fingerprint) }, uniquingKeysWith: { first, _ in first })
        let started = generation
        inFlight += 1
        // Each stage's completion comes back to the main actor; a clear or reindex request in
        // between ends the operation (no further index write, no fingerprints). The fingerprints
        // are written only when the index has everything (a failure is retried next time).
        let finish: @MainActor (String?) -> Void = { failure in
            inFlight -= 1
            defer { submitWaitingClear() }
            if let failure {
                Log.write("spotlight: \(failure)")
            } else if started == generation, let file = hashFile,
                      let data = try? JSONEncoder().encode(fingerprints) {
                try? data.write(to: file, options: .atomic)
                Log.write("spotlight: indexed \(changedEntries.count), removed \(gone.count)")
            }
        }
        let current: @MainActor () -> Bool = {
            if started != generation { finish("stopped: cleared or asked again meanwhile") }
            return started == generation
        }
        let remove: @MainActor () -> Void = {
            guard !gone.isEmpty else { return finish(nil) }
            CSSearchableIndex.default().deleteSearchableItems(withIdentifiers: gone) { error in
                let failure = error.map { "removing \(gone.count) games failed: \($0.localizedDescription)" }
                onMain { finish(failure) }
            }
        }
        let add: @MainActor () -> Void = {
            guard current() else { return }
            // A game started while the index was emptied: the icons are not read during play
            // (the ledger is still missing, so the next sync rebuilds).
            if Shell.shared?.session.state.active == true {
                return finish("full rebuild put off: a game started")
            }
            guard !changedEntries.isEmpty else { return remove() }
            CSSearchableIndex.default().indexSearchableItems(changedEntries.map(item)) { error in
                let failure = error.map { "indexing \(changedEntries.count) games failed: \($0.localizedDescription)" }
                onMain {
                    if let failure { finish(failure) } else if current() { remove() }
                }
            }
        }
        if ledger == nil {
            CSSearchableIndex.default().deleteAllSearchableItems { error in
                let failure = error.map { "clearing before a full rebuild failed: \($0.localizedDescription)" }
                onMain {
                    if let failure {
                        finish(failure)
                    } else {
                        // Everything is gone now: an unconfirmed earlier removal is confirmed too.
                        if started == generation, !clearWaiting, let marker = clearMarker {
                            try? FileManager.default.removeItem(at: marker)
                        }
                        add()
                    }
                }
            }
        } else {
            add()
        }
    }

    nonisolated private static func onMain(_ work: @escaping @MainActor () -> Void) {
        DispatchQueue.main.async { MainActor.assumeIsolated { work() } }
    }

    /// ui.spotlight was turned off: the app's items leave Spotlight. The marker and the ledger
    /// change at once; the removal itself waits for an operation on its way (its writes are
    /// already submitted and must not land after it).
    private static func clear() {
        if AppBridge.testMode {
            Log.write("spotlight: dry run (UI script): would remove all items")
            return
        }
        generation += 1
        // The marker stays until the index confirms: a removal cut short is finished at the next
        // start, whatever the setting says then.
        if let marker = clearMarker { FileManager.default.createFile(atPath: marker.path, contents: nil) }
        if let file = hashFile { try? FileManager.default.removeItem(at: file) }
        clearWaiting = true
        submitWaitingClear()
    }

    private static func submitWaitingClear() {
        guard clearWaiting, inFlight == 0 else { return }
        clearWaiting = false
        clearGeneration += 1
        let mine = clearGeneration
        inFlight += 1
        CSSearchableIndex.default().deleteAllSearchableItems { error in
            let failure = error?.localizedDescription
            onMain {
                inFlight -= 1
                if let failure {
                    Log.write("spotlight: removing all items failed: \(failure) (retried at the next start)")
                } else {
                    // A later clear still to come keeps the marker.
                    if mine == clearGeneration, !clearWaiting, let marker = clearMarker {
                        try? FileManager.default.removeItem(at: marker)
                    }
                    Log.write("spotlight: all items removed")
                }
                submitWaitingClear()
            }
        }
    }

    /// macOS rebuilt its index (or lost items): the ledger no longer says what it holds. Done
    /// before the request is acknowledged (the ledger file is the persisted state). Asked-for ids
    /// stay in the ledger with an invalid fingerprint, so the next sync indexes those still in
    /// the library and removes the others, also after a restart. During an operation whose
    /// writes are not recorded yet, the whole ledger goes (full rebuild).
    fileprivate static func reindex(_ ids: [String]?) {
        generation += 1
        if let ids, inFlight == 0, var ledger = storedFingerprints(), let file = hashFile {
            for id in ids { ledger[id.lowercased()] = "" }
            let written = (try? JSONEncoder().encode(ledger)).map { (try? $0.write(to: file, options: .atomic)) != nil } ?? false
            if !written { try? FileManager.default.removeItem(at: file) }
        } else if let file = hashFile {
            try? FileManager.default.removeItem(at: file)
        }
        Log.write("spotlight: macOS asks to index \(ids.map { "\($0.count) items" } ?? "everything") again")
        if let shell = Shell.shared { changed(shell) }
    }

    static func entries(_ games: [LibraryGame]) -> [Entry] {
        var seen = Set<String>()
        var result: [Entry] = []
        // Several files of one game: the one played last speaks for it.
        for game in games.sorted(by: { $0.lastPlayed > $1.lastPlayed }) where game.hasProgramId {
            let id = game.programId.lowercased()
            guard seen.insert(id).inserted else { continue }
            let hours = game.playTime / 3600
            var description = game.platformName.isEmpty ? "Game" : "\(game.platformName) game"
            if hours > 0 { description += " · \(hours) h played" }
            let keywords = [game.publisher, game.programId.uppercased()].filter { !$0.isEmpty }
            // A game without a picture file shows its generated cover, rendered once.
            let iconPath = game.iconPath.isEmpty ? GeneratedCoverFile.path(game) : game.iconPath
            let fields = [id, game.displayTitle, description, keywords.joined(separator: ","), iconPath]
            result.append(Entry(id: id, title: game.displayTitle, description: description,
                                keywords: keywords, iconPath: iconPath,
                                fingerprint: fnv1a(fields.joined(separator: "\u{1f}"))))
        }
        return result
    }

    private static func item(_ entry: Entry) -> CSSearchableItem {
        let attributes = CSSearchableItemAttributeSet(contentType: .content)
        attributes.title = entry.title
        attributes.displayName = entry.title
        attributes.contentDescription = entry.description
        attributes.keywords = entry.keywords
        if !entry.iconPath.isEmpty {
            attributes.thumbnailData = try? Data(contentsOf: URL(fileURLWithPath: entry.iconPath))
        }
        let item = CSSearchableItem(uniqueIdentifier: entry.id, domainIdentifier: "games",
                                    attributeSet: attributes)
        // Items expire after a month by default; a game stays until it leaves the library.
        item.expirationDate = .distantFuture
        return item
    }

    private static var dataFolder: URL? {
        let folders = Bridge.decode([String: String].self, eg_app_folders_json()) ?? [:]
        guard let data = folders["data"], !data.isEmpty else { return nil }
        return URL(fileURLWithPath: data, isDirectory: true)
    }
    private static var hashFile: URL? { dataFolder?.appendingPathComponent("spotlight.hash") }
    /// Exists while a removal of all items is not confirmed.
    private static var clearMarker: URL? { dataFolder?.appendingPathComponent("spotlight.clear") }

    /// nil: no ledger, or one that cannot be read.
    private static func storedFingerprints() -> [String: String]? {
        guard let file = hashFile, let data = try? Data(contentsOf: file) else { return nil }
        return try? JSONDecoder().decode([String: String].self, from: data)
    }

    private static func fnv1a(_ text: String) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01b3
        }
        return String(format: "%016llx", hash)
    }

    // MARK: a result was chosen

    /// A result chosen before the library knew the game (the app was started by it): tried again
    /// when the scan has settled.
    private static var pending: String?

    static func drainPending(_ shell: Shell) {
        guard let id = pending, shell.library.loaded, !shell.library.scanning else { return }
        pending = nil
        open(id, shell: shell)
    }

    /// Spotlight result `id` (program ID) chosen: start that game as Play does. Another game
    /// running or paused is never replaced: the app only comes forward.
    static func open(_ id: String, shell: Shell) {
        let id = id.lowercased()
        Log.write("spotlight: open \(id)")
        if !AppBridge.quiet { NSApp.activate() }
        if shell.session.state.active {
            Log.write("spotlight: a game is active (\(shell.session.state.phase)); only coming forward")
            if shell.session.state.gameWindow {
                if !AppBridge.quiet { shell.game.bringToFront() }
            } else {
                shell.showLibrary()
            }
            return
        }
        shell.showLibrary()
        // Several files of the game: a playable one first, then the one played last.
        guard let game = shell.library.games
            .filter({ $0.programId.lowercased() == id })
            .map({ (game: $0, playable: $0.state == .ok && FileManager.default.fileExists(atPath: $0.path)) })
            .max(by: { ($0.playable ? 1 : 0, $0.game.lastPlayed) < ($1.playable ? 1 : 0, $1.game.lastPlayed) })?.game
        else {
            if !shell.library.loaded || shell.library.scanning {
                Log.write("spotlight: \(id) not in the library yet; waiting for the scan")
                pending = id
            } else {
                Log.write("spotlight: \(id) is not in the library")
            }
            return
        }
        shell.library.selection = game.id
        guard shell.library.welcomeStep == nil else {
            Log.write("spotlight: welcome flow active; \(game.displayTitle) selected only")
            return
        }
        GameActions.play(shell, game)
    }

    // MARK: UI script

    /// "spotlight": what would be in the index now (count and the fingerprint of all items).
    static func describe(_ shell: Shell) -> String {
        let entries = entries(shell.library.games)
        let stored = storedFingerprints() ?? [:]
        let changed = entries.filter { stored[$0.id] != $0.fingerprint }.count
        let gone = Set(stored.keys).subtracting(entries.map(\.id)).count
        let all = fnv1a(entries.map(\.fingerprint).sorted().joined())
        let titles = entries.prefix(3).map { "\($0.id)=\($0.title) [\($0.description)]" }.joined(separator: "; ")
        return "on=\(SettingsBridge.bool("ui.spotlight")) items=\(entries.count) hash=\(all) changed=\(changed) removed=\(gone) dryRun=\(AppBridge.testMode) first: \(titles)"
    }
}

/// Core Spotlight's requests to index again (after macOS rebuilt its index). They arrive on any
/// queue; the work happens on the main actor.
private final class Reindexer: NSObject, CSSearchableIndexDelegate {
    func searchableIndex(_ searchableIndex: CSSearchableIndex,
                         reindexAllSearchableItemsWithAcknowledgementHandler acknowledgementHandler: @escaping () -> Void) {
        nonisolated(unsafe) let acknowledge = acknowledgementHandler
        DispatchQueue.main.async { MainActor.assumeIsolated { Spotlight.reindex(nil); acknowledge() } }
    }

    func searchableIndex(_ searchableIndex: CSSearchableIndex,
                         reindexSearchableItemsWithIdentifiers identifiers: [String],
                         acknowledgementHandler: @escaping () -> Void) {
        nonisolated(unsafe) let acknowledge = acknowledgementHandler
        DispatchQueue.main.async { MainActor.assumeIsolated { Spotlight.reindex(identifiers); acknowledge() } }
    }
}
