// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Dock icon's menu (applicationDockMenu: through eg_shell_dock_menu): "Continue ‹game›" while
// no game runs, "Resume ‹game›" while one is paused, nothing while one plays. AppKit asks on every
// right-click, so the menu is built per call and costs nothing at other times. macOS adds Options,
// Show All Windows, Hide and Quit itself.

import AppKit

@MainActor
enum DockMenu {
    /// One entry as the menu shows it (also what the UI-script step "dockmenu" logs).
    struct Item {
        enum Kind { case resume, `continue` }
        var kind: Kind
        var title: String
        var subtitle: String?
        var enabled: Bool
        var game: LibraryGame?
        /// Resume: the paused game's boot path (a menu shown for another game does nothing).
        var sessionPath: String?
    }

    /// The line under "Continue ‹game›" from the save history ("Last played 2 hr. ago · 42 min");
    /// nil: no line.
    static var subtitle: (LibraryGame) -> String? = { HistoryText.dockSubtitle($0) }

    /// What the menu holds right now (at most one entry).
    static func items(_ shell: Shell) -> [Item] {
        // The welcome flow is the app's whole state until it ends.
        guard shell.library.welcomeStep == nil else { return [] }
        let session = shell.session.state
        // Busy (queued work, a modal question, a boot on its way, an emulation that had to be
        // terminated): the entry is shown, but cannot be chosen.
        let blocked = !shell.canStartGame || AppBridge.modalActive || session.orphaned
        switch session.phase {
        case .running:
            return []
        case .paused:
            let title = shell.session.title.isEmpty ? "Game" : shell.session.title
            return [Item(kind: .resume, title: "Resume \(title)", enabled: !shell.state.busy && !AppBridge.modalActive && !session.orphaned,
                         sessionPath: shell.session.path)]
        case .idle, .stopping:
            // The game played last that can start now; one on a drive that is not connected, or
            // gone (also when the library has not noticed yet), gives way to the one before it.
            // (Newest first: usually only that one file is looked at.)
            guard let game = shell.library.games
                .filter({ $0.lastPlayed > 0 && $0.canPlay })
                .sorted(by: { $0.lastPlayed > $1.lastPlayed })
                .first(where: { FileManager.default.fileExists(atPath: $0.path) })
            else { return [] }
            return [Item(kind: .continue, title: "Continue \(game.displayTitle)",
                         subtitle: subtitle(game), enabled: !blocked && session.phase == .idle, game: game)]
        }
    }

    /// The menu handed to AppKit last: kept until the next one, since the Dock sends a chosen
    /// item's action back to it.
    private static var shown: NSMenu?

    static func menu(_ shell: Shell) -> NSMenu {
        let menu = NSMenu(title: "Dock")
        shown = menu
        menu.autoenablesItems = false
        for entry in items(shell) {
            let item = ClosureItem(title: entry.title, action: #selector(ClosureItem.fire), keyEquivalent: "")
            item.target = item
            item.subtitle = entry.subtitle
            item.isEnabled = entry.enabled
            if let game = entry.game {
                item.image = icon(shell, game)
            }
            item.handler = { [weak shell] in
                guard let shell else { return }
                perform(shell, entry)
            }
            menu.addItem(item)
        }
        return menu
    }

    /// Does what `shown` says if it is still on offer now (the state may have changed since the
    /// menu was built: the same action for the same game must be enabled again).
    static func perform(_ shell: Shell, _ shown: Item) {
        guard let entry = items(shell).first(where: {
            $0.kind == shown.kind && $0.game?.path == shown.game?.path && $0.sessionPath == shown.sessionPath
        }),
              entry.enabled else {
            Log.write("dock menu: \(shown.title) not available now")
            return
        }
        Log.write("dock menu: \(entry.title)")
        switch entry.kind {
        case .resume:
            SessionBridge.setPaused(false)
            if !AppBridge.quiet { shell.game.bringToFront() }
        case .continue:
            guard let game = entry.game else { return }
            if !AppBridge.quiet { NSApp.activate() }
            shell.play(game.path)
        }
    }

    /// The game's library picture at menu size (the generated cover as its rendered file).
    private static func icon(_ shell: Shell, _ game: LibraryGame) -> NSImage? {
        let path = game.iconPath.isEmpty ? GeneratedCoverFile.path(game) : game.iconPath
        guard let source = shell.library.artwork.image(for: game)
            ?? (path.isEmpty ? nil : NSImage(contentsOfFile: path))
        else { return nil }
        let image = source.copy() as? NSImage ?? source
        image.size = NSSize(width: 16, height: 16)
        return image
    }
}

extension ClosureItem {
    @objc func fire() { handler() }
}
