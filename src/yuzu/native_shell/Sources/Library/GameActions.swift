// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// What can be done with a game: the context menu (design-fable.md "Library") and the actions
// behind it and the inspector. Destructive actions say exactly what is deleted and what is kept.

import AppKit
import SwiftUI

@MainActor
enum GameActions {
    static func play(_ shell: Shell, _ game: LibraryGame, globalConfig: Bool = false) {
        switch game.state {
        case .ok:
            shell.play(game.path, globalConfig: globalConfig)
        case .needsKeys:
            shell.library.requestedSetup = .keys
        default:
            shell.state.message = "\(game.displayTitle) cannot be started: \(game.statusReason)"
            NSSound.beep()
        }
    }

    static func showInspector(_ shell: Shell, _ game: LibraryGame) {
        shell.library.selection = game.id
        shell.library.showInspector = true
    }

    /// The "i" on the stage: shows the inspector for the game on stage and puts it away again.
    static func toggleInspector(_ shell: Shell, _ game: LibraryGame) {
        if shell.library.showInspector {
            shell.library.showInspector = false
        } else {
            showInspector(shell, game)
        }
    }

    static func showInFinder(_ game: LibraryGame) {
        NSWorkspace.shared.activateFileViewerSelecting([game.finderURL])
    }

    static func copyTitleId(_ game: LibraryGame) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(game.programId, forType: .string)
    }

    static func showShaderCache(_ shell: Shell, _ game: LibraryGame) {
        let path = LibraryBridge.shaderCachePath(game)
        guard !path.isEmpty else { return }
        if FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
        } else {
            NSWorkspace.shared.open(URL(fileURLWithPath: path).deletingLastPathComponent())
            shell.state.message = "\(game.displayTitle) has no shader cache yet."
        }
    }

    static func clearShaderCache(_ shell: Shell, _ game: LibraryGame) {
        let path = LibraryBridge.shaderCachePath(game)
        guard !path.isEmpty else { return }
        guard FileManager.default.fileExists(atPath: path) else {
            shell.state.message = "\(game.displayTitle) has no shader cache."
            return
        }
        if let reason = shaderCacheInUse(shell, game) {
            shell.state.message = reason
            NSSound.beep()
            return
        }
        let bytes = shell.library.shaderCacheBytes[game.programId] ?? 0
        let size = bytes > 0 ? Format.bytes(UInt64(bytes)) + " of " : ""
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Clear the shader cache of \u{201C}\(game.displayTitle)\u{201D}?"
        alert.informativeText = """
            This deletes \(size)compiled shaders MacGlantine stored for this game, in \
            \((path as NSString).abbreviatingWithTildeInPath). The game builds them again while \
            you play, so it may stutter for a while.

            Save data, settings, play time and the shader files shared by all games are kept.
            """
        alert.addButton(withTitle: "Clear Shader Cache").hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        present(alert, shell) { response in
            guard response == .alertFirstButtonReturn else { return }
            // Checked again right before deleting: a game may have started meanwhile.
            if let reason = shaderCacheInUse(shell, game) {
                shell.state.message = reason
                NSSound.beep()
                return
            }
            do {
                try FileManager.default.removeItem(atPath: path)
                shell.library.forgetShaderCache(game.programId)
                shell.state.message = "Shader cache of \(game.displayTitle) cleared."
            } catch {
                shell.state.message = "The shader cache could not be cleared: \(error.localizedDescription)"
                NSSound.beep()
            }
        }
    }

    /// Why the cache cannot be cleared now: the running (or orphaned) session uses this title.
    private static func shaderCacheInUse(_ shell: Shell, _ game: LibraryGame) -> String? {
        let state = SessionBridge.state()
        if state.orphaned {
            return "Relaunch MacGlantine before clearing a shader cache: the last game had to be terminated."
        }
        guard state.active, let id = UInt64(game.programId, radix: 16), id != 0 else { return nil }
        // By title ID: the running program may have been started from another file.
        if state.programId == id || state.programId & ~0xFFF == id & ~0xFFF {
            return "Stop \(game.displayTitle) before clearing its shader cache."
        }
        return nil
    }

    static func rename(_ shell: Shell, _ game: LibraryGame) {
        let alert = NSAlert()
        alert.messageText = "Edit Display Name"
        alert.informativeText = """
            \(game.fileName) has no name of its own. The name you enter is shown in the library; \
            leave it empty to show \u{201C}\(game.title)\u{201D} again.
            """
        let field = NSTextField(string: game.userTitle.isEmpty ? game.title : game.userTitle)
        field.frame = NSRect(x: 0, y: 0, width: 300, height: 24)
        alert.accessoryView = field
        alert.addButton(withTitle: "Rename")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = field
        present(alert, shell) { response in
            guard response == .alertFirstButtonReturn else { return }
            let name = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            LibraryBridge.setUserTitle(game, name == game.title ? "" : name)
        }
    }

    static func remove(_ shell: Shell, _ game: LibraryGame) {
        let alert = NSAlert()
        alert.messageText = "Remove \u{201C}\(game.displayTitle)\u{201D} from the library?"
        alert.informativeText = """
            Only the library entry is removed. The game stays where it is \
            (\((game.finderURL.path as NSString).abbreviatingWithTildeInPath)), and its save \
            data, settings, play time and shader cache are kept. Add it again at any time.
            """
        alert.addButton(withTitle: "Remove")
        alert.addButton(withTitle: "Cancel")
        present(alert, shell) { response in
            if response == .alertFirstButtonReturn {
                LibraryBridge.remove(game)
            }
        }
    }

    /// Choose Cover…: an image file becomes the game's cover (Covers.swift).
    static func chooseCover(_ shell: Shell, _ game: LibraryGame) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.image]
        panel.prompt = "Choose"
        panel.message = "Choose a picture for \(game.displayTitle). The middle of it is used as a square cover."
        let choose = { (response: NSApplication.ModalResponse) in
            if response == .OK, let url = panel.url {
                setCover(shell, game, from: url)
            }
        }
        if let window = shell.libraryWindow?.window, window.isVisible {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { choose(response) } }
        } else {
            choose(panel.runModal())
        }
    }

    static func setCover(_ shell: Shell, _ game: LibraryGame, from url: URL) {
        Covers.set(game, from: url) { ok in
            shell.state.message = ok ? "\(game.displayTitle) has a new cover."
                                     : "\(url.lastPathComponent) could not be used as a cover."
            if !ok { NSSound.beep() }
        }
    }

    /// Files dropped onto a game: an image becomes its cover; an update or DLC attaches to it
    /// (the library sorts content by title ID); anything else is added as a game.
    static func attach(_ shell: Shell, _ urls: [URL], to game: LibraryGame) {
        guard !urls.isEmpty else { return }
        if game.hasProgramId, urls.count == 1, let url = urls.first, Covers.isImage(url) {
            setCover(shell, game, from: url)
            return
        }
        LibraryBridge.add(urls.map(\.path))
        let names = urls.map(\.lastPathComponent).joined(separator: ", ")
        shell.state.message = "Added \(names). An update or DLC for \(game.displayTitle) shows up "
            + "in its add-ons once it is read."
    }

    private static func present(_ alert: NSAlert, _ shell: Shell,
                                _ done: @escaping @MainActor (NSApplication.ModalResponse) -> Void) {
        if let window = shell.libraryWindow?.window, window.isVisible {
            alert.beginSheetModal(for: window) { response in
                MainActor.assumeIsolated { done(response) }
            }
        } else {
            done(alert.runModal())
        }
    }
}

/// Context menu of a game.
struct GameMenu: View {
    let shell: Shell
    let game: LibraryGame

    var body: some View {
        let idle = shell.canStartGame
        Button("Play") { GameActions.play(shell, game) }
            .disabled(!idle || !(game.canPlay || game.state == .needsKeys))
        Button("Play with Global Settings") { GameActions.play(shell, game, globalConfig: true) }
            .disabled(!idle || !game.canPlay)
        Divider()
        Button("Show Inspector") { GameActions.showInspector(shell, game) }
        if game.hasProgramId {
            Toggle("Favorite", isOn: Binding(get: { game.favorite },
                                             set: { LibraryBridge.setFavorite(game, $0) }))
        }
        Divider()
        Button("Show in Finder") { GameActions.showInFinder(game) }
        if game.hasProgramId {
            Button("Open Save Data") { LibraryBridge.openSaveData(game) }
                .disabled(!game.canPlay)
            Button("Save History…") { shell.showHistory(game) }
                .disabled(!game.canPlay || shell.session.state.active)
            Button("Open Mod Folder") { LibraryBridge.openModFolder(game) }
        }
        Divider()
        Button("Settings for This Game…") { shell.showGameSettings(game) }
            .disabled(!game.canPlay)
        if game.hasProgramId {
            Menu("Shader Cache") {
                Button("Show in Finder") { GameActions.showShaderCache(shell, game) }
                Button("Clear…") { GameActions.clearShaderCache(shell, game) }
            }
            Button("Copy Title ID") { GameActions.copyTitleId(game) }
        }
        if game.canRename {
            Button("Edit Display Name…") { GameActions.rename(shell, game) }
        }
        if game.hasProgramId {
            Button("Choose Cover…") { GameActions.chooseCover(shell, game) }
            if !game.lastPicture.isEmpty {
                Button("Use Last Picture as Cover") {
                    GameActions.setCover(shell, game, from: URL(fileURLWithPath: game.lastPicture))
                }
            }
            if game.iconSource == "user" || game.iconSource == "auto" {
                Button("Remove Custom Cover") { Covers.remove(game) }
            }
        }
        if game.removable {
            Divider()
            Button("Remove from Library…") { GameActions.remove(shell, game) }
        }
        if shell.preferences.showDeveloperFeatures {
            Divider()
            Menu("Develop") {
                Button("Verify Integrity") { ToolsBridge.verifyGame(game.path) }
                    .disabled(!idle || !game.canPlay)
            }
        }
    }
}
