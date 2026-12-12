// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The menu bar (design-fable.md "Menus"): MacGlantine, File, Edit, View, Game, Window, Help, and
// the hidden Develop menu ("Show features for developers", ui.show_developer_features). Every
// keyboard shortcut of the app is here and carries Cmd, so keys without Cmd always reach the game.

import AppKit

/// A menu item that runs a closure; `validate` gives (enabled, checked).
@MainActor
final class ClosureItem: NSMenuItem {
    var handler: () -> Void = {}
    var validate: () -> (Bool, Bool) = { (true, false) }
}

@MainActor
final class MainMenu: NSObject, NSMenuItemValidation, NSMenuDelegate {
    let menu = NSMenu(title: "Main")
    private unowned let shell: Shell
    private let recentMenu = NSMenu(title: "Open Recent")
    private var developItem: NSMenuItem!
    private var pauseItem: NSMenuItem!
    private var inspectorItem: NSMenuItem!

    init(shell: Shell) {
        self.shell = shell
        super.init()
        build()
    }

    // MARK: building blocks

    private var session: SessionState { shell.session.state }
    private var canAct: Bool { !shell.state.busy && !AppBridge.modalActive }

    private func item(_ title: String, _ key: String = "", _ modifiers: NSEvent.ModifierFlags = .command,
                      enabled: @escaping () -> Bool = { true }, checked: @escaping () -> Bool = { false },
                      _ handler: @escaping () -> Void) -> NSMenuItem {
        let item = ClosureItem(title: title, action: #selector(run(_:)), keyEquivalent: key)
        item.keyEquivalentModifierMask = modifiers
        item.target = self
        item.handler = handler
        item.validate = { (enabled(), checked()) }
        return item
    }

    /// A command implemented by the host app (Commands); `argument` is read when it runs.
    private func command(_ title: String, _ id: String, _ key: String = "",
                         _ modifiers: NSEvent.ModifierFlags = .command,
                         argument: @escaping () -> String? = { "" }) -> NSMenuItem {
        item(title, key, modifiers,
             enabled: { Commands.state(id).enabled && argument() != nil },
             checked: { Commands.state(id).checked }) {
            if let value = argument() {
                Commands.perform(id, value)
            }
        }
    }

    /// Standard AppKit item sent along the responder chain (or to `target`).
    private func standard(_ title: String, _ action: Selector, _ key: String = "",
                          _ modifiers: NSEvent.ModifierFlags = .command, target: AnyObject? = nil) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.keyEquivalentModifierMask = modifiers
        item.target = target
        return item
    }

    private func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenuItem {
        let sub = NSMenu(title: title)
        items.forEach(sub.addItem)
        let top = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        top.submenu = sub
        return top
    }

    @objc private func run(_ sender: NSMenuItem) {
        (sender as? ClosureItem)?.handler()
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        guard let item = item as? ClosureItem else { return true }
        let (enabled, checked) = item.validate()
        item.state = checked ? .on : .off
        if item === pauseItem {
            item.title = session.phase == .paused ? "Resume" : "Pause"
        } else if item === inspectorItem {
            item.title = shell.library.showInspector ? "Hide Inspector" : "Show Inspector"
        }
        return enabled && canAct
    }

    // MARK: menus

    private func build() {
        let shell = self.shell
        let idle = { shell.canStartGame }
        let playing = { shell.session.state.active && shell.session.state.phase != .stopping }
        let library = shell.library

        // "Check for Updates…" only in official builds (Updates.swift).
        let updateItems = shell.updates.map { updates in
            [item("Check for Updates\u{2026}", enabled: { updates.canCheck }) { updates.check() }]
        } ?? []
        menu.addItem(submenu("MacGlantine", [
            item("About MacGlantine") { shell.showAbout() },
        ] + updateItems + [
            .separator(),
            item("Settings…", ",") { shell.showSettings() },
            .separator(),
            servicesItem(),
            .separator(),
            standard("Hide MacGlantine", #selector(NSApplication.hide(_:)), "h", target: NSApp),
            standard("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h",
                     [.command, .option], target: NSApp),
            standard("Show All", #selector(NSApplication.unhideAllApplications(_:)), target: NSApp),
            .separator(),
            item("Quit MacGlantine", "q") { shell.quit() },
        ]))

        recentMenu.delegate = self
        let recent = NSMenuItem(title: "Open Recent", action: nil, keyEquivalent: "")
        recent.submenu = recentMenu
        menu.addItem(submenu("File", [
            item("Open Game…", "o", enabled: idle) { shell.openGame() },
            recent,
            item("Add Games…", "o", [.command, .shift]) { shell.addGames() },
            .separator(),
            item("Install Keys…", enabled: idle) { shell.chooseKeys() },
            item("Install Firmware…", enabled: { idle() && shell.setup.status.keys }) { shell.chooseFirmware() },
            .separator(),
            item("Show Data Folder in Finder") { Folders.data.show() },
            item("Show Screenshots in Finder") { Folders.screenshots.show() },
            .separator(),
            standard("Close Window", #selector(NSWindow.performClose(_:)), "w"),
        ]))

        menu.addItem(submenu("Edit", [
            standard("Undo", Selector(("undo:")), "z"),
            standard("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            standard("Cut", #selector(NSText.cut(_:)), "x"),
            standard("Copy", #selector(NSText.copy(_:)), "c"),
            standard("Paste", #selector(NSText.paste(_:)), "v"),
            standard("Select All", #selector(NSText.selectAll(_:)), "a"),
            .separator(),
            item("Find…", "f") { shell.focusSearch() },
        ]))

        inspectorItem = item("Show Inspector", "i", [.command, .option]) {
            library.showInspector.toggle()
        }
        let sortItems = LibraryModel.SortKey.allCases.map { key in
            item(key.label, checked: { library.sortKey == key }) { library.sort(by: key) }
        }
        let sizeItems = LibraryModel.IconSize.allCases.map { size in
            item(size.label, enabled: { library.viewMode != .list }, checked: { library.iconSize == size }) {
                library.iconSize = size
            }
        }
        menu.addItem(submenu("View", [
            item("as Showcase", "1", checked: { library.viewMode == .showcase }) { library.viewMode = .showcase },
            item("as Grid", "2", checked: { library.viewMode == .grid }) { library.viewMode = .grid },
            item("as List", "3", checked: { library.viewMode == .list }) { library.viewMode = .list },
            .separator(),
            submenu("Sort By", sortItems + [
                .separator(),
                item("Ascending", checked: { library.sortAscending }) { library.sortAscending = true },
                item("Descending", checked: { !library.sortAscending }) { library.sortAscending = false },
            ]),
            submenu("Cover Size", sizeItems),
            item("Favorites Only", checked: { library.favoritesOnly }) { library.favoritesOnly.toggle() },
            .separator(),
            inspectorItem,
            .separator(),
            standard("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ]))

        pauseItem = item("Pause", "p", enabled: playing) {
            SessionBridge.setPaused(shell.session.state.phase != .paused)
        }
        menu.addItem(submenu("Game", [
            pauseItem,
            item("Stop", ".", enabled: playing) { SessionBridge.stop() },
            item("Restart", "r", enabled: playing) { SessionBridge.restart() },
            .separator(),
            item("Screenshot", "s", enabled: { shell.session.state.phase == .running }) {
                SessionBridge.screenshot()
            },
            .separator(),
            item("Uncapped Frame Rate", "u", checked: { shell.session.state.uncapped }) {
                SessionBridge.setUncapped(!shell.session.state.uncapped)
            },
            item("Docked Mode", "d", checked: { shell.session.state.docked }) {
                SessionBridge.setDocked(!shell.session.state.docked)
            },
            item("Mute", "m", [.command, .shift], checked: { shell.session.state.muted }) {
                SessionBridge.setMuted(!shell.session.state.muted)
            },
            .separator(),
            item("Quick Settings", "j", enabled: { shell.session.state.gameWindow },
                 checked: { shell.game.quickSettingsShown }) {
                shell.game.toggleQuickSettings()
            },
            item("Game Bar", "b", [.command, .shift], enabled: { shell.session.state.gameWindow },
                 checked: { shell.game.barShown }) {
                shell.game.toggleBar()
            },
            item("Performance HUD", "p", [.command, .shift],
                 checked: { shell.game.hud.performance != .off }) {
                // Off, frame rate, with frame time, detailed (Settings > Overlays has the rest).
                shell.game.hud.refreshSettings()
                shell.game.hud.cyclePerformance()
            },
            .separator(),
            item("Controllers…", enabled: { !shell.state.busy }) { shell.showControllers() },
        ]))

        developItem = buildDevelopMenu()
        updateDevelopMenu()

        let window = submenu("Window", [
            standard("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            standard("Zoom", #selector(NSWindow.performZoom(_:))),
            .separator(),
            item("Library", "0") { shell.showLibrary() },
            item("Game Window", enabled: { shell.session.state.gameWindow }) {
                shell.game.bringToFront()
            },
            .separator(),
            standard("Bring All to Front", #selector(NSApplication.arrangeInFront(_:)), target: NSApp),
        ])
        NSApp.windowsMenu = window.submenu
        menu.addItem(window)

        let help = submenu("Help", [
            item("Show Logs in Finder") { Folders.logs.show() },
            item("Export Diagnostics…") { shell.exportDiagnostics() },
        ])
        NSApp.helpMenu = help.submenu
        menu.addItem(help)
    }

    private func servicesItem() -> NSMenuItem {
        let services = NSMenuItem(title: "Services", action: nil, keyEquivalent: "")
        services.submenu = NSMenu(title: "Services")
        NSApp.servicesMenu = services.submenu
        return services
    }

    /// Develop (Safari pattern): only with "Show features for developers". Game items act on the
    /// game selected in the Library.
    private func buildDevelopMenu() -> NSMenuItem {
        let shell = self.shell
        let library = shell.library
        let selectedPath = { library.selectedGame.map(\.path) }
        let idle = { shell.canStartGame }
        return submenu("Develop", [
            item("Switches…") { shell.showSwitches() },
            .separator(),
            submenu("Launch Applet", [
                command("Album", "develop.applet.album"),
                command("Mii Editor", "develop.applet.mii_edit"),
                command("Controller Applet", "develop.applet.controller"),
                command("Home Menu", "develop.applet.home_menu"),
                .separator(),
                command("amiibo Nickname and Owner", "develop.applet.cabinet_nickname"),
                command("amiibo Game Data Eraser", "develop.applet.cabinet_eraser"),
                command("amiibo Restorer", "develop.applet.cabinet_restorer"),
                command("amiibo Formatter", "develop.applet.cabinet_formatter"),
            ]),
            item("Load amiibo…", enabled: { ToolsBridge.amiibo == .wanted }) { shell.chooseAmiibo() },
            item("Remove amiibo", enabled: { ToolsBridge.amiibo == .present }) { ToolsBridge.removeAmiibo() },
            .separator(),
            item("Verify Installed Contents", enabled: idle) { ToolsBridge.verifyInstalled() },
            item("Verify Selected Game", enabled: { idle() && selectedPath() != nil }) {
                if let path = selectedPath() { ToolsBridge.verifyGame(path) }
            },
            .separator(),
            submenu("Data Folders", [
                item("Data") { Folders.data.show() },
                item("NAND") { Folders.nand.show() },
                item("SD Card") { Folders.sdmc.show() },
                item("Mods") { Folders.mods.show() },
                item("Logs") { Folders.logs.show() },
            ]),
        ])
    }

    /// Shows or hides Develop (before Window) when the preference changes.
    func updateDevelopMenu() {
        let shown = menu.items.contains(developItem)
        if shell.preferences.showDeveloperFeatures && !shown {
            let window = menu.items.firstIndex { $0.title == "Window" } ?? menu.items.count
            menu.insertItem(developItem, at: window)
        } else if !shell.preferences.showDeveloperFeatures && shown {
            menu.removeItem(developItem)
        }
    }

    // MARK: NSMenuDelegate (Open Recent)

    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu === recentMenu else { return }
        menu.removeAllItems()
        let shell = self.shell
        let paths = LibraryBridge.recent()
        for path in paths {
            let url = URL(fileURLWithPath: path)
            // Loose dumps boot from <game>/exefs/main: show the game folder's name.
            let name = url.lastPathComponent == "main" && url.deletingLastPathComponent().lastPathComponent == "exefs"
                ? url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
                : url.lastPathComponent
            let entry = item(name, enabled: { shell.canStartGame }) {
                shell.play(path)
            }
            entry.toolTip = path
            menu.addItem(entry)
        }
        if paths.isEmpty {
            let empty = NSMenuItem(title: "No Recent Games", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            menu.addItem(empty)
        }
    }
}
