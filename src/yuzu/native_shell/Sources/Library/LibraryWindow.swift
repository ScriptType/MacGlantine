// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Library window: single pane, showcase, grid or list. It has no visible title bar: the
// content and the game's light run to the top edge, and the few controls (view mode, search,
// view options, Add Games, Settings, inspector) are standard toolbar items floating over it next
// to the window buttons. The inspector's button is the last one, over the column it shows and
// hides; Escape puts the column away too. Closing the window only hides it (Window > Library, Cmd+0, or the Dock icon bring it
// back).

import AppKit
import Observation
import SwiftUI

@MainActor
final class LibraryWindowController: NSObject, NSWindowDelegate, NSToolbarDelegate, NSSearchFieldDelegate,
    NSMenuDelegate {
    private enum Item {
        static let viewMode = NSToolbarItem.Identifier("viewMode")
        static let options = NSToolbarItem.Identifier("options")
        static let add = NSToolbarItem.Identifier("add")
        static let settings = NSToolbarItem.Identifier("settings")
        static let inspector = NSToolbarItem.Identifier("inspector")
        static let search = NSToolbarItem.Identifier("search")
    }

    private let shell: Shell
    private var model: LibraryModel { shell.library }
    let window: NSWindow
    private let searchItem = NSSearchToolbarItem(itemIdentifier: Item.search)
    private var viewModeItem: NSToolbarItemGroup!
    private let optionsMenu = NSMenu(title: "View Options")
    private var optionsItem: NSMenuToolbarItem!
    private var inspectorItem: NSToolbarItem!
    private var escapeMonitor: Any?
    /// Narrowest window: without the inspector, and what the inspector's column adds to it.
    private static let minWidth = LibraryLayout.minWidth

    init(shell: Shell) {
        self.shell = shell
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1000, height: 640),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        // The title stays for the Window menu and Mission Control (test variants carry their tag);
        // the window itself shows none.
        window.title = "MacGlantine"
        if let variant = AppBridge.about()?.variant, !variant.isEmpty {
            window.title = "MacGlantine \u{2013} \(variant)"
        }
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.setFrameAutosaveName(Self.autosaveName)
        window.minSize = NSSize(width: Self.minWidth, height: 420)
        window.contentView = NSHostingView(rootView: LibraryView(shell: shell, model: shell.library))

        buildItems()
        let toolbar = NSToolbar(identifier: "library")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        window.toolbar = toolbar
        window.toolbarStyle = .unified
        searchItem.searchField.placeholderString = "Title, publisher, title ID, file"
        searchItem.searchField.delegate = self
        if window.frame.origin == .zero {
            window.center()
        }
        syncToolbar()
        // Escape puts the inspector away wherever the keyboard is in this window. Not while a
        // text is being edited (the search field clears itself first) and not under a sheet.
        escapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.keyCode == 53,
                  event.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty
            else { return event }
            let number = event.windowNumber
            let taken = MainActor.assumeIsolated { self?.closeInspector(keyIn: number) ?? false }
            return taken ? nil : event
        }
    }

    private func closeInspector(keyIn number: Int) -> Bool {
        guard number == window.windowNumber, model.showInspector, model.welcomeStep == nil,
              model.launchingGame == nil, window.attachedSheet == nil, !(window.firstResponder is NSText)
        else { return false }
        model.showInspector = false
        return true
    }

    /// Narrowest window now: the inspector's column comes on top of the narrowest Library.
    private var minWidthNow: CGFloat {
        Self.minWidth + (model.showInspector ? InspectorView.width : 0)
    }

    /// Dragging the window's edge stops there too, whatever the content's own minimum says.
    func windowWillResize(_ sender: NSWindow, to frameSize: NSSize) -> NSSize {
        NSSize(width: max(frameSize.width, minWidthNow), height: frameSize.height)
    }

    /// A window that is too narrow for the Library and the column grows, towards the side where
    /// the screen has room.
    private func fitInspector() {
        // Not while the window stands in for the game window or is on its way (it fits again
        // when it is home).
        guard home == nil, !moving else { return }
        let width = minWidthNow
        guard window.minSize.width != width else { return }
        window.minSize.width = width
        guard window.frame.width < width, !window.styleMask.contains(.fullScreen) else { return }
        var frame = window.frame
        frame.size.width = width
        if let screen = window.screen?.visibleFrame, frame.maxX > screen.maxX {
            frame.origin.x = max(screen.minX, screen.maxX - width)
        }
        // Not AppKit's own animated resize: that one blocks while the column moves in.
        if Motion.reduced || !window.isVisible {
            window.setFrame(frame, display: true)
        } else {
            NSAnimationContext.runAnimationGroup { context in
                context.duration = 0.3
                window.animator().setFrame(frame, display: true)
            }
        }
    }

    // MARK: standing in for the game window

    private static let autosaveName = "GlantineLibrary"
    /// The Library's own frame while it stands in the game window's place.
    private var home: NSRect?
    /// Counts the moves; a move that is still on its way has the last number.
    private var moves = 0
    private var moving = false

    var standsIn: Bool { home != nil }

    /// The Library can take this frame for a moment: it is at home and at rest, on screen as a
    /// plain window, the frame is on the same display and no smaller than the Library may be,
    /// and motion is wanted.
    func canStandIn(for frame: NSRect) -> Bool {
        func display(_ rect: NSRect) -> Int? {
            NSScreen.screens.firstIndex { $0.frame.contains(NSPoint(x: rect.midX, y: rect.midY)) }
        }
        guard !Motion.reduced, home == nil, !moving, !window.isMiniaturized,
              !window.styleMask.contains(.fullScreen), window.attachedSheet == nil,
              let own = display(window.frame), own == display(frame),
              frame.width >= minWidthNow, frame.height >= window.minSize.height else { return false }
        return true
    }

    /// The window moves and grows (or shrinks) into the game window's frame in one calm move,
    /// then `done` runs. Its own frame is kept for the way back and is not what gets saved.
    func standIn(for frame: NSRect, animated: Bool, then done: @escaping @MainActor () -> Void = {}) {
        home = window.frame
        window.setFrameAutosaveName("")
        move(to: frame, animated: animated) { _ in done() }
    }

    /// Back to its own frame (after the game window took over, when a start was refused, when a
    /// game ended).
    func comeHome(animated: Bool) {
        guard let home else { return }
        self.home = nil
        move(to: home, animated: animated) { [self] last in
            // Saved again from here on (this also reads the saved frame, which is this one).
            // Not when the window has left again meanwhile.
            guard last, self.home == nil else { return }
            window.setFrameAutosaveName(Self.autosaveName)
            fitInspector()
        }
    }

    /// `done` is told whether this move is still the last one asked for.
    private func move(to frame: NSRect, animated: Bool, then done: @escaping @MainActor (Bool) -> Void) {
        moves += 1
        let number = moves
        guard animated, window.isVisible, !Motion.reduced, window.frame != frame else {
            moving = false
            window.setFrame(frame, display: window.isVisible)
            done(true)
            return
        }
        moving = true
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = Motion.roomSeconds
            context.timingFunction = Motion.roomCurve
            window.animator().setFrame(frame, display: true)
        }, completionHandler: {
            MainActor.assumeIsolated {
                let last = self.moves == number
                if last { self.moving = false }
                done(last)
            }
        })
    }

    func show() {
        // UI-script test runs never bring a window to the front.
        if AppBridge.quiet {
            QuietWindows.park(window)
            window.orderBack(nil)
        } else {
            window.makeKeyAndOrderFront(nil)
        }
    }

    func hide() {
        window.orderOut(nil)
        shell.pad.sync()
        // The window keeps its views: what polls for them stops here.
        shell.controllers.sync()
    }

    func focusSearch() {
        searchItem.beginSearchInteraction()
    }

    // MARK: toolbar items

    private func buildItems() {
        viewModeItem = NSToolbarItemGroup(
            itemIdentifier: Item.viewMode,
            images: [symbol("rectangle.inset.topleft.filled", "Showcase"), symbol("square.grid.2x2", "Grid"),
                     symbol("list.bullet", "List")],
            selectionMode: .selectOne, labels: ["Showcase", "Grid", "List"], target: self,
            action: #selector(viewModeChanged(_:)))
        viewModeItem.label = "View"
        viewModeItem.toolTip = "Showcase (the focused game on stage), grid or list"

        // One menu for how the games are listed: order, what is shown, cover size.
        optionsMenu.delegate = self
        optionsMenu.autoenablesItems = false
        optionsItem = NSMenuToolbarItem(itemIdentifier: Item.options)
        optionsItem.menu = optionsMenu
        optionsItem.image = symbol("line.3.horizontal.decrease", "View Options")
        optionsItem.label = "View Options"
        optionsItem.toolTip = "Sort, filter and cover size"

        inspectorItem = NSToolbarItem(itemIdentifier: Item.inspector)
        inspectorItem.image = symbol("info.circle", "Inspector")
        inspectorItem.label = "Inspector"
        inspectorItem.toolTip = "Show or hide the inspector (⌥⌘I)"
        inspectorItem.target = self
        inspectorItem.action = #selector(toggleInspector(_:))
    }

    private func symbol(_ name: String, _ description: String) -> NSImage {
        NSImage(systemSymbolName: name, accessibilityDescription: description) ?? NSImage()
    }

    @objc private func viewModeChanged(_ sender: NSToolbarItemGroup) {
        model.viewMode = [.showcase, .grid, .list][min(max(sender.selectedIndex, 0), 2)]
    }

    @objc private func toggleInspector(_ sender: Any?) {
        model.showInspector.toggle()
    }

    @objc private func addGames(_ sender: Any?) {
        shell.addGames()
    }

    @objc private func showSettings(_ sender: Any?) {
        shell.showSettings()
    }

    // The controller steers the Library only while its window has the keyboard.
    func windowDidBecomeKey(_ notification: Notification) {
        shell.pad.sync()
    }

    func windowDidResignKey(_ notification: Notification) {
        shell.pad.sync()
    }

    /// Keeps the toolbar controls in step with the model (the menu bar changes it too).
    private func syncToolbar() {
        withObservationTracking {
            // The welcome flow and a starting game have the window to themselves: no library
            // controls above them.
            // Nor above the empty light it comes back as after a game.
            window.toolbar?.isVisible = model.welcomeStep == nil && model.launchingGame == nil && !model.returning
            viewModeItem.selectedIndex = [.showcase, .grid, .list].firstIndex(of: model.viewMode) ?? 0
            // A filled mark while a filter hides games.
            optionsItem.image = symbol(model.filtersActive ? "line.3.horizontal.decrease.circle.fill"
                                                           : "line.3.horizontal.decrease", "View Options")
            inspectorItem.image = symbol(model.showInspector ? "info.circle.fill" : "info.circle", "Inspector")
            inspectorItem.toolTip = model.showInspector ? "Hide the inspector (⌥⌘I)" : "Show the inspector (⌥⌘I)"
            fitInspector()
            if searchItem.searchField.stringValue != model.searchText {
                searchItem.searchField.stringValue = model.searchText
            }
        } onChange: {
            DispatchQueue.main.async {
                MainActor.assumeIsolated { self.syncToolbar() }
            }
        }
    }

    // MARK: NSToolbarDelegate

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [Item.viewMode, .flexibleSpace, Item.search, Item.options, Item.add, Item.settings, Item.inspector]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar) + [.space]
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier identifier: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        switch identifier {
        case Item.viewMode: return viewModeItem
        case Item.options: return optionsItem
        case Item.inspector: return inspectorItem
        case Item.search: return searchItem
        case Item.settings:
            // Where can I go: Settings is one click away from the games (also Cmd-,).
            let item = NSToolbarItem(itemIdentifier: identifier)
            item.image = symbol("gearshape", "Settings")
            item.label = "Settings"
            item.toolTip = "Settings (\u{2318},)"
            item.target = self
            item.action = #selector(showSettings(_:))
            return item
        case Item.add:
            let item = NSToolbarItem(itemIdentifier: identifier)
            item.image = symbol("plus", "Add Games")
            item.label = "Add Games"
            item.toolTip = "Add games (⇧⌘O)"
            item.target = self
            item.action = #selector(addGames(_:))
            return item
        default: return nil
        }
    }

    // MARK: view options menu (rebuilt when opened)

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        if menu === optionsMenu {
            menu.addItem(header("Sort By"))
            for key in LibraryModel.SortKey.allCases {
                menu.addItem(action(key.label, checked: model.sortKey == key) { [model] in
                    model.sort(by: key)
                })
            }
            menu.addItem(.separator())
            menu.addItem(action("Ascending", checked: model.sortAscending) { [model] in
                model.sortAscending = true
            })
            menu.addItem(action("Descending", checked: !model.sortAscending) { [model] in
                model.sortAscending = false
            })
            menu.addItem(.separator())
            menu.addItem(header("Show"))
            for (id, name) in [("switch", "Switch"), ("switch2", "Switch 2")] {
                menu.addItem(action(name, checked: model.platformFilter.contains(id)) { [model] in
                    model.platformFilter.formSymmetricDifference([id])
                })
            }
            menu.addItem(.separator())
            menu.addItem(action("Favorites Only", checked: model.favoritesOnly) { [model] in
                model.favoritesOnly.toggle()
            })
            let formats = model.formats
            if !formats.isEmpty {
                menu.addItem(.separator())
                menu.addItem(header("Format"))
                for format in formats {
                    menu.addItem(action(format, checked: model.formatFilter.contains(format)) { [model] in
                        model.formatFilter.formSymmetricDifference([format])
                    })
                }
            }
            menu.addItem(.separator())
            let all = action("Show All Games", checked: false) { [model] in model.clearFilters() }
            all.isEnabled = model.filtersActive
            menu.addItem(all)
            menu.addItem(.separator())
            menu.addItem(header("Cover Size"))
            for size in LibraryModel.IconSize.allCases {
                let item = action(size.label, checked: model.iconSize == size) { [model] in
                    model.iconSize = size
                }
                item.isEnabled = model.viewMode != .list
                menu.addItem(item)
            }
        }
    }

    private func header(_ title: String) -> NSMenuItem {
        NSMenuItem.sectionHeader(title: title)
    }

    private func action(_ title: String, checked: Bool, _ handler: @escaping () -> Void) -> NSMenuItem {
        let item = ClosureItem(title: title, action: #selector(runItem(_:)), keyEquivalent: "")
        item.target = self
        item.handler = handler
        item.state = checked ? .on : .off
        return item
    }

    @objc private func runItem(_ sender: NSMenuItem) {
        (sender as? ClosureItem)?.handler()
    }

    // MARK: NSSearchFieldDelegate

    func controlTextDidChange(_ notification: Notification) {
        model.searchText = searchItem.searchField.stringValue
    }
}
