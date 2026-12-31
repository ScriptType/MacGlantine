// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Preview tool: the scenes glantine-preview can draw. Each one sets up the mock world, builds
// the same views the app shows and captures them.

import AppKit
import SwiftUI

@MainActor
enum PreviewScenes {
    static func loadingState(_ shell: Shell, _ stage: Int, _ value: UInt64, _ total: UInt64,
                             skipped: Bool = false, remaining: Int? = nil) -> GameState {
        let state = shell.game.state
        state.loading = true
        state.path = shell.session.path
        (state.stage, state.value, state.total) = (stage, value, total)
        state.precacheSkipped = skipped
        state.precacheRemaining = remaining
        return state
    }

    static func shell(_ prepare: () -> Void = {}) -> Shell {
        UserDefaults.standard.removeObject(forKey: "LibraryViewOptions")
        // A scene that looks at the other console's view must not leave it chosen for the next.
        UserDefaults.standard.removeObject(forKey: "SettingsConsole")
        MockWorld.games = MockWorld.defaultGames
        MockWorld.keys = true
        MockWorld.firmware = true
        MockWorld.scanning = false
        MockWorld.values.removeAll()
        MockWorld.pending.removeAll()
        MockWorld.gameValues.removeAll()
        MockWorld.locked.removeAll()
        MockWorld.session.phase = 0
        MockWorld.session.game_window = false
        MockWorld.sessionTitle = ""
        prepare()
        let shell = Shell()
        Shell.shared = shell
        shell.preferences.refresh()
        shell.setup.refresh()
        shell.session.refresh()
        shell.library.refresh()
        return shell
    }

    static func add(_ name: String, _ run: @escaping @MainActor () -> Void) {
        PreviewMain.scenes.append((name, run))
    }

    static func library(_ name: String, size: NSSize = NSSize(width: 1180, height: 760), dark: Bool = true,
                        prepare: @escaping () -> Void = {}, then: @escaping (Shell) -> Void = { _ in }) {
        add(name) {
            let shell = shell(prepare)
            then(shell)
            let controller = LibraryWindowController(shell: shell)
            controller.window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            controller.window.setContentSize(size)
            Snapshot.park(controller.window)
            Snapshot.settle(1.2)
            Snapshot.capture(controller.window, name)
            controller.window.orderOut(nil)
        }
    }

    /// A running game for the game-window scenes.
    static func playing(_ index: Int = 0, paused: Bool = false, firstBoot: Bool = false) -> Shell {
        shell {
            MockWorld.session.phase = paused ? 2 : 1
            MockWorld.session.game_window = true
            MockWorld.session.first_boot = firstBoot
            MockWorld.sessionTitle = MockWorld.games[index].title
            MockWorld.sessionPath = MockWorld.path(index)
        }
    }

    static let gameSize = NSSize(width: 1280, height: 720)

    /// A piece of game chrome over a stand-in game picture; `glass` draws the panel's glass.
    static func chrome<Content: View>(_ name: String, alignment: Alignment = .top, glass: CGFloat? = nil,
                                      picture: Bool = true, wait: TimeInterval = 0.8,
                                      @ViewBuilder _ content: @escaping (Shell) -> Content,
                                      prepare: @escaping () -> Shell = { playing() }) {
        add(name) {
            let shell = prepare()
            // Decode the artwork before the capture.
            _ = shell.library.games.map { shell.library.artwork.image(for: $0) }
            Snapshot.settle(0.5)
            let view = ZStack(alignment: alignment) {
                if picture { SamplePicture() } else { Color.black }
                Group {
                    if let glass {
                        content(shell).glassEffect(.regular, in: RoundedRectangle(cornerRadius: glass, style: .continuous))
                            .padding(14)
                    } else {
                        content(shell)
                    }
                }
            }
            .environment(\.colorScheme, .dark)
            Snapshot.view(name, size: gameSize, background: .black, wait: wait, view)
        }
    }

    /// The Settings window on a pane.
    static func settings(_ name: String, pane: SettingsPane, dark: Bool = true, search: String = "",
                         size: NSSize = NSSize(width: 1000, height: 760),
                         prepare: @escaping () -> Shell = { shell() },
                         then: @escaping (SettingsModel) -> Void = { _ in }) {
        add(name) {
            let shell = prepare()
            let controller = SettingsWindowController(shell: shell)
            controller.model.reload()
            controller.model.pane = pane
            controller.model.search = search
            then(controller.model)
            let window = controller.previewWindow
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.setContentSize(size)
            Snapshot.park(window)
            Snapshot.settle(1.0)
            Snapshot.capture(window, name)
            window.orderOut(nil)
        }
    }

    static func register() {
        chrome("game-loading", picture: false) { shell in
            LoadingView(shell: shell, state: loadingState(shell, 1, 1204, 3310), session: shell.session)
        }
        chrome("game-loading-first", picture: false) { shell in
            LoadingView(shell: shell, state: loadingState(shell, 0, 0, 0), session: shell.session)
        } prepare: { playing(3, firstBoot: true) }
        // The first-start shader step: its measure, why it runs, Skip and Stop.
        chrome("game-loading-precache", picture: false) { shell in
            LoadingView(shell: shell, state: loadingState(shell, LoadStage.precache, 412, 3120, remaining: 20),
                        session: shell.session)
        } prepare: { playing(3, firstBoot: true) }
        chrome("game-loading-precache-skipped", picture: false) { shell in
            LoadingView(shell: shell, state: loadingState(shell, LoadStage.precache, 418, 3120, skipped: true),
                        session: shell.session)
        } prepare: { playing(3, firstBoot: true) }
        chrome("game-pause") { shell in PauseView(shell: shell) } prepare: { playing(paused: true) }
        // The card with the controller on it: on Resume, and on a control of the row.
        chrome("game-pause-pad") { shell in PauseView(shell: shell) } prepare: {
            let shell = playing(paused: true)
            shell.game.state.pausePad = .resume
            return shell
        }
        chrome("game-pause-pad-row") { shell in PauseView(shell: shell) } prepare: {
            let shell = playing(paused: true)
            shell.game.state.pausePad = .stop
            return shell
        }
        chrome("game-bar", glass: 25) { shell in
            shell.game.bar.load()
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        chrome("game-quick", alignment: .topTrailing, glass: 20) { shell in
            shell.game.quickModel.reload()
            return QuickSettingsView(shell: shell, model: shell.game.quickModel, session: shell.session)
        }
        for (name, performance, shaders, size) in [("hud-minimal", "1", "1", "1"), ("hud-standard", "2", "2", "1"),
                                                   ("hud-detailed", "3", "3", "1"), ("hud-large", "3", "2", "2")] {
            chrome(name, alignment: .center) { shell in
                MockWorld.values["ui.hud_performance"] = performance
                MockWorld.values["ui.hud_shaders"] = shaders
                MockWorld.values["ui.hud_size"] = size
                let hud = shell.game.hud
                hud.refreshSettings()
                for i in 0..<40 {
                    let fps = 60 - (i % 13 == 7 ? 21 : Double(i % 3))
                    hud.stats(fps: fps, frameMs: 1000 / fps, speed: 100)
                }
                hud.shaders(building: 31)
                hud.shaders(building: 12)
                shell.game.state.notices = [
                    GameState.Notice(kind: .screenshot, text: "Screenshot saved – click to show it", symbol: "camera.fill", path: "/tmp/x.png"),
                    GameState.Notice(kind: .controller, text: "DualSense Wireless Controller connected", symbol: "gamecontroller.fill"),
                ]
                return ZStack {
                    PerformanceHUD(hud: hud).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: hud.performanceAnchor.alignment)
                    ShaderHUD(hud: hud).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: hud.shadersAnchor.alignment)
                    NoticeView(state: shell.game.state, hud: hud)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: hud.noticesAnchor.alignment)
                }
                .padding(14)
            }
        }
        for (name, chord, connected) in [("hud-sticks", "Left_Stick+Right_Stick", false), ("hud-chord", "Home+Plus", true),
                                         ("hud-connected", "Left_Stick+Right_Stick", true)] {
            chrome(name, alignment: .bottom) { shell in
                let state = shell.game.state
                let hud = shell.game.hud
                if connected {
                    state.post(.init(kind: .controller, text: "DualSense Wireless Controller connected",
                                     symbol: "gamecontroller.fill"))
                }
                precondition(state.gameBarHint("") == nil)
                let hint = state.gameBarHint(chord, left: connected ? nil : "l.joystick.press.down",
                                             right: connected ? nil : "r.joystick.press.down")
                if let hint { state.post(hint) }
                precondition(state.notices.count == (connected ? 2 : 1) && state.gameBarHint(chord) == nil)
                return VStack(spacing: 6) {
                    NoticeView(state: state, hud: hud, hintOnly: true)
                    if connected { NoticeView(state: state, hud: hud) }
                }
                .padding(14)
            }
        }
        chrome("game-error", glass: 20) { shell in
            shell.game.state.guestError = "svcBreak: the game stopped a thread (Panic)."
            shell.game.state.guestErrorCount = 1
            return GuestErrorBanner(shell: shell, state: shell.game.state)
        }

        settings("settings-overview", pane: .overview)
        settings("settings-overview-light", pane: .overview, dark: false)
        settings("settings-shortcuts", pane: .shortcuts, size: NSSize(width: 1000, height: 900))
        settings("settings-users", pane: .profiles)
        add("who-plays") {
            let model = WhoPlaysModel(users: UsersBridge.list(), title: "Lumen Drift", choose: { _ in }, cancel: {})
            Snapshot.sheet("who-plays", WhoPlaysSheet(model: model))
            model.move(1)
            Snapshot.sheet("who-plays-pad", WhoPlaysSheet(model: model))
        }
        settings("settings-overview-setup", pane: .overview) {
            shell { MockWorld.keys = false; MockWorld.firmware = false; MockWorld.games = [] }
        }
        settings("settings-graphics", pane: .graphics) { shell() } then: { model in
            if let item = model.item("resolution_setup") { model.set(item, "6") }
            model.expandedRows.insert("resolution_setup")
        }
        settings("settings-graphics-light", pane: .graphics, dark: false)
        // A controller in Settings: on the panes, and on a row of the pane.
        settings("settings-pad-panes", pane: .graphics) { shell() } then: { $0.padShown = true }
        settings("settings-pad-row", pane: .graphics) { shell() } then: { model in
            let rows = model.padRows(developer: false)
            model.padStep(.down, rows: rows)
            model.padStep(.down, rows: rows)
        }
        settings("settings-graphics-advanced", pane: .graphics, size: NSSize(width: 1000, height: 1100)) { shell() } then: {
            $0.expandedAdvanced.insert(.graphics)
        }
        settings("settings-graphics-running", pane: .graphics) { playing() }
        settings("settings-shaders", pane: .graphics) { shell() } then: {
            $0.expandedRows.insert("shaders_in_background")
            $0.scrollTarget = "shaders_in_background"
        }
        settings("settings-shaders-advanced", pane: .graphics) { shell() } then: {
            $0.expandedAdvanced.insert(.graphics)
            $0.scrollTarget = "shaders_in_background"
        }
        // Search isolates rows that sit below the fold of their pane.
        settings("settings-search-shader", pane: .graphics, search: "shader")
        settings("settings-search-scope", pane: .graphics, search: "full-resolution")
        settings("settings-search-video", pane: .graphics, search: "video frame rate")
        settings("settings-audio", pane: .audio)
        settings("settings-input", pane: .input)
        settings("settings-overlays", pane: .overlays, size: NSSize(width: 1000, height: 1000)) { shell() } then: { model in
            if let item = model.item("ui.hud_performance") { model.set(item, "3") }
        }
        settings("settings-system", pane: .system)
        settings("settings-firmware", pane: .firmware) { shell { MockWorld.firmware = false } }
        settings("settings-library", pane: .library)
        settings("settings-general", pane: .general, size: NSSize(width: 1000, height: 1000))
        settings("settings-advanced", pane: .advanced)
        settings("settings-help", pane: .help) { shell() } then: { $0.openSymptom = "stutter" }
        settings("settings-help-closed", pane: .help)
        settings("settings-search", pane: .graphics, search: "sharp")
        settings("settings-locked", pane: .graphics) {
            shell { MockWorld.locked = ["vsync_mode"]; MockWorld.values["vsync_mode"] = "1" }
        }
        for (name, step) in [("welcome-1-hello", LibraryModel.WelcomeStep.hello), ("welcome-2-keys", .keys),
                             ("welcome-3-firmware", .firmware), ("welcome-4-games", .games),
                             ("welcome-5-controller", .controller), ("welcome-6-picture", .picture),
                             ("welcome-7-ready", .ready)] {
            library(name) { MockWorld.keys = false; MockWorld.firmware = false; MockWorld.games = [] } then: {
                $0.library.considerWelcome($0.setup.status)
                $0.library.welcomeStep = step
            }
        }
        library("welcome-light", dark: false) { MockWorld.keys = false; MockWorld.games = [] } then: {
            $0.library.welcomeStep = .keys
        }
        add("game-settings") {
            let shell = shell()
            let game = shell.library.games[4]
            MockWorld.gameValues[game.path] = ["resolution_setup": "6", "anti_aliasing": "2"]
            let model = SettingsModel(target: .game(game))
            model.reload()
            _ = shell.library.artwork.image(for: game)
            Snapshot.settle(0.4)
            Snapshot.view("game-settings", size: NSSize(width: 780, height: 640), background: .black,
                          GameSettingsSheet(shell: shell, model: model, game: game))
        }
        for (name, state, fraction, title, detail) in [
            ("task-running", "running", 0.46, "Installing firmware", "Copying the firmware files\u{2026}"),
            ("task-done", "done", 1.0, "Firmware installed", "Version 21.0.0."),
            ("task-failed", "failed", 1.0, "Firmware was not installed",
             "No firmware files (.nca) were found in \u{201C}Downloads\u{201D}. Choose the folder or .zip that holds the dumped firmware."),
        ] {
            add(name) {
                let model = TaskModel()
                model.event = TaskEvent(kind: "firmware", state: state, fraction: fraction, title: title, detail: detail)
                Snapshot.sheet(name, TaskSheet(model: model, cancel: {}, retry: {}, done: {}))
                Snapshot.sheet(name + "-light", dark: false, TaskSheet(model: model, cancel: {}, retry: {}, done: {}))
            }
        }
        // Customize Buttons: a controller's player, the keyboard's player with a mapping waiting
        // for its input, and the light appearance.
        for (name, player, target, dark) in [("controllers", 0, "", true), ("controllers-keyboard", 1, "button:2", true),
                                             ("controllers-light", 0, "", false)] {
            add(name) {
                _ = shell()
                let model = ControllersModel()
                model.begin()
                model.player = player
                if !target.isEmpty { model.capture(target) }
                Snapshot.view(name, size: NSSize(width: 860, height: 700), dark: dark, background: dark ? .black : .white,
                              ControllersSheet(model: model, gameRunning: false, done: {}))
                model.stopCapture(cancel: true)
            }
        }
        // The game's software keyboard: a name with a limit, a refused text, a password.
        add("keyboard") {
            let model = KeyboardModel(AppletEvent(applet: "keyboard", event: "show", inline: false, ok: "OK",
                                                  header: "Name your island", sub: "You can change the name later.",
                                                  guide: "Island name", initial: "Brightwater", max: 10, min: 1,
                                                  password: false, multiline: false, denied: "@%", allowed: "",
                                                  canCancel: true))
            Snapshot.sheet("keyboard", KeyboardSheet(model: model))
            Snapshot.sheet("keyboard-light", dark: false, KeyboardSheet(model: model))
            model.padShown = true
            model.check = "This name cannot be used. Try another one."
            Snapshot.sheet("keyboard-check", KeyboardSheet(model: model))
        }
        add("guest-error") {
            let model = GuestErrorModel(text: "The game reported an error. Try again; if it keeps happening, the game's maker can tell what the code means.",
                                        code: "2002-4005 (0x0001F402)")
            Snapshot.sheet("guest-error", GuestErrorSheet(model: model, done: {}))
            model.padShown = true
            Snapshot.sheet("guest-error-light", dark: false, GuestErrorSheet(model: model, done: {}))
        }
        add("keyboard-password") {
            let model = KeyboardModel(AppletEvent(applet: "keyboard", event: "show", inline: false, ok: "Join",
                                                  header: "Room password", sub: "", guide: "8 digits", initial: "1234",
                                                  max: 8, min: 8, password: true, multiline: false, denied: "",
                                                  allowed: "0123456789", canCancel: true))
            Snapshot.sheet("keyboard-password", KeyboardSheet(model: model))
        }
        add("failure-keys") {
            let failure = LoadFailure(title: "Starling Atlas", path: "/Games/Starling Atlas.nsp",
                                      reason: "The keys needed to read this game are missing or too old. Install current keys (File > Install Keys).",
                                      code: "0007-0034", detail: "The titlekey and/or titlekek is incorrect or the section header is invalid.",
                                      kind: "keys")
            Snapshot.sheet("failure-keys", LoadFailureView(failure: failure, details: "details"))
        }
        // The console switch: what each view lists and says.
        for console in GameConsole.allCases {
            settings("console-\(console.rawValue)-system", pane: .system, then: {
                $0.chosenConsole = console
                $0.expandedAdvanced.insert(.system)
                $0.scrollTarget = "memory_layout_mode"
            })
            settings("console-\(console.rawValue)-graphics", pane: .graphics, then: {
                $0.chosenConsole = console
                $0.scrollTarget = console == .switch2 ? "shaders_in_background" : "shaders_in_background_switch1"
            })
        }
        // Contact sheets of the pane glyphs: on a tile, chosen, and bare at four sizes (the last
        // is the sidebar's real size), with the pane names and a row of system symbols (rounded,
        // semibold) to compare weight and grid. "before" is the set's first draft, "after" its second
        // (the rose and the key redrawn by its author).
        for (name, dark, before) in [("glyph-sheet-before", true, true), ("glyph-sheet-before-light", false, true),
                                     ("glyph-sheet", true, false), ("glyph-sheet-light", false, false)] {
            add(name) {
                let panes = SettingsPane.standard
                let reference = ["sparkles", "display", "speaker.wave.2", "gamecontroller", "rectangle.on.rectangle",
                                 "cpu", "key", "person.2", "folder", "gearshape", "keyboard",
                                 "slider.horizontal.3", "book"]
                let column: CGFloat = 104
                let originals = handedOver
                let art: (SettingsPane) -> GlyphArt = { pane in
                    let glyph = Glyph(rawValue: pane.symbol)
                    if before, let glyph, let original = originals[glyph] { return original }
                    return glyph?.art ?? GlyphArt()
                }
                let sheet = VStack(alignment: .leading, spacing: 22) {
                    HStack(spacing: 0) {
                        ForEach(panes) { ArtTile(art: art($0), side: 72, tile: .plain).frame(width: column) }
                    }
                    HStack(spacing: 0) {
                        ForEach(panes) { ArtTile(art: art($0), side: 72, tile: .chosen).frame(width: column) }
                    }
                    ForEach([48.0, 24.0, 20.0, 16.8], id: \.self) { side in
                        HStack(spacing: 0) {
                            ForEach(panes) { ArtTile(art: art($0), side: side, tile: .none).frame(width: column) }
                        }
                    }
                    HStack(spacing: 0) {
                        ForEach(reference, id: \.self) { name in
                            Image(systemName: name)
                                .font(.system(size: 20, weight: .semibold, design: .rounded))
                                .foregroundStyle(.secondary)
                                .frame(width: column)
                        }
                    }
                    HStack(spacing: 0) {
                        ForEach(panes) { pane in
                            Text(pane.title).font(.system(size: 11)).foregroundStyle(.secondary).frame(width: column)
                        }
                    }
                }
                .padding(.vertical, 30)
                .padding(.horizontal, 14)
                .surface()
                Snapshot.sheet(name, dark: dark, sheet)
            }
        }
        add("game-closing") {
            let shell = playing()
            Snapshot.sheet("game-closing", ClosingView(state: shell.game.state, title: shell.session.title))
        }
        library("library")
        library("library-light", dark: false)
        library("library-grid") { } then: { $0.library.viewMode = .grid }
        library("library-selected") { } then: { $0.library.selection = $0.library.games[4].id }
        library("library-cover") { } then: { $0.library.selection = $0.library.games[3].id }
        library("library-narrow", size: NSSize(width: 700, height: 560))
        library("library-list") { } then: { $0.library.viewMode = .list }
        library("library-empty") { MockWorld.games = [] }
        library("library-setup-keys") { MockWorld.keys = false }
        library("library-inspector") { } then: {
            $0.library.selection = $0.library.games.first?.id
            $0.library.showInspector = true
        }
        // The column in the other views, in light, and at the narrowest window it allows.
        library("library-inspector-stage") { } then: { $0.library.showInspector = true }
        library("library-inspector-grid") { } then: {
            $0.library.viewMode = .grid
            $0.library.selection = $0.library.games[4].id
            $0.library.showInspector = true
        }
        library("library-inspector-list") { } then: {
            $0.library.viewMode = .list
            $0.library.selection = $0.library.games[2].id
            $0.library.showInspector = true
        }
        library("library-inspector-none") { } then: {
            $0.library.viewMode = .grid
            $0.library.showInspector = true
        }
        library("library-inspector-light", dark: false) { } then: {
            $0.library.selection = $0.library.games[3].id
            $0.library.showInspector = true
        }
        library("library-inspector-narrow", size: NSSize(width: 940, height: 600)) { } then: {
            $0.library.showInspector = true
        }
        // The app's mark and name: the Command Rose at its sizes, the Overview glyph, the wordmark.
        for (name, dark) in [("brand-sheet", true), ("brand-sheet-light", false)] {
            add(name) {
                let sheet = VStack(alignment: .leading, spacing: 26) {
                    HStack(alignment: .center, spacing: 34) {
                        ForEach([132.0, 96.0, 58.0, 28.0, 15.0], id: \.self) { RoseMark(size: $0) }
                        RoseMark(size: 96, color: Theme.leaf)
                    }
                    HStack(alignment: .center, spacing: 26) {
                        ForEach([72.0, 48.0, 28.0, 24.0], id: \.self) { GlyphTile("glyph.rose", side: $0) }
                        GlyphTile("glyph.rose", side: 28, filled: true)
                        ForEach([48.0, 24.0, 20.0, 16.0], id: \.self) { GlyphTile("glyph.rose", side: $0, bare: true) }
                    }
                    Wordmark(size: 64)
                    HStack(alignment: .firstTextBaseline, spacing: 30) {
                        Wordmark(size: 44)
                        Wordmark(size: 34)
                        Wordmark(size: 26)
                    }
                    HStack(alignment: .firstTextBaseline, spacing: 30) {
                        Text(Brand.name).font(.display(26))
                        Text("Relaunch \(Brand.name) to play again").font(.system(size: 13))
                    }
                }
                .padding(36)
                .surface()
                Snapshot.sheet(name, dark: dark, sheet)
            }
        }
        // The controller in the game bar and in Quick Settings.
        chrome("game-bar-pad", glass: 25) { shell in
            shell.game.bar.load()
            shell.game.state.padItem = .vsync
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        chrome("game-bar-pad-hdr", glass: 25) { shell in
            MockWorld.values["hdr_mode"] = "1"
            shell.game.bar.load()
            shell.game.state.padItem = .hdr
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        chrome("game-bar-pad-volume", glass: 25) { shell in
            shell.game.bar.load()
            shell.game.state.padItem = .volume
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        // The volume in the controller's hand (accept on it): the ring is filled, the value follows.
        chrome("game-bar-pad-volume-hand", glass: 25) { shell in
            shell.game.bar.load()
            shell.game.state.padItem = .volume
            shell.game.state.padVolume = 65
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        // Stop chosen by controller: the bar's own question, and the bar under it.
        chrome("game-pad-question", glass: 24) { _ in
            PadQuestionView(question: PadQuestion(title: "Stop The Legend of Zelda Ocarina of Time?",
                                                  info: "Unsaved progress will be lost.", verb: "Stop")) { _ in }
        }
        chrome("game-bar-pad-question", glass: 25) { shell in
            shell.game.bar.load()
            shell.game.state.padItem = .stop
            shell.game.state.padQuestion = PadQuestion(title: "Stop The Legend of Zelda Ocarina of Time?",
                                                       info: "Unsaved progress will be lost.", verb: "Stop")
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        chrome("game-bar-pad-pause", glass: 25) { shell in
            shell.game.bar.load()
            shell.game.state.padItem = .pause
            return GameBarView(shell: shell, game: shell.game, bar: shell.game.bar, session: shell.session)
        }
        chrome("game-quick-pad", alignment: .topTrailing, glass: 20) { shell in
            shell.game.quickModel.reload()
            shell.game.state.padItem = .quick
            shell.game.state.padQuickRow = 2
            return QuickSettingsView(shell: shell, model: shell.game.quickModel, session: shell.session)
        }
        movies()
    }

    /// A parked Library window for a film.
    static func stage(_ prepare: @escaping () -> Void = {}) -> (Shell, LibraryWindowController) {
        let shell = shell(prepare)
        let controller = LibraryWindowController(shell: shell)
        controller.window.appearance = NSAppearance(named: .darkAqua)
        controller.window.setContentSize(NSSize(width: 1180, height: 760))
        Snapshot.park(controller.window)
        Snapshot.settle(1.2)
        return (shell, controller)
    }

    /// Films of what stills cannot show (Recorder.swift): the models change at set times.
    static func movies() {
        add("movie-library") {
            let (shell, controller) = stage()
            let library = shell.library
            let ids = Dictionary(library.games.map { ($0.title, $0.id) }, uniquingKeysWith: { first, _ in first })
            let id: @MainActor (String) -> LibraryGame.ID? = { ids[$0] }
            var steps: [(TimeInterval, @MainActor () -> Void)] = [
                // The focus moves: hero and light follow.
                (0.7, { library.selection = id("Glass Harbor") }),
                (2.4, { library.selection = id("Ember Protocol") }),
                (4.1, { library.selection = id("Verdant") }),
                // A favourite is taken away and given back.
                (7.6, { if let game = library.selectedGame { LibraryBridge.setFavorite(game, false) } }),
                (8.5, { if let game = library.selectedGame { LibraryBridge.setFavorite(game, true) } }),
            ]
            // The pointer crosses a cover: it lifts and leans toward it.
            for step in 0...14 {
                let x = 0.1 + 0.8 * Double(step) / 14
                steps.append((5.6 + Double(step) * 0.09, {
                    library.hover.point = UnitPoint(x: x, y: 0.35 + 0.3 * x)
                    library.hover.game = id("Hollow Tide")
                }))
            }
            steps.append((7.1, { library.hover.game = nil }))
            Movie.record(controller.window, "movie-library", seconds: 9.6, steps: steps)
            controller.window.orderOut(nil)
        }
        add("movie-inspector") {
            let (shell, controller) = stage()
            let library = shell.library
            let steps: [(TimeInterval, @MainActor () -> Void)] = [
                // The column comes in: the stage and the grid make room in the same movement.
                (0.8, { library.showInspector = true }),
                (2.6, { library.selection = library.games[4].id }),
                (4.2, { library.showInspector = false }),
                (5.6, { library.viewMode = .grid }),
                (6.4, { library.showInspector = true }),
                (8.0, { library.showInspector = false }),
            ]
            Movie.record(controller.window, "movie-inspector", seconds: 9.2, steps: steps)
            controller.window.orderOut(nil)
        }
        // Play, the game, and back, as two windows on a desk: the Library takes the game window's
        // place while its picture turns into the loading picture, the game window appears exactly
        // there, and at the end the Library comes back from there. (In the app these are real
        // windows moved by LibraryWindowController.standIn; here they are two boxes in one
        // recorded window, moved with the same duration and curve.)
        add("movie-room") {
            let shell = shell()
            let index = MockWorld.games.firstIndex { $0.title == "Lumen Drift" } ?? 0
            let home = NSRect(x: 80, y: 250, width: 1180, height: 760)
            let room = NSRect(x: 130, y: 36, width: 1700, height: 984)
            let bar: CGFloat = 28
            let stageWindow = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1880, height: 1056),
                                       styleMask: [.borderless], backing: .buffered, defer: false)
            stageWindow.appearance = NSAppearance(named: .darkAqua)
            let desk = NSView(frame: stageWindow.contentLayoutRect)
            desk.wantsLayer = true
            let wall = NSHostingView(rootView: LinearGradient(
                colors: [Color(hex: 0x27323B), Color(hex: 0x3D4A52), Color(hex: 0x56585A)],
                startPoint: .topLeading, endPoint: .bottomTrailing))
            wall.frame = desk.bounds
            wall.autoresizingMask = [.width, .height]
            desk.addSubview(wall)
            stageWindow.contentView = desk
            let box: @MainActor (NSRect, NSView) -> NSView = { frame, content in
                let view = NSView(frame: frame)
                view.wantsLayer = true
                view.layer?.cornerRadius = 14
                view.layer?.masksToBounds = true
                view.layer?.borderWidth = 1
                view.layer?.borderColor = NSColor(white: 1, alpha: 0.14).cgColor
                content.frame = view.bounds
                content.autoresizingMask = [.width, .height]
                view.addSubview(content)
                desk.addSubview(view)
                return view
            }
            let lights = HStack(spacing: 8) {
                ForEach([0xFF5F57, 0xFEBC2E, 0x28C840], id: \.self) { Circle().fill(Color(hex: UInt32($0))).frame(width: 12, height: 12) }
            }
            let libraryBox = box(home, NSHostingView(rootView: LibraryView(shell: shell, model: shell.library)
                .overlay(alignment: .topLeading) { lights.padding(.leading, 13).padding(.top, 11) }))
            // The game window: a title bar like any titled window's, the game's picture under it.
            let gameContent: @MainActor (Bool) -> NSView = { loading in
                NSHostingView(rootView: VStack(spacing: 0) {
                    ZStack {
                        Color(white: 0.17)
                        Text(MockWorld.games[index].title).font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.85))
                        HStack { lights.padding(.leading, 13); Spacer() }
                    }
                    .frame(height: bar)
                    if loading {
                        LoadingView(shell: shell, state: shell.game.state, session: shell.session)
                    } else {
                        SamplePicture()
                    }
                }
                .environment(\.colorScheme, .dark))
            }
            final class Held { var view: NSView? }
            let gameBox = Held()
            // Step by step on this thread with the app's curve, as AppKit moves a window's frame
            // (the content is laid out anew at every size on the way).
            let move: @MainActor (NSView, NSRect) -> Void = { view, frame in BoxMove(view, to: frame).start() }
            Snapshot.park(stageWindow)
            Snapshot.settle(1.4)
            var steps: [(TimeInterval, @MainActor () -> Void)] = [
                // Play: the picture changes and the window moves, in one move.
                (0.9, {
                    shell.library.launchTitleBar = bar
                    shell.library.launching = MockWorld.path(index)
                    move(libraryBox, room)
                }),
                // The boot held the thread for a moment; now the game window is up, exactly there.
                (2.2, {
                    MockWorld.session.phase = 1
                    MockWorld.session.game_window = true
                    MockWorld.sessionTitle = MockWorld.games[index].title
                    MockWorld.sessionPath = MockWorld.path(index)
                    shell.session.refresh()
                    _ = loadingState(shell, 0, 0, 0)
                    gameBox.view = box(room, gameContent(true))
                    libraryBox.isHidden = true
                    shell.library.launching = nil
                    shell.library.launchCoverUp = false
                }),
            ]
            for step in 0...14 {
                steps.append((2.6 + Double(step) * 0.1, { _ = loadingState(shell, 1, UInt64(step) * 128, 1800) }))
            }
            // The first picture of the game.
            steps.append((4.3, {
                    gameBox.view?.removeFromSuperview()
                    gameBox.view = box(room, gameContent(false))
            }))
            // The game ends: the Library appears where the game window was and goes home.
            steps.append((5.9, {
                    gameBox.view?.removeFromSuperview()
                    MockWorld.session.phase = 0
                    MockWorld.session.game_window = false
                    shell.session.refresh()
                    shell.library.selection = shell.library.games.first { $0.path == MockWorld.path(index) }?.id
                    shell.library.returning = true
                    libraryBox.frame = room
                    libraryBox.isHidden = false
            }))
            steps.append((5.96, { move(libraryBox, home) }))
            steps.append((5.96 + Motion.roomSeconds * 0.6, { shell.library.returning = false }))
            // (Two windows' worth of desk at one pixel per point: the recorder keeps up.)
            Movie.record(stageWindow, "movie-room", seconds: 7.4, scale: 1, steps: steps)
            stageWindow.orderOut(nil)
        }
        add("movie-launch") {
            let (shell, controller) = stage()
            let index = MockWorld.games.firstIndex { $0.title == "Lumen Drift" } ?? 0
            var steps: [(TimeInterval, @MainActor () -> Void)] = [
                (0.9, { shell.library.launching = MockWorld.path(index) }),
                // The game window takes over: its loading view is the same picture (here in the
                // same window; in the app the Library hides and the game window shows it).
                (2.7, {
                    MockWorld.session.phase = 1
                    MockWorld.session.game_window = true
                    MockWorld.sessionTitle = MockWorld.games[index].title
                    MockWorld.sessionPath = MockWorld.path(index)
                    shell.session.refresh()
                    let state = loadingState(shell, 0, 0, 0)
                    controller.window.toolbar = nil
                    controller.window.contentView = NSHostingView(
                        rootView: LoadingView(shell: shell, state: state, session: shell.session).ignoresSafeArea())
                }),
            ]
            for step in 0...24 {
                steps.append((3.3 + Double(step) * 0.1, {
                    _ = loadingState(shell, 1, UInt64(step) * 75, 1800)
                }))
            }
            steps.append((5.9, { _ = loadingState(shell, 2, 0, 0) }))
            Movie.record(controller.window, "movie-launch", seconds: 6.6, steps: steps)
            controller.window.orderOut(nil)
        }
        add("movie-settings") {
            let shell = shell()
            let controller = SettingsWindowController(shell: shell)
            let model = controller.model
            model.reload()
            let window = controller.previewWindow
            window.appearance = NSAppearance(named: .darkAqua)
            window.setContentSize(NSSize(width: 1000, height: 760))
            Snapshot.park(window)
            Snapshot.settle(1.0)
            let way: [SettingsPane] = [.graphics, .audio, .input, .overlays, .help, .overlays, .graphics, .overview]
            let steps = way.enumerated().map { index, pane -> (TimeInterval, @MainActor () -> Void) in
                (0.7 + Double(index) * 0.95, { model.pane = pane })
            }
            Movie.record(window, "movie-settings", seconds: 8.6, steps: steps)
            window.orderOut(nil)
        }
        add("movie-learnmore") {
            let shell = shell()
            let controller = SettingsWindowController(shell: shell)
            let model = controller.model
            model.reload()
            model.pane = .graphics
            let window = controller.previewWindow
            window.appearance = NSAppearance(named: .darkAqua)
            window.setContentSize(NSSize(width: 1000, height: 760))
            Snapshot.park(window)
            Snapshot.settle(1.0)
            // "Learn more" opens and closes on three rows.
            let rows = ["vsync_mode", "resolution_setup", "aspect_ratio"]
            var steps: [(TimeInterval, @MainActor () -> Void)] = []
            for (index, row) in rows.enumerated() {
                // As the row's button does it.
                steps.append((0.6 + Double(index) * 1.1, { withAnimation(Motion.calm) { _ = model.expandedRows.insert(row) } }))
            }
            for (index, row) in rows.enumerated() {
                steps.append((4.2 + Double(index) * 0.9, { withAnimation(Motion.calm) { _ = model.expandedRows.remove(row) } }))
            }
            Movie.record(window, "movie-learnmore", seconds: 7.4, steps: steps)
            window.orderOut(nil)
        }
        add("movie-switches") {
            // The developer Switches table scrolled by a few rows at a time (a user saw its
            // switches flip as if someone had clicked them).
            let shell = shell { MockWorld.values["ui.show_developer_features"] = "true" }
            let controller = SettingsWindowController(shell: shell)
            let model = controller.model
            model.reload()
            // Every second switch on, so a recycled row would show a change.
            let toggles = model.items.filter { item in
                if case .toggle = item.control { return !item.locked }
                return false
            }
            for (index, item) in toggles.enumerated() where index % 2 == 0 {
                model.setOn(item, true)
            }
            model.pane = .switches
            let window = controller.previewWindow
            window.appearance = NSAppearance(named: .darkAqua)
            window.setContentSize(NSSize(width: 1000, height: 760))
            Snapshot.park(window)
            Snapshot.settle(1.2)
            func table(_ view: NSView?) -> NSTableView? {
                guard let view else { return nil }
                if let found = view as? NSTableView { return found }
                return view.subviews.lazy.compactMap(table).first
            }
            let rows = table(window.contentView)
            var steps: [(TimeInterval, @MainActor () -> Void)] = []
            for step in 1...40 {
                steps.append((0.5 + Double(step) * 0.12, {
                    guard let rows, let clip = rows.enclosingScrollView?.contentView else { return }
                    clip.scroll(to: NSPoint(x: 0, y: CGFloat(step) * 90))
                    rows.enclosingScrollView?.reflectScrolledClipView(clip)
                }))
            }
            Movie.record(window, "movie-switches", seconds: 6.2, steps: steps)
            print(rows == nil ? "movie-switches: no table found" : "movie-switches: table with \(rows!.numberOfRows) rows")
            window.orderOut(nil)
        }
        add("movie-welcome") {
            let (shell, controller) = stage { MockWorld.keys = false; MockWorld.firmware = false; MockWorld.games = [] }
            let library = shell.library
            Movie.record(controller.window, "movie-welcome", seconds: 7.4, steps: [
                (0.6, { library.welcomeStep = .keys }),
                // The keys arrive: the step answers.
                (2.0, { MockWorld.keys = true; shell.libraryChanged() }),
                (3.2, { library.welcomeStep = .firmware }),
                (4.2, {
                    MockWorld.firmware = true
                    MockWorld.games = MockWorld.defaultGames
                    shell.libraryChanged()
                }),
                (5.0, { library.welcomeStep = .ready }),
            ])
            controller.window.orderOut(nil)
        }
    }
}

/// The two glyphs of the chosen set as they were in its first draft (for the "before" sheet only).
@MainActor let handedOver: [Glyph: GlyphArt] = [
    .rose: GlyphArt(strokes: ["M8.2 7.7C8.6 2.8 15.1 2.1 16.3 7C20.8 5.7 23 11.6 17.7 14.1C20.2 18.1 15.3 22 11.9 17.9C8.2 21.8 3.2 18.1 6 13.8C1.1 12.2 3.1 6.1 8.2 7.7Z"],
                    seeds: [(12, 11.9, 2.75, 1.45)]),
    .key: GlyphArt(strokes: [
        "M12 3.1C14.3 3.1 15.8 4.6 15.6 6.7C15.4 8.8 13.4 10.3 12 10.3C10.6 10.3 8.6 8.8 8.4 6.7C8.2 4.6 9.7 3.1 12 3.1Z",
        "M12 10.3V16.3M12 13.6H15.1M5.2 16.7V18Q5.2 20.2 7.4 20.2H16.6Q18.8 20.2 18.8 18V16.7",
    ]),
]

/// A drawing on the contact sheet: on a tile, on a chosen tile, or alone at the given size.
struct ArtTile: View {
    enum Tile { case none, plain, chosen }
    let art: GlyphArt
    let side: CGFloat
    let tile: Tile

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: side * 0.3, style: .continuous)
        let ink = tile == .chosen ? AnyShapeStyle(Theme.canvas) : AnyShapeStyle(Color.primary)
        let box = tile == .none ? side : side * 0.7
        ZStack {
            if tile != .none {
                shape.fill(tile == .chosen ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(Color.primary.opacity(0.07)))
            }
            Canvas { context, _ in art.draw(in: &context, box: box, ink: ink) }
                .frame(width: box, height: box)
                .opacity(tile == .chosen ? 1 : 0.82)
        }
        .frame(width: side, height: side)
    }
}

/// Films: moves a view's frame the way AppKit moves a window's, step by step on the main thread
/// along the app's curve (Motion.roomCurve, Motion.roomSeconds).
@MainActor
private final class BoxMove {
    private let view: NSView
    private let from: NSRect
    private let to: NSRect
    private let began = Date()
    private let control: (x1: Double, y1: Double, x2: Double, y2: Double)
    private var timer: Timer?

    init(_ view: NSView, to frame: NSRect) {
        self.view = view
        from = view.frame
        to = frame
        var first = [Float](repeating: 0, count: 2)
        var second = [Float](repeating: 0, count: 2)
        Motion.roomCurve.getControlPoint(at: 1, values: &first)
        Motion.roomCurve.getControlPoint(at: 2, values: &second)
        control = (Double(first[0]), Double(first[1]), Double(second[0]), Double(second[1]))
    }

    func start() {
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 120, repeats: true) { _ in
            MainActor.assumeIsolated { self.step() }
        }
    }

    private static func curve(_ a: Double, _ b: Double, _ t: Double) -> Double {
        3 * a * t * (1 - t) * (1 - t) + 3 * b * t * t * (1 - t) + t * t * t
    }

    private func step() {
        let x = min(1, Date().timeIntervalSince(began) / Motion.roomSeconds)
        // The curve's parameter for this time (by halving), then its height there.
        var (low, high) = (0.0, 1.0)
        for _ in 0..<24 {
            let mid = (low + high) / 2
            if Self.curve(control.x1, control.x2, mid) < x { low = mid } else { high = mid }
        }
        let y = CGFloat(Self.curve(control.y1, control.y2, (low + high) / 2))
        view.frame = NSRect(x: from.minX + (to.minX - from.minX) * y, y: from.minY + (to.minY - from.minY) * y,
                            width: from.width + (to.width - from.width) * y,
                            height: from.height + (to.height - from.height) * y)
        if x >= 1 {
            timer?.invalidate()
            timer = nil
        }
    }
}
