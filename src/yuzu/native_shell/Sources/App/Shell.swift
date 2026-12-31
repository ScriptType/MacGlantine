// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The native shell (the macOS UI): owns the menu bar,
// the Library window and the other native windows, and hands over to the game window while a
// game runs. Bridge events arrive
// through EntryPoints.swift; everything runs on the main actor.
//
// Module layout (one Swift module, glantine_native_shell):
//   App/      Shell (this), entry points, menu bar, About window
//   Common/   bridge wrappers (the only code that calls eg_*), log
//   Library/  Library window: grid/list, inspector, setup screens, game actions
//   Settings/ preferences, Settings window (registry panes, Developer group)
//   Game/     session model, game window hand-off and its chrome (bar, Quick Settings,
//             loading, pause, notices, closing sheet)
//   Setup/    keys/firmware status

import AppKit
import GameController
import UniformTypeIdentifiers
import Observation
import SwiftUI

/// App-wide UI state shown by several windows.
@MainActor @Observable
final class ShellState {
    /// Queued work of the host app runs (it may ask a question): native actions are disabled.
    var busy = false
    /// Last message from the app (boot failure, ...), shown in the Library window.
    var message = ""
}

@MainActor
final class Shell: NSObject {
    static var shared: Shell?

    let state = ShellState()
    let session = SessionModel()
    let library = LibraryModel()
    let preferences = Preferences()
    let setup = SetupModel()
    /// Long tasks of the emulator (installing firmware), shown as a sheet.
    let tasks = TaskSheets()
    /// "Customize Buttons": the controllers editor.
    let controllerSheets = ControllerSheets()
    /// The welcome flow's controller step (WelcomeFlow).
    let welcomePad = WelcomePadCheck()
    /// The game's software keyboard and error display.
    let applets = AppletSheets()
    /// Settings > Users.
    let users = UsersModel()
    /// Settings > Library & Data: the save, shader and mod folders.
    let dataFolders = DataFoldersModel()
    /// Settings > Shortcuts: the controller hotkey waiting for its buttons.
    let hotkeyCapture = HotkeyCapture()
    let game = GameController()
    let controllers = ControllerWatch()
    /// A controller steering the app's own windows (only while no game runs).
    let pad = AppPad()
    /// Move-in from other emulators (welcome step, Settings > Overview).
    let moveIn = MoveInModel()
    /// Settings rows for places outside the Settings window (the welcome flow's preset step).
    private(set) lazy var presetModel = SettingsModel()

    /// In-app updates (official builds only; nil otherwise, see Updates.swift).
    private(set) var updates: Updates?
    private(set) var libraryWindow: LibraryWindowController!
    private var mainMenu: MainMenu!
    private var about: AboutWindowController?
    private var settingsWindow: SettingsWindowController?

    func start() {
        // Move-in when something was found; keys and firmware not after a move-in brought them.
        library.welcomeSkips = { [weak self] step in
            guard let self else { return false }
            switch step {
            case .moveIn: return !self.moveIn.found
            case .keys: return self.moveIn.copied && self.setup.status.keys
            case .firmware: return self.moveIn.copied && self.setup.status.firmware
            default: return false
            }
        }
        // No window tabs (AppKit would add tab items to View and Window).
        NSWindow.allowsAutomaticWindowTabbing = false
        // An unwatched script run keeps every window out of sight.
        QuietWindows.start()
        preferences.refresh()
        setup.refresh()
        session.libraryTitle = { [library] path in
            library.games.first { $0.path == path || $0.otherPaths.contains(path) }?.displayTitle
        }
        session.refresh()
        // The welcome flow is decided where the library's state is applied (refresh is
        // throttled, so a check made here could see the state before).
        library.setupStatus = { [setup] in setup.status }
        // A Spotlight result that came before the scan found its game starts once it has.
        library.refreshed = { [weak self] in if let self { Spotlight.drainPending(self) } }
        library.refresh()

        libraryWindow = LibraryWindowController(shell: self)
        updates = Updates.make { [weak self] in
            guard let self else { return false }
            return self.canStartGame && !self.tasks.running
        }
        mainMenu = MainMenu(shell: self)
        NSApp.mainMenu = mainMenu.menu
        showLibrary()
        if !AppBridge.quiet {
            NSApp.activate()
        }
        Log.write("started; visible: \(visibleWindows())")
        if let run = AppBridge.previousRun(), run.crashed {
            // Not over a game booted from the command line: it waits for the Library.
            pendingCrashReport = run.report
            pendingAbnormalRunOffer = true // (LowMemory.swift: after the crash notice)
            showPendingCrashNotice()
        }
        pad.start()
        Spotlight.changed(self)
        UIScript.startIfRequested(shell: self)
    }

    func visibleWindows() -> String {
        NSApp.windows.filter(\.isVisible).map { "\($0.windowNumber):\($0.title.prefix(24))" }
            .joined(separator: ", ")
    }

    // MARK: bridge events

    func gameWindow(view: NSView?) {
        if let window = view?.window {
            game.attach(window, shell: self)
            if !preferences.keepLibraryOpen, libraryWindow.window.isVisible {
                // (When the Library stood in the game window's place, the game window is now
                // exactly over it with the same picture: nothing is seen to change.)
                if libraryWindow.standsIn {
                    let (stand, real) = (libraryWindow.window.frame, window.frame)
                    // (If the game window came up somewhere else after all, e.g. a game with its
                    // own docked setting, it stays where the emulator put it: its size is the
                    // emulator's to choose. The log says so.)
                    Log.write("hand-off: the Library stood at \(NSStringFromRect(stand)), the game window is at \(NSStringFromRect(real))\(stand == real ? "" : " (not the same)")")
                }
                libraryWindow.hide()
                libraryHiddenForGame = true
            }
            endLaunchStage()
            endGameSettings()
            // Sheets left on a window that the hand-off hid (the Library just now, or a
            // restart's game window) would block every later sheet.
            dismissAlertOnHiddenParent()
            endFailureSheetOnHiddenParent()
            if AppBridge.glassAtStart {
                game.showQuickSettings()
            }
            Log.write("hand-off: game window \(window.windowNumber) shown; visible: \(visibleWindows())")
        } else {
            endLaunchStage()
            // The game's keyboard or error sheet goes with its window.
            applets.gameWindowHidden()
            let playedPath = game.state.path
            // Where the game was: the Library comes back from there (below). Not from a full
            // screen (a game that ended there, the app quitting).
            let gameFrame = game.inFullScreen ? nil : game.window?.frame
            // The Library is still away as the hand-off left it (not brought forward meanwhile).
            let away = libraryHiddenForGame && !libraryWindow.window.isVisible
            game.detach()
            // A sheet on the hidden game window would block every later question.
            dismissAlertOnHiddenParent()
            endFailureSheetOnHiddenParent()
            // The Library comes back with the game that was played on stage, rising out of its
            // light (the launch in reverse). Only when it was hidden for the game.
            // (A Library the user closed, or one that stayed open, is left as it is.)
            if away, !playedPath.isEmpty,
               let played = library.visibleGames.first(where: { $0.path == playedPath }) {
                library.selection = played.id
                library.returning = true
            }
            // The way in, backwards: the Library appears where the game window was, as the
            // game's light alone, and goes back to its own place and size; its content comes up
            // as it arrives.
            let comesBack = away && gameFrame.map(libraryWindow.canStandIn(for:)) == true
            if comesBack, let gameFrame {
                Log.write("hand-off: the Library comes back from the game window's place, \(NSStringFromRect(gameFrame))")
                libraryWindow.standIn(for: gameFrame, animated: false)
                // Also when the game is not among the games shown: the shelf is not seen at the
                // game window's size.
                library.returning = true
            }
            if library.returning {
                // Cleared once the window is on screen again, so the rise is seen (a turn of the
                // main queue alone can pass before anything is drawn); on the way home, once
                // most of the way is done, so the shelf is not seen rearranging itself.
                DispatchQueue.main.asyncAfter(deadline: .now() + (comesBack ? Motion.roomSeconds * 0.6 : 0.06)) {
                    MainActor.assumeIsolated { Shell.shared?.library.returning = false }
                }
            }
            libraryHiddenForGame = false
            // No activation: the stop may have come from the game itself while the user is in
            // another app (the Library just comes back in its place).
            showLibrary()
            if comesBack {
                // After the window is on screen where the game was.
                DispatchQueue.main.async {
                    MainActor.assumeIsolated { Shell.shared?.libraryWindow.comeHome(animated: true) }
                }
            }
            Log.write("hand-off: library shown; visible: \(visibleWindows())")
        }
        session.refresh()
        if view == nil {
            showPendingCrashNotice()
            showPendingLowMemoryOffer()
        }
    }

    /// Where a controller steers the app now (AppPad): the window of ours that has the keyboard.
    /// Nowhere while a game runs, starts or stops, while the app works on something, and while
    /// the user is in another app. (The welcome flow asks for files: it is the pointer's.)
    var padPlace: PadPlace? {
        // Also while the app is busy with just that, and not in front: the instance it waits for
        // may be the active one already and hang, and macOS does not bring this one back.
        if nextAlert != nil { return .next }
        guard NSApp.isActive else { return nil }
        if session.state.phase == .stopping {
            // A stop that hangs: Force Stop, once the closing sheet offers it.
            return game.forceStopHasKeyboard ? .closing : nil
        }
        if session.state.phase == .paused {
            // A paused game, and the player went to Settings or the Library from its card: the
            // controller follows there (the game reads nothing while it is held), with back
            // leading to the game again.
            guard !state.busy, !bootPending, let key = NSApp.keyWindow else { return nil }
            if key === controllerSheets.window { return .controllers }
            if settingsWindow?.isKey ?? false { return .settings }
            if settingsPanelHasKeyboard(key) { return .sheet }
            return key === libraryWindow?.window && key.attachedSheet == nil ? .pausedGame : nil
        }
        guard !session.state.active, !state.busy, !bootPending, library.launching == nil,
              let key = NSApp.keyWindow, let libraryWindow = libraryWindow?.window else { return nil }
        if key === controllerSheets.window { return .controllers }
        if let moveInSheet, key === moveInSheet { return .moveIn }
        if settingsWindow?.isKey ?? false { return .settings }
        if settingsPanelHasKeyboard(key) { return .sheet }
        if let step = library.welcomeStep {
            // The welcome flow in the Library window (its file panels are the pointer's); its
            // Move-in step has rows of its own.
            guard key === libraryWindow && libraryWindow.attachedSheet == nil else { return nil }
            return step == .moveIn && moveIn.found ? .moveIn : .welcome
        }
        if key === libraryWindow {
            guard libraryWindow.attachedSheet == nil else { return nil }
            // "Add your keys" or "Add the firmware" stands in the Library's place.
            return library.setupTask(setup.status) == nil ? .library : .setup
        }
        // A sheet on the Library has the keyboard.
        guard key.sheetParent === libraryWindow else { return nil }
        if key === gameSettingsSheet { return .gameSettings }
        if key === historySheet { return .history }
        if key === whoPlaysSheet { return .whoPlays }
        return key === failureSheet ? .failure : .sheet
    }

    /// A panel or a question on Settings (a file panel a pad button opened, as a sheet or modal)
    /// has the keyboard: B leaves it.
    private func settingsPanelHasKeyboard(_ key: NSWindow) -> Bool {
        guard let settings = settingsNSWindow, settings.isVisible else { return false }
        return key.sheetParent === settings || (NSApp.modalWindow === key && key is NSSavePanel)
    }

    /// Menu or B in Settings: the window closes and the Library has the controller again.
    func padClosesSettings() {
        closeSettings()
        if session.state.active {
            // Opened from a paused game's card: back to the game.
            game.bringToFront()
        } else {
            showLibrary()
        }
    }

    /// B while a sheet on the Library has the keyboard: the way out Escape would take, when the
    /// sheet has one.
    func padCancelsSheet() {
        // The panel that has the keyboard (a sheet on either window, or a modal file panel).
        let key = NSApp.keyWindow
        let candidates = [key?.sheetParent != nil || NSApp.modalWindow === key ? key : nil,
                          libraryWindow?.window.attachedSheet, settingsNSWindow?.attachedSheet]
        guard let sheet = candidates.compactMap({ $0 }).first else { return }
        if let alert, alert.window === sheet {
            // Our own notices and questions: the second button leaves things as they are (OK,
            // Later, Cancel).
            sheet.sheetParent?.endSheet(sheet, returnCode: .alertSecondButtonReturn)
        } else if let panel = sheet as? NSSavePanel {
            panel.cancel(nil)
        } else if let cancel = Self.cancelButton(in: sheet.contentView) {
            cancel.performClick(nil)
        }
    }

    /// The button Escape presses (or, failing that, the one that says Cancel).
    private static func cancelButton(in view: NSView?) -> NSButton? {
        var buttons: [NSButton] = []
        func collect(_ view: NSView?) {
            guard let view else { return }
            if let button = view as? NSButton, button.isEnabled { buttons.append(button) }
            view.subviews.forEach(collect)
        }
        collect(view)
        return buttons.first { $0.keyEquivalent == "\u{1b}" } ?? buttons.first { $0.title == "Cancel" }
    }

    /// A place that shows the connected controllers is on screen and no game runs (the only
    /// time ControllerWatch may poll).

    var controllersOnScreen: Bool {
        guard !session.state.active else { return false }
        if let step = library.welcomeStep, step == .controller || step == .ready,
           libraryWindow?.window.isVisible ?? false {
            return true
        }
        return settingsWindow?.showsInput ?? false
    }

    func sessionChanged() {
        let wasActive = session.state.active
        session.refresh()
        // A game starting or ending reloads the input devices under the controllers editor.
        if session.state.active != wasActive { controllerSheets.end() }
        // A game's own settings can only be read while idle: the open sheet follows.
        gameSettingsModel?.refresh()
        // A game start takes the controllers: the watch stops before anything else.
        controllers.sync()
        pad.sync()
        library.refreshScanning()
        game.sessionChanged(session.state)
        updates?.resumeDeferred()
    }

    func libraryChanged() {
        setup.refresh()
        library.refresh()
        // The game's settings could not be read while the library was (or a game ran).
        if gameSettingsModel?.gameBusy == true {
            gameSettingsModel?.refresh()
        }
        settingsWindow?.refresh()
        Spotlight.changed(self)
    }

    func settingsChanged() {
        preferences.refresh()
        mainMenu.updateDevelopMenu()
        session.refresh()
        settingsWindow?.refresh()
        if settingsNSWindow?.isVisible ?? false { users.reload() }
        if library.welcomeStep == .picture {
            presetModel.refresh()
        }
        game.settingsChanged()
        Spotlight.changed(self)
    }

    func modalChanged(_ active: Bool) {
        state.busy = active
        pad.sync()
        if !active, bootAfterMove == nil {
            // The queued boot (if any) has returned: started or refused. (While a start still
            // waits for its window to arrive, what returned was something else.)
            bootPending = false
            if !SessionBridge.state().active {
                endLaunchStage()
            }
        }
        if !active {
            // Keys or firmware may have been installed by the work that just ended.
            setup.refresh()
            updates?.resumeDeferred()
        }
    }

    /// Dock icon click or activation: a window must be visible.
    func reopen() {
        let visible = NSApp.windows.contains { $0.isVisible && !($0 is NSPanel) }
        if !visible {
            if session.state.gameWindow {
                game.bringToFront()
            } else {
                showLibrary()
            }
        }
    }

    func message(level: Int, text: String) {
        state.message = text
        Log.write("message (\(level)): \(text)")
        if level >= 2 {
            NSSound.beep()
        }
    }

    // MARK: actions (menu, windows)

    /// A boot was requested and its queued call has not finished yet.
    private var bootPending = false {
        // The controller is the game's from the moment a start is asked for, and the Library's
        // again when the start was refused.
        didSet { if bootPending != oldValue { pad.sync() } }
    }

    var canStartGame: Bool { !state.busy && !bootPending && !session.state.active }

    // MARK: Move-in sheet (Settings > Overview)

    private(set) var moveInSheet: NSWindow?

    /// The Move-in card as a sheet on the window the user works in. A copy or undo closes it: the
    /// task sheet takes its place.
    func showMoveIn() {
        // Not over a running task's sheet (this one would wait behind it).
        guard moveInSheet == nil, !tasks.running, let window = workWindow, window.attachedSheet == nil else { return }
        moveIn.scan()
        let sheet = SheetHost.window(MoveInSheet(shell: self, model: moveIn, close: { [weak self] in
            self?.endMoveIn()
        }))
        moveInSheet = sheet
        window.beginSheet(sheet)
        Log.write("sheet: move-in")
    }

    func endMoveIn() {
        SheetHost.end(moveInSheet)
        moveInSheet = nil
    }

    /// The open "Who is playing?" sheet.
    private var whoPlaysSheet: NSWindow?
    private(set) var whoPlaysModel: WhoPlaysModel?

    private func endWhoPlays() {
        SheetHost.end(whoPlaysSheet)
        whoPlaysSheet = nil
        whoPlaysModel = nil
    }

    func play(_ path: String, globalConfig: Bool = false, userChosen: Bool = false) {
        guard canStartGame, !path.isEmpty, whoPlaysSheet == nil || userChosen else {
            Log.write("play: not now (busy \(state.busy), start pending \(bootPending), game active \(session.state.active))")
            return
        }
        // "Ask for a user at every game start": the question comes before anything moves.
        // (On the Library when it is up: a controller that chose Play there answers it there.)
        if !userChosen, SettingsBridge.bool("ui.select_user_on_boot"),
           let window = libraryWindow.window.isVisible ? libraryWindow.window : workWindow {
            users.reload()
            if users.state.users.count > 1, users.state.locked.isEmpty {
                let title = library.games.first { $0.path == path }?.displayTitle ?? ""
                let model = WhoPlaysModel(users: users.state, title: title, choose: { [weak self] user in
                    guard let self else { return }
                    self.endWhoPlays()
                    UsersBridge.select(user.index)
                    self.play(path, globalConfig: globalConfig, userChosen: true)
                }, cancel: { [weak self] in self?.endWhoPlays() })
                let sheet = SheetHost.window(WhoPlaysSheet(model: model))
                whoPlaysModel = model
                whoPlaysSheet = sheet
                window.beginSheet(sheet)
                Log.write("sheet: who plays")
                return
            }
        }
        state.message = ""
        bootPending = true
        Log.write("play: \(path)")
        // A sheet on the Library would stay on it when the game window takes over.
        endGameSettings()
        // The boot reloads the input devices: the controllers editor keeps what it has and closes.
        controllerSheets.end()
        // The Library turns into the game's loading picture; the game window continues it.
        guard libraryWindow?.window.isVisible ?? false, !libraryWindow.window.isMiniaturized,
              library.games.contains(where: { $0.path == path }) else {
            SessionBridge.boot(path, globalConfig: globalConfig)
            return
        }
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .now)
        var started = false
        let start = {
            guard !started else { return }
            started = true
            SessionBridge.boot(path, globalConfig: globalConfig)
        }
        // The boot holds this thread until the game window is up, so whatever is to move moves
        // before it.
        // (Not in unwatched script runs: they keep their windows at the back and their timing.)
        if !preferences.keepLibraryOpen, !AppBridge.quiet, let room = SessionBridge.gameWindowFrame,
           libraryWindow.canStandIn(for: room.frame) {
            // The Library window itself takes the game window's place while its picture turns
            // into the loading picture; the game window then appears exactly there. The boot
            // follows the move (half a second; a little longer if its end is never reported).
            Log.write("play: the Library takes the game window's place, \(NSStringFromRect(room.frame)), title bar \(room.titleBar)")
            library.launchTitleBar = room.titleBar
            library.launchShown = nil
            library.launching = path
            starts += 1
            let number = starts
            bootAfterMove = (path, globalConfig, number)
            libraryWindow.standIn(for: room.frame, animated: true) { Shell.shared?.bootMoved(number) }
            DispatchQueue.main.asyncAfter(deadline: .now() + Motion.roomSeconds + 0.4) {
                MainActor.assumeIsolated { Shell.shared?.bootMoved(number) }
            }
            return
        }
        // The Library keeps its frame: the boot waits for the stage's first picture (one layout
        // pass; at most a quarter second if the window does not draw).
        library.launchTitleBar = 0
        library.launchShown = start
        library.launching = path
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            MainActor.assumeIsolated { start() }
        }
    }

    /// The boot that waits for the Library window to arrive in the game window's place.
    private var bootAfterMove: (path: String, globalConfig: Bool, start: Int)?
    /// Counts such starts: the move's end and the safety timer of one start never begin another.
    private var starts = 0

    private func bootMoved(_ start: Int) {
        guard let boot = bootAfterMove, boot.start == start else { return }
        bootAfterMove = nil
        SessionBridge.boot(boot.path, globalConfig: boot.globalConfig)
    }

    /// The game window took over, or the start was refused: the Library is itself again, at its
    /// own place (at once when it is hidden or a sheet is about to hang from it).
    private func endLaunchStage(animated: Bool = true) {
        library.launching = nil
        library.launchCoverUp = false
        library.launchShown = nil
        libraryWindow?.comeHome(animated: animated)
        pad.sync()
    }

    /// A game file opened in Finder or dropped on the Dock icon starts, as Play does. As with a
    /// Spotlight result, a running or paused game is never replaced: the app only comes forward.
    func openFromFinder(_ path: String) {
        Log.write("finder: open \(path)")
        if !AppBridge.quiet { NSApp.activate() }
        if session.state.active {
            Log.write("finder: a game is active (\(session.state.phase)); only coming forward")
            if session.state.gameWindow {
                if !AppBridge.quiet { game.bringToFront() }
            } else {
                showLibrary()
            }
            return
        }
        showLibrary()
        let known = library.games.first { $0.path == path }
        if let known { library.selection = known.id }
        guard library.welcomeStep == nil else {
            Log.write("finder: welcome flow active; added only")
            return
        }
        if let known {
            GameActions.play(self, known)
        } else {
            play(path) // Just added: the scan has not read it yet.
        }
    }

    func openGame() {
        guard canStartGame else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Play"
        panel.message = "Choose a game file (or exefs/main inside an extracted folder)."
        if panel.runModal() == .OK, let url = panel.url {
            play(url.path)
        }
    }

    /// Add Games… (File menu, toolbar, empty library): files and folders, several at once.
    func addGames() {
        // Not on a window that is turning into a game's (the sheet would go down with it).
        guard library.launching == nil else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.prompt = "Add Games"
        panel.message = "Choose game files, extracted folders, or folders of games (subfolders are scanned automatically)."
        let add = { (response: NSApplication.ModalResponse) in
            if response == .OK {
                self.addGames(panel.urls.map(\.path))
            }
        }
        if let window = libraryWindow?.window, window.isVisible {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { add(response) } }
        } else {
            add(panel.runModal())
        }
    }

    /// Dropped or picked items (a game running defers the scan until it stops).
    /// File > Install Keys…: prod.keys from a panel on the window the user works in.
    func chooseKeys() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let keys = UTType(filenameExtension: "keys") {
            panel.allowedContentTypes = [keys]
        }
        panel.prompt = "Install Keys"
        panel.message = "Select prod.keys from your console (title.keys in the same folder will be installed too)."
        choose(panel) { [self] url in
            if let error = SetupBridge.installKeys(url.path) {
                message(level: 2, text: error)
            } else {
                message(level: 0, text: "Keys installed.")
            }
            setup.refresh()
        }
    }

    /// File > Install Firmware…: a folder of .nca files or a .zip of one. The progress and the
    /// outcome are the task sheet's.
    func chooseFirmware() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.zip, .folder]
        panel.prompt = "Install Firmware"
        panel.message = "Select a firmware folder (.nca files) or a .zip archive. This replaces any existing firmware."
        choose(panel) { url in SetupBridge.installFirmware(url.path) }
    }

    /// Develop > Load amiibo…: a dumped amiibo (.bin) for the game that is waiting for one.
    func chooseAmiibo() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let bin = UTType(filenameExtension: "bin") {
            panel.allowedContentTypes = [bin]
        }
        panel.prompt = "Load"
        panel.message = "Select an amiibo file (.bin) to scan."
        let load: (NSApplication.ModalResponse) -> Void = { [self] response in
            guard response == .OK, let url = panel.url else { return }
            if let error = ToolsBridge.loadAmiibo(url.path) {
                message(level: 2, text: error)
            }
        }
        if let window = sheetWindow {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { load(response) } }
        } else {
            load(panel.runModal())
        }
    }

    private func choose(_ panel: NSOpenPanel, _ done: @escaping @MainActor (URL) -> Void) {
        let answer: (NSApplication.ModalResponse) -> Void = { response in
            if response == .OK, let url = panel.url { done(url) }
        }
        if let window = workWindow {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { answer(response) } }
        } else {
            answer(panel.runModal())
        }
    }

    func addGames(_ paths: [String]) {
        guard !paths.isEmpty else { return }
        LibraryBridge.add(paths)
        state.message = paths.count == 1 ? "Adding \((paths[0] as NSString).lastPathComponent)…"
                                         : "Adding \(paths.count) items…"
    }

    func showLibrary() {
        libraryWindow.show()
    }

    func showAbout() {
        if about == nil {
            about = AboutWindowController()
        }
        about?.show()
    }

    var settingsModel: SettingsModel? { settingsWindow?.model }

    func showSettings(pane: SettingsPane? = nil) {
        if settingsWindow == nil {
            settingsWindow = SettingsWindowController(shell: self)
        }
        settingsWindow?.show(pane: pane)
    }

    /// Settings > Input > Customize Buttons (also Game > Controllers…).
    func showControllers() {
        controllerSheets.show(shell: self)
    }

    /// The Settings window (nil until it was opened once).
    var settingsNSWindow: NSWindow? { settingsWindow?.nsWindow }

    /// The window the user is working in, for a sheet that belongs to no window in particular:
    /// Settings when it is up, else the Library.
    var workWindow: NSWindow? {
        if let settings = settingsNSWindow, settings.isVisible { return settings }
        return libraryWindow.window.isVisible ? libraryWindow.window : nil
    }

    // MARK: a game's own settings (sheet on the Library)

    private(set) var gameSettingsSheet: NSWindow?
    private(set) var gameSettingsModel: SettingsModel?
    private var gameSettingsResize: NSObjectProtocol?
    /// The hand-off to the game window hid the Library (it comes back when the game ends).
    private var libraryHiddenForGame = false

    /// "Settings for this game": the rows that can differ per game.
    func showGameSettings(_ game: LibraryGame) {
        endGameSettings()
        showLibrary()
        let model = SettingsModel(target: .game(game))
        model.reload()
        let sheet = NSWindow(contentViewController: NSHostingController(rootView: GameSettingsSheet(
            shell: self, model: model, game: game)))
        sheet.styleMask = [.titled]
        gameSettingsModel = model
        gameSettingsSheet = sheet
        fitGameSettings()
        libraryWindow.window.beginSheet(sheet)
        // The sheet stays inside the Library window while that is resized: its row of buttons
        // with Done is always in view.
        gameSettingsResize = NotificationCenter.default.addObserver(
            forName: NSWindow.didResizeNotification, object: libraryWindow.window, queue: .main) { _ in
            MainActor.assumeIsolated { Shell.shared?.fitGameSettings() }
        }
        Log.write("sheet: settings for \(game.displayTitle)")
    }

    /// Sizes the game's sheet to the Library window as it is now (at most 760 x 640), keeping it
    /// hung from the same place.
    private func fitGameSettings() {
        guard let sheet = gameSettingsSheet, let parent = libraryWindow?.window else { return }
        let room = parent.contentLayoutRect.size
        let content = NSSize(width: min(760, max(520, room.width - 60)),
                             height: min(640, max(300, room.height - 70)))
        let size = sheet.frameRect(forContentRect: NSRect(origin: .zero, size: content)).size
        guard size != sheet.frame.size else { return }
        if sheet.sheetParent == nil {
            // Not shown yet: the window places it when the sheet begins.
            sheet.setContentSize(content)
        } else {
            // Shown: same top edge, centred under the Library's top.
            sheet.setFrame(NSRect(x: parent.frame.midX - size.width / 2, y: sheet.frame.maxY - size.height,
                                  width: size.width, height: size.height), display: true)
        }
    }

    func endGameSettings() {
        if let token = gameSettingsResize {
            NotificationCenter.default.removeObserver(token)
            gameSettingsResize = nil
        }
        if let sheet = gameSettingsSheet {
            sheet.sheetParent?.endSheet(sheet)
            sheet.orderOut(nil)
        }
        gameSettingsSheet = nil
        gameSettingsModel = nil
    }

    // MARK: a game's save history (sheet on the Library)

    private(set) var historySheet: NSWindow?
    private(set) var historyModel: HistoryModel?

    /// Save History: the game's kept saves, restore and undo.
    func showHistory(_ game: LibraryGame) {
        endHistory()
        showLibrary()
        let model = HistoryModel(game: game)
        let sheet = SheetHost.window(HistorySheet(shell: self, model: model))
        historyModel = model
        historySheet = sheet
        libraryWindow.window.beginSheet(sheet)
        Log.write("sheet: save history for \(game.displayTitle)")
    }

    func endHistory() {
        // A restore the user did not undo: said once more in the Library.
        if let restored = historyModel?.restored, let title = historyModel?.game.displayTitle {
            message(level: 0, text: "Restored save for \(title) from \(restored).")
        }
        SheetHost.end(historySheet)
        historySheet = nil
        historyModel = nil
    }

    /// UI scripts: what the Settings window's close button does.
    func closeSettings() {
        settingsWindow?.close()
    }

    /// Develop > Switches...: the Developer group's Switches table.
    func showSwitches() {
        showSettings(pane: .switches)
    }

    /// Edit > Find: the search field of the window the user is in.
    func focusSearch() {
        if settingsWindow?.isKey ?? false {
            settingsWindow?.model.searchFocus += 1
            return
        }
        showLibrary()
        // The welcome flow has no search (its toolbar is hidden).
        guard library.welcomeStep == nil else { return }
        libraryWindow.focusSearch()
    }

    /// Cmd+Q, Quit menu. One question at a time: while a confirmation is open the new request
    /// only brings it forward; while a stop runs, quitting needs no second question.
    func quit() {
        dismissAlertOnHiddenParent()
        if nextAlert != nil {
            // Quitting answers it too. (Should the quit be refused, it is asked again.)
            nextQuestion(0)
            AppBridge.answerNext(stop: false)
        }
        // An informational sheet (crash notice, relaunch offer) does not hold up a Quit when no
        // game runs.
        if let alert, alertInformational, !session.state.active {
            alert.window.sheetParent?.endSheet(alert.window, returnCode: .cancel)
            self.alert = nil
        }
        if let alert {
            Log.write("quit: a confirmation is open")
            alert.window.makeKeyAndOrderFront(nil)
            NSSound.beep()
            return
        }
        if game.state.padQuestion != nil {
            Log.write("quit: the game bar's question is open")
            NSSound.beep()
            return
        }
        if tasks.running {
            // The task holds the core (and the quit would be queued behind it): its sheet has
            // Cancel.
            Log.write("quit: a task is running")
            NSSound.beep()
            return
        }
        if session.state.phase == .stopping {
            SessionBridge.confirmed(.quit)
            return
        }
        // Our own sheets do not hold up a Quit: a game's settings are saved row by row, and a
        // start-failed note has been read. (With one of them open the Quit did nothing.) While a
        // game runs the Quit can still be cancelled, so the sheets stay until it is decided.
        if !session.state.active {
            endGameSettings()
            endFailureSheet()
            // (A demo of the game's keyboard or error sheet on the Library.)
            applets.gameWindowHidden()
        }
        // The mapping is kept as it is (as Done would).
        controllerSheets.end()
        // A finished task's result and the question who plays do not hold up a Quit either (with
        // any sheet open the quit would do nothing).
        tasks.end()
        endWhoPlays()
        AppBridge.quit()
    }

    // MARK: sheets (confirmations, load failure, relaunch, crash notice)

    /// The open NSAlert (one at a time).
    private(set) var alert: NSAlert?
    /// It only informs (crash notice, relaunch offer): Quit may close it.
    private var alertInformational = false
    /// Crash notice waiting until no game runs.
    private var pendingCrashReport: String?
    /// LowMemory.swift: sheets that wait until no game runs.
    var pendingGraphicsFault = false
    var pendingFaultOutOfMemory = false
    var pendingFaultChipStands = false
    var pendingAbnormalRunOffer = false
    /// The open load-failure sheet.
    private(set) var failureSheet: NSWindow?

    /// Where a sheet goes: the game window while it is shown, else the Library.
    var sheetWindow: NSWindow? {
        if session.state.gameWindow, let window = game.window, window.isVisible {
            return window
        }
        return libraryWindow.window.isVisible ? libraryWindow.window : nil
    }

    /// Ends a sheet whose window was hidden underneath it (it would block every later sheet).
    func dismissAlertOnHiddenParent() {
        guard let alert, let parent = alert.window.sheetParent, !parent.isVisible else { return }
        Log.write("sheet dismissed: its window was hidden (\(alert.messageText))")
        parent.endSheet(alert.window, returnCode: .cancel)
        self.alert = nil
    }

    func present(_ alert: NSAlert, on window: NSWindow?, informational: Bool = false,
                         _ done: @escaping @MainActor (NSApplication.ModalResponse, Bool) -> Void) {
        self.alert = alert
        alertInformational = informational
        if let window {
            let token = ObjectIdentifier(alert)
            let suppression = alert.suppressionButton
            alert.beginSheetModal(for: window) { response in
                MainActor.assumeIsolated {
                    guard let shell = Shell.shared else { return }
                    let suppressed = suppression?.state == .on
                    Log.write("sheet answered: \(response.rawValue)")
                    // A newer sheet may already have replaced this one.
                    if let current = shell.alert, ObjectIdentifier(current) == token {
                        shell.alert = nil
                    }
                    done(response, suppressed)
                    // (LowMemory.swift: an offer that waited for this sheet.)
                    shell.showPendingLowMemoryOffer()
                }
            }
        } else {
            // No window to attach to: an app-modal alert (only activates when already active).
            let response = alert.runModal()
            let suppressed = alert.suppressionButton?.state == .on
            self.alert = nil
            done(response, suppressed)
            showPendingLowMemoryOffer() // (as after a sheet)
        }
        Log.write("sheet: \(alert.messageText) (window \(alert.window.windowNumber))")
    }

    /// A notice gives way to a question about the running game or the next one.
    private func noticeGivesWay() {
        guard let alert, alertInformational else { return }
        alert.window.sheetParent?.endSheet(alert.window, returnCode: .cancel)
        self.alert = nil
    }

    /// eg_shell_confirm: "Stop <game>? Unsaved progress will be lost." and its siblings.
    func confirm(_ action: ConfirmAction, exitLocked: Bool, byPad: Bool = false) {
        dismissAlertOnHiddenParent()
        noticeGivesWay()
        if alert != nil || game.state.padQuestion != nil {
            // Cmd+Q during the stop question: no second question on top.
            Log.write("confirm \(action): a confirmation is already open")
            alert?.window.makeKeyAndOrderFront(nil)
            NSSound.beep()
            return
        }
        if action == .quit && session.state.phase == .stopping {
            SessionBridge.confirmed(.quit)
            return
        }
        let title = session.title.isEmpty ? "the game" : session.title
        let message: String
        let verb: String
        switch action {
        case .stop:
            message = "Stop \(title)?"
            verb = "Stop"
        case .restart:
            message = "Restart \(title)?"
            verb = "Restart"
        case .quit:
            message = "Quit MacGlantine?"
            verb = "Quit"
        case .relaunch:
            message = "Relaunch MacGlantine?"
            verb = "Relaunch"
        }
        var info = action == .stop || action == .restart ? "Unsaved progress will be lost."
                                                         : "\(title) is running. Unsaved progress will be lost."
        if exitLocked {
            info += " The game is currently asking not to be closed (it may be saving)."
        }
        // Stop chosen in the game bar by controller, or a controller hotkey's stop, restart or
        // quit: the bar asks in its own card, which the controller answers (a system alert is
        // not the controller's to answer). A bar brought up only for the question goes with it.
        let barWasUp = game.state.padItem != nil || game.state.pausePad != nil
        if (action == .stop && game.takePadStopRequest())
            || (byPad && action != .relaunch && game.padTakesForQuestion()) {
            game.askByPad(PadQuestion(title: message, info: info, verb: verb)) { [weak self] yes in
                guard yes else {
                    Log.write("confirm \(action): cancelled")
                    if !barWasUp { self?.game.endPad() }
                    return
                }
                Log.write("confirm \(action): confirmed")
                SessionBridge.confirmed(action)
            }
            return
        }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = message
        alert.informativeText = info
        alert.addButton(withTitle: verb).hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        alert.showsSuppressionButton = true
        alert.suppressionButton?.title = "Don't ask again"
        present(alert, on: sheetWindow) { response, suppressed in
            guard response == .alertFirstButtonReturn else {
                Log.write("confirm \(action): cancelled")
                return
            }
            if suppressed {
                // "Confirm before stopping": never ask (ConfirmStop::Ask_Never).
                SettingsBridge.change("ui.confirm_before_stopping", "2")
            }
            Log.write("confirm \(action): confirmed\(suppressed ? ", don't ask again" : "")")
            SessionBridge.confirmed(action)
        }
    }

    /// eg_shell_load_failed: sheet with the game, the plain reason, the code in a disclosure,
    /// Show Log and Copy Details.
    func loadFailed(json: String) {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let failure = try? decoder.decode(LoadFailure.self, from: Data(json.utf8)) else { return }
        bootPending = false
        endLaunchStage(animated: false)
        endFailureSheet()
        // On the Library: no session runs after a failed boot, and a restart's game window is
        // about to be hidden.
        showLibrary()
        let window = libraryWindow.window
        let sheet = NSWindow(contentViewController: NSHostingController(rootView: LoadFailureView(
            failure: failure, details: failureDetails(failure))))
        sheet.styleMask = [.titled]
        failureSheet = sheet
        window.beginSheet(sheet)
        NSSound.beep()
        Log.write("sheet: load failure \(failure.title): \(failure.reason) [\(failure.code)] (window \(sheet.windowNumber))")
    }

    private func endFailureSheetOnHiddenParent() {
        if let sheet = failureSheet, let parent = sheet.sheetParent, !parent.isVisible {
            endFailureSheet()
        }
    }

    func endFailureSheet() {
        if let sheet = failureSheet {
            sheet.sheetParent?.endSheet(sheet)
            sheet.orderOut(nil)
            failureSheet = nil
        }
    }

    private func failureDetails(_ failure: LoadFailure) -> String {
        var text = "\(failure.title) could not be started.\n\(failure.reason)\n"
        if !failure.code.isEmpty { text += "Code: \(failure.code)\n" }
        if !failure.detail.isEmpty { text += "Loader: \(failure.detail)\n" }
        text += "File: \(failure.path)\n"
        if let about = AppBridge.about() {
            text += "\n" + about.copyText + "\n"
        }
        return text
    }

    /// The next game's instance takes long. It goes away by itself when that one is there (this
    /// process ends) or the wait is over.
    func nextQuestion(_ what: Int32) {
        if what == 0 {
            let question = nextAlert
            nextAsks(nil)
            if let question {
                if alert === question { alert = nil }
                question.window.sheetParent?.endSheet(question.window, returnCode: .cancel)
            }
            return
        }
        if !session.state.gameWindow { showLibrary() }
        noticeGivesWay()
        // Without a window the question would be modal, and nothing else in the app would run: the
        // instance that is there by now would not be seen. Behind another sheet it would wait unseen.
        guard nextAlert == nil, alert == nil, let window = sheetWindow,
              window.attachedSheet == nil else {
            return AppBridge.answerNext(stop: false)
        }
        let question = NSAlert()
        question.messageText = "MacGlantine is still opening"
        question.informativeText = what == 1 ? "Your game will launch as soon as it's ready."
                                             : "Your Library will open as soon as it's ready."
        question.addButton(withTitle: "Stop Waiting").keyEquivalent = ""
        question.addButton(withTitle: "Keep Waiting").keyEquivalent = "\r"
        if PadKey.connected {
            for (button, key) in zip(question.buttons, [PadKey.accept, .back]) {
                button.image = NSImage(systemSymbolName: key.symbol, accessibilityDescription: key.spoken)
                button.imagePosition = .imageLeading
            }
        }
        nextAsks(question)
        present(question, on: window) { response, _ in
            guard let shell = Shell.shared, shell.nextAlert === question else { return }
            shell.nextAsks(nil)
            AppBridge.answerNext(stop: response == .alertFirstButtonReturn)
        }
    }

    /// A or B on that question. A press in its first second was meant for what was there before.
    func padAnswersNext(stop: Bool) {
        guard let question = nextAlert, Date().timeIntervalSince(nextAlertShown) > 1 else { return }
        question.window.sheetParent?.endSheet(question.window, returnCode: stop ? .alertFirstButtonReturn
                                                                                : .alertSecondButtonReturn)
    }

    /// The question comes or goes: the controller goes with it, in front or not.
    private func nextAsks(_ question: NSAlert?) {
        nextAlert = question
        nextAlertShown = Date()
        // On for the whole app where SDL runs (sdl_driver.cpp): left as it was.
        if question != nil {
            backgroundEvents = GCController.shouldMonitorBackgroundEvents
            GCController.shouldMonitorBackgroundEvents = true
        } else if let backgroundEvents {
            GCController.shouldMonitorBackgroundEvents = backgroundEvents
            self.backgroundEvents = nil
        }
        pad.sync()
    }

    private var nextAlert: NSAlert?
    private var nextAlertShown = Date.distantPast
    private var backgroundEvents: Bool?

    /// eg_shell_relaunch_needed: emulation had to be terminated; no game starts until a relaunch.
    func relaunchNeeded(_ text: String) {
        bootPending = false
        endLaunchStage(animated: false)
        guard alert == nil else { return }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Relaunch MacGlantine to play again"
        alert.informativeText = text
        alert.addButton(withTitle: "Relaunch")
        alert.addButton(withTitle: "Later")
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                guard let shell = Shell.shared, shell.alert == nil else { return }
                if !shell.session.state.gameWindow { shell.showLibrary() }
                shell.present(alert, on: shell.sheetWindow, informational: true) { response, _ in
                    if response == .alertFirstButtonReturn {
                        AppBridge.relaunch()
                    }
                }
            }
        }
    }

    private func showPendingCrashNotice() {
        guard let report = pendingCrashReport, !session.state.active, alert == nil else { return }
        pendingCrashReport = nil
        crashNotice(report: report)
    }

    /// The previous run did not quit normally.
    private func crashNotice(report: String) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "MacGlantine quit unexpectedly"
        alert.informativeText = "The last session closed unexpectedly. Export Diagnostics bundles the crash report, logs, settings, and build info into a zip file you can share. Saves, keys, and games are never included. File paths are, with your macOS username replaced by \"user\"."
        alert.addButton(withTitle: "Export Diagnostics…")
        alert.addButton(withTitle: "OK")
        Log.write("crash notice (report: \(report.isEmpty ? "none" : report))")
        present(alert, on: libraryWindow.window, informational: true) { response, _ in
            if response == .alertFirstButtonReturn {
                Shell.shared?.exportDiagnostics()
            }
        }
    }

    func exportDiagnostics() {
        Diagnostics.exportInteractive(from: sheetWindow)
    }
}

/// The load failure sheet: what happened in plain words, what the user can do about it, and the
/// technical details for whoever helps.
struct LoadFailureView: View {
    let failure: LoadFailure
    let details: String

    private let showDetails = State(initialValue: false)

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: symbol)
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(Circle().fill(Theme.amber))
                VStack(alignment: .leading, spacing: 5) {
                    Text("\(failure.title) could not be started").font(.display(17))
                        .fixedSize(horizontal: false, vertical: true)
                    Text(failure.reason).font(.system(size: 13)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if !advice.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("WHAT YOU CAN DO").font(.eyebrow).tracking(0.9)
                        .foregroundStyle(.secondary)
                    ForEach(advice, id: \.self) { line in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Image(systemName: "arrow.turn.down.right").font(.system(size: 10, weight: .bold))
                                .foregroundStyle(Theme.accent)
                            Text(line).font(.system(size: 12.5)).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous).fill(Color.primary.opacity(0.05)))
            }
            if !failure.code.isEmpty || !failure.detail.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Button {
                        showDetails.wrappedValue.toggle()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "chevron.right").font(.system(size: 9, weight: .bold))
                                .rotationEffect(.degrees(showDetails.wrappedValue ? 90 : 0))
                            Text("Technical details")
                        }
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.secondary)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityValue(showDetails.wrappedValue ? "expanded" : "collapsed")
                    if showDetails.wrappedValue {
                        VStack(alignment: .leading, spacing: 3) {
                            if !failure.code.isEmpty { Text("Code: \(failure.code)") }
                            if !failure.detail.isEmpty { Text(failure.detail) }
                            Text(failure.path).foregroundStyle(.secondary)
                        }
                        .font(.system(size: 11, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            HStack(spacing: 8) {
                Button("Show Log") { Diagnostics.showLog() }
                Button("Copy Details") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(details, forType: .string)
                }
                Spacer()
                if let action {
                    Button(action.title) {
                        Shell.shared?.endFailureSheet()
                        action.run()
                    }
                }
                Button("OK") { Shell.shared?.endFailureSheet() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(22)
        .frame(width: 480, alignment: .leading)
        .surface()
        .tint(Theme.tint)
    }

    private var kind: String { failure.kind ?? "" }

    private var symbol: String {
        switch kind {
        case "keys": "key.fill"
        case "driver": "display.trianglebadge.exclamationmark"
        case "relaunch": "arrow.clockwise"
        case "busy", "later": "hourglass"
        default: "exclamationmark.triangle.fill"
        }
    }

    /// The next steps that fit the failure, most likely first.
    private var advice: [String] {
        switch kind {
        case "keys":
            ["Install prod.keys dumped from your console. Older keys can't open newer games.",
             "If keys are already installed, dump updated keys after updating your console."]
        case "file":
            ["The file may be incomplete or corrupted—check its size against the original.",
             "If it still won't open, re-dump the game. Other games aren't affected.",
             "Expand Technical details below to see the exact loader error."]
        case "addon":
            ["If this is an update or DLC, drag it onto the Library window instead. It will attach to its base game automatically.",
             "Then launch the base game."]
        case "format":
            ["MacGlantine supports .nsp, .xci, .nup, .nca, and extracted game folders (containing exefs/main).",
             "If this is an update or DLC, add it to the Library so it attaches to its game."]
        case "driver":
            ["Close other GPU-heavy apps and try again.",
             "If it keeps happening, use Help > Export Diagnostics… and share the file."]
        case "relaunch":
            ["Relaunch MacGlantine, then launch the game again. No progress is lost."]
        case "busy":
            ["Wait for the current installation to finish, then launch the game again."]
        default:
            []
        }
    }

    private typealias Action = (title: String, run: @MainActor () -> Void)

    private var action: Action? {
        let path = failure.path
        switch kind {
        case "keys":
            // Keys may be installed but too old: the Firmware pane installs and replaces.
            return Action("Install Keys…", { Shell.shared?.showSettings(pane: .firmware) })
        case "file", "format", "addon":
            guard !path.isEmpty else { return nil }
            return Action("Show in Finder", {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            })
        case "driver":
            return Action("Export Diagnostics…", { Shell.shared?.exportDiagnostics() })
        case "relaunch":
            return Action("Relaunch", { AppBridge.relaunch() })
        default:
            return nil
        }
    }
}
