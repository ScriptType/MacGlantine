// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Game window is the host app's window that holds the render view (shown while a game
// runs). The shell tracks it for the hand-off and puts its chrome over it as child panels
// (OverlayPanel): the game bar, Quick Settings, the loading view, the pause view, notice pills and
// the fatal-error banner. Nothing is over the game unless it is summoned or something happens;
// hidden pieces are released. The frame rate is in the window title (the host app sets it).
// Whether the Library stays open meanwhile is "Keep Library open while playing"
// (ui.keep_library_open, Shell.gameWindow). General > Game window: "Show game bar"
// (ui.show_game_bar), "Auto-hide interface" (ui.auto_hide_interface), "Launch games in full
// screen" (ui.fullscreen). EDEN_NX2_NATIVE_SHELL_BAR=1 keeps the bar shown for cost
// measurements.

import AppKit
import GameController
import Observation
import SwiftUI

/// What the game window's chrome shows; refreshed by bridge events.
@MainActor @Observable
final class GameState {
    struct Notice: Identifiable, Equatable {
        enum Kind { case screenshot, controller, gameBarHint }
        let id = UUID()
        var kind: Kind
        var text: String
        var symbol: String
        var secondSymbol: String?
        /// Screenshot: clicking reveals this file.
        var path = ""
    }

    var loading = false
    /// Boot path of the session (taken at hand-off, not per progress event).
    var path = ""
    /// 0 preparing, 1 loading shaders, 3 the first-start shader step (LoadStage.precache),
    /// 2 launching.
    var stage = 0
    var value: UInt64 = 0
    var total: UInt64 = 0
    /// The first-start shader step was asked to end (it finishes the builds in flight).
    var precacheSkipped = false
    /// About how long the step still takes, in seconds (nil: not known yet).
    var precacheRemaining: Int?
    /// The pause card has the controller: the control it is on (nil: it has not).
    var pausePad: PauseItem?
    /// The controller whose loss paused the game (pauseForLostSeat), for the pause card's line.
    var lostSeatName = ""
    var notices: [Notice] = []
    private var gameBarHintShown = false
    var guestError = ""
    var guestErrorCount = 0
    /// The closing sheet offers Force Stop (the stop took longer than 5 s).
    var stopSlow = false
    var quickShown = false
    var fullScreen = false
    /// The controller has the game bar: the control it is on (nil: the game has the controller).
    var padItem: PadItem?
    /// The controller is in Quick Settings: the row it is on.
    var padQuickRow: Int?
    /// The controller has taken the volume in hand (A on it): the value it has reached. Shown at
    /// once; the game hears each step, the last one is saved.
    var padVolume: Int?
    /// The bar's own question is open (Stop, chosen by controller).
    var padQuestion: PadQuestion?

    func resetNotices() {
        notices.removeAll()
        gameBarHintShown = false
    }

    func post(_ item: Notice) {
        notices.removeAll { $0.kind == item.kind }
        notices.append(item)
        if item.kind == .gameBarHint { gameBarHintShown = true }
    }

    /// Once per game, after loading or when the first controller arrives later.
    func gameBarHint(_ chord: String, left: String? = nil, right: String? = nil) -> Notice? {
        guard !loading, !gameBarHintShown, !chord.isEmpty else { return nil }
        if chord == "Left_Stick+Right_Stick" {
            var hint = Notice(kind: .gameBarHint, text: "Press both sticks in (L3 + R3) to open the game bar",
                              symbol: "gamecontroller")
            if let left, let right {
                hint.symbol = left
                hint.secondSymbol = right
            }
            return hint
        }
        return Notice(kind: .gameBarHint, text: "Press \(ControllerHotkeysSection.pretty(chord)) to open the game bar",
                      symbol: "gamecontroller")
    }
}

/// Stages of eg_shell_loading the shell treats in a way of their own.
enum LoadStage {
    /// The first start of a game builds its compute shaders once; it can be skipped.
    static let precache = 3
}

/// The pause card's controls: Resume, and the row under it.
enum PauseItem: Int {
    case resume, settings, library, stop
}

/// The bar's controls in the order the controller walks them.
enum PadItem: Int, CaseIterable {
    case pause, frameRate, vsync, docked, filter, antiAliasing, hdr, mute, volume, screenshot, cover,
         quick, fullScreen, stop
}

/// What arrives from the controller: a press of a direction, of accept (the lower face button)
/// or of back (the right one). In a game also: the direction was let go (`rest`), and the pads
/// were taken away by something else (`lost`). The numbers are eg_shell_pad_step's.
enum PadStep: Int {
    case up, down, left, right, accept, back, rest, lost
}

/// A question the game bar asks the controller: answered with accept and back, by a click, or
/// with Return and Escape.
struct PadQuestion: Equatable {
    var title: String
    var info: String
    /// The word on the button that agrees ("Stop").
    var verb: String
}

@MainActor
final class GameController {
    /// Same as the host app's pointer timer (native_host/game_window.mm HideDelay).
    static let hideDelay: TimeInterval = 2.5

    private(set) weak var window: NSWindow?
    private weak var shell: Shell?
    let state = GameState()
    let bar = GameBarModel()
    let quickModel = SettingsModel()
    let hud = HUDModel()

    private let barPanel = OverlayPanel("game bar", placement: .top, glass: true, cornerRadius: 25)
    private let quickPanel = OverlayPanel("quick settings", placement: .topTrailing, glass: true)
    private let loadingPanel = OverlayPanel("loading", placement: .fill, glass: false)
    private let pausePanel = OverlayPanel("pause", placement: .fill, glass: false)
    private let bannerPanel = OverlayPanel("guest error", placement: .top, glass: true)
    // HUD pieces (HUD.swift): flat, and the value pieces let clicks through to the game.
    private let performancePanel = OverlayPanel("hud performance", placement: .corner(.topLeft),
                                                glass: false, passThrough: true)
    private let shaderPanel = OverlayPanel("hud shaders", placement: .corner(.bottomRight),
                                           glass: false, passThrough: true)
    private let noticePanel = OverlayPanel("notices", placement: .corner(.bottom), glass: false)
    // A screenshot notice can be clicked; the hint always lets clicks through to the game.
    private let hintPanel = OverlayPanel("game bar hint", placement: .corner(.bottom), glass: false, passThrough: true)
    private let questionPanel = OverlayPanel("question", placement: .center, glass: true, cornerRadius: 24)
    private var panels: [OverlayPanel] {
        [loadingPanel, pausePanel, performancePanel, shaderPanel, noticePanel, hintPanel, barPanel, quickPanel,
         bannerPanel, questionPanel]
    }

    private var observers: [NSObjectProtocol] = []
    private var monitors: [Any] = []
    private var hideTimer: Timer?
    private var closingSheet: NSWindow?
    private var closingDelay: Timer?
    private var leavingFullScreen = false
    private var slowStopTimer: Timer?
    private var shellSessionStopping: Bool { shell?.session.state.phase == .stopping }
    private var enterFullScreenAtStart = false

    var quickSettingsShown: Bool { quickPanel.isShown }
    var barShown: Bool { barPanel.isShown }
    var inFullScreen: Bool { window?.styleMask.contains(.fullScreen) ?? false }

    // MARK: hand-off

    func attach(_ window: NSWindow, shell: Shell) {
        let again = self.window === window
        // A restart: the controller is the new session's.
        endPad()
        self.shell = shell
        self.window = window
        // Full screen is the native one (green button, View > Enter Full Screen, Ctrl-Cmd-F).
        window.collectionBehavior.insert(.fullScreenPrimary)
        state.loading = true
        state.path = SessionBridge.path
        state.stage = 0
        state.value = 0
        state.total = 0
        state.precacheSkipped = false
        state.guestError = ""
        state.guestErrorCount = 0
        state.resetNotices()
        hud.refreshSettings()
        hud.resetSession()
        shaderBurst += 1
        performancePanel.hide()
        shaderPanel.hide()
        if again {
            // Restart or program change: the old session's banner and pills go.
            bannerPanel.hide()
            noticePanel.hide()
            hintPanel.hide()
            endClosingSheet()
        } else {
            // A piece whose content changes size (the bar gains the controller's line, a HUD
            // value gets longer) is placed again with the others.
            for panel in panels where panel.contentResized == nil {
                panel.contentResized = { Shell.shared?.game.placePanels() }
            }
            installObservers(window)
            // A command-line boot's --fullscreen / path decides, else the setting. Never in
            // UI-script test runs (full screen takes over the display).
            let launch = SessionBridge.takeLaunchFullScreen() ?? shell.preferences.launchFullScreen
            enterFullScreenAtStart = launch && !AppBridge.testMode
        }
        bar.load()
        showLoading()
        if AppBridge.barForced {
            showBar()
        }
        if enterFullScreenAtStart && !inFullScreen {
            enterFullScreenAtStart = false
            DispatchQueue.main.async {
                MainActor.assumeIsolated { Shell.shared?.game.window?.toggleFullScreen(nil) }
            }
        }
    }

    func detach() {
        closingDelay?.invalidate()
        closingDelay = nil
        leavingFullScreen = false
        endClosingSheet()
        hideTimer?.invalidate()
        hideTimer = nil
        releasePad()
        endPrecachePad()
        panels.forEach { $0.hide() }
        syncPausePad()
        state.quickShown = false
        state.fullScreen = false
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
        monitors.forEach(NSEvent.removeMonitor)
        monitors.removeAll()
        state.loading = false
        state.resetNotices()
        hud.resetSession()
        window = nil
    }

    func bringToFront() {
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    func toggleFullScreen() {
        window?.toggleFullScreen(nil)
    }

    func leaveFullScreen() {
        guard let window, inFullScreen, !leavingFullScreen else { return }
        leavingFullScreen = true
        window.toggleFullScreen(nil)
    }

    private func installObservers(_ window: NSWindow) {
        let center = NotificationCenter.default
        for name in [NSWindow.didResizeNotification, NSWindow.didEnterFullScreenNotification,
                     NSWindow.didExitFullScreenNotification] {
            observers.append(center.addObserver(forName: name, object: window, queue: .main) { _ in
                MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
            })
        }
        // The controller has the bar only while the game window is what the user is in.
        for (name, object) in [(NSWindow.didResignKeyNotification, window as AnyObject?),
                               (NSWindow.didBecomeKeyNotification, window as AnyObject?),
                               (NSWindow.didEndSheetNotification, window as AnyObject?),
                               (NSApplication.didBecomeActiveNotification, nil),
                               (NSApplication.didResignActiveNotification, nil)] {
            observers.append(center.addObserver(forName: name, object: object, queue: .main) { _ in
                // After this turn of the run loop the new key window is known.
                DispatchQueue.main.async {
                    MainActor.assumeIsolated { Shell.shared?.game.padFocusLeft() }
                }
            })
        }
        observers.append(center.addObserver(forName: .GCControllerDidConnect, object: nil,
                                            queue: .main) { note in
            let name = (note.object as? GCController)?.vendorName ?? "A controller"
            MainActor.assumeIsolated {
                Shell.shared?.game.notice(.controller, "\(name) connected", "gamecontroller.fill")
                Shell.shared?.game.teachGameBarChord()
            }
        })
        // A controller that goes away never says that its direction was let go.
        observers.append(center.addObserver(forName: .GCControllerDidDisconnect, object: nil,
                                            queue: .main) { _ in
            MainActor.assumeIsolated { Shell.shared?.game.endRepeat() }
        })
        // The pointer summons the bar; Esc leaves full screen. Local monitors see the events
        // before the game window does and run only for pointer moves and key presses.
        if let monitor = NSEvent.addLocalMonitorForEvents(matching: [.mouseMoved], handler: { event in
            let number = event.windowNumber
            MainActor.assumeIsolated { Shell.shared?.game.mouseMoved(windowNumber: number) }
            return event
        }) {
            monitors.append(monitor)
        }
        if let monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown], handler: { event in
            let (number, code, repeated) = (event.windowNumber, event.keyCode, event.isARepeat)
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
                .subtracting([.capsLock, .numericPad, .function]).rawValue
            let swallow = MainActor.assumeIsolated {
                guard let game = Shell.shared?.game else { return false }
                return game.keyAnswersQuestion(windowNumber: number, keyCode: code, modifiers: flags,
                                               repeated: repeated)
                    || game.returnSkipsPrecache(windowNumber: number, keyCode: code, modifiers: flags,
                                                repeated: repeated)
                    || game.escapeLeavesFullScreen(windowNumber: number, keyCode: code, modifiers: flags)
            }
            return swallow ? nil : event
        }) {
            monitors.append(monitor)
        }
    }

    func placePanels() {
        guard let window else { return }
        state.fullScreen = inFullScreen
        if !inFullScreen {
            leavingFullScreen = false
        }
        barPanel.placement = hud.barAtBottom ? .bottom : .top
        quickPanel.placement = hud.barAtBottom ? .bottomTrailing : .topTrailing
        // Quick Settings stays clear of the bar, also when the bar carries the controller's line.
        quickPanel.barClearance = max(OverlayPanel.barRow, barPanel.isShown ? barPanel.contentHeight + 16 : 0)
        // HUD pieces that share an anchor stack away from the edge.
        var used: [HUDAnchor: CGFloat] = [:]
        for (panel, anchor) in [(performancePanel, hud.performanceAnchor), (shaderPanel, hud.shadersAnchor),
                                (noticePanel, hud.noticesAnchor), (hintPanel, hud.noticesAnchor)] {
            panel.placement = .corner(anchor)
            panel.stackOffset = used[anchor] ?? 0
            if panel.isShown {
                used[anchor, default: 0] += panel.contentHeight + 6
            }
        }
        panels.forEach { $0.place(over: window) }
    }

    /// Esc (no modifiers) in the full-screen game window leaves full screen; the key does not
    /// reach the game then.
    private func escapeLeavesFullScreen(windowNumber: Int, keyCode: UInt16, modifiers: UInt) -> Bool {
        guard keyCode == 53, modifiers == 0, let window, windowNumber == window.windowNumber,
              inFullScreen else { return false }
        window.toggleFullScreen(nil)
        return true
    }

    // MARK: session events

    func sessionChanged(_ session: SessionState) {
        guard let window, session.gameWindow else { return }
        // Pause: dim + "Paused" + Resume (nothing runs behind it, so it costs no frames).
        if session.phase == .paused && !state.loading {
            if !pausePanel.isShown {
                pausePanel.show(over: window, PauseView(shell: shell ?? Shell.shared!))
                // The bar and the other chrome stay above the dim.
                reorderAbovePause()
            }
        } else {
            pausePanel.hide()
        }
        syncPausePad()
        if session.phase == .stopping {
            // No controls once the stop began; full screen ends with the game (the host app hides
            // the window only after it left).
            hideQuickSettings()
            hideBar(force: true)
            leaveFullScreen()
            // Shown only when the stop takes more than a second (quick stops never flash it).
            if closingSheet == nil && closingDelay == nil {
                closingDelay = Timer.scheduledTimer(withTimeInterval: 1, repeats: false) { _ in
                    MainActor.assumeIsolated {
                        guard let game = Shell.shared?.game else { return }
                        game.closingDelay = nil
                        if game.shellSessionStopping {
                            game.beginClosingSheet()
                        }
                    }
                }
            }
        } else {
            closingDelay?.invalidate()
            closingDelay = nil
            leavingFullScreen = false
            endClosingSheet()
        }
        if barPanel.isShown {
            bar.refresh()
        }
        if session.phase != .running {
            // The numbers of a paused or stopping game are not its performance.
            hud.clearStats()
        }
        updateHUD()
    }

    func settingsChanged() {
        hud.refreshSettings()
        updateHUD()
        if barPanel.isShown {
            bar.refresh()
        }
        if quickPanel.isShown {
            quickModel.refresh()
            DispatchQueue.main.async {
                MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
            }
        }
        // "Show game bar" off is about the pointer; a bar the controller asked for stays.
        if let shell, !shell.preferences.showGameBar && !AppBridge.barForced && state.padItem == nil {
            hideBar()
        } else if barPanel.isShown {
            // "Auto-hide interface" may have changed: the timer follows it.
            scheduleHide()
        }
    }

    private func reorderAbovePause() {
        guard let window else { return }
        for panel in [performancePanel, shaderPanel, noticePanel, hintPanel, barPanel, quickPanel, bannerPanel,
                      questionPanel] {
            if let child = panel.panel {
                window.removeChildWindow(child)
                window.addChildWindow(child, ordered: .above)
            }
        }
    }

    // MARK: loading

    private func showLoading() {
        guard let window, let shell else { return }
        loadingPanel.hide()
        loadingPanel.show(over: window, LoadingView(shell: shell, state: state, session: shell.session))
        reorderAbovePause()
    }

    func loading(stage: Int, value: UInt64, total: UInt64) {
        guard window != nil else { return }
        if stage != LoadStage.precache {
            endPrecachePad()
        }
        if stage < 0 {
            state.loading = false
            loadingPanel.hide()
            Log.write("loading done")
            teachGameBarChord()
            if let shell {
                sessionChanged(shell.session.state)
            }
            updateHUD()
            return
        }
        state.stage = stage
        state.value = value
        state.total = total
        if !state.loading {
            // A program change reloads the shader cache: the loading view comes back, and the
            // HUD of the program before it goes.
            state.loading = true
            state.precacheSkipped = false
            hud.resetSession()
            updateHUD()
            showLoading()
        }
        if stage == LoadStage.precache {
            beginPrecachePad()
            estimatePrecache()
        }
    }

    // MARK: the first-start shader step

    /// The step has the controller for one thing: back skips it.
    private var precachePad = false

    /// Skip (the button, Return, or back on the controller): the step ends after the builds in
    /// flight and the game starts; the rest is built at the game's next start.
    func skipPrecache(by source: String = "button") {
        guard state.loading, state.stage == LoadStage.precache, !state.precacheSkipped else { return }
        state.precacheSkipped = true
        state.precacheRemaining = nil
        Log.write("precache: skipped by \(source) at \(state.value) of \(state.total)")
        SessionBridge.skipPrecache()
    }

    private func beginPrecachePad() {
        guard !precachePad else { return }
        precachePad = true
        Log.write("precache: step shown, \(state.total) programs")
        precacheSince = ProcessInfo.processInfo.systemUptime
        state.precacheRemaining = nil
        beginAppletPad(owner: "precache") { [weak self] step in
            // Only in the game window the user is in: the pads also arrive while another app
            // is in front.
            guard let self, step == .back, self.gameHasFocus else { return }
            self.skipPrecache(by: "controller")
        }
    }

    private func endPrecachePad() {
        guard precachePad else { return }
        precachePad = false
        state.precacheRemaining = nil
        endAppletPad(owner: "precache")
    }

    /// When the step was first shown.
    private var precacheSince: TimeInterval = 0

    /// A rough remainder from the pace so far: nothing in the first 3 s or before a twentieth
    /// is done, then in coarse steps that only ever go down (a number that jumps is worse than
    /// none).
    private func estimatePrecache() {
        let elapsed = ProcessInfo.processInfo.systemUptime - precacheSince
        guard !state.precacheSkipped, elapsed >= 3, state.total > 0, state.value * 20 >= state.total,
              state.value < state.total else { return }
        let left = elapsed / Double(state.value) * Double(state.total - state.value)
        let coarse = left < 10 ? 5 : left < 60 ? Int((left / 10).rounded(.up)) * 10
            : Int((left / 60).rounded(.up)) * 60
        if coarse < state.precacheRemaining ?? .max {
            state.precacheRemaining = coarse
        }
    }

    /// Return (no modifiers) in the game window skips the step while it runs.
    private func returnSkipsPrecache(windowNumber: Int, keyCode: UInt16, modifiers: UInt, repeated: Bool) -> Bool {
        guard keyCode == 36 || keyCode == 76, modifiers == 0, let window,
              windowNumber == window.windowNumber || windowNumber == loadingPanel.windowNumber,
              state.loading, state.stage == LoadStage.precache else { return false }
        if !repeated {
            skipPrecache(by: "Return")
        }
        return true
    }

    // MARK: game bar

    private func mouseMoved(windowNumber: Int) {
        guard let window, let shell, windowNumber > 0, window.isOnActiveSpace,
              window.occlusionState.contains(.visible) else { return }
        // The pointer itself must be over the game or the chrome (a key window also gets moves
        // from elsewhere on the screen).
        let point = NSEvent.mouseLocation
        let overGame = windowNumber == window.windowNumber && window.frame.contains(point)
        let overChrome = panels.contains { $0.isShown && $0.windowNumber == windowNumber && $0.contains(point) }
        guard overGame || overChrome else { return }
        if !barPanel.isShown {
            guard shell.preferences.showGameBar, window.attachedSheet == nil,
                  shell.session.state.phase != .stopping else { return }
            showBar()
        }
        scheduleHide()
    }

    /// The pointer moved over the game (UIScript "pointer" calls this too).
    func pointerMoved() {
        guard let shell, window != nil else { return }
        if !barPanel.isShown && shell.preferences.showGameBar {
            showBar()
        }
        scheduleHide()
    }

    func showBar() {
        guard let window, let shell, !barPanel.isShown,
              shell.session.state.phase != .stopping else { return }
        bar.refresh()
        barPanel.show(over: window, GameBarView(shell: shell, game: self, bar: bar,
                                                session: shell.session))
        scheduleHide()
    }

    /// `force`: also the bar EDEN_NX2_NATIVE_SHELL_BAR keeps shown (a stop begins).
    func hideBar(force: Bool = false) {
        // The controller does not stay in a bar that is gone (also one the cost measurement
        // keeps shown).
        releasePad()
        guard force || !AppBridge.barForced else { return }
        hideTimer?.invalidate()
        hideTimer = nil
        barPanel.hide()
    }

    func toggleBar() {
        if barPanel.isShown { hideBar() } else { showBar() }
    }

    private func scheduleHide() {
        hideTimer?.invalidate()
        hideTimer = nil
        // The bar stays while the controller is in it (B puts it away).
        guard let shell, shell.preferences.autoHideInterface, !AppBridge.barForced,
              state.padItem == nil else { return }
        hideTimer = Timer.scheduledTimer(withTimeInterval: Self.hideDelay, repeats: false) { _ in
            MainActor.assumeIsolated { Shell.shared?.game.hideTimerFired() }
        }
    }

    private func hideTimerFired() {
        hideTimer = nil
        // Not while the pointer rests on the bar or on Quick Settings.
        let point = NSEvent.mouseLocation
        if barPanel.contains(point) || quickPanel.contains(point) || bar.editing {
            scheduleHide()
            return
        }
        hideBar()
    }

    // MARK: Quick Settings (More…, Cmd+J)

    func toggleQuickSettings() {
        if quickPanel.isShown {
            hideQuickSettings()
        } else {
            showQuickSettings()
        }
    }

    func showQuickSettings() {
        // (Not under the bar's question: one thing to answer at a time.)
        guard let window, let shell, !quickPanel.isShown, state.padQuestion == nil,
              shell.session.state.phase != .stopping else { return }
        // The running game's console decides what the rows mean and how their values are named.
        quickModel.follow(shell.library.games.first { $0.path == shell.session.path })
        quickModel.reload()
        quickPanel.show(over: window, QuickSettingsView(shell: shell, model: quickModel,
                                                        session: shell.session))
        state.quickShown = true
        // SwiftUI lays the rows out on the next pass: size the panel to them afterwards.
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
        }
    }

    func hideQuickSettings() {
        quickPanel.hide()
        state.quickShown = false
        state.padQuickRow = nil
    }

    // MARK: the bar by controller ("Game Bar" controller hotkey, Settings > Shortcuts)

    /// The hotkey: the bar comes up with the controller in it. From then on the game reads
    /// neutral pads; direction pad or left stick move, accept changes, back puts the bar away.
    /// Nothing animates and nothing is polled: each step arrives as one call from the input
    /// thread. (The one timer is the repeat of a held direction on the volume.)
    func padAsksForBar() {
        // Only in the game window the user is in: the pads also arrive while another app or
        // another window of this one is in front.
        guard let window, let shell, window.attachedSheet == nil, !state.loading,
              [.running, .paused].contains(shell.session.state.phase), gameHasFocus else { return }
        // (While the bar has the pads the hotkey cannot fire: the hotkeys read what the game
        // reads. Back closes.)
        guard state.padItem == nil else { return }
        // The pads are not free while a controller dialog or the controller applet is open.
        guard SessionBridge.takePads(true) else { return }
        // The controller is in the bar before the bar is drawn, so a bar that comes up for it
        // has its second line (what the buttons do) from its first picture and never changes
        // height in front of the player. (A bar the pointer had brought up gains the line; its
        // panel follows, OverlayPanel.contentResized.)
        state.padItem = .pause
        if !barPanel.isShown {
            showBar()
        }
        guard barPanel.isShown else {
            state.padItem = nil
            SessionBridge.takePads(false)
            return
        }
        hideTimer?.invalidate()
        hideTimer = nil
        Log.write("pad: has the game bar")
        refitBar()
    }

    /// The game window, or one of its own panels, has the keyboard in the active app.
    private var gameHasFocus: Bool {
        // An unwatched script run never has the focus: its game window counts as the one the
        // user is in, so the controller's routes can be tried without showing anything.
        if AppBridge.quiet {
            return window?.isVisible ?? false
        }
        guard let window, NSApp.isActive, window.isVisible, window.occlusionState.contains(.visible),
              let key = NSApp.keyWindow else { return false }
        return key === window || panels.contains { $0.isShown && $0.windowNumber == key.windowNumber }
    }

    /// Another window or another app took over: the controller is the game's again (and a
    /// question nobody is at is withdrawn).
    func padFocusLeft() {
        if state.padItem != nil && !gameHasFocus {
            endPad()
        }
        syncPausePad()
    }

    /// When Stop was last chosen in the bar by controller.
    private var padStopRequest: TimeInterval = 0

    /// The confirmation that comes up now belongs to that choice (asked within the last two
    /// seconds, the controller still in the bar). Taken once.
    /// A controller hotkey asks a question: the controller gets the bar (if it has neither the
    /// bar nor the pause card) so it can answer. False when it cannot have it.
    func padTakesForQuestion() -> Bool {
        if state.padItem == nil && state.pausePad == nil {
            padAsksForBar()
        }
        return state.padItem != nil || state.pausePad != nil
    }

    func takePadStopRequest() -> Bool {
        let asked = (state.padItem != nil || state.pausePad != nil)
            && ProcessInfo.processInfo.systemUptime - padStopRequest < 2
        padStopRequest = 0
        return asked
    }

    /// Back: the bar goes, the game has the controller back (once the buttons are up, so this
    /// press does not reach it).
    func endPad() {
        guard state.padItem != nil else { return }
        hideQuickSettings()
        releasePad()
        hideBar()
        if barPanel.isShown {
            refitBar()
        }
    }

    private func releasePad() {
        guard state.padItem != nil else { return }
        endRepeat()
        withdrawQuestion()
        state.padItem = nil
        state.padQuickRow = nil
        state.padVolume = nil
        SessionBridge.takePads(false)
        Log.write("pad: back to the game")
        // A paused game's card takes over from the bar.
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.game.syncPausePad() }
        }
    }

    /// The bar is one line taller while the controller is in it.
    private func refitBar() {
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
        }
    }

    // MARK: a game's keyboard or error sheet by controller

    /// What a controller step does while one of the game's own sheets is open.
    private var appletPad: ((PadStep) -> Void)?

    /// What has the controllers through beginAppletPad: one of the game's own sheets
    /// ("sheet"), the first-start shader step ("precache") or the pause card ("pause").
    private var appletPadOwner: String?

    /// A sheet of the game (its software keyboard, its error display) came up on the game
    /// window, or one of the shell's own stops (the shader step, the pause card) is shown: the
    /// controllers are its until endAppletPad. The bar, if the controller was in it, goes
    /// first; a sheet of the game takes over from the pause card. Nothing happens if something
    /// else holds the pads.
    func beginAppletPad(owner: String = "sheet", _ handler: @escaping (PadStep) -> Void) {
        endPad()
        guard appletPad == nil else {
            if appletPadOwner == "pause" {
                state.pausePad = nil
            }
            appletPad = handler
            appletPadOwner = owner
            SessionBridge.rearmPads()
            return
        }
        guard SessionBridge.takePads(true) else {
            Log.write("pad: not free for the game's \(owner)")
            return
        }
        appletPad = handler
        appletPadOwner = owner
        SessionBridge.rearmPads()
        Log.write("pad: has the game's \(owner)")
    }

    /// Ends the turn `owner` began (not one that something else has taken over since).
    func endAppletPad(owner: String = "sheet") {
        guard appletPad != nil, appletPadOwner == owner else { return }
        appletPad = nil
        appletPadOwner = nil
        SessionBridge.takePads(false)
        Log.write("pad: back to the game")
        if owner != "pause" {
            // A paused game's card takes over again.
            DispatchQueue.main.async {
                MainActor.assumeIsolated { Shell.shared?.game.syncPausePad() }
            }
        }
    }

    // MARK: the pause card by controller

    /// The pause card has the controller while it is what the user is at: the game is paused,
    /// its window has the keyboard, and neither the bar nor a sheet has the pads. Called
    /// whenever one of these may have changed.
    func syncPausePad() {
        let wanted = window != nil && pausePanel.isShown && shellSessionPaused && !state.loading
            && state.padItem == nil && window?.attachedSheet == nil && gameHasFocus
        if wanted {
            guard state.pausePad == nil, appletPad == nil else { return }
            beginAppletPad(owner: "pause") { [weak self] step in self?.pauseStep(step) }
            if appletPadOwner == "pause" {
                state.pausePad = .resume
            }
        } else if state.pausePad != nil {
            state.pausePad = nil
            withdrawQuestion()
            endAppletPad(owner: "pause")
        }
    }

    private var shellSessionPaused: Bool { shell?.session.state.phase == .paused }
    /// The row's control the controller was on last (down from Resume goes back to it).
    private var pauseRowItem = PauseItem.library

    /// Up and down move between Resume and the row, left and right along the row; accept takes
    /// the control, back resumes (the way back to the game).
    private func pauseStep(_ step: PadStep) {
        guard let item = state.pausePad, gameHasFocus else { return }
        if state.padQuestion != nil {
            // The card's own question (Stop): a new press of accept or back answers it.
            guard step == .accept || step == .back else { return }
            if questionTooFresh {
                Log.write("question: \(step) came too early, ignored")
            } else {
                answerQuestion(step == .accept, by: "controller")
            }
            return
        }
        switch step {
        case .up:
            state.pausePad = .resume
        case .down:
            if item == .resume { state.pausePad = pauseRowItem }
        case .left, .right:
            guard item != .resume,
                  let next = PauseItem(rawValue: item.rawValue + (step == .left ? -1 : 1)), next != .resume
            else { return }
            state.pausePad = next
            pauseRowItem = next
        case .back:
            Log.write("pause card: resume by controller (back)")
            SessionBridge.setPaused(false)
        case .accept:
            Log.write("pause card: \(item) by controller")
            pauseAction(item)
        case .rest, .lost:
            break
        }
    }

    /// What a control of the pause card does (a click or the controller's accept).
    func pauseAction(_ item: PauseItem) {
        guard let shell else { return }
        switch item {
        case .resume: SessionBridge.setPaused(false)
        case .settings: shell.showSettings(pane: .graphics)
        case .library: shell.showLibrary()
        case .stop:
            if state.pausePad != nil {
                // The question that may follow is asked over the game, where the controller
                // answers it (Shell.confirm, askByPad).
                padStopRequest = ProcessInfo.processInfo.systemUptime
            }
            SessionBridge.stop()
        }
    }

    func padStep(_ raw: Int) {
        if let appletPad, let step = PadStep(rawValue: raw) {
            if step == .lost {
                self.appletPad = nil
                appletPadOwner = nil
                state.pausePad = nil
            } else if step != .rest {
                appletPad(step)
            }
            return
        }
        guard let item = state.padItem, let shell, let step = PadStep(rawValue: raw) else { return }
        // Whatever comes next, a held direction is no longer repeated.
        endRepeat()
        switch step {
        case .rest:
            return
        case .lost:
            Log.write("pad: taken by something else")
            endPad()
            return
        default:
            // One line per press while the bar has the controller (a run's log shows what arrived).
            Log.write("pad: \(step)")
        }
        if state.padQuestion != nil {
            // Accept agrees, back cancels, nothing else moves under the question. Only while the
            // game window is what the user is in, and not in the question's first moments (a
            // second press that was already on its way is not an answer).
            guard gameHasFocus, step == .accept || step == .back else { return }
            if questionTooFresh {
                Log.write("question: \(step) came too early, ignored")
            } else {
                answerQuestion(step == .accept, by: "controller")
            }
            return
        }
        // A sheet over the game is not the controller's.
        guard window?.attachedSheet == nil else { return }
        if let row = state.padQuickRow {
            quickStep(step, row: row)
            return
        }
        if state.padVolume != nil {
            volumeStep(step)
            return
        }
        let session = shell.session.state
        switch step {
        case .left, .right:
            let next = item.rawValue + (step == .left ? -1 : 1)
            state.padItem = PadItem(rawValue: next) ?? item
        case .back:
            endPad()
        case .accept:
            switch item {
            case .pause: SessionBridge.setPaused(session.phase != .paused)
            case .frameRate: SessionBridge.setUncapped(!session.uncapped)
            case .vsync: bar.cycle("vsync_mode")
            case .docked: SessionBridge.setDocked(!session.docked)
            case .filter: bar.cycle("scaling_filter")
            case .antiAliasing: bar.cycle("anti_aliasing")
            case .hdr: bar.cycle("hdr_mode")
            case .mute: SessionBridge.setMuted(!session.muted)
            case .volume: state.padVolume = session.volume
            case .screenshot:
                if session.phase == .running { SessionBridge.screenshot() }
            case .cover:
                if session.phase == .running { SessionBridge.captureCover() }
            case .quick:
                showQuickSettings()
                if quickPanel.isShown { state.padQuickRow = 0 }
            case .fullScreen: toggleFullScreen()
            case .stop:
                // The question that may follow is the bar's own (Shell.confirm, askByPad).
                padStopRequest = ProcessInfo.processInfo.systemUptime
                SessionBridge.stop()
            }
        case .up, .down, .rest, .lost:
            break
        }
    }

    // MARK: the volume in hand (accept on it)

    /// A step of the scale, and the repeat of a held direction: after 0.4 s, twelve a second.
    private static let volumeStride = 5
    private var repeatTimer: Timer?
    /// The game hears a volume that is not saved yet.
    private var volumeUnsaved = false

    /// Left and right (or down and up) change the volume and repeat while held; accept or back
    /// lets go of it.
    private func volumeStep(_ step: PadStep) {
        switch step {
        case .accept, .back:
            state.padVolume = nil
        case .left, .down, .right, .up:
            let delta = step == .left || step == .down ? -Self.volumeStride : Self.volumeStride
            guard nudgeVolume(delta) else { return }
            let timer = Timer(fire: Date(timeIntervalSinceNow: 0.4), interval: 1.0 / 12, repeats: true) { _ in
                MainActor.assumeIsolated {
                    guard let game = Shell.shared?.game else { return }
                    if !game.nudgeVolume(delta) { game.endRepeat() }
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            repeatTimer = timer
        case .rest, .lost:
            break
        }
    }

    /// False: the end of the scale (or the volume is no longer in hand).
    private func nudgeVolume(_ delta: Int) -> Bool {
        guard let now = state.padVolume else { return false }
        let next = min(max(now + delta, 0), 200)
        guard next != now else { return false }
        state.padVolume = next
        SessionBridge.tryVolume(next)
        shell?.session.heard(volume: next)
        volumeUnsaved = true
        return true
    }

    /// The direction was let go (or anything else happened): no more repeats, and the volume it
    /// arrived at is saved, once.
    func endRepeat() {
        repeatTimer?.invalidate()
        repeatTimer = nil
        if volumeUnsaved, let volume = state.padVolume {
            SessionBridge.setVolume(volume)
        }
        volumeUnsaved = false
    }

    // MARK: the bar's question (Stop chosen by controller)

    private var questionAnswer: (@MainActor (Bool) -> Void)?
    private var questionSince: TimeInterval = 0
    /// The question came up less than 0.4 s ago: too soon to have been read.
    private var questionTooFresh: Bool { ProcessInfo.processInfo.systemUptime - questionSince < 0.4 }

    /// Asks in the bar's own card over the game. The answer counts only from a new press: the
    /// controller's accept and back after both were up once (the bridge sees to it), and neither
    /// they nor a key in the first 0.4 s; a click any time. `answer` runs once; false also when
    /// the question is withdrawn (the bar goes, the game stops, the user leaves the window).
    func askByPad(_ question: PadQuestion, _ answer: @escaping @MainActor (Bool) -> Void) {
        guard let window, state.padItem != nil || state.pausePad != nil, state.padQuestion == nil else {
            answer(false)
            return
        }
        hideQuickSettings()
        state.padVolume = nil
        state.padQuestion = question
        questionAnswer = answer
        questionSince = ProcessInfo.processInfo.systemUptime
        SessionBridge.rearmPads()
        questionPanel.show(over: window, PadQuestionView(question: question) { yes in
            // After the click has returned: the answer closes the panel the button is in.
            DispatchQueue.main.async {
                MainActor.assumeIsolated { Shell.shared?.game.answerQuestion(yes, by: "click") }
            }
        })
        Log.write("question: \(question.title)")
        refitBar()
    }

    private func answerQuestion(_ yes: Bool, by source: String) {
        guard state.padQuestion != nil, let answer = questionAnswer else { return }
        Log.write("question: \(yes ? "yes" : "no") by \(source)")
        questionAnswer = nil
        state.padQuestion = nil
        questionPanel.hide()
        answer(yes)
        if yes {
            // The game stops: nothing more to steer.
            endPad()
        }
    }

    private func withdrawQuestion() {
        guard state.padQuestion != nil else { return }
        Log.write("question: withdrawn")
        let answer = questionAnswer
        questionAnswer = nil
        state.padQuestion = nil
        questionPanel.hide()
        answer?(false)
    }

    /// The key that answered the question, while it may still be held.
    private var answeredKey: UInt16?

    /// Return agrees and Escape (or Cmd-.) cancels while the question is open; the keys do not
    /// reach the game then. Only a new press answers: a key that repeats because it is held is
    /// swallowed, also after it answered (a held Escape would leave full screen next).
    private func keyAnswersQuestion(windowNumber: Int, keyCode: UInt16, modifiers: UInt,
                                    repeated: Bool) -> Bool {
        guard state.padQuestion != nil, let window else {
            if repeated, keyCode == answeredKey { return true }
            answeredKey = nil
            return false
        }
        guard windowNumber == window.windowNumber
            || panels.contains(where: { $0.isShown && $0.windowNumber == windowNumber }) else { return false }
        let command = NSEvent.ModifierFlags.command.rawValue
        let yes = modifiers == 0 && (keyCode == 36 || keyCode == 76)
        let no = (modifiers == 0 && keyCode == 53) || (modifiers == command && keyCode == 47)
        guard yes || no else { return false }
        if repeated {
            return true
        }
        if questionTooFresh {
            Log.write("question: key \(keyCode) came too early, ignored")
        } else {
            answeredKey = keyCode
            answerQuestion(yes, by: yes ? "Return" : "Escape")
        }
        return true
    }

    /// Quick Settings by controller: up and down walk the rows (the frame rate first), left,
    /// right and accept change the row's value, back goes to the bar again.
    private func quickStep(_ step: PadStep, row: Int) {
        guard let shell, quickPanel.isShown else {
            state.padQuickRow = nil
            return
        }
        let rows = QuickSettingsView.rows(quickModel)
        switch step {
        case .up: state.padQuickRow = max(row - 1, 0)
        case .down: state.padQuickRow = min(row + 1, rows.count)
        case .back: hideQuickSettings()
        case .left, .right, .accept:
            guard row > 0 else {
                let uncapped = shell.session.state.uncapped
                SessionBridge.setUncapped(step == .accept ? !uncapped : step == .right)
                return
            }
            guard rows.indices.contains(row - 1) else { return }
            quickModel.padChange(rows[row - 1], step)
        case .rest, .lost:
            break
        }
    }

    // MARK: HUD (performance, shader activity, notices)

    /// Shows the HUD pieces that have something to show now and releases the others.
    func updateHUD() {
        guard let window, let shell else { return }
        let running = !state.loading && shell.session.state.phase == .running
        var changed = false
        func set<Content: View>(_ panel: OverlayPanel, shown: Bool, _ content: @autoclosure () -> Content) {
            if shown && !panel.isShown {
                panel.show(over: window, content())
                changed = true
            } else if !shown && panel.isShown {
                panel.hide()
                changed = true
            }
        }
        set(performancePanel, shown: hud.performance != .off && hud.hasStats && running,
            PerformanceHUD(hud: hud))
        set(shaderPanel, shown: hud.shaders != .off && hud.shaderShown && !state.loading,
            ShaderHUD(hud: hud))
        set(noticePanel, shown: hud.notices && state.notices.contains { $0.kind != .gameBarHint },
            NoticeView(state: state, hud: hud))
        set(hintPanel, shown: hud.notices && state.notices.contains { $0.kind == .gameBarHint },
            NoticeView(state: state, hud: hud, hintOnly: true))
        if changed {
            // Summoned chrome stays above a HUD piece that appeared after it.
            for panel in [barPanel, quickPanel, bannerPanel, questionPanel] {
                if let child = panel.panel {
                    window.removeChildWindow(child)
                    window.addChildWindow(child, ordered: .above)
                }
            }
        }
        // SwiftUI lays the content out on the next pass: size and stack the panels afterwards.
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
        }
    }

    /// eg_shell_stats: the app's 500 ms tick, sent only while the game runs and the performance
    /// piece is on.
    func stats(fps: Double, frameMs: Double, speed: Double) {
        guard window != nil, hud.performance != .off, !state.loading,
              shell?.session.state.phase == .running else { return }
        let first = !hud.hasStats
        hud.stats(fps: fps, frameMs: frameMs, speed: speed)
        if first {
            updateHUD()
        } else {
            refitHUD()
        }
    }

    /// After a value changed: a piece whose content grew or shrank (a third digit) is placed
    /// again, with the pieces stacked on it. Nothing happens while the sizes hold.
    private func refitHUD() {
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                guard let game = Shell.shared?.game else { return }
                if [game.performancePanel, game.shaderPanel, game.noticePanel].contains(where: \.needsFit) {
                    game.placePanels()
                }
            }
        }
    }

    private func teachGameBarChord() {
        guard window != nil, hud.notices, let controller = GCController.current ?? GCController.controllers().first,
              let chord = SettingsBridge.hotkeys().first(where: { $0.group == "Main Window" && $0.name == "Game Bar" })?
                  .controller else { return }
        let pad = controller.extendedGamepad
        if let hint = state.gameBarHint(chord, left: pad?.leftThumbstickButton?.sfSymbolsName,
                                       right: pad?.rightThumbstickButton?.sfSymbolsName) {
            notice(hint, seconds: 7)
        }
    }

    /// A controller that held a seat went away (eg_shell_seat_lost; its buttons were let go). The
    /// pause on a lost controller (General > Background) is its notice; without it a toast says so.
    func seatLost(player: Int, name: String) {
        guard window != nil else { return }
        if pauseForLostSeat(player: player, name: name) { return }
        let seat = player == 8 ? "Handheld" : "Player \(player + 1)"
        notice(.controller, "\(name.isEmpty ? "A controller" : name) disconnected · \(seat)",
               "gamecontroller", seconds: 6)
    }

    func notice(_ kind: GameState.Notice.Kind, _ text: String, _ symbol: String, path: String = "",
                seconds: TimeInterval = 4) {
        notice(GameState.Notice(kind: kind, text: text, symbol: symbol, path: path), seconds: seconds)
    }

    private func notice(_ item: GameState.Notice, seconds: TimeInterval) {
        guard window != nil, hud.notices else { return }
        state.post(item)
        updateHUD()
        // One wake-up per notice (by its id: a stale one finds nothing to remove).
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
            MainActor.assumeIsolated { Shell.shared?.game.removeNotice(item.id) }
        }
    }

    func removeNotice(_ id: UUID) {
        state.notices.removeAll { $0.id == id }
        updateHUD()
    }

    /// The shader piece stays this long after the last shader is built (one piece per burst, not
    /// one flash per shader).
    static let shaderLinger: TimeInterval = 2.5

    /// Counts the times the shader count reached zero: a linger wake-up only hides the piece if
    /// no later burst (or game) came after the one it was set for.
    private var shaderBurst = 0

    func shadersBuilding(_ count: Int) {
        hud.shaders(building: count)
        guard window != nil else { return }
        if count > 0 {
            if !hud.shaderShown {
                hud.shaderShown = true
                updateHUD()
            } else {
                refitHUD()
            }
        } else if hud.shaderShown {
            // "Shaders ready" is narrower than the count it replaces.
            refitHUD()
            shaderBurst += 1
            let burst = shaderBurst
            DispatchQueue.main.asyncAfter(deadline: .now() + Self.shaderLinger) {
                MainActor.assumeIsolated {
                    guard let game = Shell.shared?.game, game.shaderBurst == burst,
                          game.hud.shaderCount == 0, game.hud.shaderShown else { return }
                    game.hud.shaderShown = false
                    game.updateHUD()
                }
            }
        }
    }

    /// Game bar "Use as Cover": the running game's picture becomes its cover.
    func coverCaptured(_ path: String) {
        let id = String(format: "%016llX", shell?.session.state.programId ?? 0)
        guard !path.isEmpty,
              let game = shell?.library.games.first(where: { $0.programId.uppercased() == id })
        else {
            if !path.isEmpty { try? FileManager.default.removeItem(atPath: path) }
            notice(.screenshot, "No frame available for cover", "exclamationmark.triangle.fill", seconds: 3)
            return
        }
        Covers.set(game, from: URL(fileURLWithPath: path)) { [weak self] ok in
            try? FileManager.default.removeItem(atPath: path)
            self?.notice(.screenshot, ok ? "Cover updated for \(game.displayTitle)" : "Could not save cover",
                         ok ? "photo.fill" : "exclamationmark.triangle.fill", seconds: 4)
        }
    }

    func screenshotSaved(_ path: String) {
        guard !path.isEmpty else {
            notice(.screenshot, "Could not save screenshot", "exclamationmark.triangle.fill", seconds: 5)
            return
        }
        notice(.screenshot, "Screenshot saved — click to view", "camera.fill", path: path,
               seconds: 5)
    }

    // MARK: fatal guest error (core notification)

    func guestError(_ text: String) {
        guard let window, let shell else { return }
        state.guestErrorCount += 1
        state.guestError = text
        Log.write("guest error: \(text)")
        if !bannerPanel.isShown {
            bannerPanel.show(over: window, GuestErrorBanner(shell: shell, state: state))
        }
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.game.placePanels() }
        }
    }

    func dismissGuestError() {
        bannerPanel.hide()
        state.guestError = ""
        state.guestErrorCount = 0
    }

    // MARK: closing sheet (stop under way; Force Stop after 5 s)

    var closingSheetShown: Bool { closingSheet != nil }
    /// The closing sheet offers Force Stop and has the keyboard: a controller's accept takes it
    /// (Shell.padPlace), so a stop that hangs is not the pointer's alone.
    var forceStopHasKeyboard: Bool {
        state.stopSlow && closingSheet != nil && NSApp.keyWindow === closingSheet
    }
    var closingSheetNumber: Int { closingSheet?.windowNumber ?? 0 }

    func beginClosingSheet() {
        guard let window, let shell, closingSheet == nil else { return }
        hideQuickSettings()
        hideBar(force: true)
        state.stopSlow = false
        let sheet = NSWindow(contentViewController: NSHostingController(
            rootView: ClosingView(state: state, title: shell.session.title)))
        sheet.styleMask = [.titled]
        closingSheet = sheet
        window.beginSheet(sheet)
        // 5 s after the stop began (the sheet itself waits 1 s).
        slowStopTimer = Timer.scheduledTimer(withTimeInterval: 4, repeats: false) { _ in
            MainActor.assumeIsolated {
                Shell.shared?.game.state.stopSlow = true
                Log.write("closing sheet: Force Stop offered")
            }
        }
        Log.write("closing sheet shown")
    }

    func endClosingSheet() {
        slowStopTimer?.invalidate()
        slowStopTimer = nil
        if let sheet = closingSheet {
            sheet.sheetParent?.endSheet(sheet)
            sheet.orderOut(nil)
            closingSheet = nil
            Log.write("closing sheet ended")
        }
        state.stopSlow = false
    }

    func forceStop() {
        Log.write("Force Stop")
        SessionBridge.forceStop()
    }

    // MARK: test support (UIScript mark)

    /// "name:window-number" of every shown piece, for screenshots of off-Space windows.
    var shownPieces: String {
        var pieces = panels.filter(\.isShown).map { "\($0.name.replacingOccurrences(of: " ", with: "_")):\($0.windowNumber)" }
        if closingSheetShown {
            pieces.append("closing:\(closingSheetNumber)")
        }
        return pieces.joined(separator: ",")
    }

    /// Writes <dir>/<mark>-<piece>.png for every shown panel.
    func snapshot(into dir: URL, mark: String) {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for panel in panels where panel.isShown {
            let name = panel.name.replacingOccurrences(of: " ", with: "_")
            try? panel.snapshotPNG()?.write(to: dir.appendingPathComponent("\(mark)-\(name).png"))
        }
    }

    var shownFrames: String {
        var frames = panels.filter(\.isShown).map {
            let f = $0.frame
            return "\($0.windowNumber)=\(Int(f.minX)),\(Int(f.minY)),\(Int(f.width)),\(Int(f.height))"
        }
        if let f = window?.frame {
            frames.insert("game=\(Int(f.minX)),\(Int(f.minY)),\(Int(f.width)),\(Int(f.height))", at: 0)
        }
        return frames.joined(separator: " ")
    }
}
