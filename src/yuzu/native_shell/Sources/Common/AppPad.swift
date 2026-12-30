// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A controller steers the app's own windows while no game runs, so a player on the couch never
// needs the pointer to start a game, and never ends up somewhere a button took them without a
// button that leads back:
//   Library          the direction pad or the left stick moves the selection, A plays, B steps
//                    back, X shows the details, Y marks a favourite, Menu opens Settings.
//   Settings         up and down walk the panes; right or A goes into the pane, where up and down
//                    walk its rows and left, right and A change one; B goes back to the panes and
//                    then closes the window, Menu closes it from anywhere, X shows the other
//                    console's settings, L and R go to the pane before or after. In the Input
//                    pane, where buttons are pressed to try the controller, only the directions
//                    (panes) and Menu (close) steer.
//   Everywhere       a held direction repeats after 0.4 s, 12 steps a second; the right stick
//                    scrolls what is in the middle of the window.
//   A game's sheet   the same rows; B or Menu is Done.
//   "Who is playing?" (before a game starts, when Settings > Users asks): up and down mark a
//                    user, A starts the game as that user, B cancels.
//   Another sheet    (start failed, a notice, a question, a file panel): B leaves it the way
//                    Escape would.
//   "Add your keys"  (shown in the Library's place when a game needs them): B is Not Now.
//   "MacGlantine is still opening": A stops waiting, B goes on.
//   A stop that hangs: once the closing sheet offers Force Stop, A takes it.
//   A paused game    (its card led to Settings or the Library): Settings as above, with B and
//                    Menu leading back to the game; in the Library only B, back to the game.
//   Welcome flow     A goes on (the step's Continue or Not Now), B goes back; the controller
//                    step goes on once its player 1 answered.
//   Customize Buttons up and down walk the players; A gives the controller that pressed it to
//                    the player shown; B or Menu is Done.
// A is the controller's lower face button and B its right one, as in the game bar. Hints draw the
// buttons of the controller that pressed last (AppPad.operating).
//
// Event-driven: the controllers' own change handlers; timers only while a direction is held
// (repeat) or the right stick is pushed (scroll). The handlers
// exist only while Shell.padPlace names a place: the app is active, one of those windows has the
// keyboard, and no game runs, starts or stops. Everything that can change that calls sync()
// (window and app notifications, the observed state, the shell at a game start), and every
// handler asks again before it acts. While a game runs its input belongs to the emulator alone.
// (The emulator's SDL asks macOS for controller events in the background too, so being in
// another app does not stop them by itself: the check does.)
//
// A press acts in one place only: when the place changes (a window or a sheet took over), no
// button counts until all of them were up once.

import AppKit
import GameController
import Observation

/// Where the controller is while no game runs.
enum PadPlace: Equatable {
    case library, setup, settings, gameSettings, whoPlays, failure, sheet, closing
    /// "MacGlantine is still opening".
    case next
    /// The Library in front of a paused game: back returns to the game.
    case pausedGame
    /// The welcome flow of a fresh install.
    case welcome
    /// Customize Buttons (the Controllers sheet on Settings).
    case controllers
    /// A game's Save History sheet on the Library.
    case history
    /// The Move-in card: the welcome step, or the sheet from Settings > Overview.
    case moveIn
}

@MainActor
final class AppPad {
    private enum Button {
        case a, b, x, y, menu, l, r
    }

    /// The controller that steered last: hints draw its buttons (PadKey).
    private(set) static weak var operating: GCController?

    private var armed = false
    private var connections: [NSObjectProtocol] = []
    private var watchers: [NSObjectProtocol] = []
    /// The place the last press or step was for.
    private var place: PadPlace?
    /// The place changed while a button was down: nothing counts until all are up.
    private var awaitRelease = false
    /// The direction each stick or pad holds now (-1, 0 or 1 per axis), by element: one step per
    /// push, and one source letting go does not release another.
    private var held: [ObjectIdentifier: (x: Int, y: Int)] = [:]
    /// Repeats the step of a held direction (0.4 s, then 12 a second).
    private var repeatTimer: Timer?
    /// The right stick's push (0 at rest) and the timer that scrolls while it is pushed.
    private var scrollPush: Float = 0
    private var scrollTimer: Timer?

    /// Once, at app start: follows everything that decides whose turn the controller is.
    func start() {
        let center = NotificationCenter.default
        for name in [NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification,
                     NSWindow.willBeginSheetNotification, NSWindow.didEndSheetNotification,
                     NSApplication.didBecomeActiveNotification, NSApplication.didResignActiveNotification] {
            watchers.append(center.addObserver(forName: name, object: nil, queue: .main) { _ in
                // After the event has settled (a sheet is still attached while it ends).
                DispatchQueue.main.async { MainActor.assumeIsolated { Shell.shared?.pad.sync() } }
            })
        }
        watch()
    }

    /// The observed part of the decision (session, the app's own work, welcome flow, launch).
    private func watch() {
        withObservationTracking {
            _ = Shell.shared?.padPlace
        } onChange: {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let pad = Shell.shared?.pad else { return }
                    pad.sync()
                    pad.watch()
                }
            }
        }
    }

    /// Arms or disarms to match the state now, and notes a change of place.
    func sync() {
        let next = Shell.shared?.padPlace
        if next != nil && !armed {
            arm()
        } else if next == nil && armed {
            disarm()
        }
        enter(next)
    }

    /// The controller is somewhere else than at its last press: a button that is down now
    /// belongs to the place before.
    private func enter(_ next: PadPlace?) {
        guard next != place else { return }
        stopRepeat()
        place = next
        awaitRelease = next != nil && anyButtonDown
    }

    private var pads: [GCExtendedGamepad] { GCController.controllers().compactMap(\.extendedGamepad) }

    private func buttons(_ pad: GCExtendedGamepad) -> [(Button, GCControllerButtonInput)] {
        [(.a, pad.buttonA), (.b, pad.buttonB), (.x, pad.buttonX), (.y, pad.buttonY), (.menu, pad.buttonMenu),
         (.l, pad.leftShoulder), (.r, pad.rightShoulder)]
    }

    private var anyButtonDown: Bool {
        pads.contains { pad in buttons(pad).contains { $0.1.isPressed } }
    }

    private func arm() {
        armed = true
        held.removeAll()
        GCController.controllers().forEach(attach)
        let center = NotificationCenter.default
        connections.append(center.addObserver(forName: .GCControllerDidConnect, object: nil, queue: .main) { _ in
            // A controller arrived: if it is still the app's turn, every connected one gets the
            // handlers (setting them again on the others changes nothing).
            MainActor.assumeIsolated {
                guard let shell = Shell.shared, shell.pad.armed, shell.padPlace != nil else { return }
                GCController.controllers().forEach(shell.pad.attach)
            }
        })
        connections.append(center.addObserver(forName: .GCControllerDidDisconnect, object: nil, queue: .main) { _ in
            // A button, direction or stick that went away with its controller is not held any more.
            MainActor.assumeIsolated {
                guard let pad = Shell.shared?.pad else { return }
                pad.held.removeAll()
                pad.stopRepeat()
                pad.stopScroll()
                if pad.awaitRelease { pad.awaitRelease = pad.anyButtonDown }
            }
        })
    }

    private func disarm() {
        armed = false
        connections.forEach(NotificationCenter.default.removeObserver)
        connections.removeAll()
        held.removeAll()
        stopRepeat()
        stopScroll()
        for pad in pads {
            pad.dpad.valueChangedHandler = nil
            pad.leftThumbstick.valueChangedHandler = nil
            pad.rightThumbstick.valueChangedHandler = nil
            buttons(pad).forEach { $0.1.pressedChangedHandler = nil }
        }
    }

    private func attach(_ controller: GCController) {
        guard let pad = controller.extendedGamepad else { return }
        let direction: GCControllerDirectionPadValueChangedHandler = { [weak controller] element, x, y in
            let source = ObjectIdentifier(element)
            MainActor.assumeIsolated {
                if x != 0 || y != 0 { AppPad.operating = controller }
                Shell.shared?.pad.direction(source, x, y)
            }
        }
        for element in [pad.dpad, pad.leftThumbstick] {
            // Where it points already (a stick still held over from the game) is not a push.
            held[ObjectIdentifier(element)] = Self.pointing(element.xAxis.value, element.yAxis.value, was: (0, 0))
            element.valueChangedHandler = direction
        }
        for (button, input) in buttons(pad) {
            input.pressedChangedHandler = { [weak controller] _, _, pressed in
                MainActor.assumeIsolated {
                    if pressed { AppPad.operating = controller }
                    Shell.shared?.pad.changed(button, pressed)
                }
            }
        }
        pad.rightThumbstick.valueChangedHandler = { _, _, y in
            MainActor.assumeIsolated { Shell.shared?.pad.scroll(y) }
        }
    }

    // MARK: presses

    /// A press as from a controller, for a script or a test: the same way from here on.
    func press(_ name: String) -> Bool {
        let named: [String: Button] = ["a": .a, "b": .b]
        guard armed, let button = named[name] else { return false }
        changed(button, true)
        changed(button, false)
        return true
    }

    private func changed(_ button: Button, _ pressed: Bool) {
        // Whose turn it is, asked at the moment of the press.
        guard let shell = Shell.shared, let now = shell.padPlace else { return }
        enter(now)
        if awaitRelease {
            awaitRelease = anyButtonDown
            return
        }
        guard pressed, !Self.recording(shell, now) else { return }
        switch now {
        case .library: library(button, shell)
        case .settings: settings(button, shell)
        case .gameSettings:
            guard let model = shell.gameSettingsModel else { return }
            switch button {
            case .a: model.padStep(.accept, rows: GameSettingsSheet.padRows(model))
            case .b, .menu: shell.endGameSettings()
            case .x, .y, .l, .r: break
            }
        case .whoPlays:
            guard let model = shell.whoPlaysModel else { return }
            model.padShown = true
            switch button {
            case .a: model.accept()
            case .b: model.cancel()
            case .x, .y, .menu, .l, .r: break
            }
        case .failure:
            if button == .a || button == .b { shell.endFailureSheet() }
        case .sheet:
            if button == .b { shell.padCancelsSheet() }
        case .next:
            if button == .a || button == .b { shell.padAnswersNext(stop: button == .a) }
        case .setup:
            // Not Now (the files themselves are chosen with the pointer).
            if button == .b, let task = shell.library.setupTask(shell.setup.status) {
                shell.library.dismissSetup(task)
            }
        case .closing:
            if button == .a { shell.game.forceStop() }
        case .pausedGame:
            if button == .b { shell.game.bringToFront() }
        case .welcome:
            // On the controller step any button may be the one that makes the pad player 1.
            if button == .b, shell.library.welcomeStep == .controller, !shell.library.welcomePadReady { return }
            if button == .a || button == .b { shell.library.padWelcome(forward: button == .a) }
        case .controllers:
            switch button {
            case .a: shell.controllerSheets.model?.padUsePressed()
            case .b, .menu:
                shell.controllerSheets.end()
                shell.settingsChanged()
            case .x, .y, .l, .r: break
            }
        case .moveIn:
            let model = shell.moveIn
            let welcome = shell.library.welcomeStep == .moveIn
            model.padShown = true
            switch button {
            case .a: model.padAccept(shell, welcome: welcome)
            case .b, .menu:
                // Not Now in the welcome flow, Close for the sheet.
                if welcome { shell.library.padWelcome(forward: true) } else { shell.endMoveIn() }
            case .x, .y, .l, .r: break
            }
        case .history:
            guard let model = shell.historyModel else { return }
            switch button {
            case .a: _ = model.pad(.accept)
            case .b: if !model.pad(.back) { shell.endHistory() }
            case .y: _ = model.pad(.undo)
            case .menu: shell.endHistory()
            case .x, .l, .r: break
            }
        }
    }

    private func library(_ button: Button, _ shell: Shell) {
        let library = shell.library
        library.padShown = true
        switch button {
        case .a:
            if let game = Self.target(shell, orStage: true) { GameActions.play(shell, game) }
        case .b:
            if library.showInspector {
                library.showInspector = false
            } else {
                library.selection = nil
            }
        case .x:
            // The inspector shows the selected game, or the one on stage.
            if library.showInspector {
                library.showInspector = false
            } else if Self.target(shell, orStage: true) != nil {
                library.showInspector = true
            }
        case .y:
            if let game = Self.target(shell, orStage: false), game.hasProgramId {
                LibraryBridge.setFavorite(game, !game.favorite)
            }
        case .menu:
            shell.showSettings()
        case .l, .r:
            break
        }
    }

    private func settings(_ button: Button, _ shell: Shell) {
        guard let model = shell.settingsModel else { return }
        model.padShown = true
        if button == .l || button == .r {
            // The pane before or after, from the rows too (not while buttons are tried).
            guard !model.padIsTried else { return }
            model.padLeavesRows()
            model.padWalksPanes(button == .l ? -1 : 1, developer: shell.preferences.showDeveloperFeatures)
            return
        }
        guard !model.padIsTried || button == .menu else { return }
        let rows = model.padRows(developer: shell.preferences.showDeveloperFeatures)
        // On a row (or a button) of the page shown (not one a search or another pane left behind).
        let onRow = model.padRow.map { id in model.padIDs(rows).contains(id) } ?? false
        switch button {
        case .a:
            // On a pane: into its rows. On a row: change it.
            model.padStep(onRow ? .accept : .down, rows: rows)
        case .b:
            if onRow {
                model.padLeavesRows()
            } else {
                shell.padClosesSettings()
            }
        case .menu:
            shell.padClosesSettings()
        case .x:
            if model.runningConsole == nil {
                model.chosenConsole = model.console == .switch2 ? .switch1 : .switch2
            }
        case .y, .l, .r:
            break
        }
    }

    /// A binding or a hotkey chord is being recorded: its buttons and directions are its own (the
    /// sheet's or the pane's navigation would end the recording).
    private static func recording(_ shell: Shell, _ now: PadPlace) -> Bool {
        switch now {
        case .controllers: shell.controllerSheets.model?.capturing != nil
        case .settings: shell.hotkeyCapture.name != nil
        default: false
        }
    }

    /// The game a button acts on: the selected one if it is among the games shown, else (for
    /// Play in the showcase only) the game on stage. Never a game the user cannot see marked.
    private static func target(_ shell: Shell, orStage: Bool) -> LibraryGame? {
        let library = shell.library
        let shown = library.visibleGames
        if let selected = shown.first(where: { $0.id == library.selection }) { return selected }
        guard orStage, library.viewMode == .showcase else { return nil }
        return library.focusGame(among: shown, runningPath: shell.session.path)
    }

    // MARK: directions

    /// Where a stick or pad at (x, y) points, per axis: past 0.6 it points, under 0.35 it rests,
    /// in between it stays as it was. Never diagonally: the stronger axis wins.
    private static func pointing(_ x: Float, _ y: Float, was: (x: Int, y: Int)) -> (x: Int, y: Int) {
        func axis(_ value: Float, _ was: Int) -> Int {
            if abs(value) > 0.6 { return value > 0 ? 1 : -1 }
            return abs(value) < 0.35 ? 0 : was
        }
        var next = (x: axis(x, was.x), y: axis(y, was.y))
        if next.x != 0, next.y != 0 {
            if abs(x) >= abs(y) { next.y = 0 } else { next.x = 0 }
        }
        return next
    }

    /// A stick or pad moved: one step when it comes to point somewhere new.
    private func direction(_ source: ObjectIdentifier, _ x: Float, _ y: Float) {
        let before = held[source] ?? (0, 0)
        let next = Self.pointing(x, y, was: before)
        held[source] = next
        guard next != before else { return }
        stopRepeat()
        guard next != (0, 0), let shell = Shell.shared, let now = shell.padPlace, !Self.recording(shell, now) else { return }
        enter(now)
        let dx = next.x != before.x ? next.x : 0
        // Up on a controller is positive y; rows count downward.
        let dy = next.y != before.y ? -next.y : 0
        guard dx != 0 || dy != 0 else { return }
        if move(dx: dx, dy: dy, shell, now) {
            startRepeat(source, next, dx: dx, dy: dy)
        }
    }

    /// While the direction is held: the same step again after 0.4 s, then 12 a second.
    private func startRepeat(_ source: ObjectIdentifier, _ pointing: (x: Int, y: Int), dx: Int, dy: Int) {
        let first = Timer(timeInterval: 0.4, repeats: false) { _ in
            MainActor.assumeIsolated {
                guard let pad = Shell.shared?.pad else { return }
                let every = Timer(timeInterval: 1.0 / 12.0, repeats: true) { _ in
                    MainActor.assumeIsolated { Shell.shared?.pad.repeatStep(source, pointing, dx: dx, dy: dy) }
                }
                RunLoop.main.add(every, forMode: .common)
                pad.repeatTimer = every
                pad.repeatStep(source, pointing, dx: dx, dy: dy)
            }
        }
        RunLoop.main.add(first, forMode: .common)
        repeatTimer = first
    }

    private func repeatStep(_ source: ObjectIdentifier, _ pointing: (x: Int, y: Int), dx: Int, dy: Int) {
        // Still held, still the app's turn, still the same place.
        guard armed, let still = held[source], still == pointing, let shell = Shell.shared,
              let now = shell.padPlace, now == place, move(dx: dx, dy: dy, shell, now) else {
            stopRepeat()
            return
        }
    }

    private func stopRepeat() {
        repeatTimer?.invalidate()
        repeatTimer = nil
    }

    /// One step of a direction in the place the controller is. False: holding it does not
    /// repeat it (nothing to walk, or it went into a pane's rows).
    @discardableResult
    private func move(dx: Int, dy: Int, _ shell: Shell, _ now: PadPlace) -> Bool {
        let step: PadStep? = dy < 0 ? .up : dy > 0 ? .down : dx < 0 ? .left : dx > 0 ? .right : nil
        guard let step else { return false }
        switch now {
        case .library:
            shell.library.padShown = true
            shell.library.moveSelection(dx: dx, dy: dy)
        case .settings:
            guard let model = shell.settingsModel else { return false }
            let developer = shell.preferences.showDeveloperFeatures
            let rows = model.padRows(developer: developer)
            if let id = model.padRow, model.padIDs(rows).contains(id) {
                model.padStep(step, rows: rows)
                // Walking rows repeats; changing one only on a scale (a choice applies each value).
                if step == .left || step == .right {
                    if let row = rows.first(where: { $0.id == id }), case .slider = row.control { return true }
                    return false
                }
            } else if step == .up || step == .down {
                model.padWalksPanes(step == .up ? -1 : 1, developer: developer)
            } else if step == .right, model.padIsTried {
                // The Input pane's buttons are being tried: right opens Customize Buttons.
                shell.showControllers()
                return false
            } else if step == .right {
                model.padStep(.down, rows: rows)
                return false
            }
        case .gameSettings:
            guard let model = shell.gameSettingsModel else { return false }
            model.padStep(step, rows: GameSettingsSheet.padRows(model))
        case .whoPlays:
            guard dy != 0 else { return false }
            shell.whoPlaysModel?.move(dy)
        case .controllers:
            guard dy != 0, let model = shell.controllerSheets.model else { return false }
            model.padMove(dy)
        case .history:
            guard dx != 0, let model = shell.historyModel else { return false }
            _ = model.pad(dx < 0 ? .left : .right)
        case .moveIn:
            shell.moveIn.padShown = true
            shell.moveIn.padMove(dx: dx, dy: dy, shell, welcome: shell.library.welcomeStep == .moveIn)
        case .welcome:
            // The picture step's preset cards, left and right.
            return shell.library.padWelcomePreset(dx: dx)
        case .failure, .sheet, .next, .setup, .closing, .pausedGame:
            return false
        }
        return true
    }

    // MARK: the right stick scrolls

    private func scroll(_ y: Float) {
        scrollPush = abs(y) > 0.2 ? y : 0
        if scrollPush == 0 {
            stopScroll()
        } else if scrollTimer == nil {
            let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { _ in
                MainActor.assumeIsolated { Shell.shared?.pad.scrollTick() }
            }
            RunLoop.main.add(timer, forMode: .common)
            scrollTimer = timer
        }
    }

    /// Scrolls the scroll view in the middle of the key window (a pushed stick: up to about
    /// 900 points a second).
    private func scrollTick() {
        guard armed, scrollPush != 0, Shell.shared?.padPlace != nil, let window = NSApp.keyWindow,
              let content = window.contentView else {
            stopScroll()
            return
        }
        let middle = NSPoint(x: content.bounds.midX, y: content.bounds.midY)
        var view = content.hitTest(content.convert(middle, to: content.superview))
        while let current = view, !(current is NSScrollView) { view = current.superview }
        guard let scrollView = view as? NSScrollView, let document = scrollView.documentView else { return }
        let clip = scrollView.contentView
        // Pushed up: towards the top.
        let delta = CGFloat(scrollPush) * 15 * (clip.isFlipped ? -1 : 1)
        let limit = max(document.frame.height - clip.bounds.height, 0)
        var origin = clip.bounds.origin
        origin.y = min(max(origin.y + delta, 0), limit)
        guard origin != clip.bounds.origin else { return }
        clip.scroll(to: origin)
        scrollView.reflectScrolledClipView(clip)
    }

    private func stopScroll() {
        scrollPush = 0
        scrollTimer?.invalidate()
        scrollTimer = nil
    }
}
