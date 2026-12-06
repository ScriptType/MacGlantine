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
//                    console's settings. In the Input pane, where buttons are pressed to try the
//                    controller, only the directions (panes) and Menu (close) steer.
//   A game's sheet   the same rows; B or Menu is Done.
//   "Who is playing?" (before a game starts, when Settings > Users asks): up and down mark a
//                    user, A starts the game as that user, B cancels.
//   Another sheet    (start failed, a notice, a question, a file panel): B leaves it the way
//                    Escape would.
//   "Add your keys"  (shown in the Library's place when a game needs them): B is Not Now.
//   A stop that hangs: once the closing sheet offers Force Stop, A takes it.
//   A paused game    (its card led to Settings or the Library): Settings as above, with B and
//                    Menu leading back to the game; in the Library only B, back to the game.
// A is the controller's lower face button and B its right one, as in the game bar.
//
// Event-driven: the controllers' own change handlers, no timer and no polling. The handlers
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
    /// The Library in front of a paused game: back returns to the game.
    case pausedGame
}

@MainActor
final class AppPad {
    private enum Button {
        case a, b, x, y, menu
    }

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
        place = next
        awaitRelease = next != nil && anyButtonDown
    }

    private var pads: [GCExtendedGamepad] { GCController.controllers().compactMap(\.extendedGamepad) }

    private func buttons(_ pad: GCExtendedGamepad) -> [(Button, GCControllerButtonInput)] {
        [(.a, pad.buttonA), (.b, pad.buttonB), (.x, pad.buttonX), (.y, pad.buttonY), (.menu, pad.buttonMenu)]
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
            // A button that went away with its controller is not held any more.
            MainActor.assumeIsolated {
                guard let pad = Shell.shared?.pad, pad.awaitRelease else { return }
                pad.awaitRelease = pad.anyButtonDown
            }
        })
    }

    private func disarm() {
        armed = false
        connections.forEach(NotificationCenter.default.removeObserver)
        connections.removeAll()
        held.removeAll()
        for pad in pads {
            pad.dpad.valueChangedHandler = nil
            pad.leftThumbstick.valueChangedHandler = nil
            buttons(pad).forEach { $0.1.pressedChangedHandler = nil }
        }
    }

    private func attach(_ controller: GCController) {
        guard let pad = controller.extendedGamepad else { return }
        let direction: GCControllerDirectionPadValueChangedHandler = { element, x, y in
            let source = ObjectIdentifier(element)
            MainActor.assumeIsolated { Shell.shared?.pad.direction(source, x, y) }
        }
        for element in [pad.dpad, pad.leftThumbstick] {
            // Where it points already (a stick still held over from the game) is not a push.
            held[ObjectIdentifier(element)] = Self.pointing(element.xAxis.value, element.yAxis.value, was: (0, 0))
            element.valueChangedHandler = direction
        }
        for (button, input) in buttons(pad) {
            input.pressedChangedHandler = { _, _, pressed in
                MainActor.assumeIsolated { Shell.shared?.pad.changed(button, pressed) }
            }
        }
    }

    // MARK: presses

    private func changed(_ button: Button, _ pressed: Bool) {
        // Whose turn it is, asked at the moment of the press.
        guard let shell = Shell.shared, let now = shell.padPlace else { return }
        enter(now)
        if awaitRelease {
            awaitRelease = anyButtonDown
            return
        }
        guard pressed else { return }
        switch now {
        case .library: library(button, shell)
        case .settings: settings(button, shell)
        case .gameSettings:
            guard let model = shell.gameSettingsModel else { return }
            switch button {
            case .a: model.padStep(.accept, rows: GameSettingsSheet.padRows(model))
            case .b, .menu: shell.endGameSettings()
            case .x, .y: break
            }
        case .whoPlays:
            guard let model = shell.whoPlaysModel else { return }
            model.padShown = true
            switch button {
            case .a: model.accept()
            case .b: model.cancel()
            case .x, .y, .menu: break
            }
        case .failure:
            if button == .a || button == .b { shell.endFailureSheet() }
        case .sheet:
            if button == .b { shell.padCancelsSheet() }
        case .setup:
            // Not Now (the files themselves are chosen with the pointer).
            if button == .b, let task = shell.library.setupTask(shell.setup.status) {
                shell.library.dismissSetup(task)
            }
        case .closing:
            if button == .a { shell.game.forceStop() }
        case .pausedGame:
            if button == .b { shell.game.bringToFront() }
        }
    }

    private func library(_ button: Button, _ shell: Shell) {
        let library = shell.library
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
        }
    }

    private func settings(_ button: Button, _ shell: Shell) {
        guard let model = shell.settingsModel else { return }
        model.padShown = true
        guard !model.padIsTried || button == .menu else { return }
        let rows = model.padRows(developer: shell.preferences.showDeveloperFeatures)
        // On a row of the page shown (not one a search or another pane left behind).
        let onRow = model.padRow.map { id in rows.contains { $0.id == id } } ?? false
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
        case .y:
            break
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
        guard next != before, next != (0, 0), let shell = Shell.shared, let now = shell.padPlace else { return }
        enter(now)
        let dx = next.x != before.x ? next.x : 0
        // Up on a controller is positive y; rows count downward.
        let dy = next.y != before.y ? -next.y : 0
        let step: PadStep? = dy < 0 ? .up : dy > 0 ? .down : dx < 0 ? .left : dx > 0 ? .right : nil
        guard let step else { return }
        switch now {
        case .library:
            shell.library.moveSelection(dx: dx, dy: dy)
        case .settings:
            guard let model = shell.settingsModel else { return }
            let developer = shell.preferences.showDeveloperFeatures
            let rows = model.padRows(developer: developer)
            if let id = model.padRow, rows.contains(where: { $0.id == id }) {
                model.padStep(step, rows: rows)
            } else if step == .up || step == .down {
                model.padWalksPanes(step == .up ? -1 : 1, developer: developer)
            } else if step == .right, !model.padIsTried {
                model.padStep(.down, rows: rows)
            }
        case .gameSettings:
            guard let model = shell.gameSettingsModel else { return }
            model.padStep(step, rows: GameSettingsSheet.padRows(model))
        case .whoPlays:
            if dy != 0 { shell.whoPlaysModel?.move(dy) }
        case .failure, .sheet, .setup, .closing, .pausedGame:
            break
        }
    }
}
