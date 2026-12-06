// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The controllers macOS knows about, for the welcome flow's controller step and the test in
// Settings > Input: their names and which buttons are held right now. It only reads the
// controllers' state (no handlers are installed, the emulator's own input code is not touched).
//
// Its 10 Hz timer and its observers exist only while no game runs and one of the two places is
// actually on screen. That is decided from the windows' state (sync), not from view callbacks:
// a window that is closed or ordered out keeps its views, so their onDisappear cannot be relied
// on. A game start (Shell.sessionChanged) disarms it at once; each tick checks again.

import AppKit
import GameController
import Observation

@MainActor @Observable
final class ControllerWatch {
    struct Pad: Identifiable, Equatable {
        var id: ObjectIdentifier
        var name: String
        /// Names of the buttons held now ("Button A", "Left Trigger").
        var pressed: [String]
    }

    private(set) var pads: [Pad] = []
    /// Some button was pressed since the watch was armed (the "it works" mark).
    private(set) var sawInput = false
    /// The timer and observers exist.
    private(set) var armed = false

    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var observers: [NSObjectProtocol] = []

    /// Arms or disarms the watch to match what is on screen now. Called when a place that shows
    /// controllers appears or goes, when the session changes, and by every tick.
    func sync() {
        let wanted = Shell.shared?.controllersOnScreen ?? false
        if wanted && !armed {
            arm()
        } else if !wanted && armed {
            disarm()
        }
    }

    private func arm() {
        armed = true
        sawInput = false
        read()
        for name in [Notification.Name.GCControllerDidConnect, .GCControllerDidDisconnect] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { Shell.shared?.controllers.tick() }
            })
        }
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { _ in
            MainActor.assumeIsolated { Shell.shared?.controllers.tick() }
        }
    }

    private func disarm() {
        armed = false
        timer?.invalidate()
        timer = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
        if pads.contains(where: { !$0.pressed.isEmpty }) {
            pads = pads.map { Pad(id: $0.id, name: $0.name, pressed: []) }
        }
    }

    private func tick() {
        sync()
        if armed {
            read()
        }
    }

    private func read() {
        let next = GCController.controllers().map { controller in
            Pad(id: ObjectIdentifier(controller), name: controller.vendorName ?? "Controller",
                pressed: controller.physicalInputProfile.allButtons.filter(\.isPressed)
                    .map { $0.localizedName ?? "Button" }.sorted())
        }
        if next != pads {
            pads = next
        }
        if !sawInput, next.contains(where: { !$0.pressed.isEmpty }) {
            sawInput = true
        }
    }
}
