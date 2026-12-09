// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings > Shortcuts: controller hotkeys. A hotkey is a set of buttons held together on
// player 1's controller ("Home + Plus"). To set one, the buttons are held and let go; what was
// held together is the hotkey. Saved at once; the earlier one comes back with Undo.

import AppKit
import SwiftUI

@MainActor @Observable
final class HotkeyCapture {
    /// The hotkey waiting for buttons.
    private(set) var name: String?
    /// What is held so far (grows while buttons are added).
    private(set) var chord = ""
    /// The change made last: the hotkey and what it was before.
    private(set) var last: (name: String, before: String)?

    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var monitor: Any?
    @ObservationIgnored private var started = Date()
    /// Buttons held when the recording began (the controller's A that started it) are not part of
    /// the chord: it starts once all are up.
    @ObservationIgnored private var awaitRelease = false

    func begin(_ hotkey: String) {
        cancel()
        name = hotkey
        chord = ""
        started = Date()
        awaitRelease = true
        // The buttons pressed for the recording must not also act.
        InputBridge.suspendHotkeys(true)
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.keyCode == 53 else { return event }
            MainActor.assumeIsolated { self?.cancel() }
            return nil
        }
        let timer = Timer(timeInterval: 0.03, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.poll() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    private func poll() {
        let held = InputBridge.heldChord()
        if awaitRelease {
            awaitRelease = !held.isEmpty
            if !awaitRelease {
                // The time to hold the chord starts now.
                started = Date()
            } else if Date().timeIntervalSince(started) > 8 {
                cancel()
            }
            return
        }
        if !held.isEmpty {
            // More buttons than before: the chord grows. Fewer: they are being let go.
            if held.split(separator: "+").count >= chord.split(separator: "+").count {
                chord = held
            }
        } else if !chord.isEmpty {
            commit()
        } else if Date().timeIntervalSince(started) > 8 {
            cancel()
        }
    }

    private func commit() {
        guard let name else { return }
        let value = chord
        stop()
        set(name, value)
    }

    func set(_ hotkey: String, _ value: String, before: String? = nil) {
        let earlier = before ?? SettingsBridge.hotkeys().first { $0.group == "Main Window" && $0.name == hotkey }?.controller ?? ""
        guard earlier != value else { return }
        SettingsBridge.setControllerHotkey(hotkey, value)
        last = (hotkey, earlier)
    }

    func undo() {
        guard let last else { return }
        SettingsBridge.setControllerHotkey(last.name, last.before)
        self.last = nil
    }

    func cancel() {
        stop()
    }

    private func stop() {
        if name != nil {
            InputBridge.suspendHotkeys(false)
        }
        timer?.invalidate()
        timer = nil
        if let monitor {
            NSEvent.removeMonitor(monitor)
            self.monitor = nil
        }
        name = nil
        chord = ""
    }
}

struct ControllerHotkeysSection: View {
    let model: SettingsModel
    let capture: HotkeyCapture

    /// What a controller hotkey can do, by its stored name, and what the app calls it. (The
    /// stored names are the config file's; hotkeys of things the app no longer has are not
    /// listed. "Game Bar" has its own row above.)
    static let names: [String: String] = [
        "Continue/Pause Emulation": "Pause or Resume",
        "Stop Emulation": "Stop",
        "Restart Emulation": "Restart",
        "Capture Screenshot": "Screenshot",
        "Fullscreen": "Full Screen",
        "Audio Mute/Unmute": "Mute",
        "Audio Volume Down": "Volume Down",
        "Audio Volume Up": "Volume Up",
        "Toggle Framerate Limit": "Uncapped Frame Rate",
        "Toggle Turbo Speed": "Turbo Speed",
        "Toggle Slow Speed": "Slow Speed",
        "Change Docked Mode": "Docked or Handheld",
        "Change Adapting Filter": "Next Scaling Filter",
        "Change GPU Mode": "Next GPU Accuracy",
        "Toggle Mouse Panning": "Mouse as Right Stick",
        "Load/Remove Amiibo": "Load or Remove amiibo",
        "Exit Glantine": "Quit \(Brand.name)",
    ]

    var body: some View {
        let all = model.hotkeys.filter { $0.group == "Main Window" && Self.names[$0.name] != nil }
            .sorted { Self.title($0.name).localizedStandardCompare(Self.title($1.name)) == .orderedAscending }
        let set = all.filter { !$0.controller.isEmpty || capture.name == $0.name }
        let unset = all.filter { $0.controller.isEmpty && capture.name != $0.name }
        let chorded = model.hotkeys.filter {
            $0.group == "Main Window" && !$0.controller.isEmpty && (Self.names[$0.name] != nil || $0.name == "Game Bar")
        }
        ForEach(Array(set.enumerated()), id: \.element.id) { index, hotkey in
            let waiting = capture.name == hotkey.name
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(Self.title(hotkey.name)).font(.system(size: 13))
                    if !waiting, let clash = Self.clash(hotkey, among: chorded) {
                        Label(clash, systemImage: "exclamationmark.triangle.fill")
                            .font(.system(size: 11)).foregroundStyle(.orange)
                    }
                }
                Spacer(minLength: 12)
                if waiting {
                    Text(capture.chord.isEmpty ? "Hold the buttons, then let go…" : Self.pretty(capture.chord))
                        .font(.system(size: 12, weight: .medium, design: .rounded))
                        .foregroundStyle(Theme.accent)
                    Button("Cancel") { capture.cancel() }.keyboardShortcut(.cancelAction)
                } else {
                    HotkeyCap(text: Self.pretty(hotkey.controller))
                    Button("Change") { capture.begin(hotkey.name) }
                        .accessibilityLabel("Change the buttons for \(Self.title(hotkey.name))")
                    Button {
                        capture.set(hotkey.name, "", before: hotkey.controller)
                        model.reload()
                    } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.tertiary) }
                        .buttonStyle(.plain)
                        .help("Remove this hotkey's buttons")
                        .accessibilityLabel("Remove the buttons for \(Self.title(hotkey.name))")
                }
            }
            .padAction(model, "hotkey.\(hotkey.name)", order: 100 + index,
                       title: "Change the buttons for \(Self.title(hotkey.name))", enabled: capture.name == nil) {
                capture.begin(hotkey.name)
            }
        }
        HStack(spacing: 12) {
            Text(capture.last != nil ? "Changed \u{201C}\(Self.title(capture.last?.name ?? ""))\u{201D}."
                                     : "Hold the buttons together on player 1's controller.")
                .font(.system(size: 12)).foregroundStyle(.secondary)
            Spacer(minLength: 12)
            if capture.last != nil {
                Button("Undo") {
                    capture.undo()
                    model.reload()
                }
                .padAction(model, "hotkey.undo", order: 900, title: "Undo the last change") {
                    capture.undo()
                    model.reload()
                }
            }
            Menu("Add a Hotkey") {
                ForEach(unset) { hotkey in
                    Button(Self.title(hotkey.name)) { capture.begin(hotkey.name) }
                }
            }
            .fixedSize()
            .disabled(unset.isEmpty)
        }
        // A finished or cancelled capture: the rows show what is stored now.
        .onChange(of: capture.name) { _, _ in model.reload() }
    }

    static func title(_ name: String) -> String { names[name] ?? name }

    /// Another hotkey with the same buttons, or buttons that contain these or are contained in
    /// them: holding the larger chord fires both.
    static func clash(_ hotkey: ControllerHotkey, among all: [ControllerHotkey]) -> String? {
        let mine = Set(hotkey.controller.split(separator: "+"))
        guard !mine.isEmpty else { return nil }
        for other in all where other.name != hotkey.name {
            let theirs = Set(other.controller.split(separator: "+"))
            let name = "\u{201C}\(title(other.name))\u{201D}"
            if theirs == mine { return "Same buttons as \(name)" }
            if theirs.isSubset(of: mine) || mine.isSubset(of: theirs) { return "Overlaps \(name): both can fire" }
        }
        return nil
    }

    static func pretty(_ chord: String) -> String {
        chord.split(separator: "+").map { part in
            switch part {
            case "Dpad_Left": "D-pad Left"
            case "Dpad_Right": "D-pad Right"
            case "Dpad_Up": "D-pad Up"
            case "Dpad_Down": "D-pad Down"
            case "Left_Stick": "Left Stick"
            case "Right_Stick": "Right Stick"
            case "Screenshot": "Capture"
            default: String(part)
            }
        }.joined(separator: " + ")
    }
}

struct HotkeyCap: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.system(size: 11.5, weight: .medium, design: .rounded))
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(RoundedRectangle(cornerRadius: 5, style: .continuous).fill(Color.primary.opacity(0.08)))
            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 1))
    }
}
