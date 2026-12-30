// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// "Customize Buttons" (Settings > Input, the Game menu, the welcome flow): the players, each
// one's controller type and device, and what every button, stick direction and motion input is
// mapped to. A sheet on the Settings window.
//
// The sheet is one editing turn of the bridge (eg_input_begin .. eg_input_end): the mapping
// changes on the live controllers as soon as an input is pressed, "Revert Changes" gives back
// the mapping the sheet opened with, Done keeps it. While it is open a running game reads
// neutral pads, so a button pressed to map it never reaches the game.

import AppKit
import GlantineBridge
import GameController
import SwiftUI

// MARK: - Bridge

struct InputOption: Decodable, Hashable {
    var value: String
    var label: String
}

struct InputButton: Decodable, Identifiable, Hashable {
    var id: Int
    var name: String
    var group: String
    var binding: String
    /// Where the bound input sits on the player's controller ("south", "l1", ...; "" = unknown).
    var element: String
}

struct InputStick: Decodable, Identifiable, Hashable {
    var id: Int
    var name: String
    /// A real stick is mapped (dead zone and range apply); else four buttons and a modifier.
    var axis: Bool
    var press: String
    var pressElement: String
    var modifier: String
    var deadzone: Int
    var range: Int
    var modifierScale: Int
    var up: String
    var down: String
    var left: String
    var right: String
}

struct InputMotion: Decodable, Identifiable, Hashable {
    var id: Int
    var name: String
    var binding: String
}

struct InputPlayer: Decodable, Identifiable, Hashable {
    var index: Int
    var name: String
    var connected: Bool
    var type: String
    var types: [InputOption]
    /// Token of the `InputState.devices` entry the mapping uses ("": none or several).
    var device: String
    var vibration: Bool
    var vibrationStrength: Int
    var buttons: [InputButton]
    var sticks: [InputStick]
    var motions: [InputMotion]
    var id: Int { index }
}

struct InputDevice: Decodable, Identifiable, Hashable {
    var index: Int
    /// The device's name for useDevice ("" for "any").
    var token: String
    var name: String
    /// "any", "keyboard" or "controller".
    var kind: String
    var id: Int { index }
}

struct InputState: Decodable, Equatable {
    var editing = false
    var players: [InputPlayer] = []
    var devices: [InputDevice] = []
}

enum InputBridge {
    static func begin() -> Bool { eg_input_begin() }
    static func end(keep: Bool) { eg_input_end(keep) }
    static func revert() { eg_input_revert() }
    static func state() -> InputState { Bridge.decode(InputState.self, eg_input_state_json()) ?? InputState() }
    static func setConnected(_ player: Int, _ on: Bool) { eg_input_set_connected(Int32(player), on) }
    static func setType(_ player: Int, _ value: String) { eg_input_set_type(Int32(player), value) }
    static func useDevice(_ player: Int, _ token: String) { eg_input_use_device(Int32(player), token) }
    /// The controller whose lower face button went down `secondsAgo` becomes the player's.
    static func usePressed(_ player: Int, secondsAgo: Double) -> Bool {
        eg_input_use_pressed(Int32(player), Int32((secondsAgo * 1000).rounded()))
    }
    static func clear(_ player: Int, _ target: String) { eg_input_clear(Int32(player), target) }
    static func setStickValue(_ player: Int, _ stick: Int, _ name: String, _ percent: Int) {
        eg_input_set_stick_value(Int32(player), Int32(stick), name, Int32(percent))
    }
    static func invertStick(_ player: Int, _ stick: Int, vertical: Bool) {
        eg_input_invert_stick(Int32(player), Int32(stick), vertical)
    }
    static func setVibration(_ player: Int, _ on: Bool, _ strength: Int) {
        eg_input_set_vibration(Int32(player), on, Int32(strength))
    }
    static func captureBegin(_ player: Int, _ target: String) -> Bool {
        eg_input_capture_begin(Int32(player), target)
    }
    /// 0 waiting, 1 mapped, 2 ended without an input.
    static func capturePoll() -> Int32 { eg_input_capture_poll() }
    static func captureKey(_ keyCode: UInt16, _ character: UInt16) { eg_input_capture_key(keyCode, character) }
    static func captureCancel() { eg_input_capture_cancel() }
    /// The controller buttons held right now, as a hotkey chord ("Home+Plus").
    static func heldChord() -> String { Bridge.take(eg_input_held_chord()) }
    static func suspendHotkeys(_ suspended: Bool) { eg_input_hotkeys_suspend(suspended) }
    /// The controller pressed a moment ago becomes player 1's: its name ("" none was pressed).
    static func claimPlayerOne() -> String { Bridge.take(eg_input_claim_player_one()) }
}

// MARK: - Model

@MainActor @Observable
final class ControllersModel {
    private(set) var state = InputState()
    var player = 0
    /// The target waiting for an input ("button:3", "stick:0:up", ...).
    private(set) var capturing: String?
    /// Something was changed since the sheet opened or the last revert.
    private(set) var changed = false
    /// The turn could not begin (the game bar or an applet has the controllers).
    private(set) var refused = false

    /// A controller steers the sheet: its hint line is shown.
    var padShown = false

    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var monitor: Any?

    var current: InputPlayer? { state.players.first { $0.index == player } }

    /// Up and down on a controller: the player before or after.
    func padMove(_ delta: Int) {
        padShown = true
        guard let index = state.players.firstIndex(where: { $0.index == player }),
              state.players.indices.contains(index + delta) else { return }
        stopCapture(cancel: true)
        player = state.players[index + delta].index
    }

    /// A on a controller: that controller becomes the shown player's (the driver has the press a
    /// moment after the shell does).
    func padUsePressed() {
        padShown = true
        let target = player
        // The press now, as the shell saw it: the driver finds the controller that made it (by
        // its time, not by which pad pressed last).
        let pressed = ProcessInfo.processInfo.systemUptime
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
            MainActor.assumeIsolated {
                guard let model = Shell.shared?.controllerSheets.model, model === self, !model.refused else { return }
                model.edit {
                    _ = InputBridge.usePressed(target, secondsAgo: ProcessInfo.processInfo.systemUptime - pressed)
                }
            }
        }
    }

    func begin() {
        refused = !InputBridge.begin()
        changed = false
        reload()
    }

    func finish() {
        stopCapture(cancel: true)
        if !refused {
            InputBridge.end(keep: true)
        }
    }

    func revert() {
        stopCapture(cancel: true)
        InputBridge.revert()
        changed = false
        reload()
    }

    func reload() {
        state = InputBridge.state()
    }

    func edit(_ change: () -> Void) {
        stopCapture(cancel: true)
        change()
        changed = true
        reload()
    }

    func capture(_ target: String) {
        if capturing == target {
            stopCapture(cancel: true)
            return
        }
        stopCapture(cancel: true)
        guard InputBridge.captureBegin(player, target) else { return }
        capturing = target
        // Keys go to the capture instead of the sheet; Escape gives up.
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { [weak self] event in
            let (code, flags) = (event.keyCode, event.modifierFlags)
            let text = event.type == .keyDown ? (event.charactersIgnoringModifiers ?? "") : ""
            let down = event.type == .keyDown
                || !flags.intersection([.shift, .control, .option, .command, .capsLock]).isEmpty
            MainActor.assumeIsolated {
                guard let self, self.capturing != nil else { return }
                if code == 53 {
                    self.stopCapture(cancel: true)
                } else if down {
                    InputBridge.captureKey(code, text.utf16.first ?? 0)
                }
            }
            return nil
        }
        let timer = Timer(timeInterval: 0.025, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.poll() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    private func poll() {
        switch InputBridge.capturePoll() {
        case Int32(EG_CAPTURE_WAITING):
            return
        case Int32(EG_CAPTURE_MAPPED):
            changed = true
            stopCapture(cancel: false)
            reload()
        default:
            stopCapture(cancel: false)
        }
    }

    func stopCapture(cancel: Bool) {
        timer?.invalidate()
        timer = nil
        if let monitor {
            NSEvent.removeMonitor(monitor)
            self.monitor = nil
        }
        if cancel, capturing != nil {
            InputBridge.captureCancel()
        }
        capturing = nil
    }
}

// MARK: - Sheet

struct ControllersSheet: View {
    let model: ControllersModel
    let gameRunning: Bool
    let done: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                GlyphTile("glyph.controller", side: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text("CONTROLLERS").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                    Text("Customize Buttons").font(.display(20))
                }
                Spacer()
                if gameRunning {
                    Label("Game input is paused while this is open", systemImage: "pause.circle")
                        .font(.system(size: 11.5)).foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)
            Rectangle().fill(Theme.hairline).frame(height: 1)
            if model.refused {
                VStack(spacing: 10) {
                    Image(systemName: "gamecontroller").font(.system(size: 30, weight: .light)).foregroundStyle(.tertiary)
                    Text("Controllers are currently in use by the game bar or an in-game dialog. Close that first, then try again.")
                        .font(.system(size: 13)).foregroundStyle(.secondary)
                        .multilineTextAlignment(.center).frame(maxWidth: 420)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                HStack(spacing: 0) {
                    PlayerList(model: model).frame(width: 190)
                    Rectangle().fill(Theme.hairline).frame(width: 1)
                    if let player = model.current {
                        PlayerPage(model: model, player: player)
                    }
                }
            }
            Rectangle().fill(Theme.hairline).frame(height: 1)
            HStack(spacing: 10) {
                Button("Revert Changes") { model.revert() }
                    .disabled(!model.changed)
                    .help("Restore the mappings from when you opened this window")
                Spacer()
                if model.capturing != nil {
                    Text("Press a key or controller button, or press Esc to cancel.")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                        .transition(.opacity)
                } else if model.padShown, let current = model.current {
                    PadHint(title: "", keys: [(.accept, "Use this controller for \(current.name)"),
                                              (.rows, "Player"), (.back, "Done")])
                        .transition(.opacity)
                }
                Button("Done") { done() }
                    .buttonStyle(ProminentButtonStyle(compact: true))
                    .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
            .animation(Motion.quick, value: model.capturing)
        }
        .frame(minWidth: 720, idealWidth: 860, maxWidth: .infinity, minHeight: 440, idealHeight: 660,
               maxHeight: .infinity)
        .surface()
        .tint(Theme.tint)
        // Escape first ends a waiting capture (the key monitor takes it); otherwise it closes.
        .onExitCommand { done() }
    }
}

private struct PlayerList: View {
    let model: ControllersModel

    var body: some View {
        ScrollView {
            VStack(spacing: 2) {
                ForEach(model.state.players) { player in
                    let chosen = player.index == model.player
                    Button {
                        model.stopCapture(cancel: true)
                        model.player = player.index
                    } label: {
                        HStack(spacing: 9) {
                            Image(systemName: player.connected ? "gamecontroller.fill" : "gamecontroller")
                                .font(.system(size: 13))
                                .foregroundStyle(player.connected ? Color.primary : Color.secondary.opacity(0.6))
                                .frame(width: 20)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(player.name).font(.system(size: 13, weight: chosen ? .semibold : .regular))
                                Text(summary(player)).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                            .fill(Color.primary.opacity(chosen ? 0.1 : 0)))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("\(player.name), \(summary(player))")
                    .accessibilityAddTraits(chosen ? .isSelected : [])
                }
            }
            .padding(10)
        }
    }

    private func summary(_ player: InputPlayer) -> String {
        guard player.connected else { return "Off" }
        let device = model.state.devices.first { !player.device.isEmpty && $0.token == player.device }
        return player.device.isEmpty ? "Mixed devices" : (device?.name ?? "On")
    }
}

private struct PlayerPage: View {
    let model: ControllersModel
    let player: InputPlayer

    var body: some View {
        let device = model.state.devices.first { !player.device.isEmpty && $0.token == player.device }
        SettingsPage {
            SettingsSection(player.name) {
                row("Connected", detail: player.index == 0
                    ? "Primary player used by most games."
                    : "Enable for additional players.") {
                    Toggle("Connected", isOn: Binding(
                        get: { player.connected },
                        set: { on in model.edit { InputBridge.setConnected(player.index, on) } }))
                        .labelsHidden().toggleStyle(.switch).controlSize(.small)
                }
                row("Controller", detail: "Controller style emulated for this player.") {
                    ValueMenu(options: player.types.map { ($0.value, $0.label) }, selection: player.type,
                              name: "Controller") { value in
                        model.edit { InputBridge.setType(player.index, value) }
                    }
                }
                row("Input device", detail: "Selecting a device maps all of its buttons automatically.") {
                    ValueMenu(options: model.state.devices.map { ($0.token, $0.index == 0 ? "Mixed or none" : $0.name) },
                              selection: player.device, name: "Input device") { token in
                        if !token.isEmpty {
                            model.edit { InputBridge.useDevice(player.index, token) }
                        }
                    }
                }
            }
            .padding(.top, 12)
            ForEach(groups, id: \.self) { group in
                SettingsSection(group) {
                    ForEach(player.buttons.filter { $0.group == group }) { button in
                        BindingRow(model: model, title: button.name, binding: button.binding,
                                   target: "button:\(button.id)", player: player.index,
                                   symbol: PadElement.symbol(button.element, device: device))
                    }
                }
            }
            ForEach(player.sticks) { stick in
                SettingsSection(stick.name) {
                    BindingRow(model: model, title: "Up", binding: stick.up, target: "stick:\(stick.id):up", player: player.index)
                    BindingRow(model: model, title: "Down", binding: stick.down, target: "stick:\(stick.id):down", player: player.index)
                    BindingRow(model: model, title: "Left", binding: stick.left, target: "stick:\(stick.id):left", player: player.index)
                    BindingRow(model: model, title: "Right", binding: stick.right, target: "stick:\(stick.id):right", player: player.index)
                    BindingRow(model: model, title: "Pressed in", binding: stick.press,
                               target: "button:\(stick.id == 0 ? 4 : 5)", player: player.index,
                               symbol: PadElement.symbol(stick.pressElement, device: device))
                    if stick.axis {
                        PercentRow(title: "Dead zone", detail: "How far the stick must move before input registers.",
                                   value: stick.deadzone, range: 0...50) { value in
                            model.edit { InputBridge.setStickValue(player.index, stick.id, "deadzone", value) }
                        }
                        PercentRow(title: "Range", detail: "How far the stick must move to reach full tilt.",
                                   value: stick.range, range: 25...150) { value in
                            model.edit { InputBridge.setStickValue(player.index, stick.id, "range", value) }
                        }
                        row("Direction", detail: "Invert an axis if the stick moves the opposite way.") {
                            Button("Flip Left/Right") { model.edit { InputBridge.invertStick(player.index, stick.id, vertical: false) } }
                            Button("Flip Up/Down") { model.edit { InputBridge.invertStick(player.index, stick.id, vertical: true) } }
                        }
                    } else {
                        BindingRow(model: model, title: "Walk (modifier)", binding: stick.modifier,
                                   target: "stick:\(stick.id):modifier", player: player.index)
                        PercentRow(title: "Walk speed", detail: "How far the stick tilts while holding the walk key.",
                                   value: stick.modifierScale, range: 5...100) { value in
                            model.edit { InputBridge.setStickValue(player.index, stick.id, "modifier_scale", value) }
                        }
                    }
                } footer: {
                    Text(stick.axis ? "To remap this stick, click any direction and move a stick."
                                    : "Mapped to keys. To switch to an analog stick, click a direction and move the stick.")
                }
            }
            SettingsSection("Motion and vibration") {
                ForEach(player.motions) { motion in
                    BindingRow(model: model, title: motion.name, binding: motion.binding,
                               target: "motion:\(motion.id)", player: player.index, prompt: "Shake the controller…")
                }
                row("Vibration", detail: "") {
                    Toggle("Vibration", isOn: Binding(
                        get: { player.vibration },
                        set: { on in model.edit { InputBridge.setVibration(player.index, on, player.vibrationStrength) } }))
                        .labelsHidden().toggleStyle(.switch).controlSize(.small)
                }
                if player.vibration {
                    PercentRow(title: "Vibration strength", detail: "", value: player.vibrationStrength, range: 1...150) { value in
                        model.edit { InputBridge.setVibration(player.index, true, value) }
                    }
                }
            }
        }
        .id(player.index)
    }

    private var groups: [String] {
        var seen: [String] = []
        for button in player.buttons where !seen.contains(button.group) {
            // The Joy-Con side buttons only exist on single Joy-Cons.
            if button.group == "Joy-Con side buttons", !["joycon_left", "joycon_right", "joycon_dual"].contains(player.type) {
                continue
            }
            seen.append(button.group)
        }
        return seen
    }

    private func row<Trailing: View>(_ title: String, detail: String,
                                     @ViewBuilder trailing: () -> Trailing) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13))
                if !detail.isEmpty {
                    Text(detail).font(.system(size: 11.5)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 12)
            trailing()
        }
    }
}

/// The symbol a connected controller itself uses for one of its inputs.
@MainActor
enum PadElement {
    /// nil: no controller of that device is known to macOS, or the place has no symbol.
    static func symbol(_ element: String, device: InputDevice?) -> String? {
        guard !element.isEmpty, let device, device.kind == "controller" else { return nil }
        let controllers = GCController.controllers()
        // The one controller there is, else the one whose name the device carries.
        let controller = controllers.count == 1 ? controllers.first : controllers.first {
            guard let name = $0.vendorName, !name.isEmpty else { return false }
            return device.name.localizedCaseInsensitiveContains(name) || name.localizedCaseInsensitiveContains(device.name)
        }
        guard let pad = controller?.extendedGamepad else { return nil }
        let input: GCControllerElement? = switch element {
        case "south": pad.buttonA
        case "east": pad.buttonB
        case "west": pad.buttonX
        case "north": pad.buttonY
        case "l1": pad.leftShoulder
        case "r1": pad.rightShoulder
        case "l2": pad.leftTrigger
        case "r2": pad.rightTrigger
        case "l3": pad.leftThumbstickButton
        case "r3": pad.rightThumbstickButton
        case "menu": pad.buttonMenu
        case "options": pad.buttonOptions
        case "home": pad.buttonHome
        case "up": pad.dpad.up
        case "down": pad.dpad.down
        case "left": pad.dpad.left
        case "right": pad.dpad.right
        default: nil
        }
        return input?.sfSymbolsName
    }
}

/// One mapping: its name and what it is mapped to. A click waits for the next input. Clear is
/// in the field while the pointer is over the row, in the context menu, and on the Delete key.
private struct BindingRow: View {
    let model: ControllersModel
    let title: String
    let binding: String
    let target: String
    let player: Int
    /// The controller's own symbol for the bound input (shown instead of the text name).
    var symbol: String?
    var prompt = "Press a key or button\u{2026}"

    private let hovered = State(initialValue: false)

    var body: some View {
        let waiting = model.capturing == target
        HStack(spacing: 12) {
            Text(title).font(.system(size: 13))
            Spacer(minLength: 12)
            Button {
                model.capture(target)
            } label: {
                Group {
                    if waiting {
                        Text(prompt)
                    } else if binding.isEmpty {
                        Text("Not set")
                    } else if let symbol {
                        Image(systemName: symbol).symbolVariant(.fill).symbolRenderingMode(.hierarchical)
                            .font(.system(size: 15))
                    } else {
                        Text(binding)
                    }
                }
                .font(.system(size: 12, weight: .medium, design: .rounded))
                .foregroundStyle(waiting ? AnyShapeStyle(Theme.accent)
                    : (binding.isEmpty ? AnyShapeStyle(.tertiary) : AnyShapeStyle(.primary)))
                .lineLimit(1)
                .padding(.horizontal, 26)
                .frame(width: 210, height: 24)
                .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .fill(Color.primary.opacity(waiting ? 0.14 : 0.08)))
                .overlay(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .strokeBorder(waiting ? Theme.accent.opacity(0.7) : Theme.hairline, lineWidth: 1))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(waiting ? "Waiting for an input. Esc cancels." : "Click, then press the key or button to use")
            .accessibilityLabel("\(title): \(binding.isEmpty ? "not set" : binding)")
            .accessibilityHint("Maps a new input")
            .onDeleteCommand { if !binding.isEmpty { model.edit { InputBridge.clear(player, target) } } }
            .animation(Motion.quick, value: waiting)
            .overlay(alignment: .trailing) {
                if hovered.wrappedValue, !binding.isEmpty, !waiting {
                    Button {
                        model.edit { InputBridge.clear(player, target) }
                    } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .padding(.trailing, 7)
                    .help("Clear this mapping")
                    .accessibilityLabel("Clear \(title)")
                    .transition(.opacity)
                }
            }
        }
        .contentShape(Rectangle())
        .onHover { hovered.wrappedValue = $0 }
        .contextMenu {
            Button("Map\u{2026}") { model.capture(target) }
            Button("Clear") { model.edit { InputBridge.clear(player, target) } }.disabled(binding.isEmpty)
        }
    }
}

/// A percentage with a slider; the value is sent when the slider is let go.
private struct PercentRow: View {
    let title: String
    let detail: String
    let value: Int
    let range: ClosedRange<Int>
    let change: (Int) -> Void

    /// The slider's value while it is dragged. (A stored State: the property-wrapper form needs a
    /// macro plugin this toolchain does not ship.)
    private let live = State<Double?>(initialValue: nil)

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13))
                if !detail.isEmpty {
                    Text(detail).font(.system(size: 11.5)).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 12)
            Slider(value: Binding(get: { live.wrappedValue ?? Double(value) }, set: { live.wrappedValue = $0 }),
                   in: Double(range.lowerBound)...Double(range.upperBound)) { editing in
                if !editing, let moved = live.wrappedValue {
                    change(Int(moved.rounded()))
                    live.wrappedValue = nil
                }
            }
            .frame(width: 152)
            .accessibilityLabel(title)
            Text("\(Int((live.wrappedValue ?? Double(value)).rounded())) %")
                .font(.numeric(12, weight: .medium)).foregroundStyle(.secondary)
                .frame(width: 46, alignment: .trailing)
        }
    }
}

/// Presents the editor as a sheet on the Settings window's Input pane.
@MainActor
final class ControllerSheets {
    private var sheet: NSWindow?
    private(set) var model: ControllersModel?

    var isOpen: Bool { sheet != nil }
    /// The sheet's window (the controller steers it while it has the keyboard).
    var window: NSWindow? { sheet }

    func show(shell: Shell) {
        guard sheet == nil else { return }
        shell.showSettings(pane: .input)
        guard let window = shell.settingsNSWindow else { return }
        let model = ControllersModel()
        model.begin()
        let sheet = SheetHost.window(ControllersSheet(model: model, gameRunning: shell.session.state.active,
                                                      done: { [weak self, weak shell] in
            self?.end()
            shell?.settingsChanged()
        }))
        let room = window.contentLayoutRect.size
        sheet.setContentSize(NSSize(width: min(860, max(720, room.width - 60)),
                                    height: min(660, max(440, room.height - 70))))
        self.model = model
        self.sheet = sheet
        window.beginSheet(sheet)
        Log.write("sheet: controllers\(model.refused ? " (refused)" : "")")
    }

    /// Keeps the mapping as it is now and closes the sheet (Done, or something else needs the
    /// controllers: a game starts or stops, the app quits).
    func end() {
        guard sheet != nil else { return }
        model?.finish()
        SheetHost.end(sheet)
        sheet = nil
        model = nil
        Log.write("sheet: controllers closed")
    }
}
