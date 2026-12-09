// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The game bar (Astris delta row 4): back to the Library, the title, and the live controls as
// icon toggles/cyclers (frame rate, V-Sync, docked, filter, anti-aliasing, HDR, volume, screenshot),
// "More…" for Quick Settings, full screen and Stop. A click cycles to the next value, the context
// menu lists every value and "Reset to Default". Every control writes the value for all games
// (Quick Settings apply to all games); the frame rate stays session-only.
// Quick Settings (More…, Cmd+J) lists the registry's quick rows, which all apply immediately.
// By controller (the "Game Bar" controller hotkey, GameController.padAsksForBar): one control of
// the bar or one row of Quick Settings carries a ring, a line under the bar says what it is and
// what the buttons do, with the buttons drawn as the controller in hand names them. The ring
// moves by steps; nothing animates. The volume is taken in hand with accept (its ring fills),
// then left and right change it, repeating while held.

import AppKit
import GameController
import Observation
import SwiftUI

/// Values of the registry rows the bar controls.
@MainActor @Observable
final class GameBarModel {
    static let cycled = ["vsync_mode", "scaling_filter", "anti_aliasing", "hdr_mode"]
    static let ids = cycled + ["use_docked_mode", "volume", "audio_muted"]

    private(set) var rows: [String: RegistryRow] = [:]
    private(set) var values: [String: EffectiveValue] = [:]
    /// Volume while the slider is dragged (committed when the drag ends: one save).
    var volumeDraft: Double?
    var editing: Bool { volumeDraft != nil }

    func load() {
        if rows.isEmpty {
            let wanted = Set(Self.ids)
            for row in SettingsBridge.registry() where wanted.contains(row.id) {
                rows[row.id] = row
            }
        }
        refresh()
    }

    func refresh() {
        let next = SettingsBridge.query(Self.ids)
        values = next
    }

    /// The value for all games (what a change writes).
    func value(_ id: String) -> String {
        guard let effective = values[id] else { return rows[id]?.setting?.default ?? "" }
        return effective.global ?? effective.value
    }

    /// The running game has its own value for the row.
    func gameOverride(_ id: String) -> String? {
        guard let effective = values[id], effective.source == "game_override" else { return nil }
        return label(id, effective.value)
    }

    func options(_ id: String) -> [RegistryRow.Option] { rows[id]?.options ?? [] }

    func label(_ id: String, _ value: String? = nil) -> String {
        let value = value ?? self.value(id)
        return options(id).first { $0.value == value }?.label ?? value
    }

    func set(_ id: String, _ value: String) {
        if SettingsBridge.change(id, value) == .rejected {
            Log.write("game bar: \(id)=\(value) rejected")
        }
        refresh()
    }

    func cycle(_ id: String) {
        let list = options(id)
        guard !list.isEmpty else { return }
        let index = list.firstIndex { $0.value == value(id) } ?? -1
        set(id, list[(index + 1) % list.count].value)
    }

    func reset(_ id: String) {
        SettingsBridge.reset(id)
        refresh()
    }

    var defaultDocked: Bool { (rows["use_docked_mode"]?.setting?.default ?? "1") == "1" }
    var defaultVolume: Int { Int(rows["volume"]?.setting?.default ?? "100") ?? 100 }
}

struct GameBarView: View {
    let shell: Shell
    let game: GameController
    let bar: GameBarModel
    let session: SessionModel

    private var state: SessionState { session.state }
    /// The control the controller is on (nil: the controller is the game's).
    private var pad: PadItem? { game.state.padQuickRow == nil ? game.state.padItem : nil }

    var body: some View {
        VStack(spacing: 5) {
            controls
            if let item = game.state.padItem {
                PadHint(title: padTitle(item), keys: padKeys(item))
                    .padding(.horizontal, 8)
                    .padding(.bottom, 2)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .fixedSize()
        .tint(Theme.tint)
    }

    private var controls: some View {
        HStack(spacing: 3) {
            // Navigation
            BarIcon(symbol: "chevron.left", help: "Show the Library (the game keeps running)") {
                shell.showLibrary()
            }
            Text(session.title)
                .font(.system(size: 13, weight: .semibold))
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: 170, alignment: .leading)
                .padding(.trailing, 6)
                .help(session.title)
            separator
            // Play state
            BarIcon(symbol: state.phase == .paused ? "play.fill" : "pause.fill", prominent: true,
                    focused: pad == .pause,
                    help: state.phase == .paused ? "Resume (Cmd-P)" : "Pause (Cmd-P)") {
                SessionBridge.setPaused(state.phase != .paused)
            }
            .disabled(state.phase == .stopping)
            separator
            // Picture: each shows its value; a click moves to the next one
            frameRate
            cycler("vsync_mode", symbol: "metronome", name: "V-Sync")
            docked
            cycler("scaling_filter", symbol: "camera.filters", name: "Filter")
            cycler("anti_aliasing", symbol: "square.on.square.dashed", name: "Anti-aliasing")
            // The app's own symbol (dist/symbols.xcassets): the word HDR.
            cycler("hdr_mode", symbol: "gamebar.hdr", custom: true, name: "HDR")
            separator
            volume
            separator
            // Tools
            BarIcon(symbol: "camera", focused: pad == .screenshot, help: "Save a screenshot (Cmd-S)") {
                SessionBridge.screenshot()
            }
            .disabled(state.phase != .running)
            BarIcon(symbol: "photo", focused: pad == .cover, help: "Use this picture as the game's cover") {
                SessionBridge.captureCover()
            }
            .disabled(state.phase != .running)
            BarIcon(symbol: "slider.horizontal.3", highlighted: game.state.quickShown,
                    focused: pad == .quick, help: "Quick Settings (Cmd-J)") { game.toggleQuickSettings() }
            separator
            // Window
            BarIcon(symbol: game.state.fullScreen ? "arrow.down.right.and.arrow.up.left"
                                                  : "arrow.up.left.and.arrow.down.right",
                    focused: pad == .fullScreen,
                    help: game.state.fullScreen ? "Leave full screen (Esc)" : "Full screen (Ctrl-Cmd-F)") {
                game.toggleFullScreen()
            }
            BarIcon(symbol: "stop.fill", tint: Theme.danger, focused: pad == .stop,
                    help: "Stop the game (Cmd-.)") {
                SessionBridge.stop()
            }
            .disabled(state.phase == .stopping)
        }
    }

    /// The control in focus by its whole name and value (the captions are short).
    private func padTitle(_ item: PadItem) -> String {
        if let question = game.state.padQuestion { return question.title }
        if game.state.padQuickRow != nil { return "Quick Settings" }
        switch item {
        case .pause: return state.phase == .paused ? "Resume" : "Pause"
        case .frameRate: return "Frame rate: \(state.uncapped ? "Uncapped (measuring)" : "Original")"
        case .vsync: return "V-Sync: \(bar.label("vsync_mode"))"
        case .docked: return "Console mode: \(state.docked ? "Docked" : "Handheld")"
        case .filter: return "Filter: \(bar.label("scaling_filter"))"
        case .antiAliasing: return "Anti-aliasing: \(bar.label("anti_aliasing"))"
        case .hdr: return "HDR: \(bar.label("hdr_mode"))"
        case .mute: return state.muted ? "Sound: muted" : "Sound: on"
        case .volume: return "Volume: \(game.state.padVolume ?? state.volume) %"
        case .screenshot: return state.phase == .running ? "Save a screenshot" : "Screenshot: not while paused"
        case .cover: return state.phase == .running ? "Use as cover" : "Cover: not while paused"
        case .quick: return "Quick Settings"
        case .fullScreen: return game.state.fullScreen ? "Leave full screen" : "Full screen"
        case .stop: return "Stop the game"
        }
    }

    private func padKeys(_ item: PadItem) -> [(PadKey, String)] {
        if let question = game.state.padQuestion {
            return [(.accept, question.verb), (.back, "Cancel")]
        }
        if game.state.padQuickRow != nil {
            return [(.rows, "Row"), (.sides, "Change"), (.back, "Back")]
        }
        if game.state.padVolume != nil {
            return [(.sides, "Quieter, louder"), (.accept, "Done")]
        }
        let move = (PadKey.sides, "Move")
        switch item {
        case .volume: return [move, (.accept, "Adjust"), (.back, "Close")]
        case .screenshot where state.phase != .running, .cover where state.phase != .running:
            return [move, (.back, "Close")]
        case .pause, .screenshot, .cover, .fullScreen, .stop: return [move, (.accept, "Do it"), (.back, "Close")]
        case .quick: return [move, (.accept, "Open"), (.back, "Close")]
        default: return [move, (.accept, "Change"), (.back, "Close")]
        }
    }

    private var separator: some View {
        Capsule().fill(.primary.opacity(0.14)).frame(width: 1, height: 22).padding(.horizontal, 5)
    }

    private var frameRate: some View {
        BarValue(symbol: "gauge.with.dots.needle.67percent",
                 caption: state.uncapped ? "Uncapped" : "Original", highlighted: state.uncapped,
                 focused: pad == .frameRate,
                 help: "Frame rate: Original runs the game at its own rate; Uncapped (measuring) removes the limit until the game stops (Cmd-U)") {
            SessionBridge.setUncapped(!state.uncapped)
        }
        .contextMenu {
            Picker("Frame Rate", selection: Binding(get: { state.uncapped },
                                                    set: { SessionBridge.setUncapped($0) })) {
                Text("Original").tag(false)
                Text("Uncapped (measuring)").tag(true)
            }
            .pickerStyle(.inline)
            Divider()
            Button("Reset to Default") { SessionBridge.setUncapped(false) }
        }
    }

    private var docked: some View {
        BarValue(symbol: state.docked ? "tv" : "ipad.landscape",
                 caption: state.docked ? "Docked" : "Handheld", focused: pad == .docked,
                 help: "Console mode: docked or handheld (Cmd-D)") {
            SessionBridge.setDocked(!state.docked)
        }
        .contextMenu {
            Picker("Console Mode", selection: Binding(get: { state.docked },
                                                      set: { SessionBridge.setDocked($0) })) {
                Text("Docked").tag(true)
                Text("Handheld").tag(false)
            }
            .pickerStyle(.inline)
            Divider()
            Button("Reset to Default") { SessionBridge.setDocked(bar.defaultDocked) }
        }
    }

    private var volume: some View {
        HStack(spacing: 4) {
            BarIcon(symbol: state.muted ? "speaker.slash.fill" : "speaker.wave.2.fill",
                    highlighted: state.muted, focused: pad == .mute,
                    help: state.muted ? "Unmute (Shift-Cmd-M)" : "Mute (Shift-Cmd-M)") {
                SessionBridge.setMuted(!state.muted)
            }
            // The value the controller has reached is shown at once (the saved one follows).
            let shown = game.state.padVolume.map(Double.init) ?? bar.volumeDraft ?? Double(state.volume)
            Slider(value: Binding(get: { shown }, set: {
                // The pointer takes over from the controller.
                if game.state.padVolume != nil { game.state.padVolume = nil }
                bar.volumeDraft = $0
            }),
                   in: 0...200) { dragging in
                if !dragging, let draft = bar.volumeDraft {
                    SessionBridge.setVolume(Int(draft.rounded()))
                    bar.volumeDraft = nil
                }
            }
            .controlSize(.mini)
            .frame(width: 76)
            .padding(.horizontal, 5)
            .frame(height: 30)
            // In the controller's hand: the ring is filled.
            .background(Capsule().fill(Theme.accent.opacity(game.state.padVolume != nil ? 0.2 : 0)))
            .overlay { PadRing(shape: Capsule(), shown: pad == .volume) }
            .help("Volume: \(Int(shown)) %")
            .accessibilityLabel("Volume")
            .accessibilityValue("\(Int(shown)) percent")
        }
        .contextMenu {
            Button("Reset to Default") {
                SessionBridge.setVolume(bar.defaultVolume)
                SessionBridge.setMuted(false)
            }
        }
    }

    private func cycler(_ id: String, symbol: String, custom: Bool = false, name: String) -> some View {
        let override = bar.gameOverride(id)
        // "FIFO (V-Sync)" -> "FIFO": the caption is short, the help has the whole name.
        let full = bar.label(id)
        let caption = Self.short(full)
        let item: PadItem = id == "vsync_mode" ? .vsync : id == "scaling_filter" ? .filter
            : id == "hdr_mode" ? .hdr : .antiAliasing
        return BarValue(symbol: symbol, custom: custom, caption: caption, focused: pad == item,
                        help: "\(name): \(full). Click for the next one, right-click for all." +
                            (override.map { " This game uses its own value: \($0)." } ?? "")) {
            bar.cycle(id)
        }
        .contextMenu {
            Picker(name, selection: Binding(get: { bar.value(id) }, set: { bar.set(id, $0) })) {
                ForEach(bar.options(id), id: \.value) { option in
                    Text(option.label).tag(option.value)
                }
            }
            .pickerStyle(.inline)
            Divider()
            Button("Reset to Default") { bar.reset(id) }
        }
    }

    /// A caption-sized name: the part before a parenthesis, initials of long product names.
    static func short(_ label: String) -> String {
        var base = label.components(separatedBy: " (").first ?? label
        // "Smooth, no tearing" -> "Smooth"
        if let name = base.components(separatedBy: ", ").first, name != base { base = name }
        if base.count <= 9 { return base }
        let words = base.split(separator: " ")
        if words.count >= 3 {
            // "AMD FidelityFX Super Resolution 3" -> "FSR 3", "Snapdragon Game Super Resolution" -> "SGSR"
            let digits = words.last.flatMap { Int($0) }.map { " \($0)" } ?? ""
            let letters = words.filter { Int($0) == nil && $0 != "AMD" }.compactMap(\.first)
            var initials = String(letters).uppercased()
            if initials.hasPrefix("FSR") || initials == "FFSR" { initials = "FSR" }
            return initials + digits
        }
        // "Nearest Neighbor" -> "Nearest"
        return words.first.map(String.init) ?? base
    }
}

/// A round icon button of the bar (an action or an on/off state).
struct BarIcon: View {
    let symbol: String
    var prominent = false
    var highlighted = false
    var tint: Color?
    /// The controller is on it.
    var focused = false
    var help = ""
    let action: () -> Void

    private let hover = State(initialValue: false)

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: prominent ? 15 : 13.5, weight: .semibold))
                .foregroundStyle(prominent ? AnyShapeStyle(Color.black)
                                           : AnyShapeStyle(highlighted ? Theme.accent : (tint ?? Color.primary)))
                .frame(width: prominent ? 38 : 32, height: prominent ? 38 : 32)
                .background(Circle().fill(prominent ? Color.white
                    : Color.primary.opacity(hover.wrappedValue ? 0.14 : (highlighted ? 0.1 : 0))))
                .overlay { PadRing(shape: Circle(), shown: focused, outside: prominent) }
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .onHover { hover.wrappedValue = $0 }
        .help(help)
        .accessibilityLabel(help.components(separatedBy: " (").first ?? help)
    }
}

/// A bar control that shows a value: icon over the value's short name.
struct BarValue: View {
    let symbol: String
    /// `symbol` is a symbol of the app's asset catalog, not an SF Symbol.
    var custom = false
    let caption: String
    var highlighted = false
    /// The controller is on it.
    var focused = false
    var help = ""
    let action: () -> Void

    private let hover = State(initialValue: false)

    var body: some View {
        Button(action: action) {
            VStack(spacing: 2) {
                (custom ? Image(symbol) : Image(systemName: symbol))
                    .font(.system(size: 13.5, weight: .medium))
                    .frame(height: 16)
                Text(caption)
                    .font(.system(size: 9.5, weight: .medium))
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            .frame(width: 54, height: 38)
            .foregroundStyle(highlighted ? Theme.accent : Color.primary)
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color.primary.opacity(hover.wrappedValue ? 0.14 : 0)))
            .overlay { PadRing(shape: RoundedRectangle(cornerRadius: 10, style: .continuous), shown: focused) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover.wrappedValue = $0 }
        .help(help.isEmpty ? caption : help)
        .accessibilityLabel(help.components(separatedBy: ":").first ?? caption)
        .accessibilityValue(caption)
    }
}

/// Where the controller is: a still ring in the app's ivory, drawn only while it is there.
struct PadRing<Outline: InsettableShape>: View {
    let shape: Outline
    let shown: Bool
    /// Around the control instead of on its edge (the white Pause button).
    var outside = false

    var body: some View {
        if shown {
            shape.inset(by: outside ? -3.5 : 0)
                .strokeBorder(Theme.accent, lineWidth: 2)
                .allowsHitTesting(false)
        }
    }
}

/// A controller input as a hint shows it. Accept and back are drawn with the symbol the
/// controller in hand gives its lower and right face button (A and B on most, a cross and a
/// circle on others), so the hint names the button the player sees.
enum PadKey: Hashable {
    case accept, back, menu, other, sides, rows
    /// The top face button (Y on most pads).
    case top

    /// A controller is connected to this Mac (a button outside the controller's own places
    /// shows its input only then).
    @MainActor static var connected: Bool { !GCController.controllers().isEmpty }

    @MainActor var symbol: String {
        // The controller that steered last (the app's own windows), else the one macOS saw last.
        let pad = (AppPad.operating ?? GCController.current ?? GCController.controllers().first)?.extendedGamepad
        switch self {
        case .accept: return pad?.buttonA.sfSymbolsName ?? "a.circle"
        case .back: return pad?.buttonB.sfSymbolsName ?? "b.circle"
        case .other: return pad?.buttonX.sfSymbolsName ?? "x.circle"
        case .top: return pad?.buttonY.sfSymbolsName ?? "y.circle"
        case .menu: return pad?.buttonMenu.sfSymbolsName ?? "line.3.horizontal.circle"
        case .sides: return "arrow.left.and.right.circle"
        case .rows: return "arrow.up.and.down.circle"
        }
    }

    /// What VoiceOver says for it.
    var spoken: String {
        switch self {
        case .accept: "Accept button"
        case .back: "Back button"
        case .other: "X button"
        case .top: "Y button"
        case .menu: "Menu button"
        case .sides: "Left and right"
        case .rows: "Up and down"
        }
    }
}

/// One controller input as a small filled symbol.
struct PadGlyph: View {
    let key: PadKey
    var size: CGFloat = 15

    var body: some View {
        Image(systemName: key.symbol)
            .symbolVariant(.fill)
            .symbolRenderingMode(.hierarchical)
            .font(.system(size: size, weight: .medium))
            .accessibilityLabel(key.spoken)
    }
}

/// While the controller is in a place: what it is on, and what the buttons do there.
struct PadHint: View {
    let title: String
    let keys: [(PadKey, String)]

    var body: some View {
        HStack(spacing: 12) {
            Text(title).font(.system(size: 11.5, weight: .medium)).monospacedDigit().lineLimit(1)
            Spacer(minLength: 16)
            ForEach(keys, id: \.0) { key, meaning in
                HStack(spacing: 4) {
                    PadGlyph(key: key)
                    Text(meaning).font(.system(size: 11)).foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}

/// More… / Cmd+J: the registry's quick rows (they apply immediately) and the frame rate.
struct QuickSettingsView: View {
    let shell: Shell
    let model: SettingsModel
    let session: SessionModel

    /// The rows under "Frame rate", in the order shown (the controller walks the same list).
    static func rows(_ model: SettingsModel) -> [SettingItem] {
        model.items.filter { $0.info.quick && !$0.isDeveloper && $0.id != "use_speed_limit" }
            .sorted { a, b in
                let order = ["graphics", "system", "audio", "input"]
                let (x, y) = (order.firstIndex(of: a.info.pane) ?? 9, order.firstIndex(of: b.info.pane) ?? 9)
                return x != y ? x < y : SettingsModel.order(a, b)
            }
    }

    var body: some View {
        let rows = Self.rows(model)
        // The row the controller is on (0: the frame rate).
        let pad = shell.game.state.padQuickRow
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Quick Settings").font(.display(15))
                Spacer()
                Text("All games").font(.caption).foregroundStyle(.secondary)
                    .help("Changes here apply to every game at once and are saved.")
            }
            row("Frame rate") {
                Picker("", selection: Binding(get: { session.state.uncapped },
                                              set: { SessionBridge.setUncapped($0) })) {
                    Text("Original").tag(false)
                    Text("Uncapped (measuring)").tag(true)
                }
                .labelsHidden()
                .frame(width: 170)
            }
            .padRow(pad == 0)
            .contextMenu { Button("Reset to Default") { SessionBridge.setUncapped(false) } }
            ForEach(Array(rows.enumerated()), id: \.element.id) { index, item in
                VStack(alignment: .leading, spacing: 2) {
                    row(item.info.label) {
                        SettingControl(model: model, item: item, gameRunning: true, width: 170)
                            .disabled(item.locked)
                    }
                    if let error = model.errors[item.id] {
                        Text(error).font(.caption).foregroundStyle(.red)
                    } else if item.gameOverride, let effective = item.effective {
                        Text("This game uses its own value: \(item.label(of: effective.value)).")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .padRow(pad == index + 1)
                .contextMenu { SettingMenu(model: model, item: item) }
            }
            Divider()
            HStack {
                Button("All Settings…") { shell.showSettings(pane: .graphics) }
                    .buttonStyle(.plain)
                    .foregroundStyle(Theme.accent)
                Spacer()
                Button("Done") { shell.game.hideQuickSettings() }
                    .controlSize(.small)
            }
        }
        .padding(18)
        .frame(width: 390, alignment: .leading)
        .tint(Theme.tint)
    }

    private func row<Control: View>(_ label: String, @ViewBuilder _ control: () -> Control) -> some View {
        HStack {
            Text(label).lineLimit(1)
            Spacer(minLength: 8)
            control()
        }
    }
}

extension View {
    /// A row the controller is on (Quick Settings, a Settings pane): a still ring around the
    /// whole row.
    func padRow(_ focused: Bool) -> some View {
        overlay {
            PadRing(shape: RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous),
                    shown: focused)
                .padding(.horizontal, -8)
                .padding(.vertical, -4)
        }
    }
}
