// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Move-in: bring keys, firmware, saves, play time and game folders over from another emulator
// on this Mac (eg_movein_*). One card, used by the welcome flow (its step after Hello) and by the
// sheet Settings > Overview opens. Every row can be left out; the copy runs as a task (the task
// sheet shows it) and the last move-in can be undone.

import AppKit
import SwiftUI

/// eg_movein_scan_json, one source.
struct MoveInSource: Decodable, Identifiable {
    struct User: Decodable, Hashable {
        var id: String
        var name: String
    }

    struct Save: Decodable {
        var programId: String
        var title: String
        var sourceUser: String
        var sourceUserName: String
        var device: Bool
        var bytes: Int64
        var conflict: Bool
    }

    struct PlayTime: Decodable {
        var programId: String
        var title: String
        var seconds: Int64
        var lastPlayed: Int64
    }

    var source: String
    var name: String
    var root: String
    var running: Bool
    var keys: Bool
    var firmware: Bool
    var firmwareFiles: Int
    var firmwareVersion: String
    var users: [User]
    var lastUser: String
    var saves: [Save]
    var playTime: [PlayTime]
    var gameFolders: [String]

    var id: String { source }

    /// Source users that own saves (taken from the saves; names from the profiles when known),
    /// the last used one first.
    var saveOwners: [User] {
        var owners: [User] = []
        for save in saves where !save.device && !owners.contains(where: { $0.id == save.sourceUser }) {
            let name = users.first { $0.id == save.sourceUser }?.name ?? save.sourceUserName
            owners.append(User(id: save.sourceUser, name: name))
        }
        return owners.sorted { first, _ in first.id == lastUser }
    }
}

/// eg_movein_state_json (the fields the UI needs).
struct MoveInState: Decodable {
    var id = ""
    var name = ""
    var state = ""
    var undoable = false
}

@MainActor
@Observable
final class MoveInModel {
    private(set) var sources: [MoveInSource] = []
    private(set) var scanned = false
    var sourceID = ""
    /// The source user whose saves are copied.
    var user = ""
    var keys = true
    var firmware = true
    var saves = true
    var playTime = true
    var folders = true
    /// A copy or undo runs (the task sheet shows it).
    private(set) var busy = false
    /// What the last copy or undo came to ("" before one).
    private(set) var outcome = ""
    /// A move-in finished in this run of the app (the welcome flow skips what it brought).
    private(set) var copied = false
    private(set) var state = MoveInState()
    /// The controller's row on the card (padShown: the controller steered it).
    var padItem: MoveInPadItem?
    var padShown = false

    var source: MoveInSource? { sources.first { $0.source == sourceID } ?? sources.first }
    var found: Bool { !sources.isEmpty }

    func scan() {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let text = MoveInBridge.scanJSON()
        do {
            sources = try decoder.decode([MoveInSource].self, from: Data(text.utf8))
        } catch {
            Log.write("movein: cannot decode the scan: \(error)")
            sources = []
        }
        scanned = true
        if !sources.contains(where: { $0.source == sourceID }) {
            choose(sources.first?.source ?? "")
        }
        refreshState()
    }

    func choose(_ id: String) {
        sourceID = id
        // The profile the source used last when it owns saves; otherwise the user picks (never guessed).
        let owners = source?.saveOwners ?? []
        user = owners.contains { $0.id == source?.lastUser } ? (source?.lastUser ?? "") : ""
    }

    func refreshState() {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        state = (try? decoder.decode(MoveInState.self, from: Data(MoveInBridge.stateJSON().utf8))) ?? MoveInState()
    }

    /// The saves that a copy takes: the chosen user's and the device saves.
    func chosenSaves(_ source: MoveInSource) -> [MoveInSource.Save] {
        source.saves.filter { $0.device || (!user.isEmpty && $0.sourceUser == user) }
    }

    /// The parts a copy takes: switched on and with something to bring (what the switches show).
    func parts(_ source: MoveInSource, status: SetupStatus) -> (keys: Bool, firmware: Bool, saves: Bool, playTime: Bool, folders: Bool) {
        (keys && source.keys && !status.keys,
         firmware && source.firmware && !status.firmware,
         saves && !chosenSaves(source).isEmpty,
         playTime && source.playTime.contains { $0.seconds > 0 },
         folders && !source.gameFolders.isEmpty)
    }

    func copy(status: SetupStatus) {
        guard let source, !busy else { return }
        let parts = parts(source, status: status)
        guard parts.keys || parts.firmware || parts.saves || parts.playTime || parts.folders else { return }
        busy = true
        outcome = ""
        // Device saves come with the saves; account saves only of the user shown.
        let choice: [String: Any] = ["source": source.source, "user": user, "keys": parts.keys,
                                     "firmware": parts.firmware, "saves": parts.saves,
                                     "play_time": parts.playTime, "game_folders": parts.folders]
        let data = (try? JSONSerialization.data(withJSONObject: choice)) ?? Data()
        Log.write("movein: copy from \(source.source)")
        MoveInBridge.run(String(decoding: data, as: UTF8.self))
    }

    func undo() {
        guard !busy else { return }
        busy = true
        outcome = ""
        Log.write("movein: undo")
        MoveInBridge.undo()
    }

    /// A "movein" task ended (TaskSheets).
    func taskEnded(_ event: TaskEvent) {
        busy = false
        outcome = event.detail
        if event.state == "done", event.title == "Moved in" { copied = true }
        if event.state == "done", event.title == "Move-in undone" { copied = false }
        scan()
    }

    // MARK: controller (AppPad .moveIn): up/down walk the rows, left/right change the profile on
    // the saves row and the source elsewhere, A switches or presses, B is Not Now / Close.

    func padItems(_ status: SetupStatus, welcome: Bool) -> [MoveInPadItem] {
        var items: [MoveInPadItem] = []
        if let source {
            if source.keys && !status.keys { items.append(.keys) }
            if source.firmware && !status.firmware { items.append(.firmware) }
            if !source.saves.isEmpty { items.append(.saves) }
            if source.playTime.contains(where: { $0.seconds > 0 }) { items.append(.playTime) }
            if !source.gameFolders.isEmpty { items.append(.folders) }
            if !source.running { items.append(.copy) }
        }
        if state.undoable { items.append(.undo) }
        if welcome { items.append(.next) }
        return items
    }

    func padMove(dx: Int, dy: Int, _ shell: Shell, welcome: Bool) {
        let items = padItems(shell.setup.status, welcome: welcome)
        guard !items.isEmpty else { return }
        if dy != 0 {
            let at = padItem.flatMap { items.firstIndex(of: $0) } ?? (dy > 0 ? -1 : items.count)
            padItem = items[min(max(at + dy, 0), items.count - 1)]
        } else if dx != 0, padItem == .saves, let source {
            let owners = source.saveOwners
            guard !owners.isEmpty else { return }
            let at = owners.firstIndex { $0.id == user } ?? (dx > 0 ? -1 : owners.count)
            user = owners[min(max(at + dx, 0), owners.count - 1)].id
        } else if dx != 0, sources.count > 1 {
            let at = sources.firstIndex { $0.source == sourceID } ?? 0
            choose(sources[min(max(at + dx, 0), sources.count - 1)].source)
        }
    }

    func padAccept(_ shell: Shell, welcome: Bool) {
        let items = padItems(shell.setup.status, welcome: welcome)
        guard let item = padItem, items.contains(item) else {
            padItem = items.first
            return
        }
        switch item {
        case .keys: keys.toggle()
        case .firmware: firmware.toggle()
        case .saves: saves.toggle()
        case .playTime: playTime.toggle()
        case .folders: folders.toggle()
        case .copy:
            copy(status: shell.setup.status)
            if !welcome { shell.endMoveIn() }
        case .undo:
            undo()
            if !welcome { shell.endMoveIn() }
        case .next: shell.library.padWelcome(forward: true)
        }
    }

    /// One line for the script log (UI script "movein card").
    var summary: String {
        "sources=\(sources.map(\.source)) source=\(source?.source ?? "-") user=\(user) keys=\(keys) firmware=\(firmware) saves=\(saves) playTime=\(playTime) folders=\(folders) busy=\(busy) undoable=\(state.undoable) outcome=\(outcome.replacingOccurrences(of: "\n", with: " | "))"
    }
}

enum MoveInPadItem: Hashable {
    case keys, firmware, saves, playTime, folders, copy, undo, next
}

/// The card: what the source has, each part with a switch, and Copy. `secondary` is the welcome
/// flow's "Not Now" or the sheet's "Close".
struct MoveInCard: View {
    let shell: Shell
    @Bindable var model: MoveInModel
    let secondary: String
    let dismiss: () -> Void
    /// A copy or undo was started.
    var started: () -> Void = {}
    /// In the welcome flow (its footer has Not Now / Continue; the controller's last row).
    var welcome = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let status = shell.setup.status
        VStack(spacing: 14) {
            GlyphTile("square.and.arrow.down.on.square", side: 64, filled: model.copied)
                .pops(on: model.copied)
            if let source = model.source {
                Text("Bring your games over from \(source.name)").font(.display(26))
                    .multilineTextAlignment(.center)
                Text("Copies what \(source.name) has on this Mac. \(source.name) itself is only read, never changed.")
                    .font(.system(size: 14)).foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                if model.sources.count > 1 {
                    Picker("From", selection: Binding(get: { model.sourceID }, set: { model.choose($0) })) {
                        ForEach(model.sources) { Text($0.name).tag($0.source) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(maxWidth: 360)
                }
                checklist(source, status: status)
                if source.running {
                    HStack(spacing: 10) {
                        Label("Quit \(source.name) first, so its saves are complete.", systemImage: "exclamationmark.triangle.fill")
                            .font(.system(size: 12.5)).foregroundStyle(Theme.amber)
                        Button("Check Again") { model.scan() }.controlSize(.small)
                    }
                }
                if !model.outcome.isEmpty {
                    Text(model.outcome)
                        .font(.system(size: 12.5)).foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.pop(from: 0.9))
                }
                buttons(source)
            } else {
                Text("Nothing to bring over").font(.display(26))
                Text("No other Switch emulator (Ryujinx, yuzu, Citron, Sudachi, Suyu or Eden) has data on this Mac.")
                    .font(.system(size: 14)).foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    if model.state.undoable { undoButton }
                    if !secondary.isEmpty {
                        Button(secondary, action: dismiss).buttonStyle(ProminentButtonStyle(compact: true))
                    }
                }
            }
        }
        .animation(reduceMotion ? Motion.fade : Motion.quick, value: model.outcome)
        .disabled(model.busy)
        // Fresh each time it shows, and when the user comes back (from quitting the source app).
        .onAppear { model.scan() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if model.source?.running ?? false { model.scan() }
        }
    }

    @ViewBuilder
    private func checklist(_ source: MoveInSource, status: SetupStatus) -> some View {
        let saves = model.chosenSaves(source)
        let seconds = source.playTime.reduce(Int64(0)) { $0 + $1.seconds }
        VStack(spacing: 0) {
            if source.keys {
                MoveInRow(title: "Keys", detail: status.keys ? "Installed here already." : "prod.keys and title.keys.",
                          on: $model.keys, available: !status.keys)
                    .padRow(ring(.keys))
            }
            if source.firmware {
                let version = source.firmwareVersion.isEmpty ? "" : "Version \(source.firmwareVersion). "
                MoveInRow(title: "Firmware",
                          detail: status.firmware ? "Installed here already." : "\(version)\(source.firmwareFiles) files.",
                          on: $model.firmware, available: !status.firmware)
                    .padRow(ring(.firmware))
            }
            if !source.saves.isEmpty {
                MoveInRow(title: "Saves", detail: savesDetail(saves), on: $model.saves, available: !saves.isEmpty) {
                    let owners = source.saveOwners
                    if owners.count > 1 || (!owners.isEmpty && model.user.isEmpty) {
                        Picker("Whose saves", selection: $model.user) {
                            if model.user.isEmpty { Text("Choose a Profile").tag("") }
                            ForEach(owners, id: \.id) { Text($0.name.isEmpty ? $0.id : $0.name).tag($0.id) }
                        }
                        .labelsHidden()
                        .fixedSize()
                    }
                }
                .padRow(ring(.saves))
            }
            if seconds > 0 {
                MoveInRow(title: "Play time", detail: "\(hours(seconds)), added to the time played here.",
                          on: $model.playTime, available: true)
                    .padRow(ring(.playTime))
            }
            if !source.gameFolders.isEmpty {
                MoveInRow(title: "Game folders",
                          detail: source.gameFolders.count == 1 ? source.gameFolders[0] : "\(source.gameFolders.count) folders.",
                          on: $model.folders, available: true)
                    .padRow(ring(.folders))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 4)
        .frame(maxWidth: 520)
        .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Color.primary.opacity(Theme.cardFill)))
    }

    private func savesDetail(_ saves: [MoveInSource.Save]) -> String {
        guard !saves.isEmpty else {
            return model.user.isEmpty ? "Choose whose saves to copy." : "None for this profile."
        }
        let owner = model.source?.saveOwners.first { $0.id == model.user }.map { $0.name.isEmpty ? "" : "\($0.name): " } ?? ""
        let names = saves.prefix(2).map { $0.title.isEmpty ? $0.programId : $0.title }
        let more = saves.count > 2 ? " and \(saves.count - 2) more" : ""
        let conflicts = saves.filter(\.conflict).count
        let replace = conflicts == 0 ? "" : " \(conflicts == 1 ? "One replaces a save" : "\(conflicts) replace saves") here; the save here is kept for Undo."
        return "\(owner)\(names.joined(separator: ", "))\(more).\(replace)"
    }

    private func hours(_ seconds: Int64) -> String {
        let h = seconds / 3600, m = (seconds / 60) % 60
        return h > 0 ? "\(h) h \(m) min" : "\(m) min"
    }

    private var undoButton: some View {
        Button("Undo Last Move-In") {
            model.undo()
            started()
        }
        .padRow(ring(.undo))
    }

    /// The controller's ring on this row.
    private func ring(_ item: MoveInPadItem) -> Bool {
        model.padShown && model.padItem == item
    }

    @ViewBuilder
    private func buttons(_ source: MoveInSource) -> some View {
        let parts = model.parts(source, status: shell.setup.status)
        let nothing = !(parts.keys || parts.firmware || parts.saves || parts.playTime || parts.folders)
        HStack(spacing: 12) {
            if model.state.undoable { undoButton }
            if !secondary.isEmpty {
                Button(secondary, action: dismiss)
            }
            // After a copy Return belongs to the way on (the welcome flow's Continue).
            Button(model.copied ? "Copy Again" : "Copy") {
                model.copy(status: shell.setup.status)
                started()
            }
                .buttonStyle(ProminentButtonStyle(compact: true))
                .keyboardShortcut(model.copied ? nil : .defaultAction)
                .disabled(source.running || nothing)
                .padRow(ring(.copy))
        }
        .padding(.top, 4)
    }
}

/// One part of the move-in with its switch. `available` false: shown, switched off (nothing to do).
private struct MoveInRow<Extra: View>: View {
    let title: String
    let detail: String
    @Binding var on: Bool
    let available: Bool
    @ViewBuilder var extra: () -> Extra

    init(title: String, detail: String, on: Binding<Bool>, available: Bool,
         @ViewBuilder extra: @escaping () -> Extra = { EmptyView() }) {
        self.title = title
        self.detail = detail
        self._on = on
        self.available = available
        self.extra = extra
    }

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13.5, weight: .medium))
                Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
                    .lineLimit(2).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            extra()
            Toggle(title, isOn: Binding(get: { on && available }, set: { on = $0 }))
                .toggleStyle(.switch)
                .labelsHidden()
                .disabled(!available)
        }
        .padding(.vertical, 9)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(title)
    }
}

/// Settings > Overview's "Move In…": the card as a sheet on the Settings window.
struct MoveInSheet: View {
    let shell: Shell
    let model: MoveInModel
    let close: () -> Void

    var body: some View {
        MoveInCard(shell: shell, model: model, secondary: "Close", dismiss: close, started: close)
            .padding(28)
            .frame(width: 600)
            .surface()
            .tint(Theme.tint)
            .onExitCommand { close() }
    }
}
