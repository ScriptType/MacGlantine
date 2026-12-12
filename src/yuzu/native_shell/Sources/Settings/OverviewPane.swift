// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings > Overview: the first thing the window shows. What the app needs to play (keys,
// firmware, games, a controller) with the next step for each, the Picture & Performance preset,
// and the way to Help.

import AppKit
import SwiftUI

struct OverviewPane: View {
    let shell: Shell
    @Bindable var model: SettingsModel
    let session: SessionModel
    let setup: SetupModel

    var body: some View {
        let status = setup.status
        let games = shell.library.games.count
        let players = model.players.filter(\.connected)
        SettingsPage(target: model.scrollTarget) {
            HStack(spacing: 16) {
                RoseMark(size: 58)
                VStack(alignment: .leading, spacing: 3) {
                    Wordmark(size: 26)
                    Text(versionLine).font(.system(size: 12)).foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(.top, 6)

            SettingsSection("Ready to play") {
                StatusRow(level: status.keys ? .ok : .attention, title: "Keys",
                          detail: status.keys ? "Installed." : "Needed to read encrypted games (NSP, XCI).",
                          action: status.keys ? "" : "Install…") { model.pane = .firmware }
                    .padAction(model, "ov.keys", order: 10, title: "Keys: go to Firmware", enabled: !status.keys) {
                        model.pane = .firmware
                    }
                StatusRow(level: status.firmware ? .ok : .attention, title: "Firmware",
                          detail: status.firmware ? "Version \(status.firmwareVersion.isEmpty ? "unknown" : status.firmwareVersion)."
                                                  : "Some games and system features need it.",
                          action: status.firmware ? "" : "Install…") { model.pane = .firmware }
                    .padAction(model, "ov.firmware", order: 11, title: "Firmware: go to Firmware",
                               enabled: !status.firmware) { model.pane = .firmware }
                StatusRow(level: games > 0 ? .ok : .off, title: "Games",
                          detail: games == 0 ? "Your library is empty." : "\(games) in your library.",
                          action: "Add Games…") { shell.addGames() }
                    .padAction(model, "ov.games", order: 12, title: "Add games") { shell.addGames() }
                StatusRow(level: players.isEmpty ? .off : .ok, title: "Controller",
                          detail: players.isEmpty ? "None set up. The keyboard works too."
                              : players.map { "\($0.name): \($0.devices.first ?? $0.type)" }.joined(separator: " · "),
                          action: "Input…") { model.pane = .input }
                    .padAction(model, "ov.input", order: 13, title: "Controller: go to Input") { model.pane = .input }
            }

            MoveInSection(shell: shell, moveIn: shell.moveIn, settings: model)

            PresetSection(model: model, session: session)

            if let updates = shell.updates {
                UpdatesSection(updates: updates, settings: model)
            }

            SettingsSection("Help") {
                HStack(spacing: 12) {
                    GlyphTile(SettingsPane.help.symbol, side: 30)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Something not right?").font(.system(size: 13.5, weight: .medium))
                        Text("Stutter, a blurry picture, no sound, a controller that does nothing: start with what you see and get the settings that matter.")
                            .font(.system(size: 12)).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 12)
                    Button("Fix a Problem") { model.pane = .help }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                        .padAction(model, "ov.help", order: 40, title: "Fix a problem") { model.pane = .help }
                }
            }
        }
    }

    private var versionLine: String {
        guard let about = model.about else { return "" }
        let variant = about.variant.isEmpty ? "" : " \(about.variant)"
        return "Version \(about.version)\(variant) · \(about.machine) · \(about.os)"
    }
}

/// In-app updates (official builds): the daily check and a check now. Installing always asks.
private struct UpdatesSection: View {
    @Bindable var updates: Updates
    let settings: SettingsModel

    var body: some View {
        SettingsSection("Updates") {
            HStack(spacing: 12) {
                GlyphTile("arrow.down.circle", side: 30)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Check for updates automatically").font(.system(size: 13.5, weight: .medium))
                    Text("Once a day. A new version is installed only when you say so.")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                Toggle("", isOn: $updates.automaticChecks)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .accessibilityLabel("Check for updates automatically")
                    .padAction(settings, "ov.autoupdate", order: 38, title: "Check for updates automatically") {
                        updates.automaticChecks.toggle()
                    }
                Button("Check for Updates\u{2026}") { updates.check() }
                    .disabled(!updates.canCheck)
                    .padAction(settings, "ov.checkupdates", order: 39, title: "Check for updates",
                               enabled: updates.canCheck) { updates.check() }
            }
        }
    }
}

/// Move in from another emulator, and undo the last move-in.
private struct MoveInSection: View {
    let shell: Shell
    let moveIn: MoveInModel
    let settings: SettingsModel

    var body: some View {
        SettingsSection("Other emulators") {
            HStack(spacing: 12) {
                GlyphTile("square.and.arrow.down.on.square", side: 30)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Move in from another emulator").font(.system(size: 13.5, weight: .medium))
                    Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                if moveIn.state.undoable {
                    Button("Undo Last Move-In") { moveIn.undo() }
                        .disabled(moveIn.busy)
                        .padAction(settings, "ov.moveinundo", order: 20, title: "Undo the last move-in",
                                   enabled: !moveIn.busy) { moveIn.undo() }
                }
                Button("Move In\u{2026}") { shell.showMoveIn() }
                    .disabled(moveIn.busy || !moveIn.found || shell.tasks.running)
                    .padAction(settings, "ov.movein", order: 21, title: "Move in from another emulator",
                               enabled: !moveIn.busy && moveIn.found && !shell.tasks.running) { shell.showMoveIn() }
            }
        }
        // Cheap (it reads folder listings and a few small files).
        .onAppear { moveIn.scan() }
    }

    private var detail: String {
        if !moveIn.found {
            return moveIn.scanned ? "No Ryujinx, yuzu, Citron, Sudachi, Suyu or Eden data on this Mac." : ""
        }
        let names = moveIn.sources.map(\.name).joined(separator: ", ")
        // The newest manifest is the one Undo takes unless it is undone already.
        let last = moveIn.state.undoable && moveIn.state.state != "undone" && !moveIn.state.name.isEmpty
            ? " Last move-in: from \(moveIn.state.name)." : ""
        return "Found: \(names). Copies keys, firmware, saves, play time and game folders.\(last)"
    }
}

private struct StatusRow: View {
    let level: StatusMark.Level
    let title: String
    let detail: String
    let action: String
    let run: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            StatusMark(level: level)
            Text(title).font(.system(size: 13.5, weight: .medium)).frame(width: 84, alignment: .leading)
            Text(detail).font(.system(size: 12.5)).foregroundStyle(.secondary).lineLimit(2)
            Spacer(minLength: 12)
            if !action.isEmpty {
                Button(action, action: run)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

/// Picture & Performance: three presets as cards; "Custom" when the rows were changed by hand.
private struct PresetSection: View {
    let model: SettingsModel
    let session: SessionModel

    var body: some View {
        let current = model.currentPreset
        VStack(alignment: .leading, spacing: 8) {
            Text("PICTURE & PERFORMANCE")
                .font(.eyebrow).tracking(0.9).foregroundStyle(.secondary)
                .padding(.leading, 16)
            HStack(alignment: .top, spacing: 12) {
                ForEach(Array(PicturePreset.all.enumerated()), id: \.element.id) { index, preset in
                    PresetCard(preset: preset, selected: current?.id == preset.id) { model.requestApply(preset) }
                        .disabled(!model.available(preset))
                        .opacity(model.available(preset) ? 1 : 0.45)
                        .padAction(model, "ov.preset.\(preset.id)", order: 30 + index,
                                   title: "Picture & Performance: \(preset.name)",
                                   enabled: model.available(preset)) { model.requestApply(preset) }
                }
            }
            Group {
                if current == nil {
                    Text("Custom: picture settings were changed one by one in Graphics. Choosing a preset replaces resolution, scaling filter, anti-aliasing and texture filtering.")
                } else if session.state.active {
                    Text("A preset applies to all games. The resolution changes when the running game starts again.")
                } else {
                    Text("A preset applies to all games and sets resolution, scaling filter, anti-aliasing and texture filtering. Fine-tune them in Graphics.")
                }
            }
            .font(.system(size: 11.5))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 16)
            .fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct PresetCard: View {
    let preset: PicturePreset
    let selected: Bool
    let choose: () -> Void

    private let hover = State(initialValue: false)

    var body: some View {
        Button(action: choose) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: preset.symbol)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(selected ? Color.white : Theme.accent)
                        .frame(width: 32, height: 32)
                        .background(Circle().fill(selected ? Theme.accent : Theme.accent.opacity(0.14)))
                    Spacer()
                    if selected {
                        Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.accent).font(.system(size: 16))
                            .transition(.pop(from: 0.4))
                    }
                }
                if let badge = preset.badge {
                    Text(badge.uppercased())
                        .font(.system(size: 9.5, weight: .semibold)).tracking(0.6)
                        .foregroundStyle(Theme.accent)
                }
                Text(preset.name).font(.display(15))
                Text(preset.summary)
                    .font(.system(size: 12)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .multilineTextAlignment(.leading)
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(preset.points, id: \.self) { point in
                        HStack(spacing: 5) {
                            Circle().fill(.secondary).frame(width: 3, height: 3)
                            Text(point).font(.system(size: 11.5, weight: .medium))
                        }
                    }
                }
                .padding(.top, 2)
                Spacer(minLength: 0)
            }
            .padding(14)
            .frame(maxWidth: .infinity, minHeight: 176, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                .fill(selected ? Theme.accent.opacity(0.1) : Color.primary.opacity(hover.wrappedValue ? 0.07 : 0.045)))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                .strokeBorder(selected ? Theme.accent : Theme.hairline, lineWidth: selected ? 1.5 : 1))
            .contentShape(Rectangle())
            .animation(Motion.quick, value: selected)
        }
        .buttonStyle(.plain)
        .onHover { hover.wrappedValue = $0 }
        .accessibilityLabel("\(preset.name) preset. \(preset.summary)")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
