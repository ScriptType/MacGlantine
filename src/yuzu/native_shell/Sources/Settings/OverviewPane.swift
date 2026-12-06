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
        SettingsPage {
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
                StatusRow(level: status.firmware ? .ok : .attention, title: "Firmware",
                          detail: status.firmware ? "Version \(status.firmwareVersion.isEmpty ? "unknown" : status.firmwareVersion)."
                                                  : "Some games and system features need it.",
                          action: status.firmware ? "" : "Install…") { model.pane = .firmware }
                StatusRow(level: games > 0 ? .ok : .off, title: "Games",
                          detail: games == 0 ? "Your library is empty." : "\(games) in your library.",
                          action: "Add Games…") { shell.addGames() }
                StatusRow(level: players.isEmpty ? .off : .ok, title: "Controller",
                          detail: players.isEmpty ? "None set up. The keyboard works too."
                              : players.map { "\($0.name): \($0.devices.first ?? $0.type)" }.joined(separator: " · "),
                          action: "Input…") { model.pane = .input }
            }

            PresetSection(model: model, session: session)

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
                ForEach(PicturePreset.all) { preset in
                    PresetCard(preset: preset, selected: current?.id == preset.id) { model.apply(preset) }
                        .disabled(!model.available(preset))
                        .opacity(model.available(preset) ? 1 : 0.45)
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
