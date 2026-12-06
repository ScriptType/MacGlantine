// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// "Settings for this game" (the Library's inspector, the game menus): the rows that can differ
// per game, in the same form as the Settings window. A row follows the value for all games
// until it is changed here; its reset gives it back. Values are saved at once into the game's
// own config and can only be read and changed while no game runs (the bridge loads that config
// into the live settings for the length of a call).

import AppKit
import SwiftUI

struct GameSettingsSheet: View {
    let shell: Shell
    let model: SettingsModel
    let game: LibraryGame

    private static let panes: [SettingsPane] = [.graphics, .system, .audio, .input, .general]

    /// What "Same as All Games" just took away (row id and the game's value), so it can be undone.
    private let taken = State<[(id: String, value: String)]>(initialValue: [])

    var body: some View {
        // The game's own values among the rows this sheet shows (a row its console fixes, or one of
        // the other console, is none of them).
        let own = model.items.filter { item in
            item.modified && SettingsGuide.rule(item.id)?.fixed[model.console] == nil
                && (model.standsAlone(item) || combined.contains { $0.members.contains(item.id) })
        }
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                GameArtwork(game: game, artwork: shell.library.artwork, side: 44, badges: false)
                VStack(alignment: .leading, spacing: 2) {
                    Text("SETTINGS FOR THIS GAME").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                    Text(game.displayTitle).font(.display(20)).lineLimit(1)
                }
                Spacer()
                if !own.isEmpty {
                    Text(own.count == 1 ? "1 of its own" : "\(own.count) of its own")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Theme.accent)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(Theme.accent.opacity(0.13)))
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)
            Rectangle().fill(Theme.hairline).frame(height: 1)
            if model.gameBusy {
                VStack(spacing: 10) {
                    Image(systemName: "pause.circle").font(.system(size: 30, weight: .light)).foregroundStyle(.tertiary)
                    Text("A game's own settings can be changed while no game runs and the library is not being read.")
                        .font(.system(size: 13)).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                SettingsPage(target: model.scrollTarget) {
                    Text("This game uses the settings for all games. A row you change here applies to this game only.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 8)
                    ForEach(Self.panes) { pane in
                        let rows = rows(pane, tier: "user")
                        let combined = combined.filter { $0.pane == pane }
                        if !rows.isEmpty || !combined.isEmpty {
                            SettingsSection(pane.title) {
                                ForEach(combined) { CombinedRow(model: model, combined: $0, gameRunning: false) }
                                ForEach(rows) { SettingRow(model: model, item: $0, gameRunning: false).id($0.id) }
                            }
                        }
                    }
                    let advanced = Self.advancedRows(model)
                    if !advanced.isEmpty {
                        let expanded = model.expandedAdvanced.contains(.advanced)
                        AdvancedHeader(count: advanced.count, expanded: expanded) {
                            if expanded { model.expandedAdvanced.remove(.advanced) } else { model.expandedAdvanced.insert(.advanced) }
                        }
                        if expanded {
                            SettingsSection("Advanced") {
                                ForEach(advanced) { SettingRow(model: model, item: $0, gameRunning: false).id($0.id) }
                            }
                        }
                    }
                }
            }
            Rectangle().fill(Theme.hairline).frame(height: 1)
            if model.padShown {
                // A controller is used here: what its buttons do.
                PadHint(title: model.padRow.flatMap { model.item($0)?.info.label } ?? "Settings for this game",
                        keys: [(.rows, "Row")] + (model.padRow == nil ? [] : [(.sides, "Change")]) + [(.back, "Done")])
                    .padding(.horizontal, 22)
                    .padding(.vertical, 8)
                Rectangle().fill(Theme.hairline).frame(height: 1)
            }
            HStack(spacing: 10) {
                Spacer()
                if !own.isEmpty {
                    Button("Same as All Games") {
                        taken.wrappedValue = own.compactMap { item in
                            item.effective.map { (id: item.id, value: $0.value) }
                        }
                        own.forEach { model.reset($0) }
                    }
                    .help("Gives every row back to the settings for all games")
                } else if !taken.wrappedValue.isEmpty {
                    // The reset is forgiven until the sheet closes or a row is changed.
                    Button("Undo") {
                        for (id, value) in taken.wrappedValue {
                            if let item = model.item(id) { model.set(item, value) }
                        }
                        taken.wrappedValue = []
                    }
                    .help("Gives the game its own values back")
                }
                Button("Done") { shell.endGameSettings() }
                    .buttonStyle(ProminentButtonStyle(compact: true))
                    .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        // As large as its window allows (Shell.showGameSettings sets the size): the row of
        // buttons with Done is always in view.
        .frame(minWidth: 520, idealWidth: 760, maxWidth: .infinity, minHeight: 300, idealHeight: 620,
               maxHeight: .infinity)
        // The game's own light, as in the Library behind it: one app, one ground.
        .surface(shell.library.artwork.palette(for: game), strength: 0.55)
        // Every change is saved at once, so Escape closes like Done.
        .onExitCommand { shell.endGameSettings() }
        .tint(Theme.tint)
    }

    private func rows(_ pane: SettingsPane, tier: String) -> [SettingItem] {
        Self.rows(model, pane, tier: tier)
    }

    private static func rows(_ model: SettingsModel, _ pane: SettingsPane, tier: String) -> [SettingItem] {
        model.items.filter { $0.info.pane == pane.registryPane && $0.info.tier == tier && model.standsAlone($0) }
            .sorted(by: SettingsModel.order)
    }

    private static func advancedRows(_ model: SettingsModel) -> [SettingItem] {
        model.items.filter { $0.info.tier == "advanced" && model.standsAlone($0) }.sorted(by: SettingsModel.order)
    }

    /// The sheet's rows a controller can change, top to bottom as shown.
    static func padRows(_ model: SettingsModel) -> [SettingItem] {
        guard !model.gameBusy else { return [] }
        let advanced = model.expandedAdvanced.contains(.advanced) ? advancedRows(model) : []
        return (panes.flatMap { rows(model, $0, tier: "user") } + advanced).filter(model.padCanChange)
    }

    /// The combined settings of this game's console whose rows can differ per game.
    private var combined: [CombinedSetting] {
        SettingsGuide.combined.filter { setting in
            setting.console == model.console && setting.members.contains { model.item($0) != nil }
        }
    }
}
