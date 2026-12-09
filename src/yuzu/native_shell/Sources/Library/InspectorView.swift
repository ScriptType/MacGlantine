// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Inspector (Opt+Cmd+I, the "i" on the stage and in the toolbar, Escape closes): a column of the
// Library window with everything about the selected game, Play, add-ons, save data and the
// shader cache. It stands on the window's own light like the rest of the Library; the stage and
// the grid give it its width.

import AppKit
import SwiftUI

struct InspectorView: View {
    let shell: Shell
    let model: LibraryModel
    /// The selected game, or the one on stage when nothing is selected.
    let game: LibraryGame?
    /// Space the window's floating controls take above the column's content.
    let top: CGFloat

    static let width: CGFloat = 300

    var body: some View {
        Group {
            if let game {
                ScrollView {
                    GameInspector(shell: shell, model: model, game: game)
                        .padding(.horizontal, 18)
                        .padding(.top, 14)
                        .padding(.bottom, 20)
                }
                .task(id: game.programId) { model.measureShaderCache(game) }
            } else {
                VStack(spacing: 6) {
                    Image(systemName: "hand.tap").font(.system(size: 28, weight: .light)).foregroundStyle(.tertiary)
                    Text("No Game Selected").font(.display(15)).foregroundStyle(.secondary)
                    Text("Select a game to see its details.").font(.callout).foregroundStyle(.tertiary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .padding(.top, top)
        .frame(width: Self.width)
        .frame(maxHeight: .infinity)
        // A column, not a card: the window's light a shade deeper, up to the window's edges.
        .background(Theme.canvas.opacity(0.34))
        .overlay(alignment: .leading) {
            // Its edge starts under the window's controls instead of running through them.
            Theme.hairline
                .frame(width: 1)
                .mask {
                    VStack(spacing: 0) {
                        LinearGradient(colors: [.clear, .black], startPoint: UnitPoint(x: 0.5, y: 0.5),
                                       endPoint: .bottom)
                            .frame(height: top + 14)
                        Color.black
                    }
                }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Inspector")
    }
}

private struct GameInspector: View {
    let shell: Shell
    let model: LibraryModel
    let game: LibraryGame

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .center, spacing: 12) {
                GameArtwork(game: game, artwork: model.artwork, side: 72)
                    .shadow(color: .black.opacity(0.3), radius: 8, y: 4)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(game.displayTitle).font(.display(17)).lineLimit(3)
                            .textSelection(.enabled)
                        if game.canRename {
                            Button { GameActions.rename(shell, game) } label: {
                                Image(systemName: "pencil")
                            }
                            .buttonStyle(.borderless)
                            .help("Edit Display Name…")
                        }
                    }
                    Text([game.platformName, game.format].filter { !$0.isEmpty }.joined(separator: " · "))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }

            if game.state != .ok {
                StateNotice(shell: shell, game: game)
            }

            HStack(spacing: 8) {
                Button { GameActions.play(shell, game) } label: {
                    Label("Play", systemImage: "play.fill").frame(maxWidth: .infinity)
                }
                .buttonStyle(ProminentButtonStyle(compact: true))
                .disabled(!shell.canStartGame || !game.canPlay)
                Menu {
                    Button("Play with Global Settings") { GameActions.play(shell, game, globalConfig: true) }
                    Button("Settings for This Game…") { shell.showGameSettings(game) }
                } label: {
                    Image(systemName: "ellipsis")
                }
                .menuStyle(.button)
                .menuIndicator(.hidden)
                .buttonStyle(GlassCircleButtonStyle(side: 30))
                .disabled(!shell.canStartGame || !game.canPlay)
            }

            InspectorSection("Information") {
                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 10, verticalSpacing: 5) {
                    // Only what is known: a row saying "Unknown" tells nothing.
                    if !game.publisher.isEmpty { row("Publisher", game.publisher) }
                    if !game.version.isEmpty { row("Version", game.version) }
                    if game.hasProgramId { row("Title ID", game.programId, mono: true) }
                    if game.size > 0 { row("Size", Format.bytes(game.size)) }
                    row("Time Played", Format.playTime(game.playTime))
                    row("Last Played", Format.lastPlayed(game.lastPlayed))
                    if game.titleSource != "embedded" {
                        row("Name From", nameSource)
                    }
                    if game.hasProgramId { row("Cover", coverSource) }
                }
            }

            InspectorSection(game.otherPaths.isEmpty ? "File" : "Files (\(game.otherPaths.count + 1))") {
                VStack(alignment: .leading, spacing: 6) {
                    FileLine(path: game.path, primary: !game.otherPaths.isEmpty)
                    ForEach(game.otherPaths, id: \.self) { path in
                        FileLine(path: path, primary: false)
                    }
                    if !game.otherPaths.isEmpty {
                        Text("MacGlantine starts the first file.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }

            if !game.addons.isEmpty {
                InspectorSection("Add-Ons") {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(game.addons, id: \.self) { addon in
                            AddOnRow(shell: shell, game: game, addon: addon)
                        }
                    }
                }
            }

            InspectorSection("Settings") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("This game follows the settings for all games unless it has values of its own.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Button("Settings for This Game…") { shell.showGameSettings(game) }
                        .controlSize(.small)
                        .disabled(!game.canPlay)
                }
            }

            if game.hasProgramId {
                InspectorSection("Save Data") {
                    VStack(alignment: .leading, spacing: 6) {
                        if game.lastSession > 0 {
                            Text("Last kept: \(HistoryFormat.when(game.lastSession))")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        HStack {
                            Button("Save History…") { shell.showHistory(game) }
                                .disabled(!game.canPlay || shell.session.state.active)
                                .help(shell.session.state.active ? "Stop the game to restore a save" : "")
                            Button("Show in Finder") { LibraryBridge.openSaveData(game) }
                                .disabled(!game.canPlay || shell.state.busy)
                        }
                        .controlSize(.small)
                    }
                }
                InspectorSection("Shader Cache") {
                    HStack {
                        Text(shaderText).foregroundStyle(.secondary)
                        Spacer()
                        Button("Show in Finder") { GameActions.showShaderCache(shell, game) }
                        Button("Clear…") { GameActions.clearShaderCache(shell, game) }
                            .disabled((model.shaderCacheBytes[game.programId] ?? -1) < 0)
                    }
                    .controlSize(.small)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var coverSource: String {
        switch game.iconSource {
        case "user": "Yours"
        case "game": "From game"
        case "auto": "Last session"
        default: "Generated"
        }
    }

    private var nameSource: String {
        switch game.titleSource {
        case "package_name": "Package name"
        case "folder_name": game.userTitle.isEmpty ? "Folder name" : "Your name"
        default: game.userTitle.isEmpty ? "File name" : "Your name"
        }
    }

    private var shaderText: String {
        switch model.shaderCacheBytes[game.programId] {
        case nil: "Measuring…"
        case let bytes? where bytes < 0: "None yet"
        case let bytes?: Format.bytes(UInt64(bytes))
        }
    }

    @ViewBuilder
    private func row(_ label: String, _ value: String, mono: Bool = false) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
            Text(value)
                .font(mono ? .callout.monospaced() : .callout)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(.callout)
    }
}

private struct InspectorSection<Content: View>: View {
    let title: String
    @ViewBuilder let content: () -> Content

    init(_ title: String, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Theme.hairline.frame(height: 1)
            Text(title.uppercased()).font(.eyebrow).tracking(0.8).foregroundStyle(.secondary)
            content()
        }
    }
}

private struct FileLine: View {
    let path: String
    let primary: Bool

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Image(systemName: primary ? "play.circle" : "doc").foregroundStyle(.secondary)
            Text((path as NSString).abbreviatingWithTildeInPath)
                .font(.caption)
                .lineLimit(3)
                .truncationMode(.middle)
                .textSelection(.enabled)
            Spacer(minLength: 0)
            Button {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            } label: {
                Image(systemName: "magnifyingglass")
            }
            .buttonStyle(.borderless)
            .help("Show in Finder")
        }
    }
}

private struct AddOnRow: View {
    let shell: Shell
    let game: LibraryGame
    let addon: LibraryAddOn

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 1) {
                Text(addon.name).lineLimit(2)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if addon.included {
                Text("Included").font(.caption).foregroundStyle(.secondary)
            } else {
                Toggle("", isOn: Binding(get: { addon.enabled },
                                         set: { LibraryBridge.setAddOn(game, addon, enabled: $0) }))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .labelsHidden()
                    .disabled(shell.session.state.active || shell.state.busy)
            }
        }
        .font(.callout)
    }

    private var detail: String {
        let kind = ["update": "Update", "dlc": "DLC", "mod": "Mod", "cheats": "Cheats"][addon.kind] ?? addon.kind
        return addon.version.isEmpty || addon.kind == "cheats" ? kind : "\(kind) \(addon.version)"
    }
}

/// Why the game cannot start, with the fix when there is one.
private struct StateNotice: View {
    let shell: Shell
    let game: LibraryGame

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol).foregroundStyle(Theme.amber).font(.title3)
            VStack(alignment: .leading, spacing: 6) {
                Text(headline).font(.callout.weight(.semibold))
                if !game.statusReason.isEmpty {
                    Text(game.statusReason).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if game.state == .needsKeys {
                    Button("Install Keys…") { shell.library.requestedSetup = .keys }
                        .controlSize(.small)
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous).fill(Theme.amber.opacity(0.12)))
    }

    private var symbol: String {
        switch game.state {
        case .needsKeys: "key.fill"
        case .unreadable: "exclamationmark.triangle.fill"
        case .offline: "externaldrive.badge.xmark"
        default: "questionmark.folder.fill"
        }
    }

    private var headline: String {
        switch game.state {
        case .needsKeys: "Keys are needed to read this game"
        case .unreadable: "This file cannot be read"
        case let .offline(volume): "The drive \u{201C}\(volume)\u{201D} is not connected"
        default: "The game file is missing"
        }
    }
}
