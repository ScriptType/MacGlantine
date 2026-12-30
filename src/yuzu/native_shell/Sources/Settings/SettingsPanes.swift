// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Native sections of the Settings panes that are not registry rows: keys and firmware, the
// controller slots, users, game folders, shortcuts, reset; and the Developer group (Switches
// table, Build Info).

import AppKit
import GlantineBridge
import SwiftUI
import UniformTypeIdentifiers

enum ExtrasPlacement { case top, bottom }

struct PaneExtras: View {
    let shell: Shell
    let model: SettingsModel
    let session: SessionModel
    let setup: SetupModel
    let pane: SettingsPane
    let placement: ExtrasPlacement

    var body: some View {
        switch (pane, placement) {
        case (.firmware, .top): FirmwareSection(shell: shell, model: model, session: session, setup: setup)
        case (.input, .top):
            PlayersSection(shell: shell, model: model)
            ControllerTestSection(shell: shell, session: session)
        case (.profiles, .top): UsersSection(shell: shell, model: shell.users, settings: model, session: session)
        case (.library, .top): GameFoldersSection(shell: shell, model: model)
        case (.library, .bottom): DataSection(shell: shell, model: shell.dataFolders, settings: model)
        case (.shortcuts, .top): ShortcutsSection(shell: shell, model: model)
        case (.advanced, .bottom): ResetSection(shell: shell, model: model)
        default: EmptyView()
        }
    }
}

/// A row that states something and offers one or two actions on the right.
private struct ActionRow<Actions: View>: View {
    let title: String
    let detail: String
    var mark: StatusMark.Level?
    var symbol: String?
    @ViewBuilder let actions: () -> Actions

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            if let mark {
                StatusMark(level: mark)
            } else if let symbol {
                Image(systemName: symbol).font(.system(size: 15)).foregroundStyle(.secondary).frame(width: 22)
            }
            VStack(alignment: .leading, spacing: 3) {
                if !title.isEmpty { Text(title).font(.system(size: 13.5, weight: .medium)) }
                if !detail.isEmpty {
                    Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 12)
            actions()
        }
    }
}

// MARK: Firmware

private struct FirmwareSection: View {
    let shell: Shell
    let model: SettingsModel
    let session: SessionModel
    let setup: SetupModel

    var body: some View {
        let status = setup.status
        let busy = shell.state.busy || session.state.active
        SettingsSection("Keys and firmware") {
            ActionRow(title: "Keys",
                      detail: status.keys ? "prod.keys is installed. Encrypted games (NSP, XCI) are ready to play."
                          : "Not installed. Required for NSP, XCI, and NCA files (.nup files and extracted folders don't need keys).",
                      mark: status.keys ? .ok : .attention) {
                Button(status.keys ? "Replace…" : "Install Keys…") { installKeys() }.disabled(busy)
                    .padAction(model, "fw.keys", order: 10, title: status.keys ? "Replace keys" : "Install keys",
                               enabled: !busy) { installKeys() }
            }
            ActionRow(title: "Firmware",
                      detail: status.firmware
                          ? "Version \(status.firmwareVersion.isEmpty ? "unknown" : status.firmwareVersion) installed."
                          : (status.keys ? "Not installed. Needed by some games and system features."
                                         : "Not installed. Install keys first."),
                      mark: status.firmware ? .ok : .attention) {
                Button(status.firmware ? "Replace…" : "Install Firmware…") { installFirmware() }
                    .disabled(busy || !status.keys)
                    .padAction(model, "fw.firmware", order: 20,
                               title: status.firmware ? "Replace firmware" : "Install firmware",
                               enabled: !busy && status.keys) { installFirmware() }
            }
            if !model.setupError.isEmpty {
                Label(model.setupError, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.danger)
            }
            if session.state.active {
                Text("Stop the running game to install keys or firmware.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            }
        } footer: {
            Text("Dump both from your own console. MacGlantine copies them into its data folder and leaves your originals untouched.")
        }
    }

    private func installKeys() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let keys = UTType(filenameExtension: "keys") {
            panel.allowedContentTypes = [keys]
        }
        panel.prompt = "Install Keys"
        panel.message = "Select prod.keys from your console. If title.keys is in the same folder, it will be installed too."
        if panel.runModal() == .OK, let url = panel.url {
            // The same bridge call as the Library's setup screen (synchronous, returns the reason).
            model.setupError = SetupBridge.installKeys(url.path) ?? ""
            shell.setup.refresh()
        }
    }

    private func installFirmware() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.zip, .folder]
        panel.prompt = "Install Firmware"
        panel.message = "Select a firmware folder containing .nca files or a .zip archive. This replaces any existing firmware."
        if panel.runModal() == .OK, let url = panel.url {
            model.setupError = ""
            SetupBridge.installFirmware(url.path)
        }
    }
}

// MARK: Input

private struct PlayersSection: View {
    let shell: Shell
    let model: SettingsModel

    var body: some View {
        let connected = model.players.filter(\.connected)
        SettingsSection("Players") {
            ForEach(connected) { player in
                ActionRow(title: player.name,
                          detail: player.devices.isEmpty ? "No input device mapped" : player.devices.joined(separator: ", "),
                          symbol: player.name == "Handheld" ? "iphone.landscape" : "gamecontroller.fill") {
                    Text(player.type).font(.system(size: 12)).foregroundStyle(.secondary)
                }
            }
            if connected.isEmpty {
                ActionRow(title: "No controller assigned",
                          detail: "Player 1 is using the keyboard. Connect a controller and assign it in Customize Buttons.",
                          mark: .attention) { EmptyView() }
            }
            ActionRow(title: "Customize Buttons",
                      detail: "Configure players, controller types, input devices, and button mappings.",
                      symbol: "slider.horizontal.2.square") {
                Button("Customize Buttons…") { shell.showControllers() }
                    .disabled(shell.state.busy)
            }
        }
    }
}

/// The controllers macOS sees, with the buttons held right now: a quick answer to "is it
/// connected and does it send anything?" before any mapping. Paused while a game runs.
private struct ControllerTestSection: View {
    let shell: Shell
    let session: SessionModel

    var body: some View {
        let watch = shell.controllers
        SettingsSection("Test a controller") {
            if session.state.active {
                Text("Paused while a game is running.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            } else if watch.pads.isEmpty {
                ActionRow(title: "No controller connected",
                          detail: "Pair a controller in System Settings > Bluetooth or connect it via USB.",
                          symbol: "gamecontroller") {
                    Button("Bluetooth Settings…") {
                        if let url = URL(string: "x-apple.systempreferences:com.apple.BluetoothSettings") {
                            NSWorkspace.shared.open(url)
                        }
                    }
                }
            } else {
                ForEach(watch.pads) { pad in
                    HStack(spacing: 12) {
                        Image(systemName: "gamecontroller.fill")
                            .foregroundStyle(pad.pressed.isEmpty ? Color.secondary : Theme.leaf).frame(width: 22)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(pad.name).font(.system(size: 13.5, weight: .medium))
                            Text(pad.pressed.isEmpty ? "Press any button to test."
                                                     : pad.pressed.prefix(4).joined(separator: ", "))
                                .font(.system(size: 12))
                                .foregroundStyle(pad.pressed.isEmpty ? Color.secondary : Theme.leaf)
                        }
                        Spacer()
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        } footer: {
            Text("Button presses appear while this window is active. If your controller shows up here but doesn't work in games, assign it in Customize Buttons.")
        }
        // Hints only: the watch decides from the windows' state (ControllerWatch.sync).
        .onAppear { watch.sync() }
        .onDisappear { watch.sync() }
    }
}

// MARK: Library & Data

private struct GameFoldersSection: View {
    let shell: Shell
    let model: SettingsModel

    var body: some View {
        let added = shell.library.games.filter(\.removable).count
        SettingsSection("Game folders") {
            if model.folders.isEmpty {
                Text("No game folders yet. Add one, or drag games onto the Library.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            }
            ForEach(Array(model.folders.enumerated()), id: \.element.id) { index, folder in
                HStack(spacing: 12) {
                    Image(systemName: "folder.fill").foregroundStyle(.secondary).frame(width: 22)
                    VStack(alignment: .leading, spacing: 2) {
                        Text((folder.path as NSString).lastPathComponent).font(.system(size: 13.5, weight: .medium))
                        Text((folder.path as NSString).abbreviatingWithTildeInPath)
                            .font(.system(size: 11.5)).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle)
                    }
                    Spacer()
                    Toggle("Include subfolders", isOn: Binding(
                        get: { folder.deepScan },
                        set: { SettingsBridge.setGameFolderDeep(folder.path, $0) }))
                        .toggleStyle(.checkbox)
                        .font(.system(size: 12))
                    Button {
                        SettingsBridge.removeGameFolder(folder.path)
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless)
                    .help("Remove from the library (the folder and its games stay on disk)")
                    .accessibilityLabel("Remove folder \((folder.path as NSString).lastPathComponent)")
                }
                .padAction(model, "folder.\(folder.path)", order: 10 + index,
                           title: "Show \((folder.path as NSString).lastPathComponent) in the Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: folder.path)])
                }
                .contextMenu {
                    Button("Show in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: folder.path)])
                    }
                    Button("Remove Folder") { SettingsBridge.removeGameFolder(folder.path) }
                }
            }
            ActionRow(title: "",
                      detail: added > 0
                          ? "\(added) \(added == 1 ? "game was" : "games were") added individually. You can remove \(added == 1 ? "it" : "them") in the Library (right-click > Remove from Library…)."
                          : "Add whole folders to scan automatically, or add individual games.") {
                Button("Add Games…") { shell.addGames() }
                    .padAction(model, "folders.add", order: 500, title: "Add games") { shell.addGames() }
            }
        } footer: {
            Text("Removing a folder only removes it from MacGlantine—your game files stay on disk.")
        }
    }
}

/// Data the app keeps and the user may want back: where it is, how much it is, and a way to
/// clear it that can be taken back (it goes to the Trash). Only while no game runs.
@MainActor @Observable
final class DataFoldersModel {
    struct Kind: Identifiable {
        var id: String
        var title: String
        var detail: String
        var symbol: String
        /// What the confirmation says is lost until the Trash is emptied.
        var warning: String
    }

    static let kinds: [Kind] = [
        Kind(id: "saves", title: "Save data", detail: "Game progress for all user profiles.",
             symbol: "square.and.arrow.down.on.square",
             warning: "All game progress will be moved to the Trash. You can restore it with Put Back in Finder until you empty the Trash."),
        Kind(id: "shaders", title: "Shader caches", detail: "Compiled graphics data; games rebuild it automatically.",
             symbol: "sparkles.rectangle.stack",
             warning: "Games will briefly stutter again while they rebuild their shaders."),
        Kind(id: "mods", title: "Mods and cheats", detail: "Mods and cheats installed for individual games.",
             symbol: "puzzlepiece.extension",
             warning: "Games will run without your mods and cheats until you restore them from the Trash."),
    ]

    private(set) var paths: [String: String] = [:]
    /// Bytes by kind; nil while it is being counted.
    private(set) var sizes: [String: Int64] = [:]
    var error = ""
    /// What was moved to the Trash last (for the line that says so).
    private(set) var trashed = ""

    func reload() {
        paths = Bridge.decode([String: String].self, eg_app_folders_json()) ?? [:]
        for kind in Self.kinds {
            guard let path = paths[kind.id], !path.isEmpty else { continue }
            let id = kind.id
            // Counting walks the folder: off the main thread.
            DispatchQueue.global(qos: .utility).async {
                let bytes = Self.size(of: path)
                DispatchQueue.main.async { MainActor.assumeIsolated { self.sizes[id] = bytes } }
            }
        }
    }

    nonisolated private static func size(of path: String) -> Int64 {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .totalFileAllocatedSizeKey]
        guard let walker = FileManager.default.enumerator(at: URL(fileURLWithPath: path), includingPropertiesForKeys: Array(keys)) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in walker {
            guard let values = try? url.resourceValues(forKeys: keys), values.isRegularFile == true else { continue }
            total += Int64(values.totalFileAllocatedSize ?? 0)
        }
        return total
    }

    func text(_ kind: Kind) -> String {
        guard let bytes = sizes[kind.id] else { return "Counting\u{2026}" }
        return bytes == 0 ? "Empty" : ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    func isEmpty(_ kind: Kind) -> Bool { (sizes[kind.id] ?? 0) == 0 }

    func show(_ kind: Kind) {
        guard let path = paths[kind.id], !path.isEmpty else { return }
        let url = URL(fileURLWithPath: path, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    /// Asks, then moves the folder's contents to the Trash (the folder itself stays).
    func clear(_ kind: Kind, shell: Shell, window: NSWindow?) {
        guard let path = paths[kind.id], !path.isEmpty, shell.canStartGame else { return }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Move \(kind.title.lowercased()) to the Trash?"
        alert.informativeText = "\(text(kind)). \(kind.warning)"
        alert.addButton(withTitle: "Move to Trash")
        alert.addButton(withTitle: "Cancel")
        alert.buttons.first?.hasDestructiveAction = true
        let answer: (NSApplication.ModalResponse) -> Void = { [self] response in
            guard response == .alertFirstButtonReturn, shell.canStartGame else { return }
            let folder = URL(fileURLWithPath: path, isDirectory: true)
            let items = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
            var failed = 0
            for item in items {
                do { try FileManager.default.trashItem(at: item, resultingItemURL: nil) } catch { failed += 1 }
            }
            error = failed == 0 ? "" : "\(failed) \(failed == 1 ? "item" : "items") could not be moved to the Trash."
            trashed = failed == items.count ? "" : kind.title
            Log.write("data: \(kind.id) moved to the Trash (\(items.count - failed) of \(items.count) items)")
            sizes[kind.id] = nil
            reload()
            // Mods are part of what the Library shows for a game.
            if kind.id == "mods" { LibraryBridge.refresh() }
        }
        if let window {
            alert.beginSheetModal(for: window) { response in MainActor.assumeIsolated { answer(response) } }
        } else {
            answer(alert.runModal())
        }
    }
}

private struct DataSection: View {
    let shell: Shell
    let model: DataFoldersModel
    let settings: SettingsModel

    var body: some View {
        let idle = shell.canStartGame
        SettingsSection("Data") {
            ForEach(Array(DataFoldersModel.kinds.enumerated()), id: \.element.id) { index, kind in
                HStack(spacing: 12) {
                    Image(systemName: kind.symbol).font(.system(size: 15)).foregroundStyle(.secondary).frame(width: 22)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(kind.title).font(.system(size: 13.5, weight: .medium))
                        Text(kind.detail).font(.system(size: 12)).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 12)
                    Text(model.text(kind)).font(.numeric(12, weight: .medium)).foregroundStyle(.secondary)
                    Button("Show in Finder") { model.show(kind) }
                        .padAction(settings, "data.\(kind.id)", order: 1000 + index,
                                   title: "Show \(kind.title) in the Finder") { model.show(kind) }
                    Button("Move to Trash\u{2026}") { model.clear(kind, shell: shell, window: shell.settingsNSWindow) }
                        .disabled(!idle || model.isEmpty(kind))
                        .help(idle ? "Moves files to the Trash after confirmation" : "Stop the running game first")
                }
                .accessibilityElement(children: .contain)
            }
            if !model.error.isEmpty {
                Label(model.error, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12)).foregroundStyle(Theme.danger)
            } else if !model.trashed.isEmpty {
                Text("\(model.trashed) moved to the Trash. Use Put Back in Finder to restore.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            }
            ActionRow(title: "Other folders", detail: "Installed content, logs, and screenshots.",
                      symbol: "externaldrive.fill") {
                Button("Data Folder") { Folders.data.show() }
                    .padAction(settings, "data.folder", order: 1100, title: "Show data folder") { Folders.data.show() }
                Button("Logs") { Folders.logs.show() }
                    .padAction(settings, "data.logs", order: 1101, title: "Show logs") { Folders.logs.show() }
                Button("Screenshots") { Folders.screenshots.show() }
                    .padAction(settings, "data.screenshots", order: 1102, title: "Show screenshots") {
                        Folders.screenshots.show()
                    }
            }
        } footer: {
            Text(idle ? "Sizes show current disk usage." : "Stop the running game before clearing data.")
        }
        .onAppear { model.reload() }
    }
}

// MARK: Shortcuts

private struct ShortcutsSection: View {
    let shell: Shell
    let model: SettingsModel

    var body: some View {
        SettingsSection("Keyboard") {
            ForEach(MenuShortcut.all(), id: \.id) { shortcut in
                HStack {
                    Text(shortcut.title).font(.system(size: 13))
                    Spacer()
                    KeyCap(text: shortcut.keys)
                }
            }
        } footer: {
            Text("Menu shortcuts always use Command so they never conflict with keyboard game controls.")
        }
        SettingsSection("Controller hotkeys") {
            GameBarChordRow(model: model)
            ControllerHotkeysSection(model: model, capture: shell.hotkeyCapture)
        }
        .disabled(shell.state.busy)
        .onDisappear { shell.hotkeyCapture.cancel() }
    }
}

/// The buttons that bring up the game bar while playing. The choices are chords no game needs
/// as a chord and no other hotkey contains.
private struct GameBarChordRow: View {
    let model: SettingsModel

    static let name = "Game Bar"
    private static let choices: [(value: String, label: String)] = [
        ("Left_Stick+Right_Stick", "Press both sticks"),
        ("Home+Dpad_Left", "Home + D-pad Left"),
        ("L+R+ZL+ZR", "All four shoulder buttons"),
        ("", "Off"),
    ]

    var body: some View {
        let current = model.hotkeys.first { $0.group == "Main Window" && $0.name == Self.name }?.controller ?? ""
        var options = Self.choices
        if !options.contains(where: { $0.value == current }) {
            options.insert((current, current.replacingOccurrences(of: "+", with: " + ")), at: 0)
        }
        return ActionRow(title: "Open game bar from controller",
                         detail: "Opens the game bar while playing. Navigate it with the D-pad—game input pauses until you close the bar.") {
            ValueMenu(options: options, selection: current, width: 230, name: "Game bar from the controller") {
                SettingsBridge.setControllerHotkey(Self.name, $0)
                model.reload()
            }
        }
        .padAction(model, "hotkey.gamebar", order: 5,
                   title: "Game bar: \(options.first { $0.value == current }?.label ?? current)",
                   change: { right in step(options, current, right ? 1 : -1) },
                   press: { step(options, current, 1) })
    }

    /// The choice before or after (the controller's left and right).
    private func step(_ options: [(value: String, label: String)], _ current: String, _ delta: Int) {
        guard let at = options.firstIndex(where: { $0.value == current }) else { return }
        let next = options[(at + delta + options.count) % options.count].value
        SettingsBridge.setControllerHotkey(Self.name, next)
        model.reload()
    }
}

private struct KeyCap: View {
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

/// Key equivalents of the native menu bar, read from NSApp.mainMenu.
struct MenuShortcut {
    var id: String
    var title: String
    var keys: String

    @MainActor
    static func all() -> [MenuShortcut] {
        var list: [MenuShortcut] = []
        func walk(_ menu: NSMenu, _ path: String) {
            for item in menu.items {
                // The standard Edit and Window commands are left out.
                if path.isEmpty, ["Edit", "Window"].contains(item.title) { continue }
                if let submenu = item.submenu {
                    walk(submenu, path.isEmpty ? item.title : path)
                } else if !item.keyEquivalent.isEmpty, !item.isHidden {
                    let title = item.title.isEmpty ? path : "\(path): \(item.title)"
                    list.append(MenuShortcut(id: "\(list.count)", title: title,
                                             keys: describe(item.keyEquivalentModifierMask, item.keyEquivalent)))
                }
            }
        }
        if let menu = NSApp.mainMenu {
            walk(menu, "")
        }
        return list
    }

    private static func describe(_ mask: NSEvent.ModifierFlags, _ key: String) -> String {
        var text = ""
        if mask.contains(.control) { text += "⌃" }
        if mask.contains(.option) { text += "⌥" }
        if mask.contains(.shift) || key != key.lowercased() { text += "⇧" }
        if mask.contains(.command) { text += "⌘" }
        switch key {
        case "\u{1b}": text += "Esc"
        case "\r": text += "↩"
        case " ": text += "Space"
        default: text += key.uppercased()
        }
        return text
    }
}

// MARK: Advanced

private struct ResetSection: View {
    let shell: Shell
    let model: SettingsModel

    var body: some View {
        SettingsSection("Reset") {
            ActionRow(title: "Reset all settings",
                      detail: "Restores all standard and advanced settings to defaults. Game folders, controllers, users, per-game settings, and developer switches are kept.",
                      symbol: "arrow.counterclockwise") {
                Button("Reset All Settings…") { confirm() }
            }
            if !model.resetError.isEmpty {
                Label(model.resetError, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.amber)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func confirm() {
        let changed = model.items.filter { !$0.isDeveloper && $0.modified && !$0.locked }
        let alert = NSAlert()
        alert.messageText = "Reset \(changed.count) \(changed.count == 1 ? "setting" : "settings") to defaults?"
        alert.informativeText = "All modified standard and advanced settings will be reset. Game folders, controller mappings, users, per-game settings, developer switches, and environment overrides are kept."
        alert.addButton(withTitle: "Reset")
        alert.addButton(withTitle: "Cancel")
        alert.alertStyle = .warning
        if alert.runModal() == .alertFirstButtonReturn {
            model.resetAll()
        }
    }
}

// MARK: Developer

struct SwitchesView: View {
    @Bindable var model: SettingsModel
    let session: SessionModel

    var body: some View {
        let rows = model.switchesRows
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Text("Switches").font(.title2.bold())
                Spacer()
                Button("Copy as Environment Lines") { model.copyEnvironmentLines(rows) }
                    .help("NAME=value lines of the shown env switches that are set")
                Button("Copy as JSON") { model.copyJSON(rows) }
                    .help("The shown rows with value, default, source and apply class")
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)
            HStack(spacing: 10) {
                TextField("Filter by name, label or description", text: $model.switchesSearch)
                    .textFieldStyle(.roundedBorder)
                Picker("Subsystem", selection: $model.switchesSubsystem) {
                    Text("All").tag("")
                    ForEach(model.subsystems, id: \.self) { Text($0).tag($0) }
                }
                .fixedSize()
                Toggle("Modified only", isOn: $model.switchesModifiedOnly)
                    .toggleStyle(.checkbox)
                Text("\(rows.count) rows").foregroundStyle(.secondary).font(.caption)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            Table(rows) {
                TableColumn("Name") { item in
                    HStack(spacing: 5) {
                        Circle().fill(item.modified ? Color.accentColor : .clear).frame(width: 6, height: 6)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(item.info.name).font(.body.monospaced())
                            Text(item.info.description.isEmpty ? item.info.label : item.info.description)
                                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        }
                    }
                    .help(item.info.description)
                    .contextMenu { SettingMenu(model: model, item: item) }
                }
                .width(min: 200, ideal: 250)
                TableColumn("Value") { item in
                    VStack(alignment: .leading, spacing: 1) {
                        SettingControl(model: model, item: item, gameRunning: session.state.active, width: 150)
                            .controlSize(.small)
                            .disabled(item.locked)
                            // The table reuses its cells while it scrolls: a control belongs to
                            // its row, and nothing in it animates because a row came into view.
                            .id(item.id)
                            .transaction { $0.animation = nil }
                        if let error = model.errors[item.id] {
                            Text(error).font(.caption2).foregroundStyle(.red)
                        } else if item.pendingRelaunch || item.pendingStart {
                            Text("pending").font(.caption2).foregroundStyle(Color.accentColor)
                        }
                    }
                }
                .width(min: 150, ideal: 155)
                TableColumn("Default") { item in
                    Text(item.label(of: item.defaultValue.isEmpty && item.isEnv ? nil : item.defaultValue))
                        .font(.caption.monospaced()).foregroundStyle(.secondary)
                }
                .width(min: 50, ideal: 60)
                TableColumn("Applies") { item in
                    Text(item.applyText).font(.caption)
                }
                .width(min: 70, ideal: 85)
                TableColumn("Source") { item in
                    Text(item.sourceText).font(.caption)
                        .foregroundStyle(item.locked ? Color.orange : Color.secondary)
                }
                .width(min: 70, ideal: 95)
                TableColumn("Risk") { item in
                    Text(item.info.risk == "none" ? "" : item.info.risk).font(.caption)
                        .foregroundStyle(item.info.risk == "crash" ? Color.red : Color.secondary)
                }
                .width(min: 40, ideal: 50)
            }
        }
    }
}

struct BuildInfoView: View {
    let model: SettingsModel

    var body: some View {
        let groups = Dictionary(grouping: model.buildInfo, by: \.group)
        let order = model.buildInfo.map(\.group).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
        VStack(alignment: .leading, spacing: 0) {
            Form {
                Section {
                    HStack {
                        Text("Build Info").font(.title2.bold())
                        Spacer()
                        Button("Copy") {
                            let text = (driverLines + model.buildInfo.map { "\($0.group) / \($0.name): \($0.value)" })
                                .joined(separator: "\n")
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(text + "\n", forType: .string)
                        }
                    }
                }
                ForEach(order, id: \.self) { group in
                    Section(group) {
                        ForEach(groups[group] ?? []) { item in
                            LabeledContent(item.name) {
                                Text(item.value).font(.body.monospaced()).textSelection(.enabled)
                                    .multilineTextAlignment(.trailing)
                            }
                        }
                    }
                }
                if let about = model.about {
                    Section("Graphics driver") {
                        LabeledContent("Driver") { Text(about.driver.isEmpty ? "-" : about.driver).textSelection(.enabled) }
                        if !about.driverDetail.isEmpty {
                            LabeledContent("Detail") {
                                Text(about.driverDetail).font(.caption.monospaced()).textSelection(.enabled)
                                    .multilineTextAlignment(.trailing)
                            }
                        }
                        LabeledContent("Machine") { Text("\(about.machine), \(about.os)") }
                    }
                }
                Section {
                    Text("Build constants are fixed when MacGlantine is compiled; changing one needs a new build.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .formStyle(.grouped)
        }
    }

    private var driverLines: [String] {
        guard let about = model.about else { return [] }
        return ["Driver: \(about.driver)", "Driver detail: \(about.driverDetail)",
                "Machine: \(about.machine), \(about.os)"]
    }
}
