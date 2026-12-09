// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings > Users: the console's users (who plays, names, pictures). Changes are saved at once.
// Removing a user keeps the save data, so "Undo" puts the same user back.

import AppKit
import GlantineBridge
import SwiftUI
import UniformTypeIdentifiers

struct ConsoleUser: Decodable, Identifiable, Hashable {
    var index: Int
    var uuid: String
    var name: String
    /// Path of the picture (JPEG), "" when the user has none.
    var image: String
    var id: String { uuid }
}

struct ConsoleUsers: Decodable, Equatable {
    var current = 0
    var max = 8
    /// Why users cannot be changed right now ("" = they can).
    var locked = ""
    var users: [ConsoleUser] = []
}

enum UsersBridge {
    static func list() -> ConsoleUsers { Bridge.decode(ConsoleUsers.self, eg_users_json()) ?? ConsoleUsers() }
    /// Each returns the reason when it failed.
    static func add(_ name: String, image: String = "", uuid: String = "") -> String? {
        failure(eg_users_add(name, image, uuid))
    }
    static func rename(_ uuid: String, _ name: String) -> String? { failure(eg_users_rename(uuid, name)) }
    static func setImage(_ uuid: String, _ path: String) -> String? { failure(eg_users_set_image(uuid, path)) }
    static func remove(_ uuid: String) -> String? { failure(eg_users_remove(uuid)) }
    static func select(_ index: Int) { eg_users_select(Int32(index)) }

    private static func failure(_ pointer: UnsafeMutablePointer<CChar>?) -> String? {
        let text = Bridge.take(pointer)
        return text.isEmpty ? nil : text
    }
}

@MainActor @Observable
final class UsersModel {
    private(set) var state = ConsoleUsers()
    var error = ""
    /// The user whose name is being typed.
    var renaming: String?
    var draft = ""
    /// The user removed last (Undo puts it back).
    private(set) var removed: ConsoleUser?

    func reload() {
        state = UsersBridge.list()
    }

    private func run(_ action: () -> String?) {
        error = action() ?? ""
        if !error.isEmpty { NSSound.beep() }
        reload()
    }

    func add() {
        let known = Set(state.users.map(\.uuid))
        var number = state.users.count + 1
        while state.users.contains(where: { $0.name == "Player \(number)" }) { number += 1 }
        run { UsersBridge.add("Player \(number)") }
        // The new user's name is selected for typing right away.
        if let created = state.users.first(where: { !known.contains($0.uuid) }) {
            beginRename(created)
        }
    }

    func beginRename(_ user: ConsoleUser) {
        draft = user.name
        renaming = user.uuid
    }

    func commitRename() {
        guard let uuid = renaming else { return }
        renaming = nil
        let name = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let user = state.users.first(where: { $0.uuid == uuid }), !name.isEmpty, name != user.name else { return }
        run { UsersBridge.rename(uuid, name) }
    }

    func remove(_ user: ConsoleUser) {
        renaming = nil
        run { UsersBridge.remove(user.uuid) }
        if error.isEmpty { removed = user }
    }

    func undoRemove() {
        guard let user = removed else { return }
        removed = nil
        run { UsersBridge.add(user.name, uuid: user.uuid) }
    }

    func forgetRemoved() { removed = nil }

    func select(_ user: ConsoleUser) {
        UsersBridge.select(user.index)
        reload()
    }

    func choosePicture(_ user: ConsoleUser, window: NSWindow?) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Picture"
        panel.message = "Choose a picture for \(user.name). It is cropped to a square."
        let use: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard response == .OK, let url = panel.url, let self else { return }
            guard let file = Self.squareJPEG(url) else {
                self.error = "The picture could not be read."
                NSSound.beep()
                return
            }
            self.run { UsersBridge.setImage(user.uuid, file) }
            try? FileManager.default.removeItem(atPath: file)
        }
        if let window {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { use(response) } }
        } else {
            use(panel.runModal())
        }
    }

    /// The picture as the console stores it: a 256-pixel square JPEG (centre crop), in a
    /// temporary file.
    private static func squareJPEG(_ url: URL) -> String? {
        guard let source = NSImage(contentsOf: url),
              let cg = source.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
        let side = min(cg.width, cg.height)
        let crop = CGRect(x: (cg.width - side) / 2, y: (cg.height - side) / 2, width: side, height: side)
        guard let square = cg.cropping(to: crop),
              let context = CGContext(data: nil, width: 256, height: 256, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.interpolationQuality = .high
        context.draw(square, in: CGRect(x: 0, y: 0, width: 256, height: 256))
        guard let scaled = context.makeImage(),
              let data = NSBitmapImageRep(cgImage: scaled).representation(using: .jpeg, properties: [.compressionFactor: 0.92])
        else { return nil }
        let file = NSTemporaryDirectory() + "user-picture-\(UUID().uuidString).jpg"
        return (try? data.write(to: URL(fileURLWithPath: file))) != nil ? file : nil
    }
}

struct UsersSection: View {
    let shell: Shell
    let model: UsersModel
    let settings: SettingsModel
    let session: SessionModel

    /// Registry rows this section shows itself (the pane does not list them again).
    static let ownRows: Set<String> = ["current_user", "ui.select_user_on_boot"]

    @FocusState private var nameFocused: Bool

    var body: some View {
        let state = model.state
        let locked = !state.locked.isEmpty
        SettingsSection("Users") {
            ForEach(Array(state.users.enumerated()), id: \.element.id) { index, user in
                row(user, current: user.index == state.current, locked: locked, only: state.users.count == 1)
                    .padAction(settings, "user.\(user.uuid)", order: 10 + index,
                               title: user.index == state.current ? "\(user.name) is the current user"
                                                                  : "Make \(user.name) the current user",
                               enabled: !locked) {
                        // By uuid now: a removal before may have moved its index.
                        if let now = model.state.users.first(where: { $0.uuid == user.uuid }) { model.select(now) }
                    }
            }
            if let removed = model.removed {
                HStack(spacing: 10) {
                    Image(systemName: "person.crop.circle.badge.minus").foregroundStyle(.secondary).frame(width: 22)
                    Text("\u{201C}\(removed.name)\u{201D} was removed. The save data is kept.")
                        .font(.system(size: 12.5)).foregroundStyle(.secondary)
                    Spacer()
                    Button("Undo") { model.undoRemove() }.disabled(locked)
                        .padAction(settings, "users.undo", order: 200, title: "Undo removing \(removed.name)",
                                   enabled: !locked) { model.undoRemove() }
                    Button {
                        model.forgetRemoved()
                    } label: { Image(systemName: "xmark") }
                        .buttonStyle(.borderless)
                        .accessibilityLabel("Dismiss")
                }
                .transition(.glide(y: -6))
            }
            HStack(spacing: 12) {
                if !model.error.isEmpty {
                    Label(model.error, systemImage: "exclamationmark.triangle.fill")
                        .font(.system(size: 12)).foregroundStyle(Theme.danger)
                        .fixedSize(horizontal: false, vertical: true)
                } else if locked {
                    Text(state.locked).font(.system(size: 12)).foregroundStyle(.secondary)
                } else {
                    Text(state.users.count >= state.max ? "The console holds at most \(state.max) users."
                                                        : "Each user has their own save data.")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                }
                Spacer(minLength: 12)
                Button("Add User") {
                    model.add()
                    nameFocused = true
                }
                .disabled(locked || state.users.count >= state.max)
                .padAction(settings, "users.add", order: 210, title: "Add a user",
                           enabled: !locked && state.users.count < state.max) {
                    model.add()
                    nameFocused = true
                }
            }
            if let ask = settings.item("ui.select_user_on_boot") {
                SettingRow(model: settings, item: ask, gameRunning: session.state.active).id(ask.id)
                    .padSetting(settings, ask.id, order: 220, title: ask.info.label)
            }
        }
        .animation(Motion.calm, value: state.users)
        .animation(Motion.calm, value: model.removed)
        .onAppear { model.reload() }
    }

    private func row(_ user: ConsoleUser, current: Bool, locked: Bool, only: Bool) -> some View {
        HStack(spacing: 12) {
            Button {
                model.select(user)
            } label: {
                Image(systemName: current ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 16))
                    .foregroundStyle(current ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(.tertiary))
                    .pops(on: current)
            }
            .buttonStyle(.plain)
            .disabled(locked)
            .help(current ? "\(user.name) is the current user" : "Make \(user.name) the current user")
            .accessibilityLabel(current ? "\(user.name), current user" : "Make \(user.name) the current user")
            .accessibilityAddTraits(current ? .isSelected : [])
            Avatar(user: user).frame(width: 34, height: 34)
            if model.renaming == user.uuid {
                TextField("Name", text: Binding(get: { model.draft }, set: { model.draft = String($0.prefix(32)) }))
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 240)
                    .focused($nameFocused)
                    .onSubmit { model.commitRename() }
                    .onExitCommand { model.renaming = nil }
                    .onChange(of: nameFocused) { _, focused in if !focused { model.commitRename() } }
                    .onAppear { nameFocused = true }
            } else {
                VStack(alignment: .leading, spacing: 1) {
                    Text(user.name).font(.system(size: 13.5, weight: .medium))
                    if current {
                        Text("Current user").font(.system(size: 11.5)).foregroundStyle(.secondary)
                    }
                }
            }
            Spacer(minLength: 12)
            Menu {
                actions(user, locked: locked, only: only)
            } label: {
                Image(systemName: "ellipsis.circle").font(.system(size: 14))
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .disabled(locked)
            .accessibilityLabel("Actions for \(user.name)")
        }
        .contextMenu { actions(user, locked: locked, only: only) }
    }

    @ViewBuilder
    private func actions(_ user: ConsoleUser, locked: Bool, only: Bool) -> some View {
        Button("Rename") {
            model.beginRename(user)
            nameFocused = true
        }
        .disabled(locked)
        Button("Change Picture…") { model.choosePicture(user, window: NSApp.keyWindow) }.disabled(locked)
        Divider()
        Button("Remove User", role: .destructive) { model.remove(user) }.disabled(locked || only)
    }
}

/// "Ask for a user at every game start": who plays this time. With the pointer, the keyboard
/// (Return takes the marked user, Escape cancels) or a controller (up and down mark, A takes, B
/// cancels: the Library's Play by controller leads here, so the controller leads on and back).
@MainActor @Observable
final class WhoPlaysModel {
    let users: ConsoleUsers
    let title: String
    /// The marked user (starts on the one who played last).
    var marked: Int
    /// A controller is used here: its buttons are shown.
    var padShown = false
    @ObservationIgnored let choose: (ConsoleUser) -> Void
    @ObservationIgnored let cancel: () -> Void

    init(users: ConsoleUsers, title: String, choose: @escaping (ConsoleUser) -> Void, cancel: @escaping () -> Void) {
        self.users = users
        self.title = title
        marked = users.current
        self.choose = choose
        self.cancel = cancel
    }

    func move(_ delta: Int) {
        padShown = true
        guard !users.users.isEmpty else { return }
        let indices = users.users.map(\.index)
        let at = indices.firstIndex(of: marked) ?? 0
        marked = indices[min(max(at + delta, 0), indices.count - 1)]
    }

    func accept() {
        if let user = users.users.first(where: { $0.index == marked }) { choose(user) }
    }
}

struct WhoPlaysSheet: View {
    let model: WhoPlaysModel

    var body: some View {
        let users = model.users
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("BEFORE THE GAME STARTS").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                Text("Who is playing?").font(.display(18))
                if !model.title.isEmpty {
                    Text(model.title).font(.system(size: 12.5)).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            VStack(spacing: 4) {
                ForEach(users.users) { user in
                    let marked = user.index == model.marked
                    Button {
                        model.choose(user)
                    } label: {
                        HStack(spacing: 12) {
                            Avatar(user: user).frame(width: 36, height: 36)
                            Text(user.name).font(.system(size: 14, weight: .medium))
                            Spacer()
                            if user.index == users.current {
                                Text("Played last").font(.system(size: 11.5)).foregroundStyle(.secondary)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous)
                            .fill(Color.primary.opacity(marked ? 0.12 : 0.05)))
                        .overlay(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous)
                            .strokeBorder(Theme.accent.opacity(marked ? 0.55 : 0), lineWidth: 1.5))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .keyboardShortcut(marked ? .defaultAction : nil)
                    .accessibilityLabel(user.index == users.current ? "\(user.name), played last" : user.name)
                    .accessibilityAddTraits(marked ? .isSelected : [])
                }
            }
            .animation(Motion.quick, value: model.marked)
            HStack {
                if model.padShown {
                    PadHint(title: "", keys: [(.rows, "User"), (.accept, "Play"), (.back, "Cancel")])
                } else {
                    Text("Settings > Users turns this question off.")
                        .font(.system(size: 11.5)).foregroundStyle(.tertiary)
                }
                Spacer()
                Button("Cancel", role: .cancel) { model.cancel() }.keyboardShortcut(.cancelAction)
            }
        }
        .padding(22)
        .frame(width: 400)
        .surface()
        .tint(Theme.tint)
    }
}

/// A user's picture; without one, the initial of the name on a tile, so users without pictures
/// still differ at a glance.
struct Avatar: View {
    let user: ConsoleUser

    var body: some View {
        Group {
            if !user.image.isEmpty, let image = NSImage(contentsOfFile: user.image) {
                Image(nsImage: image).resizable().interpolation(.high).scaledToFill()
            } else {
                GeometryReader { box in
                    ZStack {
                        Color.primary.opacity(0.09)
                        Text(String(user.name.trimmingCharacters(in: .whitespaces).prefix(1)).uppercased())
                            .font(.display(box.size.height * 0.46))
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .clipShape(Circle())
        .overlay(Circle().strokeBorder(Theme.hairline, lineWidth: 1))
        .accessibilityHidden(true)
    }
}
