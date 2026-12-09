// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Save history in the Library (eg_bridge.h "Save history"): the picture of where the player
// last stopped behind the stage, and the line the Dock menu shows under "Continue".

import AppKit
import SwiftUI

/// The last picture of the game in focus, as a soft light behind the Library: filling the
/// window, blurred, toned towards the canvas so text on it stays readable, and drifting slowly
/// (still with Reduce Motion). Nothing when the game has no picture.
struct LastFrameBackdrop: View {
    let path: String
    var strength = 1.0
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if let image = LastFrameImages.image(path) {
            GeometryReader { geometry in
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    // A slow breath (30 s each way); still with Reduce Motion.
                    .phaseAnimator(reduceMotion ? [false] : [false, true]) { picture, drifted in
                        picture.scaleEffect(drifted ? 1.04 : 1.0)
                    } animation: { _ in
                        .easeInOut(duration: 30)
                    }
                    .blur(radius: 40, opaque: true)
                    .clipped()
            }
            .overlay(Theme.canvas.opacity(scheme == .dark ? 0.5 : 0.6))
            .opacity(0.9 * strength * Theme.ambient)
            .ignoresSafeArea()
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
    }
}

/// Decoded pictures by path and modification date (a copy of a session that did not save
/// replaces its picture in place).
@MainActor
enum LastFrameImages {
    private static var cache: [String: (Date, NSImage)] = [:]

    static func image(_ path: String) -> NSImage? {
        guard !path.isEmpty,
              let modified = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date
        else { return nil }
        if let (date, image) = cache[path], date == modified { return image }
        guard let image = NSImage(contentsOfFile: path) else { return nil }
        if cache.count > 48 { cache.removeAll() }
        cache[path] = (modified, image)
        return image
    }
}

enum HistoryText {
    /// "Last played 2 hr. ago · 42 min" for the game's newest kept session; nil without one.
    /// The Dock menu's subtitle under "Continue ‹title›".
    static func dockSubtitle(_ game: LibraryGame) -> String? {
        guard game.lastSession > 0 else { return nil }
        let when = Date(timeIntervalSince1970: TimeInterval(game.lastSession))
        let relative = RelativeDateTimeFormatter()
        relative.unitsStyle = .short
        var text = "Last played \(relative.localizedString(for: when, relativeTo: Date()))"
        if game.lastSessionPlayed >= 60 {
            let duration = DateComponentsFormatter()
            duration.unitsStyle = .short
            duration.allowedUnits = game.lastSessionPlayed >= 3600 ? [.hour, .minute] : [.minute]
            if let played = duration.string(from: TimeInterval(game.lastSessionPlayed)) {
                text += " · \(played)"
            }
        }
        return text
    }
}

// MARK: - The history sheet

/// What a controller (or the UI script) does in the history sheet.
enum HistoryPadInput {
    case left, right, accept, back, undo
}

/// The game's kept saves as the sheet shows them, and what the sheet is asking.
@MainActor @Observable
final class HistoryModel {
    let game: LibraryGame
    private(set) var list = HistoryList(sessions: [], undo: "", bytes: 0, pending: false)
    /// The card in focus (index into list.sessions).
    var selected = 0
    /// "Replace your current save…?" is up for the selected card.
    var confirming = false
    /// "Delete all kept copies…?" is up.
    var clearing = false
    /// After a restore: what was brought back; Undo is offered while it shows.
    private(set) var restored: String?
    private(set) var error = ""
    /// A controller steered the sheet: its button hints show.
    var padShown = false

    init(game: LibraryGame) {
        self.game = game
        reload()
    }

    func reload() {
        list = HistoryBridge.list(game)
        selected = min(selected, max(list.sessions.count - 1, 0))
    }

    var current: HistorySession? { list.sessions.indices.contains(selected) ? list.sessions[selected] : nil }
    var gameRunning: Bool { Shell.shared?.session.state.active ?? false }
    var canRestore: Bool { current?.restorable == true && !gameRunning && !list.pending }

    func move(_ dx: Int) {
        guard !confirming, !clearing, !list.sessions.isEmpty else { return }
        selected = min(max(selected + dx, 0), list.sessions.count - 1)
    }

    func askRestore() {
        guard canRestore else { return }
        error = ""
        confirming = true
    }

    func restore() {
        guard let item = current, canRestore else { return }
        confirming = false
        let reason = HistoryBridge.restore(game, item.id)
        if reason.isEmpty {
            restored = HistoryFormat.when(item.ended)
            error = ""
        } else {
            error = reason
        }
        reload()
        selected = 0
    }

    func undo() {
        guard restored != nil, !gameRunning else { return }
        let reason = HistoryBridge.undo(game)
        error = reason
        if reason.isEmpty { restored = nil }
        reload()
    }

    func keepAsIs() {
        error = HistoryBridge.keepAsIs()
        reload()
    }

    func askClear() {
        guard !list.sessions.isEmpty else { return }
        error = ""
        clearing = true
    }

    func clear() {
        clearing = false
        error = HistoryBridge.clear(game)
        restored = nil
        reload()
    }

    /// One controller press. False: the sheet closes (back with nothing to cancel).
    func pad(_ input: HistoryPadInput) -> Bool {
        padShown = true
        switch input {
        case .left: move(-1)
        case .right: move(1)
        case .accept:
            if clearing { clear() } else if confirming { restore() } else { askRestore() }
        case .back:
            if confirming || clearing {
                confirming = false
                clearing = false
            } else {
                return false
            }
        case .undo: undo()
        }
        return true
    }
}

enum HistoryFormat {
    /// "Today 21:14", "Yesterday 09:02", "Tue 14:02", "3 Dec 14:02".
    static func when(_ unix: Int64) -> String {
        let date = Date(timeIntervalSince1970: TimeInterval(unix))
        let calendar = Calendar.current
        let time = date.formatted(date: .omitted, time: .shortened)
        if calendar.isDateInToday(date) { return "Today \(time)" }
        if calendar.isDateInYesterday(date) { return "Yesterday \(time)" }
        let formatter = DateFormatter()
        let days = calendar.dateComponents([.day], from: date, to: Date()).day ?? 99
        formatter.setLocalizedDateFormatFromTemplate(days < 6 ? "EEE" : "d MMM")
        return "\(formatter.string(from: date)) \(time)"
    }

    static func played(_ seconds: Int64) -> String? {
        guard seconds >= 60 else { return nil }
        let formatter = DateComponentsFormatter()
        formatter.unitsStyle = .short
        formatter.allowedUnits = seconds >= 3600 ? [.hour, .minute] : [.minute]
        return formatter.string(from: TimeInterval(seconds)).map { "Played \($0)" }
    }

    static func tag(_ item: HistorySession) -> String? {
        switch item.kind {
        case "before_restore": "Before restore"
        case "before_move_in": "Before Move-in"
        default: item.unclean ? "Kept at start" : nil
        }
    }
}

/// Save History: the game's kept saves as cards, newest first. Restore asks first and keeps the
/// current save (Undo while the banner shows). The controller: left/right choose, A restores
/// (A again confirms, B cancels), Y undoes, B closes.
struct HistorySheet: View {
    let shell: Shell
    let model: HistoryModel

    var body: some View {
        let game = model.game
        let users = Set(model.list.sessions.map(\.userName)).count
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                GameArtwork(game: game, artwork: shell.library.artwork, side: 44, badges: false)
                VStack(alignment: .leading, spacing: 2) {
                    Text("SAVE HISTORY").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                    Text(game.displayTitle).font(.display(20)).lineLimit(1)
                }
                Spacer()
                if model.list.bytes > 0 {
                    Text("\(ByteCountFormatter.string(fromByteCount: model.list.bytes, countStyle: .file)) kept")
                        .font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)
            Rectangle().fill(Theme.hairline).frame(height: 1)

            if model.list.pending {
                notice("Restoring this game's save was interrupted and could not be undone. Nothing was changed since; the game starts again once you keep the save as it is now.",
                       action: "Keep the Save As It Is") { model.keepAsIs() }
            } else if let restored = model.restored {
                notice("Restored the save from \(restored).", action: "Undo", hint: model.padShown ? "Y" : nil) {
                    model.undo()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
            }

            if model.list.sessions.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "clock.arrow.circlepath").font(.system(size: 30, weight: .light))
                        .foregroundStyle(.tertiary)
                    Text("A copy of the save is kept each time you stop playing.")
                        .font(.system(size: 13)).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView(.horizontal, showsIndicators: false) {
                        LazyHStack(spacing: 16) {
                            ForEach(Array(model.list.sessions.enumerated()), id: \.element.id) { index, item in
                                HistoryCard(game: game, artwork: shell.library.artwork, item: item,
                                            selected: index == model.selected, showUser: users > 1)
                                    .id(item.id)
                                    .onTapGesture {
                                        withAnimation(Motion.quick) { model.selected = index }
                                    }
                            }
                        }
                        .padding(.horizontal, 22)
                        .padding(.vertical, 18)
                    }
                    .onChange(of: model.selected) { _, index in
                        guard model.list.sessions.indices.contains(index) else { return }
                        withAnimation(Motion.calm) { proxy.scrollTo(model.list.sessions[index].id, anchor: .center) }
                    }
                }
                .frame(maxHeight: .infinity)
            }

            if !model.error.isEmpty {
                Text(model.error).font(.system(size: 12)).foregroundStyle(Theme.danger)
                    .padding(.horizontal, 22).padding(.bottom, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            Rectangle().fill(Theme.hairline).frame(height: 1)
            footer
                .padding(.horizontal, 22)
                .padding(.vertical, 14)
        }
        .frame(width: 640, height: 420)
        .surface(shell.library.artwork.palette(for: game), strength: 0.55)
        .animation(Motion.calm, value: model.confirming)
        .animation(Motion.calm, value: model.clearing)
        .animation(Motion.calm, value: model.restored)
    }

    @ViewBuilder private var footer: some View {
        if model.confirming, let item = model.current {
            HStack(spacing: 10) {
                Text("Replace your current save with the one from \(HistoryFormat.when(item.ended))? Your current save is kept, so you can undo this.")
                    .font(.system(size: 12.5)).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Cancel") { model.confirming = false }.keyboardShortcut(.cancelAction)
                Button(model.padShown ? "Restore  Ⓐ" : "Restore") { model.restore() }
                    .keyboardShortcut(.defaultAction)
            }
        } else if model.clearing {
            HStack(spacing: 10) {
                Text("Delete all \(model.list.sessions.count) kept copies of this game's save? Your current save stays as it is.")
                    .font(.system(size: 12.5)).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Cancel") { model.clearing = false }.keyboardShortcut(.cancelAction)
                Button("Delete", role: .destructive) { model.clear() }
            }
        } else {
            HStack(spacing: 10) {
                Button("Clear Save History…") { model.askClear() }
                    .disabled(model.list.sessions.isEmpty || model.list.pending)
                Spacer()
                if model.padShown {
                    Text("◀ ▶ Choose   Ⓑ Close").font(.system(size: 11)).foregroundStyle(.secondary)
                }
                Button("Close") { shell.endHistory() }.keyboardShortcut(.cancelAction)
                Button(model.padShown ? "Restore…  Ⓐ" : "Restore…") { model.askRestore() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!model.canRestore)
                    .help(model.gameRunning ? "Stop the game to restore a save"
                          : model.current?.restorable == false ? "The user who played is no longer on this Mac" : "")
            }
        }
    }

    private func notice(_ text: String, action: String, hint: String? = nil,
                        perform: @escaping () -> Void) -> some View {
        HStack(spacing: 10) {
            Text(text).font(.system(size: 12.5)).fixedSize(horizontal: false, vertical: true)
            Spacer()
            Button(hint.map { "\(action)  \($0)" } ?? action, action: perform)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 10)
        .background(Theme.accent.opacity(0.08))
    }
}

/// One kept save: its picture (else the game's artwork, dimmed), when, how long, and a tag for
/// the copies the app took on its own. The card in focus lifts.
struct HistoryCard: View {
    let game: LibraryGame
    let artwork: ArtworkCache
    let item: HistorySession
    let selected: Bool
    let showUser: Bool

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 12, style: .continuous)
        VStack(alignment: .leading, spacing: 8) {
            ZStack {
                if let image = LastFrameImages.image(item.picture) {
                    Image(nsImage: image).resizable().aspectRatio(contentMode: .fill)
                } else {
                    GameArtwork(game: game, artwork: artwork, side: 124, badges: false).opacity(0.45)
                }
            }
            .frame(width: 220, height: 124)
            .clipShape(shape)
            .overlay(alignment: .topLeading) {
                if let tag = HistoryFormat.tag(item) {
                    Text(tag).font(.system(size: 10.5, weight: .semibold))
                        .padding(.horizontal, 7).padding(.vertical, 3)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(8)
                }
            }
            .overlay { shape.strokeBorder(Color.primary.opacity(selected ? 0.55 : 0.08), lineWidth: selected ? 2 : 1) }
            VStack(alignment: .leading, spacing: 2) {
                Text(HistoryFormat.when(item.ended)).font(.system(size: 13, weight: .semibold, design: .rounded))
                HStack(spacing: 6) {
                    if let played = HistoryFormat.played(item.playedSeconds) { Text(played) }
                    if showUser, !item.userName.isEmpty { Text(item.userName) }
                }
                .font(.system(size: 11.5)).foregroundStyle(.secondary)
            }
        }
        .frame(width: 220)
        .scaleEffect(selected ? 1 + 0.03 * Motion.travel : 1)
        .shadow(color: .black.opacity(selected ? 0.22 : 0), radius: 14, y: 6)
        .animation(Motion.quick, value: selected)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
