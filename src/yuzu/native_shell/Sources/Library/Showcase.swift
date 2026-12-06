// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Library's showcase: the game in focus as a hero (artwork, title, what you can do with it)
// and the cover tiles of the grid. The window takes the focused game's ambient colours
// (LibraryView puts AmbientBackdrop behind this).

import AppKit
import SwiftUI

/// The game in focus: large artwork, title, one line of facts, Play and the actions next to it.
struct HeroView: View {
    let shell: Shell
    let model: LibraryModel
    let game: LibraryGame
    let palette: AmbientPalette
    /// The window is narrow: smaller artwork and title.
    let compact: Bool

    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var running: Bool { shell.session.state.active && shell.session.path == game.path }

    var body: some View {
        let art: CGFloat = compact ? 156 : 224
        HStack(alignment: .center, spacing: compact ? 22 : 34) {
            GameArtwork(game: game, artwork: model.artwork, side: art, badges: false)
                .shadow(color: palette.primary.color.opacity(0.5 * Theme.ambient), radius: 44, y: 20)
                .shadow(color: .black.opacity(0.4), radius: 14, y: 8)
                .onTapGesture(count: 2) { GameActions.play(shell, game) }
                // The launch stage's cover starts here and takes this one's place.
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(LibraryLayout.space)) } action: { frame in
                    model.coverFrames[game.id] = frame
                }
                .opacity(model.launchCoverUp && model.launching == game.path ? 0 : 1)
                // Another game takes the stage: its cover grows in, the old one fades.
                .id(game.id)
                .transition(reduceMotion ? .opacity : .asymmetric(
                    insertion: .scale(scale: 0.9).combined(with: .opacity), removal: .opacity))
            VStack(alignment: .leading, spacing: 0) {
                Text(eyebrow)
                    .font(.eyebrow)
                    .tracking(1.4)
                    .foregroundStyle(palette.accent(scheme))
                Text(game.displayTitle)
                    .font(.display(compact ? 28 : 40))
                    .tracking(compact ? -0.2 : -0.5)
                    .lineLimit(2)
                    .minimumScaleFactor(0.55)
                    .padding(.top, 6)
                    .textSelection(.enabled)
                facts.padding(.top, 10)
                if game.state != .ok {
                    stateLine.padding(.top, 12)
                }
                actions.padding(.top, compact ? 16 : 22)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .id(game.id)
            .transition(reduceMotion ? AnyTransition.opacity : AnyTransition(.blurReplace))
        }
        .animation(reduceMotion ? Motion.fade : Motion.calm, value: game.id)
        .padding(.horizontal, compact ? 24 : 40)
        .padding(.top, compact ? 14 : 22)
        .padding(.bottom, compact ? 20 : 30)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(alignment: .trailing) {
            // The game's rose, large and faint, leaving the stage on the right.
            Rose.seeded(GeneratedCover.seed(game))
                .stroke(palette.accent(scheme).opacity((scheme == .dark ? 0.13 : 0.2) * Theme.heroRose),
                        style: StrokeStyle(lineWidth: 1, lineJoin: .round))
                .frame(width: art * 2.3, height: art * 2.3)
                .offset(x: art * 0.75, y: -art * 0.1)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        .contextMenu { GameMenu(shell: shell, game: game) }
    }

    private var eyebrow: String {
        if running { return "NOW PLAYING" }
        if game.state != .ok { return game.stateText.uppercased() }
        if game.lastPlayed > 0 { return "CONTINUE PLAYING" }
        return "READY TO PLAY"
    }

    /// The game's facts as one quiet line.
    private var facts: some View {
        let parts = [game.idLabel ?? "", game.platformName, game.version.isEmpty ? "" : "v\(game.version)",
                     game.playTime > 0 ? Format.playTime(game.playTime) + " played" : "",
                     game.lastPlayed > 0 ? "Last played " + Format.lastPlayedRelative(game.lastPlayed).lowercased() : "",
                     game.publisher].filter { !$0.isEmpty }
        return Text(parts.joined(separator: "   \u{00B7}   "))
            .font(.system(size: 12.5))
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .textSelection(.enabled)
    }

    private var stateLine: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.amber)
            Text(game.statusReason.isEmpty ? game.stateText : game.statusReason)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(.callout)
    }

    private var actions: some View {
        HStack(spacing: 10) {
            if running {
                Button { shell.game.bringToFront() } label: {
                    Label("Show Game", systemImage: "arrow.up.forward.app.fill")
                }
                .buttonStyle(ProminentButtonStyle())
                Button { SessionBridge.stop() } label: { Image(systemName: "stop.fill") }
                    .buttonStyle(GlassCircleButtonStyle())
                    .help("Stop the game")
                    .accessibilityLabel("Stop the game")
            } else if game.state == .needsKeys {
                Button { model.requestedSetup = .keys } label: {
                    Label("Install Keys…", systemImage: "key.fill")
                }
                .buttonStyle(ProminentButtonStyle())
            } else {
                Button { GameActions.play(shell, game) } label: {
                    Label(game.lastPlayed > 0 ? "Continue" : "Play", systemImage: "play.fill")
                }
                .buttonStyle(ProminentButtonStyle())
                .disabled(!shell.canStartGame || !game.canPlay)
                .help(game.canPlay ? "Play (Return)" : game.statusReason)
            }
            if game.hasProgramId {
                Button {
                    // A favourite is felt as well as seen (trackpads with haptics).
                    if !game.favorite {
                        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .now)
                    }
                    LibraryBridge.setFavorite(game, !game.favorite)
                } label: {
                    Image(systemName: game.favorite ? "star.fill" : "star")
                        .foregroundStyle(game.favorite ? Theme.amber : Color.primary)
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .pops(on: game.favorite)
                }
                .buttonStyle(GlassCircleButtonStyle())
                .help(game.favorite ? "Remove from Favorites" : "Add to Favorites")
                .accessibilityLabel(game.favorite ? "Remove from Favorites" : "Add to Favorites")
            }
            Button { GameActions.toggleInspector(shell, game) } label: { Image(systemName: "info") }
                .buttonStyle(GlassCircleButtonStyle(active: model.showInspector))
                .help(model.showInspector ? "Hide the inspector (⌥⌘I)" : "Details, add-ons and data (⌥⌘I)")
                .accessibilityLabel(model.showInspector ? "Hide details" : "Show details")
            Menu {
                GameMenu(shell: shell, game: game)
            } label: {
                Image(systemName: "ellipsis")
            }
            .menuStyle(.button)
            .menuIndicator(.hidden)
            .buttonStyle(GlassCircleButtonStyle())
            .help("More")
            .accessibilityLabel("More actions")
        }
    }
}

extension Format {
    /// "Today", "Yesterday", "5 days ago", then the date.
    static func lastPlayedRelative(_ unix: Int64) -> String {
        guard unix > 0 else { return "Never played" }
        let date = Date(timeIntervalSince1970: TimeInterval(unix))
        let calendar = Calendar.current
        if calendar.isDateInToday(date) { return "Today" }
        if calendar.isDateInYesterday(date) { return "Yesterday" }
        let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: date),
                                           to: calendar.startOfDay(for: Date())).day ?? 0
        if days > 0 && days < 31 { return "\(days) days ago" }
        return date.formatted(date: .abbreviated, time: .omitted)
    }
}

/// A cover in the grid. Hover lifts it and tilts it toward the pointer under a moving highlight;
/// the selected one carries a ring in its own colour.
struct GameTile: View {
    let shell: Shell
    let model: LibraryModel
    let game: LibraryGame
    let side: CGFloat
    /// There is no hero: the selected tile is where a launch starts from.
    var reports = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var scheme

    /// Pointer position over this cover, 0...1 on both axes (nil: not hovered).
    private var pointer: UnitPoint? {
        model.hover.game == game.id ? model.hover.point : nil
    }

    var body: some View {
        let selected = model.selection == game.id
        let targeted = model.dropTarget == game.id
        VStack(alignment: .leading, spacing: 9) {
            cover(selected: selected, targeted: targeted)
            VStack(alignment: .leading, spacing: 2) {
                Text(game.displayTitle)
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(1)
                    .truncationMode(.tail)
                Text(caption)
                    .font(.system(size: 11.5))
                    .foregroundStyle(game.state == .ok ? AnyShapeStyle(.secondary) : AnyShapeStyle(Theme.amber))
                    .lineLimit(1)
            }
            .padding(.horizontal, 3)
        }
        .frame(width: side, alignment: .leading)
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { GameActions.play(shell, game) }
        .simultaneousGesture(TapGesture().onEnded { model.selection = game.id })
        .contextMenu { GameMenu(shell: shell, game: game) }
        .help(tooltip)
        .onDrop(of: [.fileURL], isTargeted: Binding(
            get: { model.dropTarget == game.id },
            set: { model.dropTarget = $0 ? game.id : (model.dropTarget == game.id ? nil : model.dropTarget) })
        ) { providers in
            FileDrop.urls(providers) { urls in GameActions.attach(shell, urls, to: game) }
            return true
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(game.displayTitle), \(caption)")
        .accessibilityAddTraits(selected ? [.isSelected, .isButton] : .isButton)
    }

    private func cover(selected: Bool, targeted: Bool) -> some View {
        let radius = GameArtwork.radius(side)
        let hovered = pointer != nil
        let tilt = reduceMotion ? UnitPoint.center : (pointer ?? .center)
        let palette = model.artwork.palette(for: game)
        let ring = palette.accent(scheme)
        let launched = model.launchCoverUp && model.launching == game.path && reports
        return GameArtwork(game: game, artwork: model.artwork, side: side)
            .onGeometryChange(for: CGRect.self) { proxy in
                reports && selected ? proxy.frame(in: .named(LibraryLayout.space)) : .zero
            } action: { frame in
                if frame != .zero { model.coverFrames[game.id] = frame }
            }
            .opacity(launched ? 0 : 1)
            .overlay {
                if let pointer, !reduceMotion {
                    // The highlight follows the pointer like light on a glossy sleeve.
                    RadialGradient(colors: [.white.opacity(0.26), .clear], center: pointer,
                                   startRadius: 0, endRadius: side * 0.75)
                        .blendMode(.plusLighter)
                        .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
                        .allowsHitTesting(false)
                }
            }
            .overlay {
                RoundedRectangle(cornerRadius: radius + 5, style: .continuous)
                    .strokeBorder(targeted ? Theme.accent : (selected ? ring : .clear),
                                  style: StrokeStyle(lineWidth: 2.5, dash: targeted ? [6, 4] : []))
                    // The ring opens around the cover when it is chosen.
                    .padding(selected || targeted ? -6 : -1)
                    .shadow(color: selected ? ring.opacity(0.45) : .clear, radius: 10)
                    .animation(reduceMotion ? Motion.fade : Motion.quick, value: selected)
            }
            .rotation3DEffect(.degrees((tilt.x - 0.5) * 9), axis: (x: 0, y: 1, z: 0), perspective: 0.7)
            .rotation3DEffect(.degrees((0.5 - tilt.y) * 9), axis: (x: 1, y: 0, z: 0), perspective: 0.7)
            .scaleEffect(hovered && !reduceMotion ? 1.04 : 1)
            // Lifted, the cover throws a little of its own colour on the ground.
            .shadow(color: palette.primary.color.opacity(hovered ? 0.3 * Theme.ambient : 0), radius: 26, y: 14)
            .shadow(color: .black.opacity(hovered ? 0.42 : 0.28), radius: hovered ? 20 : 9, y: hovered ? 13 : 5)
            .animation(reduceMotion ? Motion.fade : Motion.quick, value: hovered)
            .animation(.interactiveSpring(response: 0.25), value: pointer)
            .onContinuousHover { phase in
                switch phase {
                case let .active(location):
                    model.hover.point = UnitPoint(x: min(max(location.x / side, 0), 1),
                                                  y: min(max(location.y / side, 0), 1))
                    if model.hover.game != game.id { model.hover.game = game.id }
                case .ended:
                    if model.hover.game == game.id { model.hover.game = nil }
                }
            }
            .zIndex(hovered ? 1 : 0)
    }

    private var caption: String {
        if !game.stateText.isEmpty {
            return game.stateText
        }
        var parts = [game.platformName.isEmpty ? game.format : game.platformName]
        if let id = game.idLabel {
            parts.append(id)
        } else if game.playTime > 0 {
            parts.append(Format.playTime(game.playTime))
        } else if let update = game.activeUpdate {
            parts.append("Update \(update.version)")
        } else if !game.otherPaths.isEmpty {
            parts.append("\(game.otherPaths.count + 1) files")
        }
        return parts.filter { !$0.isEmpty }.joined(separator: " · ")
    }

    private var tooltip: String {
        var lines = [game.displayTitle]
        if !game.publisher.isEmpty { lines.append(game.publisher) }
        if game.state != .ok, !game.statusReason.isEmpty { lines.append(game.statusReason) }
        return lines.joined(separator: "\n")
    }
}
