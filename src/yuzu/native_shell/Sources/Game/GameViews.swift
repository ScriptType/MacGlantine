// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Views of the game window's chrome (GameController): loading, pause, the fatal guest error
// banner and the closing sheet. The HUD pieces (performance, shaders, notices) are in HUD.swift.

import AppKit
import SwiftUI

extension LibraryGame {
    /// A stand-in for a game that is not in the library (booted from a file): generated cover.
    static func placeholder(title: String, programId: String) -> LibraryGame {
        LibraryGame(path: "", otherPaths: [], programId: programId, title: title,
                    titleSource: "file_name", userTitle: "", publisher: "", displayVersion: "",
                    platform: "unknown", format: "", size: 0, icon: "", iconPath: "", status: "ok",
                    statusReason: "", addons: [], playTime: 0, lastPlayed: 0, launchCount: 0,
                    group: "", favorite: false, removable: false)
    }
}

/// While the game starts: its artwork on its own ambient colours, the title, and the game's rose
/// drawing itself as the shaders load.
struct LoadingView: View {
    let shell: Shell
    let state: GameState
    let session: SessionModel

    var body: some View {
        let path = state.path
        let title = session.title.isEmpty ? "Starting…" : session.title
        let game = shell.library.games.first { $0.path == path }
            ?? .placeholder(title: title, programId: String(format: "%016llX", session.state.programId))
        let palette = shell.library.artwork.palette(for: game)
        ZStack {
            Color.black
            AmbientBackdrop(palette: palette, strength: LoadingPicture.light)
            LoadingPicture(game: game, artwork: shell.library.artwork, palette: palette, title: title,
                           fraction: fraction, stageText: stageText, detailText: detailText)
        }
        .overlay(alignment: .bottom) {
            VStack(spacing: 12) {
                if precache && state.precacheSkipped {
                    Text("Starting after the shaders in progress. The rest is built at the next start.")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                } else if precache || session.state.firstBoot {
                    VStack(spacing: 3) {
                        // The same sentence through the whole first start.
                        Label(Self.firstStart, systemImage: "sparkles")
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                        if precache {
                            // What Skip costs, one step quieter.
                            Text("Skip to play now. The game may stutter at first; the rest is built at the next start.")
                                .font(.system(size: 11.5))
                                .foregroundStyle(.tertiary)
                        }
                    }
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                }
                // Stop leaves (quiet, on the left); Skip goes on to the game (on the right, where
                // the likely action is), well apart: they are opposite ways out.
                HStack(spacing: 24) {
                    // A long first start can be left: the way out is on the picture, not only in the menu.
                    Button("Stop") { SessionBridge.stop() }
                        .buttonStyle(.plain)
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.7))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(.white.opacity(0.1)))
                        .contentShape(Capsule())
                        .disabled(session.state.phase == .stopping)
                        .help("Stop the game and go back to the Library")
                    if precache && !state.precacheSkipped {
                        Button { shell.game.skipPrecache() } label: {
                            HStack(spacing: 6) {
                                Text("Skip")
                                // The controller's way to it, while one is connected.
                                if PadKey.connected {
                                    PadGlyph(key: .back, size: 14)
                                }
                            }
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 12.5, weight: .semibold))
                        .padding(.horizontal, 16)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(.white.opacity(0.2)))
                        .contentShape(Capsule())
                        .disabled(session.state.phase == .stopping)
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel("Skip, start the game now")
                        .accessibilityAddTraits(.isButton)
                        .help("Start the game now (Return); the remaining shaders are built at its next start")
                    }
                }
            }
            .padding(.bottom, 24)
            .padding(.horizontal, 30)
            .animation(Motion.calm, value: precache)
            .animation(Motion.calm, value: state.precacheSkipped)
        }
        .environment(\.colorScheme, .dark)
        .foregroundStyle(.white)
    }

    /// Why a first start takes longer (shown from its first stage to the shader step).
    private static let firstStart =
        "First start: MacGlantine builds this game's shaders once, so the game doesn't stutter while you play."

    /// The first-start shader step runs (it has a measure and can be skipped).
    private var precache: Bool { state.stage == LoadStage.precache }

    /// 0...1 while shaders load or are built, nil when the stage has no measure (or the measure
    /// no longer says what is left: the step was skipped).
    private var fraction: Double? {
        (state.stage == 1 || (precache && !state.precacheSkipped)) && state.total > 0
            ? Double(min(state.value, state.total)) / Double(state.total) : nil
    }

    private var stageText: String {
        switch state.stage {
        case 1 where state.total > 0: "Loading shaders"
        case LoadStage.precache: state.precacheSkipped ? "Finishing\u{2026}" : "Building shaders"
        case 2: "Starting the game\u{2026}"
        default: "Getting ready\u{2026}"
        }
    }

    private var detailText: String {
        switch state.stage {
        case 1 where state.total > 0:
            "\(Self.count(state.value)) of \(Self.count(state.total))"
        case LoadStage.precache:
            if state.precacheSkipped {
                "Almost there"
            } else if state.total > 0 {
                "\(Self.count(state.value)) of \(Self.count(state.total))" + Self.remainder(state.precacheRemaining)
            } else {
                "Reading the game"
            }
        case 2: "Almost there"
        default: "Reading the game"
        }
    }

    /// Counts are written the way the app's language (English) groups them, whatever the
    /// system's region is: "3,120".
    private static func count(_ value: UInt64) -> String {
        value.formatted(.number.locale(Locale(identifier: "en_US")))
    }

    /// " · about 20 s" / " · about 2 min" once the pace is known; "" before.
    private static func remainder(_ seconds: Int?) -> String {
        guard let seconds else { return "" }
        if seconds < 10 { return " \u{00B7} a few seconds" }
        return seconds < 60 ? " \u{00B7} about \(seconds) s" : " \u{00B7} about \(seconds / 60) min"
    }
}

/// A game's loading picture: its artwork in the middle of its rose, the title and what is
/// happening. The game window's loading view and the Library's launch stage both draw it, so the
/// one continues the other without a cut.
struct LoadingPicture: View {
    /// How much of the game's colours the ground under the picture takes.
    static let light = 1.25
    /// Sides of the cover and of the rose around it; the height the whole picture takes.
    static let cover: CGFloat = 168
    static let rose: CGFloat = 404
    static let height: CGFloat = 560

    let game: LibraryGame
    let artwork: ArtworkCache
    let palette: AmbientPalette
    let title: String
    var fraction: Double?
    var stageText = "Getting ready\u{2026}"
    var detailText = "Reading the game"
    /// Launch stage: the cover's way to its place (zero and 1 when it has arrived) ...
    var coverOffset = CGSize.zero
    var coverScale: CGFloat = 1
    /// ... and how far the rest of the picture has come in (0...1).
    var arrival = 1.0
    /// Launch stage: the cover's place in the Library view's space.
    var coverFrame: ((CGRect) -> Void)?

    var body: some View {
        // In a window too short or too narrow for the whole picture it is drawn smaller.
        GeometryReader { geometry in
            let fit = min(1, geometry.size.height / Self.height, geometry.size.width / (Self.rose + 60))
            picture(fit: fit)
                .scaleEffect(fit)
                .frame(width: geometry.size.width, height: geometry.size.height)
        }
    }

    private func picture(fit: CGFloat) -> some View {
        ZStack {
            VStack(spacing: 0) {
                GameArtwork(game: game, artwork: artwork, side: Self.cover, badges: false)
                    .shadow(color: palette.primary.color.opacity(0.55 * arrival), radius: 48, y: 22)
                    .shadow(color: .black.opacity(0.5), radius: 16, y: 8)
                    .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(LibraryLayout.space)) } action: { frame in
                        coverFrame?(frame)
                    }
                    .scaleEffect(coverScale)
                    // The way is measured in the window's points; the picture may be drawn smaller.
                    .offset(CGSize(width: coverOffset.width / fit, height: coverOffset.height / fit))
                    // The artwork sits in the middle of the app's rose: its five loops stand
                    // around the cover like petals, and its line draws itself as shaders load.
                    // It stays at the cover's place while the cover travels there.
                    .background {
                        RoseProgress(fraction: fraction, color: palette.tint.color)
                            .frame(width: Self.rose, height: Self.rose)
                            .offset(y: -CommandRose.sink(Self.rose))
                            .scaleEffect(1 - 0.1 * (1 - arrival) * Motion.travel)
                            .opacity(arrival)
                    }
                    // Room for the rose's upper loop, so the whole figure is what gets centred.
                    .padding(.top, (Self.rose - Self.cover) / 2)
                Group {
                    Text(title)
                        .font(.display(28))
                        .lineLimit(2)
                        .minimumScaleFactor(0.6)
                        .multilineTextAlignment(.center)
                        .shadow(color: .black.opacity(0.6), radius: 10)
                        // Under the rose's lower loops, not across them.
                        .padding(.top, CommandRose.below(Self.rose) - Self.cover / 2 + 16)
                    HStack(spacing: 8) {
                        if fraction == nil {
                            ProgressView().controlSize(.small)
                        }
                        Text(stageText).font(.system(size: 13.5, weight: .semibold))
                        Text(detailText).font(.numeric(13, weight: .regular)).foregroundStyle(.white.opacity(0.62))
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(.black.opacity(0.35)))
                    .padding(.top, 16)
                }
                .opacity(arrival)
                .offset(y: (1 - arrival) * 14 * Motion.travel)
            }
            .padding(40)
        }
    }
}

/// The Command Rose as a progress figure, in the game's colour: the faint whole line, and the
/// part drawn so far. Redrawn only when the fraction changes (no animation of its own).
struct RoseProgress: View {
    let fraction: Double?
    let color: Color

    var body: some View {
        let rose = CommandRoseLine()
        ZStack {
            rose.stroke(color.opacity(0.22), style: StrokeStyle(lineWidth: 1, lineJoin: .round))
            if let fraction {
                rose.trim(from: 0, to: max(0.01, fraction))
                    .stroke(color.opacity(0.85), style: StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round))
                    .shadow(color: color.opacity(0.6), radius: 6)
            }
        }
        .accessibilityElement()
        .accessibilityLabel("Loading")
        .accessibilityValue(fraction.map { "\(Int($0 * 100)) percent" } ?? "")
    }
}

/// The game bar's question to the controller ("Stop <game>?"), in a glass card over the game.
/// Each button carries the controller input that presses it. It appears in one step.
struct PadQuestionView: View {
    let question: PadQuestion
    let answer: @MainActor (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 5) {
                Text(question.title).font(.display(17)).lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Text(question.info).font(.system(size: 12.5)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 10) {
                choice(.back, "Cancel", fill: Color.primary.opacity(0.13), text: .primary) { answer(false) }
                choice(.accept, question.verb, fill: Theme.danger, text: .white) { answer(true) }
            }
        }
        .padding(20)
        .frame(width: 340, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(question.title)
    }

    private func choice(_ key: PadKey, _ title: String, fill: Color, text: Color,
                        _ action: @escaping @MainActor () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                PadGlyph(key: key, size: 16)
                Text(title).font(.system(size: 13, weight: .semibold))
            }
            .foregroundStyle(text)
            .frame(maxWidth: .infinity)
            .frame(height: 34)
            .background(Capsule().fill(fill))
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
    }
}

/// Dim + "Paused" + Resume over the stopped picture.
struct PauseView: View {
    let shell: Shell

    /// The card has arrived (it rises a little once, when the game is held).
    private let arrived = State(initialValue: false)

    var body: some View {
        ZStack {
            // The picture dims in one step: the game is held, not gone.
            Color.black.opacity(0.58)
            VStack(spacing: 0) {
                Image(systemName: "pause.fill")
                    .font(.system(size: 26, weight: .bold))
                    .frame(width: 64, height: 64)
                    .background(Circle().fill(.white.opacity(0.14)))
                Text("Paused").font(.display(30)).padding(.top, 18)
                if !shell.session.title.isEmpty {
                    Text(shell.session.title).font(.system(size: 13)).foregroundStyle(.white.opacity(0.65))
                        .lineLimit(1).padding(.top, 4)
                }
                // Why the game was held when the player did not do it (one quiet line).
                if let line = Self.reasonLine(shell.session.state.pauseReason,
                                              controller: shell.game.state.lostSeatName) {
                    Text(line).font(.system(size: 12)).foregroundStyle(.white.opacity(0.55))
                        .multilineTextAlignment(.center).padding(.top, 10)
                        .transition(.opacity)
                }
                // The controller, while the card has it, is on one control (PauseItem).
                let pad = shell.game.state.pausePad
                Button {
                    shell.game.pauseAction(.resume)
                } label: {
                    Label("Resume", systemImage: "play.fill")
                }
                .buttonStyle(ProminentButtonStyle())
                .padFocus(pad == .resume, shape: Capsule())
                .help("Resume (Cmd-P)")
                .padding(.top, 26)
                HStack(spacing: 18) {
                    PauseAction(symbol: "slider.horizontal.3", title: "Settings", focused: pad == .settings) {
                        shell.game.pauseAction(.settings)
                    }
                    PauseAction(symbol: "square.grid.2x2", title: "Library", focused: pad == .library) {
                        shell.game.pauseAction(.library)
                    }
                    PauseAction(symbol: "stop.fill", title: "Stop", focused: pad == .stop) {
                        shell.game.pauseAction(.stop)
                    }
                }
                .padding(.top, 22)
                if pad != nil {
                    // What the buttons do here, while the controller is on the card.
                    HStack(spacing: 14) {
                        HStack(spacing: 4) {
                            PadGlyph(key: .accept)
                            Text("Select").font(.system(size: 11)).foregroundStyle(.white.opacity(0.62))
                        }
                        HStack(spacing: 4) {
                            PadGlyph(key: .back)
                            Text("Resume").font(.system(size: 11)).foregroundStyle(.white.opacity(0.62))
                        }
                    }
                    .padding(.top, 20)
                    .transition(.opacity)
                }
            }
            .animation(Motion.quick, value: shell.game.state.pausePad)
            .animation(Motion.fade, value: shell.session.state.pauseReason)
            .foregroundStyle(.white)
            .opacity(arrived.wrappedValue ? 1 : 0)
            .offset(y: arrived.wrappedValue ? 0 : 10 * Motion.travel)
        }
        .environment(\.colorScheme, .dark)
        .onAppear {
            // After the panel is on screen (it appears a moment after its view does).
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                MainActor.assumeIsolated { withAnimation(Motion.calm) { arrived.wrappedValue = true } }
            }
        }
    }
}

extension PauseView {
    /// The pause card's line for a pause the player did not ask for (nil: none).
    static func reasonLine(_ reason: SessionState.PauseReason, controller: String) -> String? {
        switch reason {
        case .user, .background: nil
        case .sleep: "Paused while your Mac slept"
        case .away: "Paused while you were away"
        case .controller:
            "\(controller.isEmpty ? "Controller" : controller) disconnected · Reconnect it or press Resume"
        }
    }
}

private struct PauseAction: View {
    let symbol: String
    let title: String
    /// The controller is on it.
    var focused = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                Image(systemName: symbol).font(.system(size: 15, weight: .medium))
                    .frame(width: 40, height: 40)
                    .background(Circle().fill(.white.opacity(focused ? 0.24 : 0.12)))
                    .padFocus(focused, shape: Circle())
                Text(title).font(.system(size: 11)).foregroundStyle(.white.opacity(focused ? 1 : 0.7))
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

private extension View {
    /// Where the controller is on a dark card: a ring a little outside the control.
    func padFocus<S: Shape>(_ focused: Bool, shape: S) -> some View {
        overlay {
            shape.stroke(.white.opacity(focused ? 0.9 : 0), lineWidth: 2).padding(-4)
        }
    }
}

/// Fatal guest error while the game runs (core notification): Stop, Keep Running, Show Log.
struct GuestErrorBanner: View {
    let shell: Shell
    let state: GameState

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: "exclamationmark.octagon.fill")
                .font(.title)
                .foregroundStyle(Theme.danger)
            VStack(alignment: .leading, spacing: 4) {
                Text(state.guestErrorCount > 1 ? "The game hit fatal errors (\(state.guestErrorCount))"
                                               : "The game hit a fatal error")
                    .font(.headline)
                Text(state.guestError)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("It may still run, or be stuck. Unsaved progress is lost when you stop it.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack {
                    Button("Show Log") { Diagnostics.showLog() }
                    Spacer()
                    Button("Keep Running") { shell.game.dismissGuestError() }
                    Button("Stop", role: .destructive) {
                        shell.game.dismissGuestError()
                        SessionBridge.stop()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Theme.danger)
                }
                .padding(.top, 4)
            }
        }
        .padding(16)
        .frame(width: 520, alignment: .leading)
    }
}

/// Sheet on the game window while a stop runs; Force Stop after 5 s.
struct ClosingView: View {
    let state: GameState
    let title: String

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text("Stopping \(title.isEmpty ? "the game" : title)…").font(.headline)
            }
            if state.stopSlow {
                Text("The game is taking long to stop.")
                Text("Force Stop ends it now. If it still does not stop, MacGlantine has to terminate it and must be relaunched before the next game.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button(role: .destructive) { Shell.shared?.game.forceStop() } label: {
                        HStack(spacing: 5) {
                            if PadKey.connected { PadGlyph(key: .accept, size: 13) }
                            Text("Force Stop")
                        }
                    }
                    .keyboardShortcut(.defaultAction)
                    .accessibilityLabel("Force Stop")
                }
            }
        }
        .padding(20)
        .frame(width: 400, alignment: .leading)
        .surface()
    }
}
