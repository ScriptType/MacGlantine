// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The welcome flow of a fresh install (no keys, no games), inside the Library window like every
// setup screen: move-in from another emulator (only when one was found), keys, firmware, games,
// a controller, a picture preset, done. One task per
// screen; every step can be skipped, the whole flow too, and nothing gates the library (.nup
// files and loose dumps need no keys). Each task stays reachable later: Settings > Overview.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// The controller step's check: a button pressed on a controller makes it player 1, and the step
/// is ready once player 1's buttons answer a new press (the game would see them).
@MainActor @Observable
final class WelcomePadCheck {
    /// The controller player 1 has now ("" none yet).
    private(set) var player1 = ""
    private(set) var answered = false
    @ObservationIgnored private var timer: Timer?
    /// The press that gave the controller to player 1 has to come up before one counts.
    @ObservationIgnored private var awaitRelease = false

    func start() {
        guard timer == nil else { return }
        let timer = Timer(timeInterval: 0.1, repeats: true) { _ in
            MainActor.assumeIsolated { Shell.shared?.welcomePad.tick() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private func tick() {
        guard let shell = Shell.shared, shell.library.welcomeStep == .controller,
              !shell.session.state.active, !shell.state.busy else { return stop() }
        // (The same controller pressing again is the check, not a new claim.)
        let claimed = InputBridge.claimPlayerOne()
        if !claimed.isEmpty, claimed != player1 {
            answered = false
            shell.library.welcomePadReady = false
            player1 = claimed
            awaitRelease = true
        }
        guard !player1.isEmpty, !answered else { return }
        let held = !InputBridge.heldChord().isEmpty
        if awaitRelease {
            awaitRelease = held
        } else if held {
            answered = true
            shell.library.welcomePadReady = true
        }
    }
}

struct WelcomeFlow: View {
    let shell: Shell
    let model: LibraryModel
    let step: LibraryModel.WelcomeStep

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var status: SetupStatus { shell.setup.status }

    var body: some View {
        VStack(spacing: 0) {
            if step != .hello && step != .ready {
                ProgressDots(step: step, steps: middleSteps).padding(.top, 18)
            }
            Spacer(minLength: 12)
            Group {
                switch step {
                case .hello: hello
                case .moveIn: moveIn
                case .keys: keys
                case .firmware: firmware
                case .games: games
                case .controller: controller
                case .picture: picture
                case .ready: ready
                }
            }
            .frame(maxWidth: 620)
            // The next step comes in from where "next" is; the old one dissolves.
            .transition(reduceMotion ? .opacity : .glide(x: 44))
            .id(step)
            Spacer(minLength: 12)
            footer
        }
        .padding(.horizontal, 40)
        .padding(.bottom, 22)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(reduceMotion ? Motion.fade : Motion.calm, value: step)
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            FileDrop.urls(providers) { urls in dropped(urls) }
            return true
        }
        .disabled(shell.state.busy)
    }

    // MARK: steps

    private var hello: some View {
        VStack(spacing: 18) {
            RoseMark(size: 132, blooms: true)
            // The name as the wordmark, never broken after "Mac".
            VStack(spacing: 6) {
                Text("Welcome to").font(.display(20)).foregroundStyle(.secondary)
                Wordmark(size: 44)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Welcome to \(Brand.name)")
            .accessibilityAddTraits(.isHeader)
            Text("Play the console games you own on your Mac. Setup takes a minute: console keys, firmware, games, and a controller.")
                .font(.system(size: 15))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineSpacing(3)
            Button { next() } label: { Label("Get Started", systemImage: "arrow.right") }
                .buttonStyle(ProminentButtonStyle())
                .keyboardShortcut(.defaultAction)
                .padding(.top, 10)
        }
        // Whether the Move-in step shows (a few folder listings and small files).
        .onAppear { if !shell.moveIn.scanned { shell.moveIn.scan() } }
    }

    private var moveIn: some View {
        // Not Now / Continue are the footer's.
        MoveInCard(shell: shell, model: shell.moveIn, secondary: "", dismiss: {}, welcome: true)
    }

    private var keys: some View {
        StepPanel(symbol: "glyph.key", title: "Add your keys",
                  text: "Encrypted games (NSP, XCI) need prod.keys from your console. .nup files and extracted folders work without keys.",
                  done: status.keys) {
            if status.keys {
                DoneLine(text: "Keys installed.")
            } else {
                DropZone(symbol: "key", title: "Drop prod.keys here", button: "Choose File…") { chooseKeys() }
                if !model.setupError.isEmpty {
                    Label(model.setupError, systemImage: "exclamationmark.triangle.fill")
                        .font(.system(size: 12.5)).foregroundStyle(Theme.danger)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private var firmware: some View {
        StepPanel(symbol: "glyph.chip", title: "Add firmware",
                  text: "Some games and system features need your console's firmware (a folder of .nca files or a .zip archive).",
                  done: status.firmware) {
            if status.firmware {
                DoneLine(text: "Firmware \(status.firmwareVersion.isEmpty ? "" : status.firmwareVersion + " ")installed.")
            } else if !status.keys {
                Label("Install keys first before adding firmware. You can also do both later in Settings > Firmware.",
                      systemImage: "info.circle")
                    .font(.system(size: 12.5)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                DropZone(symbol: "shippingbox", title: "Drop firmware folder or .zip here",
                         button: "Choose…") { chooseFirmware() }
            }
        }
    }

    private var games: some View {
        StepPanel(symbol: "glyph.shelf", title: "Add your games",
                  text: "Pick a folder of games or individual files (.nup, .nsp, .xci, or extracted folders). Updates and DLC are detected automatically.",
                  done: !model.games.isEmpty && !model.scanning) {
            DropZone(symbol: "folder.badge.plus", title: "Drop games or folders here", button: "Add Games…") {
                shell.addGames()
            }
            if model.scanning {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Scanning for games…").font(.system(size: 12.5)).foregroundStyle(.secondary)
                }
            } else if !model.games.isEmpty {
                DoneLine(text: model.games.count == 1 ? "1 game found." : "\(model.games.count) games found.")
            }
        }
    }

    private var controller: some View {
        let watch = shell.controllers
        let check = shell.welcomePad
        return StepPanel(symbol: "glyph.controller", title: "Connect a controller",
                         text: "Pair a controller in System Settings > Bluetooth or plug it in via USB, then press any button to assign it as Player 1. You can also play with the keyboard.",
                         done: check.answered && !shell.session.state.active) {
            if shell.session.state.active {
                // Nothing moves or polls beside a running game.
                Label("Paused while a game is running.", systemImage: "pause.circle")
                    .font(.system(size: 13)).foregroundStyle(.secondary)
                    .padding(.vertical, 6)
            } else if watch.pads.isEmpty {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Waiting for a controller…").font(.system(size: 13)).foregroundStyle(.secondary)
                }
                .padding(.vertical, 6)
            } else {
                VStack(spacing: 10) {
                    ForEach(watch.pads) { pad in ControllerLine(pad: pad) }
                    // Seeing the controller is not yet playing with it: player 1 has to answer.
                    Group {
                        if check.answered {
                            Label("\(check.player1) is ready as Player 1.", systemImage: "checkmark.circle.fill")
                                .foregroundStyle(Theme.leaf)
                        } else if !check.player1.isEmpty {
                            Text("\(check.player1) assigned to Player 1. Press any button to verify.")
                                .foregroundStyle(Color.secondary)
                        } else {
                            Text("Press any button on the controller to assign it as Player 1.")
                                .foregroundStyle(Color.secondary)
                        }
                    }
                    .font(.system(size: 12.5, weight: .medium))
                    .animation(Motion.quick, value: check.answered)
                    Button("Customize Buttons…") { shell.showControllers() }
                        .disabled(shell.state.busy)
                        .padding(.top, 4)
                }
            }
        }
        // Hints only: the watch decides from the windows' state (ControllerWatch.sync).
        .onAppear {
            watch.sync()
            check.start()
        }
        .onDisappear {
            watch.sync()
            check.stop()
        }
    }

    private var picture: some View {
        let settings = shell.presetModel
        let current = settings.currentPreset
        return VStack(spacing: 16) {
            Text("Choose graphics quality").font(.display(26))
            Text("Pick a starting preset for all games. You can change it anytime in Settings > Overview.")
                .font(.system(size: 14)).foregroundStyle(.secondary).multilineTextAlignment(.center)
            HStack(alignment: .top, spacing: 12) {
                ForEach(Array(PicturePreset.all.enumerated()), id: \.element.id) { index, preset in
                    PresetCard(preset: preset, selected: current?.id == preset.id) {
                        shell.library.clickWelcomePreset(preset, in: settings)
                    }
                        .disabled(!settings.available(preset))
                        // Where the controller is (left and right move, A chooses).
                        .overlay {
                            RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                                .stroke(Theme.accent.opacity(shell.library.welcomePresetFocus == index ? 0.9 : 0),
                                        lineWidth: 2)
                                .padding(-4)
                        }
                }
            }
            // As tall as their text, not as the window.
            .fixedSize(horizontal: false, vertical: true)
            .padding(.top, 6)
        }
        .frame(maxWidth: 620)
        .onAppear {
            settings.reload()
        }
    }

    private var ready: some View {
        let pads = shell.controllers.pads
        // "You're set" only when a game can actually be started; otherwise say what is open.
        let playable = model.games.contains(where: \.canPlay)
        return VStack(spacing: 16) {
            RoseMark(size: 96, color: playable ? Theme.leaf : Theme.accent, blooms: true)
            Text(playable ? "You're ready to play" : "Finish setup anytime").font(.display(32))
            if !playable {
                Text("You can complete any skipped steps later in Settings > Overview.")
                    .font(.system(size: 14)).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            VStack(alignment: .leading, spacing: 9) {
                SummaryLine(ok: status.keys, text: status.keys ? "Keys installed" : "Keys: add later in Settings > Firmware")
                SummaryLine(ok: status.firmware, text: status.firmware ? "Firmware installed" : "Firmware: add later in Settings > Firmware")
                SummaryLine(ok: !model.games.isEmpty,
                            text: model.games.isEmpty ? "No games yet — drag files onto the Library anytime" : "\(model.games.count) \(model.games.count == 1 ? "game" : "games") in your library")
                SummaryLine(ok: shell.welcomePad.answered || !pads.isEmpty,
                            text: shell.welcomePad.answered ? "\(shell.welcomePad.player1) assigned to Player 1"
                                : pads.first.map { "\($0.name) connected (assign in Settings > Input)" } ?? "Using keyboard for now")
            }
            .padding(16)
            .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Color.primary.opacity(0.05)))
            Button { model.finishWelcome() } label: { Label("Open Library", systemImage: "arrow.right") }
                .buttonStyle(ProminentButtonStyle())
                .keyboardShortcut(.defaultAction)
                .padding(.top, 8)
        }
        .onAppear { shell.controllers.sync() }
        .onDisappear { shell.controllers.sync() }
    }

    // MARK: navigation

    @ViewBuilder private var footer: some View {
        if step == .hello {
            Button("Skip setup") { model.finishWelcome() }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .font(.system(size: 12.5))
        } else if step == .ready {
            HStack {
                Button { back() } label: { Label("Back", systemImage: "chevron.left") }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                Spacer()
            }
            .font(.system(size: 12.5))
        } else {
            HStack {
                Button { back() } label: { Label("Back", systemImage: "chevron.left") }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Skip setup") { model.finishWelcome() }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .padding(.trailing, 10)
                // Return continues a finished step; an open one is only skipped by a click.
                if done {
                    Button("Continue") { next() }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                        .keyboardShortcut(.defaultAction)
                        .padRow(moveInRing)
                } else {
                    Button("Not Now") { next() }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                        .padRow(moveInRing)
                }
            }
            .font(.system(size: 12.5))
        }
    }

    /// The step's task is done (the button says Continue instead of Not Now).
    private var done: Bool {
        switch step {
        case .moveIn: shell.moveIn.copied
        case .keys: status.keys
        case .firmware: status.firmware
        case .games: !model.games.isEmpty
        case .controller: shell.welcomePad.answered
        default: true
        }
    }

    /// The Move-in step's controller ring is on the way on (its last row).
    private var moveInRing: Bool {
        step == .moveIn && shell.moveIn.padShown && shell.moveIn.padItem == .next
    }

    private func go(_ step: LibraryModel.WelcomeStep) {
        model.setupError = ""
        model.welcomeStep = step
    }

    /// The steps between Hello and Ready this flow shows (LibraryModel.welcomeSkips decides, for
    /// the pointer and the controller alike).
    private var middleSteps: [LibraryModel.WelcomeStep] { model.welcomeMiddle(step) }

    private func next() {
        go(model.welcomeAfter(step))
    }

    private func back() {
        go(model.welcomeBefore(step))
    }

    // MARK: tasks

    /// A drop goes where the file belongs, whatever step is showing: a keys file is installed,
    /// the firmware step takes its folder or .zip, everything else is added as games.
    private func dropped(_ urls: [URL]) {
        guard let first = urls.first else { return }
        if urls.count == 1, first.pathExtension.lowercased() == "keys" {
            installKeys(first)
        } else if step == .firmware, status.keys, !status.firmware {
            SetupBridge.installFirmware(first.path)
        } else {
            shell.addGames(urls.map(\.path))
        }
    }

    private func chooseKeys() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Install Keys"
        panel.message = "Select prod.keys (title.keys in the same folder will be installed too)."
        present(panel) { installKeys($0) }
    }

    private func chooseFirmware() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.zip, .folder]
        panel.prompt = "Install Firmware"
        panel.message = "Select a firmware folder (.nca files) or a .zip archive."
        present(panel) { SetupBridge.installFirmware($0.path) }
    }

    private func present(_ panel: NSOpenPanel, _ done: @escaping @MainActor (URL) -> Void) {
        guard let window = shell.libraryWindow?.window else { return }
        panel.beginSheetModal(for: window) { response in
            MainActor.assumeIsolated {
                if response == .OK, let url = panel.url { done(url) }
            }
        }
    }

    private func installKeys(_ url: URL) {
        model.setupError = SetupBridge.installKeys(url.path) ?? ""
        if !model.setupError.isEmpty { NSSound.beep() }
        shell.setup.refresh()
    }
}

// MARK: - Pieces (also used by the single setup screens, SetupView.swift)

/// One task: a coloured symbol, a title, two lines of why, then the task's own content.
/// One setup step: its mark, what it is for, and its content. Every step answers the same way:
/// `done` turns the mark to the accent with one bounce, and whatever the content swaps (a drop
/// zone for a success line, a wait for a result) arrives with the same small spring.
struct StepPanel<Content: View>: View {
    let symbol: String
    let title: String
    let text: String
    /// The step has what it asked for.
    var done = false
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(spacing: 14) {
            GlyphTile(symbol, side: 64, filled: done)
                .pops(on: done)
                .animation(Motion.quick, value: done)
            Text(title).font(.display(26))
            Text(text)
                .font(.system(size: 14))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 12) { content() }
                .padding(.top, 8)
                .animation(Motion.quick, value: done)
        }
    }
}

/// Where a file can be dropped, with the button that opens a picker instead.
struct DropZone: View {
    let symbol: String
    let title: String
    let button: String
    let choose: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: symbol).font(.system(size: 24, weight: .light)).foregroundStyle(.secondary)
            Text(title).font(.system(size: 13.5, weight: .medium))
            Button(button, action: choose).controlSize(.large)
        }
        .padding(.vertical, 22)
        .frame(maxWidth: 440)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color.primary.opacity(0.04)))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous)
            .strokeBorder(Color.primary.opacity(0.2), style: StrokeStyle(lineWidth: 1.5, dash: [7, 5])))
    }
}

struct DoneLine: View {
    let text: String

    var body: some View {
        Label(text, systemImage: "checkmark.circle.fill")
            .font(.system(size: 14, weight: .medium))
            .foregroundStyle(Theme.leaf)
            .padding(.vertical, 8)
            // The step just succeeded: the line arrives with one small spring.
            .transition(.pop(from: 0.85))
    }
}

private struct SummaryLine: View {
    let ok: Bool
    let text: String

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: ok ? "checkmark.circle.fill" : "circle.dashed")
                .foregroundStyle(ok ? Theme.leaf : Color.secondary)
            Text(text).font(.system(size: 13.5))
        }
    }
}

/// A connected controller and the buttons held on it right now.
struct ControllerLine: View {
    let pad: ControllerWatch.Pad

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "gamecontroller.fill")
                .foregroundStyle(pad.pressed.isEmpty ? Color.secondary : Theme.leaf)
                // Answers each press, so the player sees the controller is heard.
                .pops(on: pad.pressed.isEmpty)
            Text(pad.name).font(.system(size: 13.5, weight: .medium))
            Spacer(minLength: 12)
            Text(pad.pressed.isEmpty ? "" : pad.pressed.prefix(3).joined(separator: ", "))
                .font(.system(size: 12)).foregroundStyle(Theme.leaf).lineLimit(1)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .frame(maxWidth: 440)
        .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Color.primary.opacity(0.05)))
        .accessibilityElement(children: .combine)
    }
}

private struct ProgressDots: View {
    let step: LibraryModel.WelcomeStep
    /// The steps the flow shows between Hello and Ready.
    let steps: [LibraryModel.WelcomeStep]

    var body: some View {
        let current = (steps.firstIndex(of: step) ?? 0) + 1
        HStack(spacing: 6) {
            ForEach(1...max(steps.count, 1), id: \.self) { index in
                Capsule()
                    .fill(index <= current ? Theme.accent : Color.primary.opacity(0.15))
                    .frame(width: index == current ? 26 : 8, height: 6)
                    .animation(Motion.quick, value: step)
            }
        }
        .animation(Motion.quick, value: step)
        .accessibilityElement()
        .accessibilityLabel("Step \(current) of \(steps.count)")
    }
}
