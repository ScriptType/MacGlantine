// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The welcome flow of a fresh install (no keys, no games), inside the Library window like every
// setup screen: keys, firmware, games, a controller, a picture preset, done. One task per
// screen; every step can be skipped, the whole flow too, and nothing gates the library (.nup
// files and loose dumps need no keys). Each task stays reachable later: Settings > Overview.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct WelcomeFlow: View {
    let shell: Shell
    let model: LibraryModel
    let step: LibraryModel.WelcomeStep

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var status: SetupStatus { shell.setup.status }

    var body: some View {
        VStack(spacing: 0) {
            if step != .hello && step != .ready {
                ProgressDots(step: step).padding(.top, 18)
            }
            Spacer(minLength: 12)
            Group {
                switch step {
                case .hello: hello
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
            Text("Play the games you own on your Mac. Setting up takes a minute: the keys and firmware of your own console, your games, and a controller.")
                .font(.system(size: 15))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineSpacing(3)
            Button { go(.keys) } label: { Label("Get Started", systemImage: "arrow.right") }
                .buttonStyle(ProminentButtonStyle())
                .keyboardShortcut(.defaultAction)
                .padding(.top, 10)
        }
    }

    private var keys: some View {
        StepPanel(symbol: "glyph.key", title: "Add your keys",
                  text: "MacGlantine reads encrypted games (NSP, XCI) with prod.keys from your own console. Games in .nup files and loose dumps start without keys.",
                  done: status.keys) {
            if status.keys {
                DoneLine(text: "Keys are installed.")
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
        StepPanel(symbol: "glyph.chip", title: "Add the firmware",
                  text: "Some games and system features need your console's firmware: a folder of .nca files, or a .zip of one.",
                  done: status.firmware) {
            if status.firmware {
                DoneLine(text: "Firmware \(status.firmwareVersion.isEmpty ? "" : status.firmwareVersion + " ")is installed.")
            } else if !status.keys {
                Label("Firmware can be installed once the keys are. You can do both later in Settings > Firmware.",
                      systemImage: "info.circle")
                    .font(.system(size: 12.5)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                DropZone(symbol: "shippingbox", title: "Drop the firmware folder or .zip here",
                         button: "Choose…") { chooseFirmware() }
            }
        }
    }

    private var games: some View {
        StepPanel(symbol: "glyph.shelf", title: "Add your games",
                  text: "Choose the folder your games are in, or single games. Game files (.nup, .nsp, .xci), loose dumps and whole folders all work; updates and DLC attach to their game.",
                  done: !model.games.isEmpty && !model.scanning) {
            DropZone(symbol: "folder.badge.plus", title: "Drop games or folders here", button: "Add Games…") {
                shell.addGames()
            }
            if model.scanning {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Looking for games…").font(.system(size: 12.5)).foregroundStyle(.secondary)
                }
            } else if !model.games.isEmpty {
                DoneLine(text: model.games.count == 1 ? "1 game found." : "\(model.games.count) games found.")
            }
        }
    }

    private var controller: some View {
        let watch = shell.controllers
        return StepPanel(symbol: "glyph.controller", title: "Connect a controller",
                         text: "Pair a controller with your Mac (System Settings > Bluetooth) or plug it in. Player 1 starts on the keyboard, so this step is optional.",
                         done: !watch.pads.isEmpty && !shell.session.state.active) {
            if shell.session.state.active {
                // Nothing moves or polls beside a running game.
                Label("Paused while a game runs: the game has the controllers.", systemImage: "pause.circle")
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
                    Text(watch.sawInput ? "Your Mac receives its buttons." : "Press any button to try it.")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(watch.sawInput ? Theme.leaf : Color.secondary)
                    // Seeing the controller is not yet playing with it: a player needs it as device.
                    VStack(spacing: 8) {
                        Text("To play with it, give it to Player 1 and check its buttons.")
                            .font(.system(size: 12.5)).foregroundStyle(.secondary)
                        Button("Customize Buttons…") { shell.showControllers() }
                            .disabled(shell.state.busy)
                    }
                    .padding(.top, 4)
                }
            }
        }
        // Hints only: the watch decides from the windows' state (ControllerWatch.sync).
        .onAppear { watch.sync() }
        .onDisappear { watch.sync() }
    }

    private var picture: some View {
        let settings = shell.presetModel
        let current = settings.currentPreset
        return VStack(spacing: 16) {
            Text("How should games look?").font(.display(26))
            Text("Pick a starting point for all games. You can change it at any time in Settings > Overview.")
                .font(.system(size: 14)).foregroundStyle(.secondary).multilineTextAlignment(.center)
            HStack(alignment: .top, spacing: 12) {
                ForEach(PicturePreset.all) { preset in
                    PresetCard(preset: preset, selected: current?.id == preset.id) { settings.apply(preset) }
                        .disabled(!settings.available(preset))
                }
            }
            // As tall as their text, not as the window.
            .fixedSize(horizontal: false, vertical: true)
            .padding(.top, 6)
        }
        .frame(maxWidth: 620)
        .onAppear { settings.reload() }
    }

    private var ready: some View {
        let pads = shell.controllers.pads
        // "You're set" only when a game can actually be started; otherwise say what is open.
        let playable = model.games.contains(where: \.canPlay)
        return VStack(spacing: 16) {
            RoseMark(size: 96, color: playable ? Theme.leaf : Theme.accent, blooms: true)
            Text(playable ? "You're set" : "Setup can wait").font(.display(32))
            if !playable {
                Text("Nothing is lost by skipping. The open steps are in Settings > Overview whenever you want them.")
                    .font(.system(size: 14)).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            VStack(alignment: .leading, spacing: 9) {
                SummaryLine(ok: status.keys, text: status.keys ? "Keys installed" : "Keys: later, in Settings > Firmware")
                SummaryLine(ok: status.firmware, text: status.firmware ? "Firmware installed" : "Firmware: later, in Settings > Firmware")
                SummaryLine(ok: !model.games.isEmpty,
                            text: model.games.isEmpty ? "No games yet: drag them onto the library" : "\(model.games.count) \(model.games.count == 1 ? "game" : "games") in your library")
                SummaryLine(ok: !pads.isEmpty,
                            text: pads.first.map { "\($0.name) connected (give it to a player in Settings > Input)" } ?? "Keyboard for now")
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
                } else {
                    Button("Not Now") { next() }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                }
            }
            .font(.system(size: 12.5))
        }
    }

    /// The step's task is done (the button says Continue instead of Not Now).
    private var done: Bool {
        switch step {
        case .keys: status.keys
        case .firmware: status.firmware
        case .games: !model.games.isEmpty
        case .controller: !shell.controllers.pads.isEmpty
        default: true
        }
    }

    private func go(_ step: LibraryModel.WelcomeStep) {
        model.setupError = ""
        model.welcomeStep = step
    }

    private func next() {
        go(LibraryModel.WelcomeStep(rawValue: step.rawValue + 1) ?? .ready)
    }

    private func back() {
        go(LibraryModel.WelcomeStep(rawValue: step.rawValue - 1) ?? .hello)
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
        panel.message = "Choose prod.keys (title.keys next to it is installed too)."
        present(panel) { installKeys($0) }
    }

    private func chooseFirmware() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.zip, .folder]
        panel.prompt = "Install Firmware"
        panel.message = "Choose a firmware folder (.nca files) or a .zip of one."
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

    var body: some View {
        HStack(spacing: 6) {
            ForEach(1..<6, id: \.self) { index in
                Capsule()
                    .fill(index <= step.rawValue ? Theme.accent : Color.primary.opacity(0.15))
                    .frame(width: index == step.rawValue ? 26 : 8, height: 6)
                    .animation(Motion.quick, value: step)
            }
        }
        .animation(Motion.quick, value: step)
        .accessibilityElement()
        .accessibilityLabel("Step \(step.rawValue) of 5")
    }
}
