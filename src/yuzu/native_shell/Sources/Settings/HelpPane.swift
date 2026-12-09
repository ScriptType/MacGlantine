// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings > Help ("Fix a problem"): the way in for someone who knows what they see, not which
// setting causes it. Each symptom says in plain words what is going on and lists the few rows
// that matter, as the real controls with advice next to them, so a try is one click; "Undo"
// puts back what the row showed before. Rows are named by registry id; one that does not exist
// is left out.

import AppKit
import SwiftUI

struct Symptom: Identifiable {
    enum Step {
        /// A registry row with what to try on it.
        case row(String, String)
        /// A combined setting (SettingsGuide.combined) with what to try on it.
        case combined(String, String)
        /// A button with its own explanation.
        case action(title: String, detail: String, button: String, run: @MainActor (Shell, SettingsModel) -> Void)
        case note(String)
    }

    var id: String
    var symbol: String
    var title: String
    /// What is going on, in two or three sentences.
    var what: String
    var steps: [Step]

    @MainActor static let all: [Symptom] = [
        Symptom(id: "stutter", symbol: "hourglass", title: "Short freezes when something new appears",
                what: "The first time a game shows an effect, MacGlantine builds its shader for your Mac, and the game waits for it. Every shader is built once and kept, so the same place is smooth the next time you pass it.",
                steps: [
                    .combined("shaders_in_background", "Keep it On: the game then runs on while shaders build."),
                    .combined("shaders_in_background_switch1", "Turn it On: the game then runs on while shaders build."),
                    .row("ui.hud_shaders", "Shows when shaders are built, so you can tell these freezes from a low frame rate."),
                    .note("Keep the shader cache: clearing it makes every freeze come back once."),
                ]),
        Symptom(id: "slow", symbol: "tortoise.fill", title: "The game runs slowly",
                what: "Your Mac cannot draw frames as fast as the game asks for. Drawing fewer pixels is what helps most.",
                steps: [
                    .action(title: "Balanced preset", detail: "Puts resolution, smoothing and texture filtering back to the values games are tuned for.",
                            button: "Use Balanced") { _, model in
                        if let preset = PicturePreset.all.first(where: { $0.id == "balanced" }) { model.apply(preset) }
                    },
                    .row("resolution_setup", "Anything above 1X costs speed; go back to 1X first."),
                    .row("gpu_accuracy", "Fast is the quick one."),
                    .row("use_docked_mode", "Handheld makes games draw a smaller picture."),
                    .row("ui.hud_performance", "Shows the frame rate while you try things."),
                ]),
        Symptom(id: "blurry", symbol: "eyeglasses", title: "The picture is blurry or has jagged edges",
                what: "Games draw at the console's resolution, which is lower than a Mac display. A higher resolution sharpens everything; smoothing and filters tidy up the rest.",
                steps: [
                    .action(title: "Sharp preset", detail: "2X resolution, SMAA and 16x texture filtering for all games.",
                            button: "Use Sharp") { _, model in
                        if let preset = PicturePreset.all.first(where: { $0.id == "sharp" }) { model.apply(preset) }
                    },
                    .row("resolution_setup", "2X is a clear step up on a 4K or Retina display."),
                    .row("anti_aliasing", "SMAA removes staircase edges."),
                    .row("scaling_filter", "Matters when the game's picture is smaller than your window."),
                    .row("max_anisotropy", "16x keeps distant ground textures sharp."),
                ]),
        Symptom(id: "tearing", symbol: "rectangle.split.1x2", title: "The picture tears or motion is uneven",
                what: "Tearing is a horizontal break in a moving picture: a new frame was shown in the middle of the display's refresh.",
                steps: [
                    .row("vsync_mode", "FIFO waits for the display and removes tearing."),
                    .action(title: "Frame rate", detail: "Uncapped is for measuring and makes games run too fast and unevenly. Original is the game's own pace.",
                            button: "Use Original") { _, _ in SessionBridge.setUncapped(false) },
                    .row("frame_gen", "Makes 30 fps games look smoother; turn it off if motion smears."),
                ]),
        Symptom(id: "glitches", symbol: "paintbrush.pointed.fill", title: "Things flicker, are missing or have wrong colours",
                what: "MacGlantine takes shortcuts that are right for almost every game. A few games need the exact, slower way.",
                steps: [
                    .row("gpu_accuracy", "Try Accurate; go back to Fast if nothing changes."),
                    .combined("shaders_in_background", "Choose Off if objects appear a moment late."),
                    .combined("shaders_in_background_switch1", "Choose Off if objects appear a moment late."),
                    .row("post_shader_enabled", "Turn it off to rule the picture effects out."),
                    .note("If one game stays wrong, Export Diagnostics below collects what a report needs."),
                ]),
        Symptom(id: "sound", symbol: "speaker.slash.fill", title: "No sound, or sound crackles",
                what: "Sound goes to the Mac's current output unless a device is chosen. Crackling usually means the game runs slower than full speed.",
                steps: [
                    .row("audio_muted", "Must be off."),
                    .row("volume", "100 % is the game's own level."),
                    .row("audio_output_device_id", "Auto follows the Mac's output."),
                    .row("sink_id", "Leave it on Auto unless sound stays broken."),
                    .row("ui.mute_when_in_background", "Silences the game while another app is in front."),
                ]),
        Symptom(id: "controller", symbol: "gamecontroller.fill", title: "My controller does nothing",
                what: "Two things have to be true: the controller is connected to the Mac (System Settings > Bluetooth, or a USB cable), and it is given to a player in Customize Buttons. Until then Player 1 is the keyboard.",
                steps: [
                    .action(title: "Is it connected?", detail: "Input lists the controllers your Mac sees and shows the buttons you press.",
                            button: "Open Input") { _, model in model.pane = .input },
                    .action(title: "Is it given to a player?", detail: "Choose the controller as a player's device and check its buttons.",
                            button: "Customize Buttons…") { shell, _ in shell.showControllers() },
                    .row("motion_enabled", "Turn it off if the camera drifts by itself."),
                ]),
        Symptom(id: "start", symbol: "xmark.octagon.fill", title: "A game does not start",
                what: "The sheet that appears names the reason. Most often keys or firmware are missing or older than the game, or the file is incomplete.",
                steps: [
                    .action(title: "Keys and firmware", detail: "Check that both are installed, from your own console.",
                            button: "Open Firmware") { _, model in model.pane = .firmware },
                    .action(title: "Log", detail: "The last lines of the log say what the game was doing.",
                            button: "Show Log") { _, _ in Diagnostics.showLog() },
                ]),
        Symptom(id: "memory", symbol: "memorychip", title: "A game runs out of graphics memory, or stops on a 16 GB Mac",
                what: "Big games need more graphics memory than a 16 GB Mac can spare. When it runs out, MacGlantine stops the game and tells you, instead of crashing. Low memory mode keeps such games running at lower picture quality.",
                steps: [
                    .action(title: "Low memory mode", detail: "Blurrier textures, and details can appear late. Applies to all games from the next game start.",
                            button: "Use Low Memory") { _, model in model.requestApply(.lowMemory) },
                    .row("resolution_setup", "Anything above 1X needs more memory; go back to 1X first."),
                    .note("Quit apps you are not using before you play: they share the Mac's memory with the game."),
                ]),
        Symptom(id: "language", symbol: "globe", title: "A game is in the wrong language",
                what: "Games ask the console for its language and region. Some only offer the languages of one region.",
                steps: [
                    .row("language_index", "The language games use for text and voices."),
                    .row("region_index", "Try the region the game was sold in."),
                ]),
        Symptom(id: "cover", symbol: "photo.on.rectangle", title: "A game has no cover or the wrong name",
                what: "Name and picture come from the game's control data. NSP, XCI and NUP files carry it; folder dumps (exefs and romfs) usually do not, so they get a generated cover and the folder's name.",
                steps: [
                    .note("After the first session, a game without a picture gets a picture of where you stopped as its cover. Right-click the game for Choose Cover…, Use Last Picture as Cover or Remove Custom Cover, or drop an image on its tile."),
                    .note("Edit Display Name… in the same menu names a game that has no name of its own."),
                    .note("For folder dumps: put the game's control.nacp and icon_AmericanEnglish.dat (from its control package) next to the exefs folder or in the game folder."),
                    .row("ui.save_history_pictures", "Off: no session pictures, so no automatic covers."),
                ]),
        Symptom(id: "overlay", symbol: "rectangle.on.rectangle.slash", title: "Something on screen is in my way",
                what: "Everything MacGlantine draws over a game can be made smaller, moved or turned off.",
                steps: [
                    .action(title: "Overlays", detail: "Form, position and size of the performance display, shader activity and notices.",
                            button: "Open Overlays") { _, model in model.pane = .overlays },
                    .row("ui.hud_shaders", "Dot is the smallest form; Off hides it."),
                    .row("ui.show_game_bar", "Off: the bar never appears on pointer moves (the Game menu keeps its commands)."),
                ]),
    ]
}

struct HelpPane: View {
    let shell: Shell
    @Bindable var model: SettingsModel
    let session: SessionModel

    var body: some View {
        SettingsPage(target: model.scrollTarget) {
            PaneHeader(model: model, session: session, title: "Fix a Problem",
                       subtitle: SettingsPane.help.subtitle, scope: false)
            if let last = model.changes.last {
                HStack(spacing: 10) {
                    Image(systemName: "arrow.uturn.backward.circle.fill").foregroundStyle(Theme.accent)
                    Text("Last change: \(last.name)").font(.system(size: 12.5))
                    Spacer()
                    Button("Undo") { model.undoLast() }
                        .help("Puts back what was set before")
                        .padAction(model, "help.undo", order: 5, title: "Undo: \(last.name)") { model.undoLast() }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Theme.accent.opacity(0.09)))
            }
            VStack(spacing: 8) {
                ForEach(Array(Symptom.all.enumerated()), id: \.element.id) { index, symptom in
                    SymptomCard(shell: shell, model: model, session: session, symptom: symptom,
                                open: model.openSymptom == symptom.id, order: 100 + index * 20)
                }
            }
            SettingsSection("Still stuck?") {
                HStack(spacing: 12) {
                    Image(systemName: "shippingbox.fill").foregroundStyle(.secondary).frame(width: 22)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Export Diagnostics").font(.system(size: 13.5, weight: .medium))
                        Text("One file with the log, the crash reports, your effective settings and build info, to share with whoever helps you. Saves, keys and games are not included.")
                            .font(.system(size: 12)).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 12)
                    Button("Export…") { shell.exportDiagnostics() }
                        .padAction(model, "help.export", order: 900, title: "Export diagnostics") {
                            shell.exportDiagnostics()
                        }
                    Button("Show Log") { Diagnostics.showLog() }
                        .padAction(model, "help.log", order: 901, title: "Show the log") { Diagnostics.showLog() }
                }
            }
        }
    }
}

private struct SymptomCard: View {
    let shell: Shell
    let model: SettingsModel
    let session: SessionModel
    let symptom: Symptom
    let open: Bool
    /// Its place on the page for the controller (its steps follow it).
    let order: Int

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                model.openSymptom = open ? nil : symptom.id
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: symptom.symbol)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(open ? Color.white : Theme.accent)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(open ? Theme.accent : Theme.accent.opacity(0.14)))
                    Text(symptom.title).font(.system(size: 13.5, weight: .semibold))
                    Spacer()
                    Image(systemName: "chevron.down").font(.system(size: 11, weight: .bold)).foregroundStyle(.secondary)
                        .rotationEffect(.degrees(open ? 180 : 0))
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 11)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(open ? "expanded" : "collapsed")
            .padAction(model, "symptom.\(symptom.id)", order: order, title: symptom.title) {
                // (Asked now: the registered press outlives this view's `open`.)
                model.openSymptom = model.openSymptom == symptom.id ? nil : symptom.id
            }
            if open {
                VStack(alignment: .leading, spacing: 0) {
                    Text(symptom.what)
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 16)
                        .padding(.bottom, 12)
                    ForEach(Array(steps.enumerated()), id: \.offset) { index, step in
                        Rectangle().fill(Theme.hairline).frame(height: 1).padding(.leading, 16)
                        stepView(step, order: order + 1 + index)
                            .padding(.horizontal, 16)
                            .padding(.vertical, 12)
                    }
                }
                .transition(.opacity)
            }
        }
        .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Color.primary.opacity(0.045)))
        .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
            .strokeBorder(open ? Theme.accent.opacity(0.5) : Theme.hairline, lineWidth: 1))
        .animation(Motion.calm, value: open)
    }

    /// The steps whose row exists in this build's registry.
    private var steps: [Symptom.Step] {
        symptom.steps.filter { step in
            switch step {
            case let .row(id, _):
                return model.item(id) != nil && SettingsGuide.listed(id, on: model.console)
            case let .combined(id, _):
                return SettingsGuide.combined.contains { $0.id == id && $0.console == model.console }
            default:
                return true
            }
        }
    }

    @ViewBuilder
    private func stepView(_ step: Symptom.Step, order: Int) -> some View {
        switch step {
        case let .row(id, advice):
            if let item = model.item(id) {
                VStack(alignment: .leading, spacing: 6) {
                    Label(advice, systemImage: "arrow.turn.down.right")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Theme.accent)
                        .fixedSize(horizontal: false, vertical: true)
                    SettingRow(model: model, item: item, gameRunning: session.state.active)
                }
                .padSetting(model, id, order: order, title: item.info.label)
            }
        case let .combined(id, advice):
            if let combined = SettingsGuide.combined.first(where: { $0.id == id }) {
                VStack(alignment: .leading, spacing: 6) {
                    Label(advice, systemImage: "arrow.turn.down.right")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Theme.accent)
                        .fixedSize(horizontal: false, vertical: true)
                    CombinedRow(model: model, combined: combined, gameRunning: session.state.active)
                }
            }
        case let .action(title, detail, button, run):
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).font(.system(size: 13.5, weight: .medium))
                    Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                Button(button) { run(shell, model) }
            }
            .padAction(model, "step.\(symptom.id).\(order)", order: order, title: title) { run(shell, model) }
        case let .note(text):
            Label(text, systemImage: "info.circle")
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
