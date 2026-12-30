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
        Symptom(id: "stutter", symbol: "hourglass", title: "Brief freezes when new effects appear",
                what: "The first time a game uses a visual effect, MacGlantine compiles its shader for your Mac. Each shader is saved after it compiles, so the same area will run smoothly next time.",
                steps: [
                    .combined("shaders_in_background", "Keep on so the game doesn't pause while shaders compile."),
                    .combined("shaders_in_background_switch1", "Turn on so the game doesn't pause while shaders compile."),
                    .row("ui.hud_shaders", "Shows when shaders are compiling so you can tell shader stutter apart from low FPS."),
                    .note("Keep your shader cache—clearing it makes these freezes happen again once."),
                ]),
        Symptom(id: "slow", symbol: "tortoise.fill", title: "Game runs slowly",
                what: "Your Mac can't render frames as fast as the game asks for. Lowering resolution helps most.",
                steps: [
                    .action(title: "Balanced preset", detail: "Resets resolution, anti-aliasing, and texture filtering to recommended defaults.",
                            button: "Use Balanced") { _, model in
                        if let preset = PicturePreset.all.first(where: { $0.id == "balanced" }) { model.apply(preset) }
                    },
                    .row("resolution_setup", "Anything above 1X slows things down. Start by returning to 1X."),
                    .row("gpu_accuracy", "Fast gives the best speed."),
                    .row("use_docked_mode", "Handheld lowers the game's resolution for better speed."),
                    .row("ui.hud_performance", "Shows your live frame rate while testing changes."),
                ]),
        Symptom(id: "blurry", symbol: "eyeglasses", title: "Blurry image or jagged edges",
                what: "Console games render below the resolution of most Mac displays. Raising resolution sharpens the whole image; anti-aliasing smooths rough edges.",
                steps: [
                    .action(title: "Sharp preset", detail: "Sets 2X resolution, SMAA anti-aliasing, and 16x texture filtering.",
                            button: "Use Sharp") { _, model in
                        if let preset = PicturePreset.all.first(where: { $0.id == "sharp" }) { model.apply(preset) }
                    },
                    .row("resolution_setup", "2X is a big step up on 4K or Retina screens."),
                    .row("anti_aliasing", "SMAA smooths jagged edges cleanly."),
                    .row("scaling_filter", "Helps when the game renders smaller than your window."),
                    .row("max_anisotropy", "16x keeps floors and distant surfaces crisp."),
                ]),
        Symptom(id: "tearing", symbol: "rectangle.split.1x2", title: "Screen tearing or uneven motion",
                what: "Screen tearing appears as a horizontal split during camera movement when frames don't line up with your display's refresh.",
                steps: [
                    .row("vsync_mode", "Smooth (FIFO) syncs with your display and eliminates tearing."),
                    .action(title: "Frame rate", detail: "Uncapped is for benchmarking and causes uneven speed. Original uses the game's normal speed.",
                            button: "Use Original") { _, _ in SessionBridge.setUncapped(false) },
                    .row("frame_gen", "Smooths out 30 FPS games; turn off if fast motion looks blurry."),
                ]),
        Symptom(id: "glitches", symbol: "paintbrush.pointed.fill", title: "Flickering, missing effects, or wrong colors",
                what: "MacGlantine uses speed optimizations that work in almost every game. A few games need the slower, more accurate mode.",
                steps: [
                    .row("gpu_accuracy", "Try Accurate; switch back to Fast if nothing improves."),
                    .combined("shaders_in_background", "Turn off if objects popping in late looks wrong."),
                    .combined("shaders_in_background_switch1", "Turn off if objects popping in late looks wrong."),
                    .row("post_shader_enabled", "Turn off to check whether post-processing effects are causing it."),
                    .note("If a game still has visual issues, use Export Diagnostics below to collect info for a bug report."),
                ]),
        Symptom(id: "sound", symbol: "speaker.slash.fill", title: "No audio or crackling sound",
                what: "Audio uses your Mac's default output unless you pick another device. Crackling usually means the game is running below full speed.",
                steps: [
                    .row("audio_muted", "Make sure Mute is off."),
                    .row("volume", "100% is normal game volume."),
                    .row("audio_output_device_id", "Auto follows your Mac's audio output."),
                    .row("sink_id", "Keep on Auto unless sound stays broken."),
                    .row("pause_sound_for_shaders", "Turn off if brief audio pauses during shader builds bother you."),
                    .row("ui.mute_when_in_background", "Mutes audio whenever another app is active."),
                ]),
        Symptom(id: "controller", symbol: "gamecontroller.fill", title: "Controller isn't working",
                what: "Your controller needs to be connected to your Mac (via Bluetooth or USB) and assigned to a player in Customize Buttons. Otherwise Player 1 uses the keyboard.",
                steps: [
                    .action(title: "Check connection", detail: "Input shows connected controllers and highlights buttons as you press them.",
                            button: "Open Input") { _, model in model.pane = .input },
                    .action(title: "Assign to a player", detail: "Select your controller as a player's input device and verify button mappings.",
                            button: "Customize Buttons…") { shell, _ in shell.showControllers() },
                    .row("motion_enabled", "Turn off if the camera drifts on its own."),
                ]),
        Symptom(id: "start", symbol: "xmark.octagon.fill", title: "Game won't start",
                what: "The error dialog explains why launch failed. Usually console keys or firmware are missing or outdated, or the game file is incomplete.",
                steps: [
                    .action(title: "Keys and firmware", detail: "Check that current keys and firmware from your console are installed.",
                            button: "Open Firmware") { _, model in model.pane = .firmware },
                    .action(title: "Log file", detail: "The end of the log shows what happened right before it stopped.",
                            button: "Show Log") { _, _ in Diagnostics.showLog() },
                ]),
        Symptom(id: "memory", symbol: "memorychip", title: "Out of graphics memory on a 16 GB Mac",
                what: "Large games can need more memory than a 16 GB Mac has available. When memory runs out, MacGlantine stops the game cleanly instead of crashing. Low memory mode lets these games run at reduced visual quality.",
                steps: [
                    .action(title: "Low memory mode", detail: "Uses softer textures and a smaller cache. Applies to all games on next launch.",
                            button: "Use Low Memory") { _, model in model.requestApply(.lowMemory) },
                    .row("resolution_setup", "Anything above 1X uses more memory. Set this back to 1X first."),
                    .note("Close other apps before playing—macOS shares memory between apps and graphics."),
                ]),
        Symptom(id: "language", symbol: "globe", title: "Game is in the wrong language",
                what: "Games read the console's language and region settings. Some games only include languages for a specific region.",
                steps: [
                    .row("language_index", "Sets the language for text and voices."),
                    .row("region_index", "Try matching the region your game came from."),
                ]),
        Symptom(id: "cover", symbol: "photo.on.rectangle", title: "Missing cover art or wrong title",
                what: "Titles and icons come from the game file. NSP, XCI, and NUP files usually include them; extracted folders often don't, so MacGlantine generates a cover and uses the folder name.",
                steps: [
                    .note("After your first session, games without cover art automatically use a snapshot of where you stopped. Right-click a game to pick a custom cover, or drop any image onto its tile."),
                    .note("Use Edit Display Name… in the right-click menu to rename a game."),
                    .note("For extracted folders, place control.nacp and icon_AmericanEnglish.dat next to the exefs folder."),
                    .row("ui.save_history_pictures", "Turning this off disables automatic session snapshots and covers."),
                ]),
        Symptom(id: "overlay", symbol: "rectangle.on.rectangle.slash", title: "Overlays are in the way",
                what: "Every overlay MacGlantine draws over your game can be resized, moved, or turned off.",
                steps: [
                    .action(title: "Overlays", detail: "Change style, corner position, and size for FPS, shaders, and notices.",
                            button: "Open Overlays") { _, model in model.pane = .overlays },
                    .row("ui.hud_shaders", "Dot is the most minimal option; Off hides it completely."),
                    .row("ui.show_game_bar", "Turn off to stop the bar from appearing on mouse movement (controls stay in the Game menu)."),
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
                        .help("Restore previous value")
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
                        Text("Creates a zip file with logs, crash reports, settings, and build info for bug reports. Saves, keys, and games are never included.")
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
