// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// What a game asks the console to show: the software keyboard (a name, a code, a message) and
// its error display. Both appear as sheets on the game window; the game waits for the answer.
// Text is typed on the Mac's keyboard, so the sheet is a plain text field with the game's own
// title, limits and button name.

import AppKit
import GlantineBridge
import SwiftUI

/// eg_shell_applet: one request or update from a guest applet. Fields a kind of event does not
/// use are absent.
struct AppletEvent: Decodable {
    var applet: String
    var event: String
    // keyboard "show"
    var inline: Bool?
    var ok: String?
    var header: String?
    var sub: String?
    var guide: String?
    var initial: String?
    var max: Int?
    var min: Int?
    var password: Bool?
    var multiline: Bool?
    var denied: String?
    var allowed: String?
    var canCancel: Bool?
    // keyboard "check"
    var confirm: Bool?
    var message: String?
    // keyboard "text" (text also: error "show")
    var text: String?
    var cursor: Int?
    // error "show"
    var code: String?
}

enum AppletBridge {
    static func keyboardSubmit(ok: Bool, text: String, confirmed: Bool = false) {
        eg_applet_keyboard_submit(ok, text, confirmed)
    }

    static func keyboardInline(_ reply: Int32, text: String) {
        eg_applet_keyboard_inline(reply, text, Int32(text.utf16.count))
    }

    static func errorFinished() { eg_applet_error_finished() }
}

@MainActor @Observable
final class KeyboardModel {
    let request: AppletEvent
    var text: String
    /// The game's answer to a submitted text: why it was not taken, or a question to confirm.
    var check = ""
    var checkConfirms = false
    /// A controller has this sheet (the game's pads are taken while it is open): its buttons
    /// are shown.
    var padShown = false

    init(_ request: AppletEvent) {
        self.request = request
        text = ""
        text = cleaned(request.initial ?? "")
    }

    var isInline: Bool { request.inline ?? false }
    var maxLength: Int { Swift.max(request.max ?? 0, 0) }
    var minLength: Int { Swift.max(request.min ?? 0, 0) }
    /// The guest counts UTF-16 units.
    var length: Int { text.utf16.count }
    var acceptable: Bool { length >= minLength && (maxLength == 0 || length <= maxLength) }

    /// What the game takes of a typed text: allowed characters only, at most its maximum.
    func cleaned(_ typed: String) -> String {
        let denied = Set(request.denied ?? "")
        let allowed = Set(request.allowed ?? "")
        var result = ""
        for character in typed {
            if denied.contains(character) { continue }
            if !allowed.isEmpty, !allowed.contains(character) { continue }
            if character.isNewline, request.multiline != true { continue }
            if maxLength > 0, result.utf16.count + String(character).utf16.count > maxLength { break }
            result.append(character)
        }
        return result
    }

    func typed(_ value: String) {
        let next = cleaned(value)
        guard next != text || value != text else { return }
        text = next
        check = ""
        checkConfirms = false
        if isInline {
            AppletBridge.keyboardInline(Int32(EG_KEYBOARD_TEXT), text: text)
        }
    }

    func submit() {
        guard acceptable else {
            NSSound.beep()
            return
        }
        if isInline {
            AppletBridge.keyboardInline(Int32(EG_KEYBOARD_ENTER), text: text)
        } else {
            AppletBridge.keyboardSubmit(ok: true, text: text, confirmed: checkConfirms)
        }
    }

    func cancel() {
        if checkConfirms {
            // Back to typing.
            check = ""
            checkConfirms = false
            return
        }
        guard request.canCancel ?? true else {
            NSSound.beep()
            return
        }
        if isInline {
            AppletBridge.keyboardInline(Int32(EG_KEYBOARD_CANCEL), text: text)
        } else {
            AppletBridge.keyboardSubmit(ok: false, text: text)
        }
    }
}

struct KeyboardSheet: View {
    let model: KeyboardModel

    @FocusState private var focused: Bool

    var body: some View {
        let request = model.request
        let header = (request.header ?? "").isEmpty ? "Enter Text" : (request.header ?? "")
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("THE GAME ASKS").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                Text(header).font(.display(18)).fixedSize(horizontal: false, vertical: true)
                if let sub = request.sub, !sub.isEmpty {
                    Text(sub).font(.system(size: 12.5)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            field(request)
                .disabled(model.checkConfirms)
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                if !model.check.isEmpty {
                    Label(model.check, systemImage: model.checkConfirms ? "questionmark.circle.fill"
                                                                        : "exclamationmark.triangle.fill")
                        .font(.system(size: 12))
                        .foregroundStyle(model.checkConfirms ? AnyShapeStyle(.primary) : AnyShapeStyle(Theme.amber))
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.glide(y: -4))
                } else if model.length < model.minLength {
                    Text("At least \(model.minLength) \(model.minLength == 1 ? "character" : "characters")")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                if model.maxLength > 0 {
                    Text("\(model.length) / \(model.maxLength)")
                        .font(.numeric(11.5, weight: .medium)).foregroundStyle(.tertiary)
                        .accessibilityLabel("\(model.length) of \(model.maxLength) characters")
                }
            }
            HStack(spacing: 10) {
                if model.padShown {
                    PadHint(title: "", keys: [(.accept, (request.ok ?? "").isEmpty ? "OK" : (request.ok ?? "OK"))]
                        + ((request.canCancel ?? true) ? [(.back, "Cancel")] : []))
                }
                Spacer()
                if model.checkConfirms || (request.canCancel ?? true) {
                    Button(model.checkConfirms ? "Change" : "Cancel") { model.cancel() }
                        .keyboardShortcut(.cancelAction)
                }
                Button((request.ok ?? "").isEmpty ? "OK" : (request.ok ?? "OK")) { model.submit() }
                    .buttonStyle(ProminentButtonStyle(compact: true))
                    .keyboardShortcut(.defaultAction)
                    .disabled(!model.acceptable)
            }
        }
        .padding(22)
        .frame(width: 460)
        .surface()
        .tint(Theme.tint)
        .animation(Motion.quick, value: model.check)
        .onAppear { focused = true }
    }

    @ViewBuilder
    private func field(_ request: AppletEvent) -> some View {
        let text = Binding(get: { model.text }, set: { model.typed($0) })
        let prompt = Text((request.guide ?? "").isEmpty ? "" : (request.guide ?? ""))
        if request.password == true {
            SecureField("Text", text: text, prompt: prompt)
                .textFieldStyle(.roundedBorder).controlSize(.large)
                .focused($focused)
                .onSubmit { model.submit() }
        } else if request.multiline == true {
            TextEditor(text: text)
                .font(.system(size: 13))
                .frame(height: 110)
                .scrollContentBackground(.hidden)
                .padding(6)
                .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .fill(Color.primary.opacity(0.06)))
                .overlay(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .strokeBorder(Theme.hairline, lineWidth: 1))
                .focused($focused)
                .accessibilityLabel("Text")
        } else {
            TextField("Text", text: text, prompt: prompt)
                .textFieldStyle(.roundedBorder).controlSize(.large)
                .focused($focused)
                .onSubmit { model.submit() }
        }
    }
}

/// The game's error display: what it says, the code for whoever helps, one way on. The app's
/// own sheet, not a system alert: an alert on the game window has been seen to go away by
/// itself while a controller button was held.
@MainActor @Observable
final class GuestErrorModel {
    let text: String
    let code: String
    var padShown = false

    init(text: String, code: String) {
        self.text = text
        self.code = code
    }
}

struct GuestErrorSheet: View {
    let model: GuestErrorModel
    let done: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(Circle().fill(Theme.amber))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 5) {
                    Text("THE GAME REPORTS").font(.eyebrow).tracking(1.2).foregroundStyle(.secondary)
                    Text("An error occurred").font(.display(18))
                    Text(model.text).font(.system(size: 13)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
            }
            if !model.code.isEmpty {
                Text("Error code \(model.code)")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous)
                        .fill(Color.primary.opacity(0.05)))
            }
            HStack(spacing: 10) {
                if model.padShown {
                    PadHint(title: "", keys: [(.accept, "OK")])
                }
                Spacer()
                Button("Copy Code") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.code, forType: .string)
                }
                .disabled(model.code.isEmpty)
                Button("OK") { done() }
                    .buttonStyle(ProminentButtonStyle(compact: true))
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(22)
        .frame(width: 460)
        .surface()
        .tint(Theme.tint)
    }
}

/// Shows what the game's applets ask for (eg_shell_applet) on the game window. While one of them
/// is up during a game the controllers are the sheet's (the game waits for the answer anyway):
/// A is the sheet's main button, B its Cancel. An answer counts only from 0.4 s after the sheet
/// came up, so a press that was on its way to the game never answers.
@MainActor
final class AppletSheets {
    private var keyboardSheet: NSWindow?
    private(set) var keyboard: KeyboardModel?
    private var errorSheet: NSWindow?
    private(set) var error: GuestErrorModel?
    private var shownSince: TimeInterval = 0
    private weak var shell: Shell?

    private var tooFresh: Bool { ProcessInfo.processInfo.systemUptime - shownSince < 0.4 }

    func event(json: String, shell: Shell) {
        self.shell = shell
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let event = try? decoder.decode(AppletEvent.self, from: Data(json.utf8)) else {
            Log.write("applet: cannot decode \(json)")
            return
        }
        Log.write("applet \(event.applet): \(event.event)")
        switch (event.applet, event.event) {
        case ("keyboard", "show"): showKeyboard(event, on: shell.sheetWindow)
        case ("keyboard", "hide"): endKeyboard()
        case ("keyboard", "check"):
            keyboard?.check = event.message ?? ""
            keyboard?.checkConfirms = event.confirm ?? false
        case ("keyboard", "text"):
            if let text = event.text, let keyboard, keyboard.text != text { keyboard.text = text }
        case ("error", "show"): showError(event, on: shell.sheetWindow)
        case ("error", "hide"): endError(answer: false)
        default: break
        }
    }

    /// The sheet is on the game window of a running game: the controllers come to it.
    private func takePads(for window: NSWindow) {
        shownSince = ProcessInfo.processInfo.systemUptime
        guard let shell, shell.session.state.active, window === shell.game.window else { return }
        shell.game.beginAppletPad { [weak self] step in self?.padStep(step) }
    }

    private func givePadsBack() {
        guard keyboardSheet == nil, errorSheet == nil else { return }
        shell?.game.endAppletPad()
    }

    private func padStep(_ step: PadStep) {
        guard step == .accept || step == .back else { return }
        if tooFresh {
            Log.write("applet: \(step) came too early, ignored")
            return
        }
        if let error {
            error.padShown = true
            if step == .accept { endError(answer: true) }
        } else if let keyboard {
            keyboard.padShown = true
            if step == .accept { keyboard.submit() } else { keyboard.cancel() }
        }
    }

    private func showKeyboard(_ event: AppletEvent, on window: NSWindow?) {
        endKeyboard()
        let model = KeyboardModel(event)
        guard let window else {
            // Nothing to show it on (the game window is gone): the game gets a cancel.
            model.cancel()
            return
        }
        keyboard = model
        let sheet = SheetHost.window(KeyboardSheet(model: model))
        keyboardSheet = sheet
        window.beginSheet(sheet)
        takePads(for: window)
    }

    private func endKeyboard() {
        guard keyboardSheet != nil else { return }
        SheetHost.end(keyboardSheet)
        keyboardSheet = nil
        keyboard = nil
        givePadsBack()
    }

    private func showError(_ event: AppletEvent, on window: NSWindow?) {
        // (An error still on screen is replaced: the game's callback for it is gone already.)
        endError(answer: false)
        guard let window else {
            AppletBridge.errorFinished()
            return
        }
        let model = GuestErrorModel(text: event.text ?? "", code: event.code ?? "")
        error = model
        let sheet = SheetHost.window(GuestErrorSheet(model: model, done: { [weak self] in
            guard let self, !self.tooFresh else { return }
            self.endError(answer: true)
        }))
        errorSheet = sheet
        window.beginSheet(sheet)
        takePads(for: window)
        Log.write("sheet: guest error \(model.code)")
    }

    /// Takes the error sheet down. `answer`: the game is told it was read (once per error: the
    /// bridge keeps the game's callback until its first answer). Without it the game closed the
    /// display itself.
    private func endError(answer: Bool) {
        guard errorSheet != nil else { return }
        SheetHost.end(errorSheet)
        errorSheet = nil
        error = nil
        if answer { AppletBridge.errorFinished() }
        givePadsBack()
    }

    /// The game window is going away: its sheets go with it (a sheet on a hidden window would
    /// block every later one). An error nobody answered is answered, so the game never waits
    /// for a sheet that no longer exists.
    func gameWindowHidden() {
        endKeyboard()
        endError(answer: true)
    }

    /// An applet sheet is open (the app's Quit closes them first when no game runs).
    var isOpen: Bool { keyboardSheet != nil || errorSheet != nil }
}
