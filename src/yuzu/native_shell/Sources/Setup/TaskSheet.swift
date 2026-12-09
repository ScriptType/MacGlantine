// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A long task of the emulator (installing firmware) as a sheet: what runs, how far it is, a way
// to stop it, and at the end what came of it. One sheet from start to result, so the answer
// appears where the user is already looking.

import AppKit
import SwiftUI

/// eg_shell_task: {"kind": "firmware", "state": "running"|"done"|"failed", "fraction": 0-1
/// (negative: not measurable), "title": str, "detail": str}.
struct TaskEvent: Decodable, Equatable {
    var kind: String
    var state: String
    var fraction: Double
    var title: String
    var detail: String
}

@MainActor
@Observable
final class TaskModel {
    var event: TaskEvent?
    /// Cancel was asked for; the task stops at its next step.
    var cancelling = false
}

struct TaskSheet: View {
    let model: TaskModel
    let cancel: () -> Void
    /// After a failure: start over (choose the files again). nil when there is nothing to choose.
    var retry: (() -> Void)?
    let done: () -> Void

    var body: some View {
        let event = model.event
        let running = event?.state == "running"
        let failed = event?.state == "failed"
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 14) {
                mark(event)
                VStack(alignment: .leading, spacing: 5) {
                    Text(event?.title ?? "").font(.display(17))
                    Text(model.cancelling && running ? "Stopping\u{2026}" : (event?.detail ?? ""))
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if running {
                if let fraction = event?.fraction, fraction >= 0 {
                    ProgressView(value: min(fraction, 1))
                        .progressViewStyle(.linear)
                        .animation(Motion.reduced ? nil : .linear(duration: 0.15), value: fraction)
                        .accessibilityLabel(event?.title ?? "Progress")
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
            }
            HStack(spacing: 10) {
                Spacer()
                // Undoing a move-in runs to its end (it puts saves back).
                if running && event?.title == "Undoing the move-in" {
                    EmptyView()
                } else if running {
                    Button("Cancel", role: .cancel) { cancel() }
                        .keyboardShortcut(.cancelAction)
                        .disabled(model.cancelling)
                } else if failed, let retry {
                    // Nothing is done after a failure: the way on is to choose again.
                    Button("Close") { done() }.keyboardShortcut(.cancelAction)
                    Button("Choose Again\u{2026}") { retry() }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                        .keyboardShortcut(.defaultAction)
                } else {
                    Button(failed ? "Close" : "Done") { done() }
                        .buttonStyle(ProminentButtonStyle(compact: true))
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(22)
        .frame(width: 440)
        .surface()
        .tint(Theme.tint)
        .onExitCommand { if running { cancel() } else { done() } }
    }

    @ViewBuilder
    private func mark(_ event: TaskEvent?) -> some View {
        switch event?.state {
        case "done":
            Image(systemName: "checkmark.circle.fill").font(.system(size: 30))
                .foregroundStyle(Theme.leaf).transition(.pop())
                .frame(width: 40, height: 40)
                .accessibilityLabel("Finished")
        case "failed":
            Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 28))
                .foregroundStyle(Theme.amber).transition(.pop())
                .frame(width: 40, height: 40)
                .accessibilityLabel("Not finished")
        default:
            // The mark of the pane the task belongs to (Firmware; Library & Data for a check).
            GlyphTile(event?.kind == "verify" ? SettingsPane.library.symbol
                      : event?.kind == "movein" ? "square.and.arrow.down.on.square" : SettingsPane.firmware.symbol,
                      side: 40)
        }
    }
}

/// Shows the running task as a sheet on the window the user works in (eg_shell_task).
@MainActor
final class TaskSheets {
    let model = TaskModel()
    private var sheet: NSWindow?

    var running: Bool { model.event?.state == "running" }

    func event(json: String, shell: Shell) {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let event = try? decoder.decode(TaskEvent.self, from: Data(json.utf8)) else {
            Log.write("task: cannot decode \(json)")
            return
        }
        if model.event?.state != "running" { model.cancelling = false }
        model.event = event
        if event.state != "running" {
            Log.write("task \(event.kind): \(event.state) - \(event.detail)")
            shell.setup.refresh()
            if event.kind == "movein" { shell.moveIn.taskEnded(event) }
        }
        guard sheet == nil else { return }
        if let window = shell.workWindow {
            let sheet = SheetHost.window(TaskSheet(model: model, cancel: { [model] in
                model.cancelling = true
                SetupBridge.cancelTask()
            }, retry: event.kind == "firmware" ? { [weak self, weak shell] in
                self?.end()
                shell?.chooseFirmware()
            } : nil, done: { [weak self] in self?.end() }))
            self.sheet = sheet
            window.beginSheet(sheet)
            Log.write("sheet: task \(event.kind)")
        } else if event.state != "running" {
            // No window to hang it from: the outcome goes where messages go.
            shell.message(level: event.state == "failed" ? 2 : 0, text: event.detail)
            model.event = nil
        }
    }

    func end() {
        SheetHost.end(sheet)
        sheet = nil
        model.event = nil
    }
}
