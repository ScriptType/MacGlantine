// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Setup inside the Library window (Astris delta row 1): one task per screen, a file can be
// dropped onto the window, and "Not Now" always leads on to the library: nothing is gated
// (.nup files and loose dumps need no keys). A screen comes back when a game needs it.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct SetupView: View {
    let shell: Shell
    let model: LibraryModel
    let task: LibraryModel.SetupTask

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 12)
            StepPanel(symbol: task == .keys ? "glyph.key" : "glyph.chip",
                      title: task == .keys ? "Add your keys" : "Add the firmware",
                      text: task == .keys
                          ? "MacGlantine reads encrypted games (NSP, XCI) with prod.keys from your own console. Games in .nup files and loose dumps start without keys."
                          : "Some games and system features need your console's firmware: a folder of .nca files, or a .zip of one.") {
                DropZone(symbol: task == .keys ? "key" : "shippingbox",
                         title: task == .keys ? "Drop prod.keys here" : "Drop the firmware folder or .zip here",
                         button: task == .keys ? "Choose Keys…" : "Choose Firmware…") { choose() }
                if !model.setupError.isEmpty {
                    Label(model.setupError, systemImage: "exclamationmark.triangle.fill")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Theme.danger)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Button("Not Now") {
                    model.setupError = ""
                    model.dismissSetup(task)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .font(.system(size: 12.5))
                .padding(.top, 4)
            }
            .frame(maxWidth: 620)
            Spacer(minLength: 12)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            FileDrop.urls(providers) { urls in
                if let url = urls.first { install(url) }
            }
            return true
        }
        .disabled(shell.state.busy)
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        if task == .keys {
            panel.canChooseFiles = true
            panel.canChooseDirectories = false
            panel.prompt = "Install Keys"
            panel.message = "Choose prod.keys (title.keys next to it is installed too)."
        } else {
            panel.canChooseFiles = true
            panel.canChooseDirectories = true
            panel.allowedContentTypes = [.zip, .folder]
            panel.prompt = "Install Firmware"
            panel.message = "Choose a firmware folder (.nca files) or a .zip of one."
        }
        guard let window = shell.libraryWindow?.window else { return }
        panel.beginSheetModal(for: window) { response in
            MainActor.assumeIsolated {
                if response == .OK, let url = panel.url {
                    install(url)
                }
            }
        }
    }

    private func install(_ url: URL) {
        model.setupError = ""
        switch task {
        case .keys:
            if let error = SetupBridge.installKeys(url.path) {
                model.setupError = error
                NSSound.beep()
            } else {
                model.requestedSetup = nil
                shell.state.message = "Keys installed."
            }
            shell.setup.refresh()
        case .firmware:
            SetupBridge.installFirmware(url.path)
        }
    }
}

/// File URLs from a drop.
enum FileDrop {
    static func urls(_ providers: [NSItemProvider], _ done: @escaping @MainActor ([URL]) -> Void) {
        let group = DispatchGroup()
        let box = URLBox()
        for provider in providers where provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            group.enter()
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                if let url { box.append(url) }
                group.leave()
            }
        }
        group.notify(queue: .main) {
            MainActor.assumeIsolated { done(box.urls) }
        }
    }

    private final class URLBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [URL] = []

        func append(_ url: URL) {
            lock.lock()
            stored.append(url)
            lock.unlock()
        }

        var urls: [URL] {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }
    }
}
