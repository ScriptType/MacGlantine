// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Help > Export Diagnostics… (also offered after a crash): one zip with the newest crash reports
// of the app (~/Library/Logs/DiagnosticReports, glantine-*), the emulator log of this and the
// previous session, the effective switches with their provenance (registry query) and the build
// info. Nothing else: no saves, keys, game files or settings files.

import AppKit
import Foundation
import UniformTypeIdentifiers

@MainActor
enum Diagnostics {
    /// Opens the current log (the previous session's when this one has none yet).
    static func showLog() {
        guard let files = AppBridge.logFiles() else { return }
        let manager = FileManager.default
        let path = manager.fileExists(atPath: files.file) ? files.file : files.previous
        guard manager.fileExists(atPath: path) else {
            NSWorkspace.shared.open(URL(fileURLWithPath: files.dir))
            return
        }
        let url = URL(fileURLWithPath: path)
        if let console = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Console") {
            NSWorkspace.shared.open([url], withApplicationAt: console, configuration: NSWorkspace.OpenConfiguration())
        } else {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }

    /// Save panel, then the zip; the result is shown in Finder.
    static func exportInteractive(from window: NSWindow?) {
        let panel = NSSavePanel()
        let stamp = DateFormatter()
        stamp.dateFormat = "yyyy-MM-dd HH.mm"
        panel.nameFieldStringValue = "MacGlantine Diagnostics \(stamp.string(from: Date())).zip"
        panel.allowedContentTypes = [.zip]
        panel.prompt = "Export"
        panel.message = "Crash reports, the log, the effective settings and build info. No saves, keys or game files; the log and crash reports contain file paths and your login name."
        let finish = { (response: NSApplication.ModalResponse) in
            guard response == .OK, let url = panel.url else { return }
            export(to: url) { error in
                if let error {
                    Shell.shared?.message(level: 2, text: "Diagnostics could not be exported: \(error)")
                } else {
                    NSWorkspace.shared.activateFileViewerSelecting([url])
                }
            }
        }
        if let window, window.isVisible {
            panel.beginSheetModal(for: window) { response in MainActor.assumeIsolated { finish(response) } }
        } else {
            finish(panel.runModal())
        }
    }

    /// Writes the zip (gathering on the main thread, copying and zipping off it).
    static func export(to url: URL, done: @escaping @MainActor (String?) -> Void) {
        let stamp = DateFormatter()
        stamp.dateFormat = "yyyyMMdd-HHmmss"
        let folder = "MacGlantine Diagnostics \(stamp.string(from: Date()))"
        let reports = AppBridge.crashReports(limit: 3).map(\.path)
        let logs = AppBridge.logFiles().map { [$0.file, $0.previous] } ?? []
        let switches = switchesJSON()
        let build = buildInfoText()
        Task.detached(priority: .userInitiated) {
            let error = write(folder: folder, reports: reports, logs: logs, switches: switches,
                              build: build, to: url)
            await MainActor.run { done(error) }
        }
        Log.write("diagnostics: exporting to \(url.path)")
    }

    /// Every active registry row with its effective value and where it comes from.
    private static func switchesJSON() -> Data {
        struct Entry: Encodable {
            var id, name, kind, tier, apply: String
            var value: String?
            var set: Bool
            var source, `default`: String
            var next: String?
            var locked: Bool
        }
        let rows = SettingsBridge.registry()
        let values = SettingsBridge.query(rows.map(\.id))
        let entries = rows.map { row -> Entry in
            let value = values[row.id]
            return Entry(id: row.id, name: row.name, kind: row.kind, tier: row.tier, apply: row.apply,
                         value: value?.value, set: value?.set ?? false, source: value?.source ?? "",
                         default: value?.default ?? row.default,
                         next: value?.nextSet == true ? value?.next : nil,
                         locked: value?.locked ?? false)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return (try? encoder.encode(entries)) ?? Data("[]".utf8)
    }

    private static func buildInfoText() -> String {
        var text = (AppBridge.about()?.copyText ?? Brand.name) + "\n\n"
        for item in SettingsBridge.buildInfo() {
            text += "\(item.group) / \(item.name): \(item.value)\n"
        }
        return text
    }

    nonisolated private static func write(folder: String, reports: [String], logs: [String],
                                          switches: Data, build: String, to url: URL) -> String? {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent(folder)
        defer { try? manager.removeItem(at: root) }
        do {
            try manager.createDirectory(at: dir.appendingPathComponent("crash reports"),
                                        withIntermediateDirectories: true)
            try manager.createDirectory(at: dir.appendingPathComponent("log"),
                                        withIntermediateDirectories: true)
            for path in reports where manager.fileExists(atPath: path) {
                let source = URL(fileURLWithPath: path)
                try manager.copyItem(at: source, to: dir.appendingPathComponent("crash reports")
                    .appendingPathComponent(source.lastPathComponent))
            }
            for path in logs where manager.fileExists(atPath: path) {
                let source = URL(fileURLWithPath: path)
                try manager.copyItem(at: source, to: dir.appendingPathComponent("log")
                    .appendingPathComponent(source.lastPathComponent))
            }
            try switches.write(to: dir.appendingPathComponent("switches.json"))
            try Data(build.utf8).write(to: dir.appendingPathComponent("build-info.txt"))
            if manager.fileExists(atPath: url.path) {
                try manager.removeItem(at: url)
            }
        } catch {
            return error.localizedDescription
        }
        // ditto is part of macOS (no developer tools needed).
        let zip = Process()
        zip.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        zip.arguments = ["-c", "-k", "--norsrc", "--keepParent", dir.path, url.path]
        do {
            try zip.run()
            zip.waitUntilExit()
        } catch {
            return error.localizedDescription
        }
        return zip.terminationStatus == 0 ? nil : "ditto exited with \(zip.terminationStatus)"
    }
}
