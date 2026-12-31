// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Help > Export Diagnostics… (also offered after a crash): one zip with the newest crash reports
// of the app (~/Library/Logs/DiagnosticReports, glantine-*), the emulator log of this and the
// previous session, the effective switches with their provenance (registry query) and the build
// info. Nothing else: no saves, keys, game files or settings files. The zip goes to public issue
// trackers, so every file in it has the home folder and login name replaced like the log does
// (/Users/user), crash reports included.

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
        panel.message = "Includes crash reports, logs, settings, and build info. Saves, keys, and games are excluded. File paths are included, with your username replaced by \"user\"."
        let finish = { (response: NSApplication.ModalResponse) in
            guard response == .OK, let url = panel.url else { return }
            export(to: url) { error in
                if let error {
                    Shell.shared?.message(level: 2, text: "Could not export diagnostics: \(error)")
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

    /// The log's censoring (common/logging.cpp: the login name becomes "user"), plus the real
    /// home folder in case it is not named after the login. Byte-wise, so JSON (.ips, switches)
    /// stays valid and log bytes that are not UTF-8 stay as they are; "\/"-escaped paths in
    /// .ips files are covered by the login name.
    nonisolated private static func redacted(_ data: Data) -> Data {
        var result = data
        var home = ""
        if let entry = getpwuid(getuid()), let dir = entry.pointee.pw_dir {
            home = String(cString: dir)
        }
        for (needle, replacement) in [(home, "/Users/user"), (NSUserName(), "user")]
        where !needle.isEmpty && needle != replacement {
            let pattern = Data(needle.utf8)
            var out = Data()
            out.reserveCapacity(result.count)
            var start = result.startIndex
            while let found = result.range(of: pattern, in: start..<result.endIndex) {
                out.append(result[start..<found.lowerBound])
                out.append(contentsOf: replacement.utf8)
                start = found.upperBound
            }
            out.append(result[start...])
            result = out
        }
        return result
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
                try redacted(Data(contentsOf: source))
                    .write(to: dir.appendingPathComponent("crash reports")
                        .appendingPathComponent(source.lastPathComponent))
            }
            for path in logs where manager.fileExists(atPath: path) {
                let source = URL(fileURLWithPath: path)
                try redacted(Data(contentsOf: source))
                    .write(to: dir.appendingPathComponent("log")
                        .appendingPathComponent(source.lastPathComponent))
            }
            try redacted(switches).write(to: dir.appendingPathComponent("switches.json"))
            try redacted(Data(build.utf8)).write(to: dir.appendingPathComponent("build-info.txt"))
        } catch {
            return error.localizedDescription
        }
        // ditto is part of macOS (no developer tools needed).
        // Made beside the copies first: an earlier export is replaced only by a finished one.
        let packed = root.appendingPathComponent("export.zip")
        let zip = Process()
        zip.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        zip.arguments = ["-c", "-k", "--norsrc", "--keepParent", dir.path, packed.path]
        do {
            try zip.run()
            zip.waitUntilExit()
            guard zip.terminationStatus == 0 else {
                return "ditto exited with \(zip.terminationStatus)"
            }
            // First to the disk it goes to (that one may be full), then over the earlier export.
            // The system names the folder for that: none beside the target, for which macOS could
            // ask in Desktop, Documents and Downloads.
            let stage = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                        appropriateFor: url, create: true)
            defer { try? manager.removeItem(at: stage) }
            let staged = stage.appendingPathComponent(url.lastPathComponent)
            try manager.moveItem(at: packed, to: staged)
            _ = try manager.replaceItemAt(url, withItemAt: staged)
        } catch {
            return error.localizedDescription
        }
        return nil
    }
}
