// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Preview tool (Preview/preview.sh): draws the shell's views over the mock bridge into PNG files
// without showing anything on the user's screen. The process never activates and has no Dock
// icon; its windows are ordered in below the desktop picture (the window server only captures
// windows that are on a display) and are captured by window id.
//
//   glantine-preview <out-dir> [scene ...]     (no scene = all; "list" prints the names)

import AppKit
import SwiftUI

/// A window that never takes the keyboard.
final class OffscreenWindow: NSWindow {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@MainActor
enum Snapshot {
    static var outDir = URL(fileURLWithPath: ".")
    static let park = NSPoint(x: 0, y: 0)
    /// Under the desktop picture: on a display for the window server, never visible.
    static let hiddenLevel = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.desktopWindow)) - 1)

    /// Lets queued work run (artwork decoding, layout passes).
    static func settle(_ seconds: TimeInterval = 0.6) {
        RunLoop.main.run(until: Date().addingTimeInterval(seconds))
    }

    static func park(_ window: NSWindow) {
        window.collectionBehavior = [.transient, .ignoresCycle, .stationary]
        window.level = hiddenLevel
        window.setFrameOrigin(park)
        window.orderBack(nil)
    }

    /// The window as the window server composites it (materials, glass, toolbar included).
    static func capture(_ window: NSWindow, _ name: String) {
        let file = outDir.appendingPathComponent("\(name).png")
        try? FileManager.default.removeItem(at: file)
        // The window server sometimes has no image of a window that was just ordered in.
        for attempt in 0..<4 where !FileManager.default.fileExists(atPath: file.path) {
            if attempt > 0 { settle(0.4) }
            let task = Process()
            task.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
            task.arguments = ["-x", "-o", "-l", "\(window.windowNumber)", file.path]
            task.standardError = FileHandle.nullDevice
            try? task.run()
            task.waitUntilExit()
        }
        let ok = FileManager.default.fileExists(atPath: file.path)
        print("\(ok ? "wrote" : "FAILED") \(file.path)")
    }

    /// A view in a borderless parked window of the given size and appearance.
    static func view<Content: View>(_ name: String, size: NSSize, dark: Bool = true,
                                    background: NSColor? = nil, wait: TimeInterval = 0.8,
                                    _ content: Content) {
        let window = OffscreenWindow(contentRect: NSRect(origin: park, size: size),
                                     styleMask: [.borderless], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.isOpaque = background != nil
        window.backgroundColor = background ?? .clear
        window.hasShadow = false
        let host = NSHostingView(rootView: content.frame(width: size.width, height: size.height))
        window.contentView = host
        park(window)
        settle(wait)
        capture(window, name)
        window.orderOut(nil)
    }

    /// A sheet at the size its content asks for, as the app shows it (the sheet window takes the
    /// hosting view's fitting size).
    static func sheet<Content: View>(_ name: String, dark: Bool = true, _ content: Content) {
        let size = NSHostingView(rootView: content).fittingSize
        view(name, size: size, dark: dark, background: NSColor(white: dark ? 0.13 : 0.96, alpha: 1), content)
    }
}

@main
enum PreviewMain {
    @MainActor static var scenes: [(String, @MainActor () -> Void)] = []

    @MainActor
    static func main() {
        let arguments = Array(CommandLine.arguments.dropFirst())
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        PreviewScenes.register()
        if arguments.first == "list" || arguments.isEmpty {
            print(scenes.map(\.0).joined(separator: "\n"))
            return
        }
        Snapshot.outDir = URL(fileURLWithPath: arguments[0])
        try? FileManager.default.createDirectory(at: Snapshot.outDir, withIntermediateDirectories: true)
        let wanted = Set(arguments.dropFirst())
        for (name, run) in scenes where wanted.isEmpty || wanted.contains(name) ||
            wanted.contains(where: { $0.hasSuffix("*") && name.hasPrefix($0.dropLast()) }) {
            run()
        }
    }
}
