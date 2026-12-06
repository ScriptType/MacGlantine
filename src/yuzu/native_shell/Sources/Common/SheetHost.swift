// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import AppKit
import SwiftUI

/// A SwiftUI view as a sheet's window, and the way such a sheet is taken down again.
@MainActor
enum SheetHost {
    static func window<Content: View>(_ view: Content) -> NSWindow {
        let sheet = NSWindow(contentViewController: NSHostingController(rootView: view))
        sheet.styleMask = [.titled]
        return sheet
    }

    static func end(_ sheet: NSWindow?) {
        guard let sheet else { return }
        sheet.sheetParent?.endSheet(sheet)
        sheet.orderOut(nil)
    }
}

/// Unwatched script runs (AppBridge.quiet) never show anything to whoever is using the Mac: every
/// window of the app lives under the desktop picture. There it is still on a display for the
/// window server (it draws, and tools can capture it by its number), but it is never seen and
/// never in front. Watched runs (first step "foreground") and normal use are untouched.
@MainActor
enum QuietWindows {
    static let level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.desktopWindow)) - 1)
    private static var observers: [NSObjectProtocol] = []

    /// Once, at app start: from then on every window that shows up is parked.
    static func start() {
        guard AppBridge.quiet, observers.isEmpty else { return }
        for name in [NSWindow.didChangeOcclusionStateNotification, NSWindow.didBecomeKeyNotification,
                     NSWindow.didBecomeMainNotification, NSWindow.willBeginSheetNotification,
                     NSWindow.didUpdateNotification] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { sweep() }
            })
        }
        sweep()
    }

    static func park(_ window: NSWindow?) {
        guard AppBridge.quiet, let window, window.level != level else { return }
        window.collectionBehavior.formUnion([.transient, .ignoresCycle, .stationary])
        window.level = level
    }

    /// Every window the app has now (also AppKit's own panels and sheets).
    static func sweep() {
        guard AppBridge.quiet else { return }
        for window in NSApp.windows {
            park(window)
            park(window.attachedSheet)
        }
    }
}
