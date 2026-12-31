// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation
import GlantineBridge

enum Log {
    /// One line on stderr, prefixed "[native-shell]" and the seconds since the first line (the
    /// emulator log is C++-only).
    /// None from the main thread once the graphics chip stands still: a full pipe would hold it.
    static func write(_ message: String) {
        if Thread.isMainThread && eg_app_chip_stands() { return }
        // Seconds since the shell's first log line (its start), so a run's log shows how long
        // each hand-over took.
        let seconds = String(format: "%8.3f", max(0, ProcessInfo.processInfo.systemUptime - started))
        FileHandle.standardError.write(Data("[native-shell] \(seconds) \(message)\n".utf8))
    }

    private static let started = ProcessInfo.processInfo.systemUptime
}
