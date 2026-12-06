// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation

enum Log {
    /// One line on stderr, prefixed "[native-shell]" and the seconds since the first line (the
    /// emulator log is C++-only).
    static func write(_ message: String) {
        // Seconds since the shell's first log line (its start), so a run's log shows how long
        // each hand-over took.
        let seconds = String(format: "%8.3f", max(0, ProcessInfo.processInfo.systemUptime - started))
        FileHandle.standardError.write(Data("[native-shell] \(seconds) \(message)\n".utf8))
    }

    private static let started = ProcessInfo.processInfo.systemUptime
}
