// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import Observation

/// The running game as the native windows show it; refreshed on eg_shell_session_changed.
@MainActor @Observable
final class SessionModel {
    private(set) var state = SessionState()
    private(set) var title = ""
    /// Boot path of the running game ("" when idle).
    private(set) var path = ""

    func refresh() {
        let next = SessionBridge.state()
        if next != state {
            state = next
        }
        let nextTitle = next.active ? SessionBridge.title : ""
        if nextTitle != title {
            title = nextTitle
        }
        let nextPath = next.active ? SessionBridge.path : ""
        if nextPath != path {
            path = nextPath
        }
    }

    /// The game was just given this volume without an announcement (SessionBridge.tryVolume):
    /// what is shown follows at once.
    func heard(volume: Int) {
        if state.volume != volume {
            state.volume = volume
        }
    }
}
