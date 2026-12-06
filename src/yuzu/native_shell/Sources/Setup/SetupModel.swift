// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import Observation

/// Keys and firmware; the Library shows a banner while keys are missing (Welcome: phase 5).
@MainActor @Observable
final class SetupModel {
    private(set) var status = SetupStatus(keys: true, firmware: true)

    func refresh() {
        status = SetupBridge.status()
    }
}
