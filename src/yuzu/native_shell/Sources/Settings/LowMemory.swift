// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Low memory mode: the preset card with its warning, and the offers after a game was stopped for
// want of graphics memory or did not end normally. It is never preselected or recommended up
// front: Balanced stays the default on every Mac, 16 GB included (owner, 0.2.3). The preset
// itself is one row for all games ("memory_profile": Low), applied at the next game start;
// everything the mode does is in the core (Common::MemProfile).

import AppKit
import SwiftUI

extension PicturePreset {
    static let lowMemory = PicturePreset(
        id: "lowmem", name: "Low memory", symbol: "memorychip",
        summary: "Uses less memory with softer textures. Helps large games run on 16 GB Macs.",
        points: ["Lower texture detail", "Smaller graphics cache", "For 16 GB Macs"],
        // MemoryProfile::Low; the picture rows stay at their defaults, as in Balanced.
        options: ["memory_profile": "1"])

    /// The presets' cards: Low memory first (the leftmost card in Overview and in Welcome, and
    /// the first stop of the controller there: its order follows this list), then the picture
    /// presets. Balanced keeps its "Recommended" point on every Mac.
    static func cards(_ picture: [PicturePreset]) -> [PicturePreset] {
        [lowMemory] + picture
    }
}

enum LowMemory {
    /// This Mac's memory in GiB. EDEN_NX2_ASSUME_RAM_GIB replaces it (UI tests).
    static let hostGiB: Int = {
        if let assumed = ProcessInfo.processInfo.environment["EDEN_NX2_ASSUME_RAM_GIB"],
           let value = Int(assumed), value > 0 {
            return value
        }
        return Int((ProcessInfo.processInfo.physicalMemory + (1 << 29)) >> 30)
    }()
}

extension SettingsModel {
    /// The memory profile row says Low (whatever the picture rows say: with one of them changed
    /// by hand the card shows "Custom", and the mode is on all the same).
    var lowMemoryActive: Bool {
        guard let row = item("memory_profile") else { return false }
        return (row.shown ?? row.defaultValue) == PicturePreset.lowMemory.options["memory_profile"]
    }

    /// Turns the mode on and leaves the picture rows as they are (the offers after a stop).
    @MainActor
    func turnLowMemoryOn() {
        guard let row = item("memory_profile"), !row.locked,
              let low = PicturePreset.lowMemory.options["memory_profile"],
              row.info.options.contains(where: { $0.value == low }) else { return }
        set(row, low)
        Log.write("low memory turned on")
    }

    /// The one way a preset is chosen (Overview by mouse and by controller, Welcome): a preset
    /// with a warning asks first.
    @MainActor
    func requestApply(_ preset: PicturePreset) {
        // (Asked only when the choice turns the mode on.)
        guard preset.id == PicturePreset.lowMemory.id, !lowMemoryActive, available(preset) else {
            apply(preset)
            return
        }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Enable Low memory mode?"
        alert.informativeText = "Designed for 16 GB Macs. Helps large games keep running instead of running out of memory, but textures look softer, details may pop in late, and some games can show visual glitches. Applies on next launch—you can switch back anytime in Settings > Overview."
        alert.addButton(withTitle: "Use Low Memory")
        alert.addButton(withTitle: "Cancel")
        guard let shell = Shell.shared else {
            if alert.runModal() == .alertFirstButtonReturn { apply(preset) }
            return
        }
        guard shell.alert == nil else {
            // Another sheet is up: the choice is not taken, said by the system sound and by
            // bringing that sheet forward.
            Log.write("low memory: the choice waits, another sheet is open")
            NSSound.beep()
            shell.alert?.window.makeKeyAndOrderFront(nil)
            return
        }
        shell.present(alert, on: NSApp.keyWindow ?? shell.sheetWindow) { response, _ in
            if response == .alertFirstButtonReturn {
                self.apply(preset)
            }
        }
    }
}

extension Shell {
    /// The host stopped the game after a graphics fault: said once the game is gone.
    /// outOfMemory: graphics memory ran out; otherwise the device was lost for another reason,
    /// and the sheet does not claim a cause. chipStands: the graphics chip does not respond, for
    /// any app; the sheet offers nothing.
    func graphicsFault(outOfMemory: Bool, chipStands: Bool) {
        pendingGraphicsFault = true
        pendingFaultOutOfMemory = outOfMemory
        pendingFaultChipStands = chipStands
        Log.write("graphics fault (\(chipStands ? "chip stands still" : outOfMemory ? "out of memory" : "device lost")): the game is being stopped")
        showPendingLowMemoryOffer()
    }

    /// Shows what is waiting, when no game runs or starts and no other sheet is up: the stop after a
    /// graphics fault, or the offer after a run that did not end normally (Macs under 32 GB).
    func showPendingLowMemoryOffer() {
        guard !session.state.active, !state.busy, alert == nil else { return }
        if pendingGraphicsFault {
            pendingGraphicsFault = false
            pendingAbnormalRunOffer = false
            if pendingFaultChipStands {
                let stop = "MacGlantine stopped the game. Save your work in other apps, quit MacGlantine, then restart the Mac."
                offerLowMemory(
                    afterFault: true, title: "The graphics chip stopped responding",
                    text: stop, stopText: stop, offerable: false)
            } else if pendingFaultOutOfMemory {
                offerLowMemory(
                    afterFault: true, title: "Out of graphics memory",
                    text: "MacGlantine stopped the game to prevent a crash. Low memory mode uses much less memory at reduced texture quality.",
                    stopText: "MacGlantine stopped the game to prevent a crash. Low memory mode is already enabled—closing other apps may help.")
            } else {
                // No cause is claimed; on a Mac under 32 GB the mode is still worth a try.
                let stop = "The graphics driver stopped responding, so MacGlantine closed the game to prevent a crash."
                offerLowMemory(
                    afterFault: true, title: "Game stopped unexpectedly",
                    text: stop + " If this keeps happening, Low memory mode may help.",
                    stopText: stop, offerable: LowMemory.hostGiB < 32)
            }
        } else if pendingAbnormalRunOffer {
            pendingAbnormalRunOffer = false
            guard LowMemory.hostGiB < 32 else { return }
            offerLowMemory(
                afterFault: false, title: "Try Low memory mode?",
                text: "Your last game didn't close cleanly. On this Mac, Low memory mode can help prevent crashes.")
        }
    }

    /// stopText: what the sheet says when the mode is not offered (it is on, or !offerable).
    private func offerLowMemory(afterFault: Bool, title: String, text: String,
                                stopText: String = "", offerable: Bool = true) {
        presetModel.reload()
        let offered = offerable && !presetModel.lowMemoryActive && presetModel.available(.lowMemory)
        // With the mode on already there is nothing to offer: after a fault the stop is still
        // said, after an abnormal run nothing is.
        guard offered || afterFault else { return }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = title
        alert.informativeText = offered ? text : stopText
        alert.addButton(withTitle: offered ? "Switch to Low Memory" : "OK")
        if offered {
            alert.addButton(withTitle: "Not Now")
        }
        Log.write("low memory offer: \(title)")
        present(alert, on: libraryWindow.window, informational: !offered) { response, _ in
            guard offered, response == .alertFirstButtonReturn, let shell = Shell.shared else { return }
            shell.presetModel.reload()
            shell.presetModel.turnLowMemoryOn()
        }
    }
}
