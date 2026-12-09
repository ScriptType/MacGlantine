// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Low memory mode: the preset card with its warning, the recommendation on 16 GB Macs, and the
// offers after a game was stopped for want of graphics memory or did not end normally. The
// preset itself is one row for all games ("memory_profile": Low), applied at the next game
// start; everything the mode does is in the core (Common::MemProfile).

import AppKit
import SwiftUI

extension PicturePreset {
    static let lowMemory = PicturePreset(
        id: "lowmem", name: "Low memory", symbol: "memorychip",
        summary: "Keeps big games running on 16 GB Macs. Trades picture quality for memory.",
        points: ["Reduced textures", "Smaller graphics cache", "For 16 GB Macs"],
        // MemoryProfile::Low; the picture rows stay at their defaults, as in Balanced.
        options: ["memory_profile": "1"])

    /// The presets' cards on this Mac: Low memory first (the leftmost card in Overview and in
    /// Welcome, and the first stop of the controller there: its order follows this list), then
    /// the picture presets; where Low memory is the recommended one it carries the badge and
    /// Balanced gives up its "Recommended" point.
    static func cards(_ picture: [PicturePreset]) -> [PicturePreset] {
        var cards = picture
        var low = lowMemory
        if LowMemory.recommended {
            low.badge = "Recommended for this Mac"
            for index in cards.indices {
                cards[index].points.removeAll { $0 == "Recommended" }
            }
        }
        return [low] + cards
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

    /// 16 GB Macs (the supported minimum): Low memory is the recommended preset.
    static var recommended: Bool { hostGiB <= 16 }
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
        alert.messageText = "Use Low memory mode?"
        alert.informativeText = "For Macs with 16 GB of memory. Games keep running where they would otherwise run out of memory and stop, but they look worse: blurrier textures, and details can appear late. Some games may show graphical errors. Applies to all games from the next game start. You can switch back at any time in Settings > Overview."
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

    /// Welcome, once, on a Mac where Low memory is recommended: preselected without the warning
    /// while the picture rows are still the untouched defaults.
    @MainActor
    func preselectLowMemory() {
        let key = "lowMemoryPreselected"
        guard LowMemory.recommended, !UserDefaults.standard.bool(forKey: key) else { return }
        UserDefaults.standard.set(true, forKey: key)
        guard currentPreset?.id == "balanced", available(.lowMemory) else { return }
        apply(.lowMemory)
        Log.write("low memory preselected (\(LowMemory.hostGiB) GB)")
    }
}

/// Under the cards: what running without the mode means on a 16 GB Mac.
struct LowMemoryNote: View {
    /// SettingsModel.lowMemoryActive
    let active: Bool

    var body: some View {
        if LowMemory.recommended, !active {
            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                Text("This Mac has 16 GB of memory. Large games can run out of memory and stop.")
                    .foregroundStyle(.secondary)
            }
            .font(.system(size: 11.5))
            .padding(.horizontal, 16)
            .fixedSize(horizontal: false, vertical: true)
        }
    }
}

extension Shell {
    /// The host stopped the game after a graphics fault: said once the game is gone.
    /// outOfMemory: graphics memory ran out; otherwise the device was lost for another reason,
    /// and the sheet does not claim a cause.
    func graphicsFault(outOfMemory: Bool) {
        pendingGraphicsFault = true
        pendingFaultOutOfMemory = outOfMemory
        Log.write("graphics fault (\(outOfMemory ? "out of memory" : "device lost")): the game is being stopped")
        showPendingLowMemoryOffer()
    }

    /// Shows what is waiting, when no game runs and no other sheet is up: the stop after a
    /// graphics fault, or the offer after a run that did not end normally (Macs under 32 GB).
    func showPendingLowMemoryOffer() {
        guard !session.state.active, alert == nil else { return }
        if pendingGraphicsFault {
            pendingGraphicsFault = false
            pendingAbnormalRunOffer = false
            if pendingFaultOutOfMemory {
                offerLowMemory(
                    afterFault: true, title: "The game ran out of graphics memory",
                    text: "MacGlantine stopped the game to avoid a crash. Low memory mode uses much less memory at lower picture quality.",
                    stopText: "MacGlantine stopped the game to avoid a crash. Low memory mode is already on.")
            } else {
                // No cause is claimed; on a Mac under 32 GB the mode is still worth a try.
                let stop = "The graphics device stopped responding. MacGlantine stopped the game to avoid a crash."
                offerLowMemory(
                    afterFault: true, title: "The game was stopped",
                    text: stop + " If this happens again, Low memory mode may help.",
                    stopText: stop, offerable: LowMemory.hostGiB < 32)
            }
        } else if pendingAbnormalRunOffer {
            pendingAbnormalRunOffer = false
            guard LowMemory.hostGiB < 32 else { return }
            offerLowMemory(
                afterFault: false, title: "Use Low memory mode?",
                text: "The last game did not end normally. On this Mac, Low memory mode can prevent that.")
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
