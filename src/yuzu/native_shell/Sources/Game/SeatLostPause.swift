// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The pause when a seated controller is lost (ui.pause_on_controller_loss), owned by the
// comfort auto-pause work. The pause card's line is then the notice; otherwise the toast is.

extension GameController {
    /// Pauses the game for a lost controller when the setting says so; true when the pause card
    /// now tells the user (no toast then). A game paused already (by the player, the Mac or an
    /// earlier pad) stays as it is and the toast tells; a background pause becomes one that only
    /// the player ends.
    func pauseForLostSeat(player: Int, name: String) -> Bool {
        let previous = state.lostSeatName
        state.lostSeatName = name // Before the pause: the card's first look has the name
        guard SessionBridge.autoPause(.controller) else {
            state.lostSeatName = previous
            return false
        }
        return true
    }
}
