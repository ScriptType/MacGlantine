// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Rows of a Settings page that are not the pane's registry rows (its buttons, the Overlays form,
// the steps of Help) as the controller walks them: up and down reach them like any row, A
// presses the button (or changes the row), left and right change a row that has values. A row
// says where it is on the page (`order`: under 1000 above the pane's registry rows, from 1000
// below them) and registers itself while it is on screen. Buttons that need the pointer or the
// keyboard afterwards (a file panel, a name to type) are still offered; B leaves such a panel.

import SwiftUI

struct PadAction {
    let id: String
    let order: Int
    let title: String
    let enabled: Bool
    let press: @MainActor () -> Void
    /// Left (false) or right (true) on a row with values; nil: a button.
    let change: (@MainActor (Bool) -> Void)?
    /// The row on screen that registered it (two panes can show the same setting: the one going
    /// away must not remove the one coming).
    var owner = UUID()
}

private struct PadActionRow: ViewModifier {
    let model: SettingsModel
    let action: PadAction
    /// Its own id for as long as it is on screen (State without the macro: no macro plugins here).
    private let owner = State(initialValue: UUID())

    func body(content: Content) -> some View {
        var mine = action
        mine.owner = owner.wrappedValue
        return content
            .padRow(model.padRow == action.id)
            .id(action.id)
            .onAppear { model.registerPadAction(mine) }
            .onChange(of: action.title) { _, _ in model.registerPadAction(mine) }
            .onChange(of: action.enabled) { _, _ in model.registerPadAction(mine) }
            .onChange(of: action.order) { _, _ in model.registerPadAction(mine) }
            .onDisappear { model.unregisterPadAction(action.id, owner: owner.wrappedValue) }
    }
}

extension View {
    /// The row or button as a stop of the controller in Settings (see the top of the file).
    func padAction(_ model: SettingsModel, _ id: String, order: Int, title: String, enabled: Bool = true,
                   change: (@MainActor (Bool) -> Void)? = nil,
                   press: @escaping @MainActor () -> Void) -> some View {
        modifier(PadActionRow(model: model, action: PadAction(id: id, order: order, title: title, enabled: enabled,
                                                              press: press, change: change)))
    }

    /// A registry row shown in a form of its own (Overlays, Help): the controller changes it as
    /// it changes a pane's rows.
    func padSetting(_ model: SettingsModel, _ id: String, order: Int, title: String, enabled: Bool = true) -> some View {
        padAction(model, "row:\(id)", order: order, title: title,
                  enabled: enabled && model.item(id).map(model.padCanChange) ?? false,
                  change: { right in
                      if let item = model.item(id) { model.padChange(item, right ? .right : .left) }
                  },
                  press: { if let item = model.item(id) { model.padChange(item, .accept) } })
    }
}
