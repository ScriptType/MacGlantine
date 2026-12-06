// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// One registry row of the Settings window: label, the one-sentence consequence, what it moves
// (one quiet line), when it applies if not at once, and "Learn more" (when to change it, the
// trade-off, the default; raw names only with developer features on). The control sits on the
// right with an inline reset when the value differs from the default. Rows set by a real
// environment variable are locked.

import AppKit
import SwiftUI

struct SettingRow: View {
    let model: SettingsModel
    let item: SettingItem
    let gameRunning: Bool

    private var developer: Bool { Shell.shared?.preferences.showDeveloperFeatures ?? false }

    var body: some View {
        let guide = SettingsGuide.guide(item.id)
        let expanded = model.expandedRows.contains(item.id)
        // The value the emulator uses on this console whatever is chosen (SettingsGuide.consoleRules).
        let fixed = SettingsGuide.rule(item.id)?.fixed[model.console]
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(item.info.label).font(.system(size: 13.5, weight: .medium))
                        if let only = SettingsGuide.rule(item.id)?.only {
                            // A row that exists for one console's games only says so as a label.
                            Text("\(only.name) only")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .overlay(Capsule().strokeBorder(Color.primary.opacity(0.2), lineWidth: 1))
                                .fixedSize()
                        }
                        if item.locked {
                            Image(systemName: "lock.fill").font(.system(size: 10)).foregroundStyle(Theme.amber)
                        } else if item.modified, fixed == nil {
                            Circle().fill(Theme.accent).frame(width: 6, height: 6)
                                // The row answers a change: its mark pops in.
                                .transition(.pop(from: 0.2))
                                .help(item.forGame ? "Only for this game" : "Changed from the default")
                                .accessibilityLabel(item.forGame ? "Only for this game" : "Changed from the default")
                        }
                    }
                    if let fixed {
                        // On this console the value is a fact: one sentence says so, nothing else.
                        Text(fixed.note)
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    } else {
                        if !item.info.description.isEmpty {
                            Text(item.info.description)
                                .font(.system(size: 12))
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        notes
                        footer(guide, expanded: expanded)
                    }
                }
                .layoutPriority(1)
                Spacer(minLength: 12)
                HStack(spacing: 6) {
                    if item.modified && !item.locked && fixed == nil {
                        Button { model.reset(item) } label: {
                            Image(systemName: "arrow.uturn.backward").font(.system(size: 11, weight: .semibold))
                        }
                        .buttonStyle(.borderless)
                        .help(item.forGame ? "Same as all games again (\(item.label(of: defaultShown)))"
                                           : "Back to the default (\(item.label(of: defaultShown)))")
                        .accessibilityLabel(item.forGame ? "Use the value for all games for \(item.info.label)"
                                                         : "Reset \(item.info.label) to the default")
                        .transition(.pop())
                    }
                    if let fixed {
                        FixedValue(text: fixed.value, name: item.info.label)
                    } else {
                        SettingControl(model: model, item: item, gameRunning: gameRunning, width: 210)
                            .disabled(item.locked)
                    }
                }
            }
            if expanded, fixed == nil {
                // Fades in where it stands; the space for it opens with the page.
                GuideDetail(item: item, guide: guide, developer: developer)
                    .transition(.opacity)
            }
        }
        .animation(Motion.quick, value: item.modified)
        .animation(Motion.calm, value: item.pendingStart || item.pendingRelaunch)
        // The row a controller is on.
        .padRow(model.padRow == item.id)
        // A fixed row is read-only everywhere: no reset from the menu either (it would change the
        // other console's value, which this view does not show).
        .contextMenu { if fixed == nil { SettingMenu(model: model, item: item) } }
    }

    private var defaultShown: String? {
        item.defaultValue.isEmpty && item.isEnv ? nil : item.defaultValue
    }

    /// What is special about the row right now: locked, queued, overridden, refused.
    @ViewBuilder private var notes: some View {
        Group {
            // A game's sheet says only where the game differs.
            if item.forGame, item.modified {
                Text("Only for this game. All games: \(item.label(of: item.inherited)).")
                    .foregroundStyle(Theme.accent)
            }
            if item.locked, let effective = item.effective {
                Text(developer ? "Set by the environment: \(item.info.name)=\(effective.value)"
                               : "Set outside the app (by an environment variable), so it cannot be changed here.")
                    .foregroundStyle(Theme.amber)
            }
            if item.gameOverride, let effective = item.effective {
                Text("The running game uses its own value: \(item.label(of: effective.value)).")
                    .foregroundStyle(.secondary)
            }
            if item.pendingStart {
                Text(gameRunning ? "Saved. It applies when the game starts again." : "Saved. It applies at the next game start.")
                    .foregroundStyle(Theme.accent)
            }
            if item.pendingRelaunch {
                Text("Saved. Now \(item.label(of: item.effective.flatMap { $0.set ? $0.value : nil })); the new value applies after MacGlantine is opened again.")
                    .foregroundStyle(Theme.accent)
            }
            if let error = model.errors[item.id] {
                Text(error).foregroundStyle(Theme.danger)
            }
        }
        .font(.system(size: 11.5))
        .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder
    private func footer(_ guide: SettingGuide?, expanded: Bool) -> some View {
        let impacts = guide?.impacts ?? []
        let timed = item.info.apply != "immediately"
        if !impacts.isEmpty || timed || guide != nil || developer {
            // One quiet line, flush with the text above: Learn more, what it affects, when it applies.
            RowFooter {
                if guide != nil || developer {
                    LearnMoreButton(expanded: expanded, name: item.info.label) {
                        // The whole page moves together (the rows below slide, nothing jumps).
                        withAnimation(Motion.reduced ? nil : Motion.calm) {
                            if expanded { model.expandedRows.remove(item.id) } else { model.expandedRows.insert(item.id) }
                        }
                    }
                }
                if !impacts.isEmpty { AffectsLine(impacts: impacts) }
                ApplyChip(apply: item.info.apply, pending: item.pendingStart || item.pendingRelaunch)
            }
            .padding(.top, 3)
        }
    }
}

/// A row's menu of values. Every one has the same width, so their edges line up down a page,
/// and a long value is cut with an ellipsis instead of widening its row. It is a menu button
/// drawn as the system's pop-up button (which sizes itself to its longest item).
struct ValueMenu: View {
    let options: [(value: String, label: String)]
    let selection: String
    var width: CGFloat = 210
    let name: String
    let choose: (String) -> Void

    @Environment(\.isEnabled) private var enabled

    var body: some View {
        let full = options.first { $0.value == selection }?.label ?? selection
        // "Smooth, no tearing (FIFO)": the technical name in brackets stays in the menu.
        let current = full.count > 24 && full.contains(", ") ? (full.components(separatedBy: " (").first ?? full) : full
        Menu {
            Picker(name, selection: Binding(get: { selection }, set: { choose($0) })) {
                ForEach(options, id: \.value) { Text($0.label).tag($0.value) }
            }
            .pickerStyle(.inline)
            .labelsHidden()
        } label: {
            HStack(spacing: 6) {
                Text(current).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 0)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .font(.system(size: 13))
            .padding(.horizontal, 10)
            .frame(width: width, height: 24)
            .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Color.primary.opacity(0.09)))
            .contentShape(Rectangle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .opacity(enabled ? 1 : 0.45)
        .help(full)
        .accessibilityLabel(name)
        .accessibilityValue(full)
    }
}

/// A value that is not a choice here (the console fixes it, or nothing can change it now): the
/// value as quiet text where the control would be. No control that looks switched off.
struct FixedValue: View {
    let text: String
    let name: String

    var body: some View {
        Text(text)
            .font(.system(size: 13))
            .foregroundStyle(.secondary)
            .frame(width: 210, alignment: .trailing)
            .accessibilityLabel("\(name): \(text)")
    }
}

/// The quiet line under a row: side by side, or one under the other when the row is narrow.
struct RowFooter<Content: View>: View {
    @ViewBuilder let content: () -> Content

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { content() }
            VStack(alignment: .leading, spacing: 3) { content() }
        }
    }
}

/// "Learn more" / "Less" under a row.
struct LearnMoreButton: View {
    let expanded: Bool
    let name: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 3) {
                // The word changes at once (a cross-fade of two words reads as a smear).
                Group {
                    Text(expanded ? "Less" : "Learn more")
                    Image(systemName: expanded ? "chevron.up" : "chevron.down").font(.system(size: 8, weight: .bold))
                }
                .transaction { $0.animation = nil }
            }
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(Theme.accent)
            .fixedSize()
            .padding(.vertical, 2.5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(expanded ? "Hide details of \(name)" : "Learn more about \(name)")
    }
}

/// A user setting that stands for several rows (CombinedSetting): the same look as a row, with
/// its choices in a menu. It is always exactly one of its choices (a value that fits none reads
/// as the first).
struct CombinedRow: View {
    let model: SettingsModel
    let combined: CombinedSetting
    let gameRunning: Bool

    var body: some View {
        // Exactly one of the choices: a value that fits none (an old mixed state) reads as the first.
        let current = model.choice(of: combined) ?? combined.choices[0]
        let members = combined.members.compactMap { model.item($0) }
        let pending = members.contains { $0.pendingStart || $0.pendingRelaunch }
        let expanded = model.expandedRows.contains(combined.id)
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(combined.label).font(.system(size: 13.5, weight: .medium))
                        if model.locked(combined) {
                            Image(systemName: "lock.fill").font(.system(size: 10)).foregroundStyle(Theme.amber)
                        } else if current.id != combined.choices.first?.id {
                            Circle().fill(Theme.accent).frame(width: 6, height: 6)
                                .accessibilityLabel("Changed from the default")
                        }
                    }
                    Text(combined.description)
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Group {
                        if current.id == combined.choices.first?.id, !combined.automaticNote.isEmpty {
                            Text(combined.automaticNote).foregroundStyle(.secondary)
                        }
                        if let member = members.first(where: \.gameOverride), let effective = member.effective {
                            Text("The running game uses its own value: \(member.label(of: effective.value)).")
                                .foregroundStyle(.secondary)
                        }
                        if pending {
                            Text(gameRunning ? "Saved. It applies when the game starts again." : "Saved. It applies at the next game start.")
                                .foregroundStyle(Theme.accent)
                        }
                    }
                    .font(.system(size: 11.5))
                    .fixedSize(horizontal: false, vertical: true)
                    RowFooter {
                        LearnMoreButton(expanded: expanded, name: combined.label) {
                            withAnimation(Motion.reduced ? nil : Motion.calm) {
                                if expanded { model.expandedRows.remove(combined.id) } else { model.expandedRows.insert(combined.id) }
                            }
                        }
                        if !combined.guide.impacts.isEmpty { AffectsLine(impacts: combined.guide.impacts) }
                        ApplyChip(apply: members.first?.info.apply ?? "immediately", pending: pending)
                    }
                    .padding(.top, 3)
                }
                .layoutPriority(1)
                Spacer(minLength: 12)
                ValueMenu(options: combined.choices.map { ($0.id, $0.label) },
                          selection: current.id, width: 210, name: combined.label) { id in
                    if let choice = combined.choices.first(where: { $0.id == id }) {
                        model.apply(choice, of: combined)
                    }
                }
                .disabled(model.locked(combined))
            }
            if expanded {
                VStack(alignment: .leading, spacing: 8) {
                    GuideLine(symbol: "lightbulb", title: "Change it when", text: combined.guide.when)
                    GuideLine(symbol: "scalemass", title: "Trade-off", text: combined.guide.tradeoff)
                    GuideLine(symbol: "arrow.uturn.backward.circle", title: "Default",
                              text: combined.choices.first?.label ?? "")
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous).fill(Color.primary.opacity(0.05)))
                .transition(.opacity)
            }
        }
    }
}

/// One line of "Learn more": a small symbol, a bold lead-in, the sentence.
struct GuideLine: View {
    let symbol: String
    let title: String
    let text: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: symbol).font(.system(size: 11)).foregroundStyle(Theme.accent).frame(width: 16)
            Text("\(Text(title).fontWeight(.semibold))  \(text)")
                .font(.system(size: 12))
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// "Learn more": when one would change the row, what it costs, its default; with developer
/// features on also the raw name, the source of the value and how the code reads it.
struct GuideDetail: View {
    let item: SettingItem
    let guide: SettingGuide?
    let developer: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let guide {
                line("lightbulb", "Change it when", guide.when)
                if !guide.tradeoff.isEmpty {
                    line("scalemass", "Trade-off", guide.tradeoff)
                }
            }
            line("arrow.uturn.backward.circle", item.forGame ? "All games" : "Default", defaultText)
            if developer {
                Rectangle().fill(Theme.hairline).frame(height: 1)
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                    technical("Name", item.info.name)
                    if item.info.id != item.info.name { technical("ID", item.info.id) }
                    technical("Kind", item.isEnv ? "Environment switch (user switch file)" : "Setting (qt-config.ini)")
                    technical("Value", effectiveText)
                    technical("Source", item.sourceText)
                    technical("Applies", item.applyText)
                    if !item.info.read.isEmpty { technical("Read", item.info.read) }
                    technical("Risk", item.info.risk)
                    technical("Subsystem", item.info.subsystem)
                }
                .textSelection(.enabled)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.insetRadius, style: .continuous).fill(Color.primary.opacity(0.05)))
    }

    private var defaultText: String {
        let value = item.label(of: item.defaultValue.isEmpty && item.isEnv ? nil : item.defaultValue)
        let text = item.info.defaultText
        return developer && !text.isEmpty && text != value ? "\(value) (\(text))" : value
    }

    private var effectiveText: String {
        guard let effective = item.effective else { return "-" }
        if item.isEnv && !effective.set { return "unset" }
        return item.label(of: effective.value)
    }

    private func line(_ symbol: String, _ title: String, _ text: String) -> some View {
        GuideLine(symbol: symbol, title: title, text: text)
    }

    private func technical(_ name: String, _ value: String) -> some View {
        GridRow {
            Text(name).font(.system(size: 11)).foregroundStyle(.secondary)
            Text(value).font(.system(size: 11, design: .monospaced)).fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct SettingMenu: View {
    let model: SettingsModel
    let item: SettingItem

    var body: some View {
        Button("Reset to Default") { model.reset(item) }
            .disabled(item.locked || !item.modified)
        if Shell.shared?.preferences.showDeveloperFeatures ?? false {
            Button("Copy Name") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(item.info.name, forType: .string)
            }
        }
    }
}

/// The value editor of a row (also used by the Developer Switches table).
struct SettingControl: View {
    let model: SettingsModel
    let item: SettingItem
    let gameRunning: Bool
    var width: CGFloat = 190

    var body: some View {
        switch item.control {
        case .toggle:
            Toggle("", isOn: Binding(get: { item.isOn }, set: { model.setOn(item, $0) }))
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
                .frame(width: width, alignment: .trailing)
                .accessibilityLabel(item.info.label)
                // One switch per row, never a reused one: a row that scrolls into a table must not
                // show the previous row's switch sliding to its own state.
                .id(item.id)
        case .picker:
            ValueMenu(options: pickerOptions.map { option in
                          // Listed values by their name in this view; "Default" and unknown ones as given.
                          (option.value, item.info.options.contains { $0.value == option.value }
                              ? item.label(of: option.value) : option.label)
                      },
                      selection: item.shown ?? "",
                      width: width, name: item.info.label) { model.set(item, $0.isEmpty ? nil : $0) }
        case .flags:
            FlagsMenu(model: model, item: item)
                .frame(width: width)
        case let .slider(range, step):
            HStack(spacing: 6) {
                Slider(value: Binding(get: { sliderValue(range) },
                                      set: { model.drafts[item.id] = format($0, step: step) }),
                       in: range) { editing in
                    if !editing { model.commitDraft(item) }
                }
                .accessibilityLabel(item.info.label)
                Text(model.drafts[item.id] ?? item.label(of: item.shown))
                    .font(.caption.monospacedDigit())
                    .frame(width: 40, alignment: .trailing)
            }
            .frame(width: width)
        case .text:
            TextField(item.defaultValue.isEmpty ? "unset" : item.defaultValue,
                      text: Binding(get: { model.drafts[item.id] ?? item.shown ?? "" },
                                    set: { model.drafts[item.id] = $0 }))
                .textFieldStyle(.roundedBorder)
                .onSubmit { model.commitDraft(item) }
                .frame(width: width)
                .accessibilityLabel(item.info.label)
                .help("Press Return to apply. Empty goes back to the default.")
        }
    }

    /// The row's options; env rows add "Default" (no user-file line), and a value outside the
    /// list is kept selectable.
    private var pickerOptions: [RegistryRow.Option] {
        var options = item.info.options
        if item.isEnv {
            let fallback = item.defaultValue.isEmpty ? "unset" : item.defaultValue
            options.insert(RegistryRow.Option(value: "", label: "Default (\(fallback))"), at: 0)
        }
        if let shown = item.shown, !options.contains(where: { $0.value == shown }) {
            options.append(RegistryRow.Option(value: shown, label: shown))
        }
        return options
    }

    private func sliderValue(_ range: ClosedRange<Double>) -> Double {
        let text = model.drafts[item.id] ?? item.shown ?? item.defaultValue
        return min(max(Double(text) ?? range.lowerBound, range.lowerBound), range.upperBound)
    }

    private func format(_ value: Double, step: Double) -> String {
        // No slider step (macOS draws a tick mark per step); the value is rounded instead.
        if item.info.setting?.integral ?? true { return String(Int(value.rounded())) }
        return String(format: "%f", (value / step).rounded() * step)
    }
}

/// Flags rows (env): a comma-separated subset of the choices.
struct FlagsMenu: View {
    let model: SettingsModel
    let item: SettingItem

    var body: some View {
        let selected = Set((item.shown ?? "").split(separator: ",").map(String.init))
        Menu(selected.isEmpty ? "None" : selected.sorted().joined(separator: ", ")) {
            ForEach(item.info.choices, id: \.self) { choice in
                Toggle(choice, isOn: Binding(get: { selected.contains(choice) }, set: { on in
                    var next = selected
                    if on { next.insert(choice) } else { next.remove(choice) }
                    let ordered = item.info.choices.filter(next.contains)
                    model.set(item, ordered.isEmpty ? nil : ordered.joined(separator: ","))
                }))
            }
        }
    }
}
