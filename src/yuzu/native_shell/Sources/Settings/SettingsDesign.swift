// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Building blocks of the Settings window: the page a pane scrolls in, its header, sections as
// raised cards, and small labels. Panes are built from these instead of a system Form so every
// pane (registry rows, overview, overlays, help) shares one look.

import SwiftUI

/// The scrolling page of a pane: one column of sections, centred and capped in width.
struct SettingsPage<Content: View>: View {
    /// A row to bring into view (its registry or combined id), e.g. when Help points at it.
    var target: String?
    @ViewBuilder let content: () -> Content

    init(target: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.target = target
        self.content = content
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    content()
                }
                .padding(.horizontal, 28)
                .padding(.top, 8)
                .padding(.bottom, 32)
                .frame(maxWidth: 780, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .onAppear { if let target { proxy.scrollTo(target, anchor: .center) } }
            .onChange(of: target) { _, next in
                // With Reduce Motion the page is there at once.
                if let next { withAnimation(Motion.reduced ? nil : Motion.calm) { proxy.scrollTo(next, anchor: .center) } }
            }
        }
    }
}

/// A pane's title with one line that says what the pane is for.
struct PaneTitle: View {
    let title: String
    var subtitle = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.display(26))
            if !subtitle.isEmpty {
                Text(subtitle).font(.system(size: 13)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.top, 4)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

/// A group of rows on a raised card with hairlines between them.
struct SettingsSection<Content: View, Footer: View>: View {
    let title: String
    @ViewBuilder let content: () -> Content
    @ViewBuilder let footer: () -> Footer

    init(_ title: String = "", @ViewBuilder content: @escaping () -> Content,
         @ViewBuilder footer: @escaping () -> Footer) {
        self.title = title
        self.content = content
        self.footer = footer
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !title.isEmpty {
                Text(title.uppercased())
                    .font(.eyebrow)
                    .tracking(0.9)
                    .foregroundStyle(.secondary)
                    .padding(.leading, 16)
                    .accessibilityAddTraits(.isHeader)
            }
            VStack(alignment: .leading, spacing: 0) {
                Group(subviews: content()) { subviews in
                    ForEach(subviews) { subview in
                        subview
                            .padding(.horizontal, 16)
                            .padding(.vertical, 12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        if subview.id != subviews.last?.id {
                            Rectangle().fill(Theme.hairline).frame(height: 1).padding(.leading, 16)
                        }
                    }
                }
            }
            // A row that opens is revealed by the growing card, never drawn over what follows.
            .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous))
            .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                .fill(Color.primary.opacity(Theme.cardFill)))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                .strokeBorder(Theme.hairline, lineWidth: 1))
            footer()
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 16)
        }
    }
}

extension SettingsSection where Footer == EmptyView {
    init(_ title: String = "", @ViewBuilder content: @escaping () -> Content) {
        self.init(title, content: content) { EmptyView() }
    }
}

/// Status of something the app needs (keys, firmware): a coloured mark, a title and one line.
struct StatusMark: View {
    enum Level { case ok, attention, off }
    let level: Level

    var body: some View {
        Image(systemName: level == .ok ? "checkmark.circle.fill"
            : (level == .attention ? "exclamationmark.triangle.fill" : "circle.dashed"))
            .font(.system(size: 17))
            .foregroundStyle(level == .ok ? Theme.leaf : (level == .attention ? Theme.amber : Color.secondary))
            .frame(width: 22)
            .accessibilityLabel(level == .ok ? "Ready" : (level == .attention ? "Needs attention" : "Not set up"))
    }
}

/// What a setting is about ("Affects sharpness and speed"): one quiet line. It names the
/// qualities the setting trades, not a direction: which way a value moves them is said under
/// "Learn more", where there is room to say it truthfully for every value.
struct AffectsLine: View {
    let impacts: [Impact]

    var body: some View {
        let names = impacts.map { $0.kind.rawValue.lowercased() }
        let list = names.count > 1 ? names.dropLast().joined(separator: ", ") + " and " + names[names.count - 1]
                                   : names.first ?? ""
        Text("Affects " + list)
            .font(.system(size: 11))
            .foregroundStyle(.tertiary)
            .fixedSize()
    }
}

/// When a change takes effect, shown only when that is not at once.
struct ApplyChip: View {
    let apply: String
    var pending = false

    var body: some View {
        if apply != "immediately" {
            HStack(spacing: 3) {
                Image(systemName: apply == "next_game_start" ? "clock" : "arrow.clockwise")
                    .font(.system(size: 9, weight: .semibold))
                Text(apply == "next_game_start" ? "Next game start" : "After relaunch")
                    .font(.system(size: 10.5, weight: .medium))
            }
            .foregroundStyle(pending ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(.tertiary))
            .fixedSize()
            .help(apply == "next_game_start"
                ? "A change is saved now and used the next time a game starts."
                : "A change is saved now and used after MacGlantine is opened again.")
        }
    }
}
