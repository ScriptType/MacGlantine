// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The Settings window (Cmd+,): one non-modal window, every change saves at once. The sidebar
// starts with Overview (what the app needs, the picture preset), then the panes people play with
// (Graphics, Audio, Input, Overlays), the console (System, Firmware, Profiles, Library & Data),
// the app (General, Shortcuts, Advanced) and Help; the hidden Developer group (Switches, Build
// Info) follows "Show features for developers". Rows come from the switch registry; each pane
// shows its standard rows and keeps the rest behind "Advanced".

import AppKit
import SwiftUI

@MainActor
final class SettingsWindowController: NSObject, NSWindowDelegate {
    private let window: NSWindow
    let model = SettingsModel()
    var nsWindow: NSWindow { window }

    init(shell: Shell) {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 980, height: 700),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        // The title stays for the Window menu and UI scripts; the window shows the pane's title.
        window.title = "Settings"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 820, height: 480)
        window.contentViewController = NSHostingController(rootView: SettingsRootView(
            shell: shell, model: model, session: shell.session, preferences: shell.preferences,
            setup: shell.setup))
        window.setContentSize(NSSize(width: 1000, height: 720))
        window.center()
        window.setFrameAutosaveName("GlantineSettings")
        window.delegate = self
    }

    func show(pane: SettingsPane? = nil) {
        if !window.isVisible {
            model.reload()
        }
        if let pane {
            model.search = ""
            model.pane = pane
        }
        // UI-script test runs never bring a window to the front.
        if AppBridge.quiet {
            QuietWindows.park(window)
            window.orderBack(nil)
        } else {
            window.makeKeyAndOrderFront(nil)
        }
    }

    func refresh() {
        if window.isVisible {
            model.refresh()
        }
    }

    func close() {
        window.performClose(nil)
    }

    /// The Input pane (with its controller test) is what the window shows now.
    var showsInput: Bool {
        window.isVisible && !window.isMiniaturized && model.pane == .input
            && model.search.trimmingCharacters(in: .whitespaces).isEmpty
    }

    func windowWillClose(_ notification: Notification) {
        model.padLeavesRows()
        // The window keeps its views when closed: the controller test stops here.
        DispatchQueue.main.async {
            MainActor.assumeIsolated { Shell.shared?.controllers.sync() }
        }
    }

    /// The controller's hint and ring go with the keyboard: they say what the buttons do here,
    /// now.
    func windowDidResignKey(_ notification: Notification) {
        model.padShown = false
        model.padLeavesRows()
    }

    /// The Settings window has the keyboard.
    var isKey: Bool { window.isKeyWindow }

    /// Preview tool: the window itself.
    var previewWindow: NSWindow { window }
}

struct SettingsRootView: View {
    let shell: Shell
    @Bindable var model: SettingsModel
    let session: SessionModel
    let preferences: Preferences
    let setup: SetupModel

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection
    @FocusState private var searching: Bool

    private var developer: Bool { preferences.showDeveloperFeatures }

    /// What the detail side shows (a pane, or the search results).
    private var page: String {
        model.search.trimmingCharacters(in: .whitespaces).isEmpty ? (model.pane ?? .overview).rawValue : "search"
    }

    var body: some View {
        HStack(spacing: 0) {
            sidebar
            Rectangle().fill(Theme.hairline).frame(width: 1).ignoresSafeArea()
            VStack(spacing: 0) {
                // A pane arrives from the side of the sidebar it lies on; the old one dissolves.
                ZStack {
                    detail
                        .id(page)
                        .transition(reduceMotion ? .opacity : .glide(y: CGFloat(model.paneStep) * 26))
                }
                .animation(reduceMotion ? Motion.fade : Motion.calm, value: page)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                if model.padShown {
                    SettingsPadHint(model: model, developer: developer)
                }
                PendingBar(model: model, session: session, state: shell.state)
                    .animation(reduceMotion ? Motion.fade : Motion.calm, value: model.pendingCount + model.relaunchCount)
            }
            .frame(minWidth: 580, maxWidth: .infinity, maxHeight: .infinity)
        }
        // The same ground as the Library: the canvas with one quiet light.
        .surface()
        .tint(Theme.tint)
        .onChange(of: session.state.active) { _, active in
            // Each game session starts with only the rows that apply now.
            if active { model.showAll = false }
            followRunningGame()
            model.refresh()
        }
        .onAppear { followRunningGame() }
        .onChange(of: developer) { _, on in
            if !on, let pane = model.pane, SettingsPane.developer.contains(pane) {
                model.pane = .advanced
            }
        }
    }

    /// While a game runs, Settings shows that game's console (what is on screen is what runs).
    private func followRunningGame() {
        model.follow(session.state.active ? shell.library.games.first { $0.path == session.path } : nil)
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 5) {
                Image(systemName: "magnifyingglass").font(.system(size: 12)).foregroundStyle(.secondary)
                TextField("Search settings", text: $model.search)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13))
                    .focused($searching)
                    // Edit > Find (Cmd-F) goes here while this window has the keyboard.
                    .onChange(of: model.searchFocus) { _, _ in searching = true }
                if !model.search.isEmpty {
                    Button { model.search = "" } label: { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.borderless)
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("Clear search")
                }
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Color.primary.opacity(0.07)))
            // Which console's games the settings are shown for. Most rows are the same setting
            // in both views; a few have a value or a meaning per console, or exist for one only.
            Picker("Settings for", selection: Binding(get: { model.console }, set: { model.chosenConsole = $0 })) {
                ForEach(GameConsole.allCases) { Text($0.name).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            // While a game runs the view is its console's.
            .disabled(model.runningConsole != nil)
            .help(model.runningConsole != nil
                ? "Shows the settings of the running game's console."
                : "Show the settings as they apply to this console's games. Most settings are shared; a few differ.")
            .accessibilityLabel("Console")
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(SettingsPane.groups.enumerated()), id: \.offset) { index, group in
                            if index > 0 {
                                Rectangle().fill(.clear).frame(height: 8)
                            }
                            ForEach(group) { pane in
                                SidebarRow(model: model, pane: pane, selection: selection).id(pane)
                            }
                        }
                        if developer {
                            Text("DEVELOPER")
                                .font(.eyebrow).tracking(0.9).foregroundStyle(.secondary)
                                .padding(.leading, 8).padding(.top, 14).padding(.bottom, 2)
                            ForEach(SettingsPane.developer) { pane in
                                SidebarRow(model: model, pane: pane, selection: selection).id(pane)
                            }
                        }
                    }
                    // The selection glides from row to row.
                    .animation(reduceMotion ? Motion.fade : Motion.quick, value: model.pane)
                }
                // A pane chosen with the keys or a controller stays in view in a short window.
                .onChange(of: model.pane) { _, pane in
                    if let pane { proxy.scrollTo(pane) }
                }
            }
            // The arrow keys walk the panes, as in a list.
            .focusable()
            .focusEffectDisabled()
            .onKeyPress(keys: [.upArrow, .downArrow]) { press in
                let panes = SettingsPane.standard + (developer ? SettingsPane.developer : [])
                guard let current = model.pane, let index = panes.firstIndex(of: current) else { return .ignored }
                let next = index + (press.key == .upArrow ? -1 : 1)
                guard panes.indices.contains(next) else { return .handled }
                model.search = ""
                model.pane = panes[next]
                return .handled
            }
            .accessibilityLabel("Settings panes")
        }
        .padding(.horizontal, 10)
        // Below the window buttons (the title bar is part of the content).
        .padding(.top, 12)
        .padding(.bottom, 10)
        .frame(width: 216)
        .background(Color.primary.opacity(0.03).ignoresSafeArea())
    }

    @ViewBuilder
    private var detail: some View {
        if !model.search.trimmingCharacters(in: .whitespaces).isEmpty {
            SearchResultsView(model: model, session: session, developer: developer)
        } else {
            switch model.pane ?? .overview {
            case .overview:
                OverviewPane(shell: shell, model: model, session: session, setup: setup)
            case .overlays:
                OverlaysPane(model: model, session: session)
            case .help:
                HelpPane(shell: shell, model: model, session: session)
            case .switches:
                SwitchesView(model: model, session: session)
            case .buildInfo:
                BuildInfoView(model: model)
            case let pane:
                PaneView(shell: shell, model: model, session: session, setup: setup, pane: pane)
            }
        }
    }
}

private struct SidebarRow: View {
    let model: SettingsModel
    let pane: SettingsPane
    let selection: Namespace.ID

    private let hover = State(initialValue: false)

    var body: some View {
        let selected = model.pane == pane && model.search.isEmpty
        Button {
            model.search = ""
            model.pane = pane
        } label: {
            HStack(spacing: 9) {
                GlyphTile(pane.symbol, side: 28, filled: selected)
                Text(pane.title).font(.system(size: 13, weight: selected ? .semibold : .regular))
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background {
                if selected, Motion.reduced {
                    RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Color.primary.opacity(0.11))
                } else if selected {
                    RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Color.primary.opacity(0.11))
                        .matchedGeometryEffect(id: "selection", in: selection)
                } else if hover.wrappedValue {
                    RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Color.primary.opacity(0.05))
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover.wrappedValue = $0 }
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// Title of a pane with the notes that hold for the whole window: values locked by the
/// environment, and what a running game means for changes.
struct PaneHeader: View {
    @Bindable var model: SettingsModel
    let session: SessionModel
    let title: String
    var subtitle = ""
    /// Search results list every match; the scope picker is for panes.
    var scope = true

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top) {
                PaneTitle(title: title, subtitle: subtitle)
                Spacer()
                if model.environmentCount > 0 {
                    Label("\(model.environmentCount) set outside the app", systemImage: "lock.fill")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Theme.amber)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(Theme.amber.opacity(0.13)))
                        .fixedSize()
                        .help("Environment variables win over these settings; such rows are shown locked.")
                        .padding(.top, 8)
                }
            }
            if session.state.active && scope {
                HStack(alignment: .center, spacing: 12) {
                    Image(systemName: "gamecontroller.fill").foregroundStyle(Theme.leaf)
                    Text("\(session.title.isEmpty ? "A game" : session.title) is running. Settings marked \u{201C}Next game start\u{201D} are saved now and used when it starts again.")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 8)
                    Picker("Show", selection: $model.showAll) {
                        Text("Adjustable now").tag(false)
                        Text("All").tag(true)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
                }
                .padding(12)
                .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Theme.leaf.opacity(0.09)))
            }
        }
    }
}

/// "N changes apply at the next game start [Restart Game]" / "M changes need a relaunch
/// [Relaunch MacGlantine]".
private struct PendingBar: View {
    let model: SettingsModel
    let session: SessionModel
    let state: ShellState

    /// Same rule as the Library and the menu: nothing while queued work runs or a game starts
    /// or stops (the bridge refuses it too).
    private var canAct: Bool {
        !state.busy && !AppBridge.modalActive && session.state.phase != .stopping
    }

    var body: some View {
        if model.pendingCount > 0 || model.relaunchCount > 0 {
            VStack(spacing: 8) {
                if model.pendingCount > 0 {
                    HStack {
                        Image(systemName: "clock").foregroundStyle(Theme.accent)
                        Text("\(count(model.pendingCount)) \(model.pendingCount == 1 ? "applies" : "apply") at the next game start.")
                        Spacer()
                        Button("Discard") { SettingsBridge.discardPending() }
                        if session.state.active {
                            Button("Restart Game") { SessionBridge.restart() }
                                .buttonStyle(ProminentButtonStyle(compact: true))
                                .disabled(!canAct)
                        }
                    }
                }
                if model.relaunchCount > 0 {
                    HStack {
                        Image(systemName: "arrow.clockwise").foregroundStyle(Theme.accent)
                        Text("\(count(model.relaunchCount)) \(model.relaunchCount == 1 ? "needs" : "need") MacGlantine to be opened again.")
                        Spacer()
                        Button("Relaunch MacGlantine") { AppBridge.relaunch() }
                            .buttonStyle(ProminentButtonStyle(compact: true))
                            .disabled(!canAct)
                    }
                }
            }
            .font(.system(size: 12.5))
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .background(.bar)
            .overlay(alignment: .top) { Rectangle().fill(Theme.hairline).frame(height: 1) }
        }
    }

    private func count(_ n: Int) -> String { n == 1 ? "1 change" : "\(n) changes" }
}

/// A registry pane: its own native sections, the standard rows by section, then "Advanced".
private struct PaneView: View {
    let shell: Shell
    @Bindable var model: SettingsModel
    let session: SessionModel
    let setup: SetupModel
    let pane: SettingsPane

    var body: some View {
        let running = session.state.active
        let visible = model.rows(for: pane, developer: false).filter {
            !running || model.showAll || $0.info.apply == "immediately"
        }
        let standard = visible.filter { $0.info.tier == "user" }
        let advanced = visible.filter { $0.info.tier == "advanced" }
        let expanded = model.expandedAdvanced.contains(pane)
        SettingsPage(target: model.scrollTarget) {
            PaneHeader(model: model, session: session, title: pane.title, subtitle: pane.subtitle)
            PaneExtras(shell: shell, model: model, session: session, setup: setup, pane: pane,
                       placement: .top)
            if pane == .graphics {
                SettingsSection("Frame rate") { FrameRateRow(session: session) }
            }
            let combined = SettingsGuide.combined(for: pane, on: model.console).filter { setting in
                setting.members.contains { model.item($0) != nil }
                    && (!running || model.showAll || setting.members.contains { model.item($0)?.info.apply == "immediately" })
            }
            let named = SettingsModel.sections(of: standard)
            ForEach(named, id: \.0) { section, rows in
                SettingsSection(section.isEmpty ? pane.title : section) {
                    ForEach(combined.filter { $0.section == section }) {
                        CombinedRow(model: model, combined: $0, gameRunning: running).id($0.id)
                    }
                    ForEach(rows) { SettingRow(model: model, item: $0, gameRunning: running).id($0.id) }
                }
            }
            // A combined setting whose section has no standard row of its own.
            ForEach(combined.filter { setting in !named.contains { $0.0 == setting.section } }) { setting in
                SettingsSection(setting.section) {
                    CombinedRow(model: model, combined: setting, gameRunning: running).id(setting.id)
                }
            }
            PaneExtras(shell: shell, model: model, session: session, setup: setup, pane: pane,
                       placement: .bottom)
            if !advanced.isEmpty {
                AdvancedHeader(count: advanced.count, expanded: expanded) {
                    if expanded { model.expandedAdvanced.remove(pane) } else { model.expandedAdvanced.insert(pane) }
                }
                if expanded {
                    ForEach(SettingsModel.sections(of: advanced), id: \.0) { section, rows in
                        SettingsSection(section.isEmpty ? "More" : section) {
                            ForEach(rows) { SettingRow(model: model, item: $0, gameRunning: running).id($0.id) }
                        }
                    }
                }
            }
            if running && !model.showAll {
                Text("Settings that apply at the next game start or after a relaunch are hidden while the game runs. Choose \u{201C}All\u{201D} to change them; they are saved and wait.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 16)
            }
        }
    }
}

/// While a controller is used in Settings: where it is and what its buttons do there, in one
/// line above the window's lower edge.
private struct SettingsPadHint: View {
    let model: SettingsModel
    let developer: Bool

    var body: some View {
        let rows = model.padRows(developer: developer)
        let row = model.padRow.flatMap { id in rows.first { $0.id == id } }
        Group {
            if model.padIsTried {
                PadHint(title: "Input: the other buttons show in the test",
                        keys: [(.rows, "Pane"), (.sides, "Customize Buttons"), (.menu, "Close")])
            } else if let row {
                PadHint(title: row.info.label,
                        keys: [(.rows, "Row"), (.sides, "Change"), (.back, "Panes"), (.menu, "Close")])
            } else if let action = model.padAction {
                PadHint(title: action.title,
                        keys: [(.rows, "Row")] + (action.change == nil ? [(.accept, "Press")] : [(.sides, "Change")])
                            + [(.back, "Panes"), (.menu, "Close")])
            } else {
                PadHint(title: (model.pane ?? .overview).title,
                        keys: [(.rows, "Pane")] + (model.padIDs(rows).isEmpty ? [] : [(.accept, "Open")])
                            + (model.runningConsole == nil
                                ? [(.other, model.console == .switch2 ? "Switch 1" : "Switch 2")] : [])
                            + [(.back, "Close")])
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 8)
        .background(.bar)
        .overlay(alignment: .top) { Rectangle().fill(Theme.hairline).frame(height: 1) }
    }
}

/// The door to a pane's expert rows: closed by default, and it says why.
struct AdvancedHeader: View {
    let count: Int
    let expanded: Bool
    let toggle: () -> Void

    var body: some View {
        Button(action: toggle) {
            HStack(spacing: 10) {
                Image(systemName: "wrench.adjustable").font(.system(size: 14)).foregroundStyle(.secondary)
                    .frame(width: 22)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Advanced").font(.system(size: 13.5, weight: .semibold))
                    Text("\(count) settings for special cases. The defaults are right for almost every game.")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.down").font(.system(size: 11, weight: .bold)).foregroundStyle(.secondary)
                    .rotationEffect(.degrees(expanded ? 180 : 0))
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(Color.primary.opacity(0.045)))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Advanced, \(count) settings")
        .accessibilityValue(expanded ? "expanded" : "collapsed")
    }
}

/// Graphics > Frame rate: "Original" (the default, always available) or "Uncapped
/// (measuring)" for this game session only.
struct FrameRateRow: View {
    let session: SessionModel

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text("Frame rate").font(.system(size: 13.5, weight: .medium))
                    if session.state.uncapped {
                        Circle().fill(Theme.accent).frame(width: 6, height: 6)
                    }
                }
                Text(session.state.active
                     ? "Original runs the game at its own frame rate. Uncapped removes the limit to measure headroom, until the game stops."
                     : "Original is the pace each game sets itself. Uncapped (for measuring) can be chosen while a game runs and lasts until it stops.")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            if session.state.active || session.state.uncapped {
                ValueMenu(options: [("original", "Original"), ("uncapped", "Uncapped (measuring)")],
                          selection: session.state.uncapped ? "uncapped" : "original", width: 210,
                          name: "Frame rate") { SessionBridge.setUncapped($0 == "uncapped") }
            } else {
                FixedValue(text: "Original", name: "Frame rate")
            }
        }
    }
}

private struct SearchResultsView: View {
    let model: SettingsModel
    let session: SessionModel
    let developer: Bool

    var body: some View {
        let groups = model.searchResults(developer: developer)
        SettingsPage(target: model.scrollTarget) {
            PaneHeader(model: model, session: session, title: "Search",
                       subtitle: groups.isEmpty ? "" : "Settings that match \u{201C}\(model.search)\u{201D}.", scope: false)
            if groups.isEmpty && model.combinedResults().isEmpty
                && model.searchResultsElsewhere(developer: developer) == 0 {
                VStack(spacing: 8) {
                    Image(systemName: "magnifyingglass").font(.system(size: 30, weight: .light)).foregroundStyle(.tertiary)
                    Text("No setting matches \u{201C}\(model.search)\u{201D}.").foregroundStyle(.secondary)
                    Button("Describe the problem instead") {
                        model.search = ""
                        model.pane = .help
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(Theme.accent)
                }
                .frame(maxWidth: .infinity)
                .padding(.top, 40)
            }
            let combined = model.combinedResults()
            if !combined.isEmpty {
                SettingsSection("For all games") {
                    ForEach(combined) { CombinedRow(model: model, combined: $0, gameRunning: session.state.active) }
                }
            }
            ForEach(groups, id: \.0) { pane, rows in
                SettingsSection(pane.title) {
                    ForEach(rows) {
                        SettingRow(model: model, item: $0, gameRunning: session.state.active).id($0.id)
                    }
                }
            }
            let elsewhere = model.searchResultsElsewhere(developer: developer)
            if elsewhere > 0 {
                let other: GameConsole = model.console == .switch2 ? .switch1 : .switch2
                Button("\(elsewhere) more in the \(other.name) settings") { model.chosenConsole = other }
                    .disabled(model.runningConsole != nil)
                    .buttonStyle(.plain)
                    .foregroundStyle(Theme.accent)
                    .font(.system(size: 12.5, weight: .medium))
                    .frame(maxWidth: .infinity)
            }
        }
    }
}
