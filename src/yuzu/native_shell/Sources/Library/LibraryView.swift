// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Content of the Library window: setup screens, the empty library, the grid or list of games,
// the inspector and a status line.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

enum LibraryLayout {
    /// The Library view's coordinate space (cover frames for the launch stage).
    static let space = "library"
    /// Height the window's floating controls take at the top; content starts or scrolls under it.
    static let topBar: CGFloat = 52
    /// Narrowest Library without the inspector.
    static let minWidth: CGFloat = 640
}

struct LibraryView: View {

    let shell: Shell
    @Bindable var model: LibraryModel

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let games = model.visibleGames
        let welcome = model.welcomeStep
        let setup = welcome == nil ? model.setupTask(shell.setup.status) : nil
        let focus = welcome == nil && setup == nil && model.viewMode != .list
            ? model.focusGame(among: games, runningPath: shell.session.path) : nil
        let palette = focus.map { model.artwork.palette(for: $0) }
        let launching = model.launchingGame
        ZStack {
            // The window takes the focused game's colours; they cross-fade when the focus moves.
            ZStack {
                if let palette {
                    AmbientBackdrop(palette: palette, strength: model.viewMode == .showcase ? 1 : 0.55)
                        .id(palette)
                        .transition(.opacity)
                    // Where the player last stopped, over the game's own light (save history).
                    if let picture = focus?.lastPicture, !picture.isEmpty {
                        LastFrameBackdrop(path: picture, strength: model.viewMode == .showcase ? 1 : 0.55)
                            .id(picture)
                            .transition(.opacity)
                    }
                } else if welcome != nil || setup != nil {
                    // Setup screens stand on the app's own colours.
                    AmbientBackdrop(palette: .neutral, strength: 0.7)
                } else {
                    // No game in focus (list view, empty library): the app's own quiet light.
                    AmbientBackdrop(palette: .neutral, strength: 0.45)
                }
            }
            // The light follows the focus slowly, behind the content, so it never competes with it.
            .animation(reduceMotion ? Motion.fade : Motion.ambient, value: palette)
            .animation(reduceMotion ? Motion.fade : Motion.ambient, value: focus?.lastPicture)
            VStack(spacing: 0) {
                if let welcome {
                    WelcomeFlow(shell: shell, model: model, step: welcome)
                } else if let setup {
                    banners(focus).padding(.top, LibraryLayout.topBar)
                    SetupView(shell: shell, model: model, task: setup)
                } else {
                    banners(focus).padding(.top, hasBanner(focus) ? LibraryLayout.topBar : 0)
                    HStack(spacing: 0) {
                        content(games, focus: focus, palette: palette ?? .neutral)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .onDrop(of: [.fileURL], isTargeted: $model.windowDropTargeted) { providers in
                                FileDrop.urls(providers) { urls in shell.addGames(urls.map(\.path)) }
                                return true
                            }
                            .overlay {
                                if model.windowDropTargeted {
                                    DropHint()
                                }
                            }
                        // The inspector is a column of this window: the stage and the grid make
                        // room for it and take it back, in one movement.
                        if model.showInspector {
                            // Only a game the grid or list shows (search and filters apply).
                            InspectorView(shell: shell, model: model,
                                          game: games.first(where: { $0.id == model.selection })
                                              ?? (model.viewMode == .showcase ? focus : nil),
                                          top: hasBanner(focus) ? 0 : LibraryLayout.topBar)
                                .transition(.slide(from: .trailing))
                        }
                    }
                    .animation(reduceMotion ? Motion.fade : Motion.calm, value: model.showInspector)
                }
            }
            // A game starts: the Library steps back and its cover becomes the loading picture.
            // A game ends: it comes forward again the same way, with that game on stage.
            .opacity(launching == nil && !model.returning ? 1 : 0)
            .scaleEffect((launching == nil && !model.returning) || reduceMotion ? 1 : 0.97)
            .blur(radius: launching == nil || reduceMotion ? 0 : 7)
            .allowsHitTesting(launching == nil)
            .accessibilityHidden(launching != nil)
            // Leaving is quick: the shelf is gone before the window has grown far, so it is not
            // seen rearranging itself on the way. (Coming back keeps the stage's pace.)
            .animation(reduceMotion ? Motion.fade : (launching != nil ? .easeOut(duration: 0.16) : Motion.stage),
                       value: model.launching)
            if let launching {
                LaunchStage(model: model, game: launching)
                    .transition(.asymmetric(insertion: .identity, removal: .opacity))
            }
        }
        .animation(reduceMotion ? Motion.fade : Motion.stage, value: model.launching)
        // Coming back, the content rises; it is hidden for that at once (never seen leaving).
        .animation(model.returning ? nil : (reduceMotion ? Motion.fade : Motion.stage), value: model.returning)
        .coordinateSpace(.named(LibraryLayout.space))
        .overlay(alignment: .bottom) { MessageToast(state: shell.state) }
        .overlay(alignment: .bottomLeading) {
            // What the controller's buttons do here, once it is used here.
            if model.padShown, welcome == nil, setup == nil, launching == nil {
                PadHint(title: "", keys: [(.accept, "Play"), (.other, "Details"), (.top, "Favourite"),
                                          (.menu, "Settings")])
                    .fixedSize()
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(.regularMaterial))
                    .padding(16)
                    .transition(.opacity)
            }
        }
        .animation(Motion.quick, value: model.padShown)
        // The narrowest Library; with the inspector the window keeps its column's width on top
        // (LibraryWindowController.fitInspector, windowWillResize).
        .frame(minWidth: LibraryLayout.minWidth, minHeight: 400)
        // No title bar: the content owns the window up to its top edge.
        .ignoresSafeArea(.container, edges: .top)
        .tint(Theme.tint)
        .disabled(shell.state.busy && launching == nil)
    }

    private func hasBanner(_ focus: LibraryGame?) -> Bool {
        let onStage = model.viewMode == .showcase && focus != nil && focus?.path == shell.session.path
        return (shell.session.state.active && !onStage)
            || (!shell.setup.status.keys && model.games.contains(where: { $0.state == .needsKeys }))
    }

    @ViewBuilder
    private func banners(_ focus: LibraryGame?) -> some View {
        // Not while the running game is on stage itself (the hero says "Now playing").
        let onStage = model.viewMode == .showcase && focus != nil && focus?.path == shell.session.path
        if shell.session.state.active && !onStage {
            Banner(symbol: "gamecontroller.fill", tint: Theme.leaf,
                   text: "\(shell.session.title.isEmpty ? "A game" : shell.session.title) is running.") {
                Button("Show Game") { shell.game.bringToFront() }
                Button("Stop") { SessionBridge.stop() }
            }
        }
        if !shell.setup.status.keys && model.setupTask(shell.setup.status) == nil &&
            model.games.contains(where: { $0.state == .needsKeys }) {
            Banner(symbol: "key.fill", tint: Theme.amber,
                   text: "Keys are not installed, so some games cannot be read.") {
                Button("Install Keys…") { model.requestedSetup = .keys }
            }
        }
    }

    @ViewBuilder
    private func content(_ games: [LibraryGame], focus: LibraryGame?, palette: AmbientPalette) -> some View {
        // Under the window's floating controls, unless a banner already keeps that space.
        let top: CGFloat = hasBanner(focus) ? 0 : LibraryLayout.topBar
        if model.games.isEmpty {
            if !model.loaded || model.scanning {
                Placeholder(symbol: nil, title: "Looking for Games…",
                            text: "Your game folders and added games are being read.")
            } else {
                Placeholder(symbol: "rose", title: "Your Library is Empty",
                            text: "Drag games onto this window, or choose Add Games. Game files (.nup, .nsp, .xci, …), loose dumps and whole folders of games all work.") {
                    Button { shell.addGames() } label: { Label("Add Games…", systemImage: "plus") }
                        .buttonStyle(ProminentButtonStyle())
                }
            }
        } else if games.isEmpty {
            Placeholder(symbol: "magnifyingglass", title: "No Results",
                        text: model.searchText.isEmpty ? "No game matches the filter."
                                                       : "No game matches \u{201C}\(model.searchText)\u{201D}.") {
                Button(model.filtersActive ? "Show All Games" : "Clear Search") {
                    model.clearFilters()
                    model.searchText = ""
                }
                .buttonStyle(ProminentButtonStyle(compact: true))
            }
        } else if model.viewMode == .list {
            VStack(spacing: 0) {
                GridHeader(model: model, shown: games.count)
                    .padding(.horizontal, 20)
                    .padding(.top, 10)
                    .padding(.bottom, 8)
                GameTable(shell: shell, model: model, games: games)
            }
            .padding(.top, top)
        } else {
            GameGrid(shell: shell, model: model, games: games,
                     hero: model.viewMode == .showcase ? focus : nil, palette: palette, top: top)
        }
    }
}

// MARK: - Grid

private struct GameGrid: View {
    let shell: Shell
    let model: LibraryModel
    let games: [LibraryGame]
    /// Showcase: the game on stage above the grid.
    let hero: LibraryGame?
    let palette: AmbientPalette
    /// Space the window's floating controls take; the games scroll under it and dissolve.
    let top: CGFloat

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private let spacing: CGFloat = 26

    var body: some View {
        let still = reduceMotion
        GeometryReader { geometry in
            let tile = model.iconSize.points
            let padding: CGFloat = geometry.size.width < 860 ? 24 : 40
            let columns = max(1, Int((geometry.size.width - 2 * padding + spacing) / (tile + spacing)))
            ScrollViewReader { scroller in
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        if let hero {
                            HeroView(shell: shell, model: model, game: hero, palette: palette,
                                     compact: geometry.size.width < 860)
                                .id("hero")
                        }
                        GridHeader(model: model, shown: games.count)
                            .padding(.horizontal, padding)
                            .padding(.top, hero == nil ? 18 : 2)
                            .padding(.bottom, 14)
                        LazyVGrid(columns: Array(repeating: GridItem(.fixed(tile), spacing: spacing, alignment: .top),
                                                 count: columns),
                                  alignment: .leading, spacing: spacing) {
                            ForEach(games) { game in
                                GameTile(shell: shell, model: model, game: game, side: tile, reports: hero == nil)
                                    .id(game.id)
                                    // Covers come into the window softly instead of being cut by its edge.
                                    .scrollTransition(.interactive, axis: .vertical) { cover, phase in
                                        cover.opacity(phase.isIdentity || still ? 1 : 0.55)
                                            .scaleEffect(phase.isIdentity || still ? 1 : 0.965)
                                    }
                            }
                        }
                        .padding(.horizontal, padding)
                        .padding(.bottom, 36)
                        .frame(maxWidth: .infinity, alignment: .topLeading)
                        // A click between the covers deselects (not one on the hero).
                        .contentShape(Rectangle())
                        .onTapGesture { model.selection = nil }
                    }
                    .frame(maxWidth: .infinity, minHeight: geometry.size.height - top, alignment: .topLeading)
                }
                .contentMargins(.top, top, for: .scrollContent)
                .mask {
                    VStack(spacing: 0) {
                        LinearGradient(colors: [.black.opacity(0), .black], startPoint: UnitPoint(x: 0.5, y: 0.25),
                                       endPoint: .bottom)
                            .frame(height: top)
                        Color.black
                    }
                }
                .focusable()
                .focusEffectDisabled()
                .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow, .return]) { press in
                    // Not behind a starting game's picture.
                    model.launching == nil ? handle(press.key) : .ignored
                }
                // Typing a name jumps to the game (spaces and punctuation belong to a name that
                // has been started; a first space is left to the system).
                .onKeyPress(phases: [.down, .repeat]) { press in
                    guard model.launching == nil, press.modifiers.isEmpty || press.modifiers == .shift,
                          let character = press.characters.first, press.characters.count == 1,
                          character.isLetter || character.isNumber
                            || (model.typing && (character == " " || character.isPunctuation)) else { return .ignored }
                    if press.phase == .down { model.typeSelect(press.characters) }
                    return .handled
                }
                .onChange(of: columns, initial: true) { _, next in model.gridColumns = next }
                // Whatever moved the selection (keys, a controller, typing): it stays in view.
                // It moves there without animation while a game runs or with Reduce Motion.
                .onChange(of: model.selection) { _, next in
                    guard let next else { return }
                    let moving = !Motion.reduced && !shell.session.state.active
                    withAnimation(moving ? Motion.calm : nil) { scroller.scrollTo(next) }
                }
            }
        }
    }

    private func handle(_ key: KeyEquivalent) -> KeyPress.Result {
        if key == .return {
            // Return plays what is on stage: the selection if it is shown, else the showcase's focus.
            if let game = games.first(where: { $0.id == model.selection }) ?? hero {
                GameActions.play(shell, game)
                return .handled
            }
            return .ignored
        }
        guard !games.isEmpty else { return .ignored }
        switch key {
        case .leftArrow: model.moveSelection(dx: -1, dy: 0)
        case .rightArrow: model.moveSelection(dx: 1, dy: 0)
        case .upArrow: model.moveSelection(dx: 0, dy: -1)
        default: model.moveSelection(dx: 0, dy: 1)
        }
        return .handled
    }
}

/// "All Games  9" over the grid: what is listed, how many, and whether a scan still runs.
private struct GridHeader: View {
    let model: LibraryModel
    let shown: Int

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(title).font(.display(15))
            Text(count).font(.numeric(12, weight: .medium)).foregroundStyle(.secondary)
            if model.scanning {
                ProgressView().controlSize(.mini).padding(.leading, 2)
                Text("Scanning…").font(.system(size: 12)).foregroundStyle(.secondary)
            }
            Spacer()
            Text("Sorted by \(model.sortKey.label)").font(.system(size: 11.5)).foregroundStyle(.tertiary)
        }
    }

    private var title: String {
        if !model.searchText.trimmingCharacters(in: .whitespaces).isEmpty { return "Results" }
        if model.favoritesOnly && model.platformFilter.isEmpty && model.formatFilter.isEmpty { return "Favorites" }
        return model.filtersActive ? "Filtered" : "All Games"
    }

    private var count: String {
        let total = model.games.count
        return shown == total ? "\(total)" : "\(shown) of \(total)"
    }
}

// MARK: - Launch

/// The Library as a game's loading picture, from the moment its start is asked for until the
/// game window is there. The cover travels from where it was (the hero, a tile) to the middle;
/// the game's light comes up and the rest of the picture follows. Meanwhile the window itself
/// takes the place and size the game window will have (LibraryWindowController.standIn), and
/// the game window's loading view draws the same picture there, so the hand-over is neither a
/// cut nor a new window popping up. With Reduce Motion it is a cross-fade in place.
private struct LaunchStage: View {
    let model: LibraryModel
    let game: LibraryGame

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The stage cover's own place (known after its first layout).
    private let place = State<CGRect?>(initialValue: nil)
    private let arrived = State(initialValue: false)

    var body: some View {
        let palette = model.artwork.palette(for: game)
        let arrival = arrived.wrappedValue ? 1.0 : 0.0
        var offset = CGSize.zero
        var scale: CGFloat = reduceMotion ? 1 : 0.9
        if !arrived.wrappedValue, !reduceMotion, let place = place.wrappedValue, let source = model.coverFrames[game.id],
           place.width > 0 {
            offset = CGSize(width: source.midX - place.midX, height: source.midY - place.midY)
            scale = source.width / place.width
        }
        return ZStack {
            ZStack {
                Color.black
                AmbientBackdrop(palette: palette, strength: LoadingPicture.light)
            }
            .opacity(arrival)
            LoadingPicture(game: game, artwork: model.artwork, palette: palette, title: game.displayTitle,
                           coverOffset: arrived.wrappedValue ? .zero : offset,
                           coverScale: arrived.wrappedValue ? 1 : scale, arrival: arrival) { frame in
                guard place.wrappedValue == nil else { return }
                place.wrappedValue = frame
                model.launchCoverUp = true
                DispatchQueue.main.async {
                    withAnimation(Motion.stage) { arrived.wrappedValue = true }
                    // The picture is on screen: the game may start now.
                    model.launchShown?()
                }
            }
            .opacity(place.wrappedValue == nil ? 0 : 1)
            // Where the game window's own loading view will draw it (under its title bar).
            .padding(.top, model.launchTitleBar)
        }
        .environment(\.colorScheme, .dark)
        .foregroundStyle(.white)
        .ignoresSafeArea()
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Starting \(game.displayTitle)")
    }
}

// MARK: - List

private struct GameTable: View {
    let shell: Shell
    @Bindable var model: LibraryModel
    let games: [LibraryGame]

    var body: some View {
        Table(games, selection: $model.selection, sortOrder: sortOrder) {
            TableColumn("Title", value: \LibraryGame.displayTitle) { game in
                HStack(spacing: 8) {
                    GameArtwork(game: game, artwork: model.artwork, side: 28, badges: false)
                    VStack(alignment: .leading, spacing: 0) {
                        Text(game.displayTitle).font(.body).lineLimit(1)
                        if let id = game.idLabel {
                            Text(id).font(.caption.monospaced()).foregroundStyle(.secondary)
                        }
                        if !game.stateText.isEmpty {
                            Text(game.stateText).font(.caption).foregroundStyle(.orange)
                        }
                    }
                    if game.favorite {
                        Image(systemName: "star.fill").foregroundStyle(.yellow).font(.caption)
                    }
                }
                .help(game.statusReason)
                .onDrop(of: [.fileURL], isTargeted: nil) { providers in
                    FileDrop.urls(providers) { urls in GameActions.attach(shell, urls, to: game) }
                    return true
                }
            }
            .width(min: 180, ideal: 250)
            TableColumn("Platform") { game in Text(game.platformName) }
                .width(min: 60, ideal: 70)
            TableColumn("Format") { game in Text(game.format) }
                .width(min: 60, ideal: 80)
            TableColumn("Version") { game in Text(game.version) }
                .width(min: 44, ideal: 52)
            TableColumn("Size", value: \LibraryGame.size) { game in
                Text(game.size == 0 ? "–" : Format.bytes(game.size)).monospacedDigit()
            }
            .width(min: 60, ideal: 75)
            TableColumn("Time Played", value: \LibraryGame.playTime) { game in
                Text(game.playTime == 0 ? "–" : Format.playTime(game.playTime)).monospacedDigit()
            }
            .width(min: 70, ideal: 90)
            TableColumn("Last Played", value: \LibraryGame.lastPlayed) { game in
                Text(game.lastPlayed == 0 ? "–" : Format.lastPlayed(game.lastPlayed))
            }
            .width(min: 90, ideal: 120)
            TableColumn("Publisher", value: \LibraryGame.publisher) { game in Text(game.publisher) }
                .width(min: 80, ideal: 140)
        }
        .scrollContentBackground(.hidden)
        .contextMenu(forSelectionType: LibraryGame.ID.self) { ids in
            if let game = model.game(ids.first) {
                GameMenu(shell: shell, game: game)
            }
        } primaryAction: { ids in
            if let game = model.game(ids.first) {
                GameActions.play(shell, game)
            }
        }
    }

    /// The table's sort indicator is the model's sort key (the model sorts).
    private var sortOrder: Binding<[KeyPathComparator<LibraryGame>]> {
        Binding(
            get: {
                let order: SortOrder = model.sortAscending ? .forward : .reverse
                switch model.sortKey {
                case .title: return [KeyPathComparator(\LibraryGame.displayTitle, order: order)]
                case .lastPlayed: return [KeyPathComparator(\LibraryGame.lastPlayed, order: order)]
                case .playTime: return [KeyPathComparator(\LibraryGame.playTime, order: order)]
                case .size: return [KeyPathComparator(\LibraryGame.size, order: order)]
                case .publisher: return [KeyPathComparator(\LibraryGame.publisher, order: order)]
                }
            },
            set: { comparators in
                guard let first = comparators.first else { return }
                let keys: [PartialKeyPath<LibraryGame>: LibraryModel.SortKey] = [
                    \LibraryGame.displayTitle: .title, \LibraryGame.lastPlayed: .lastPlayed,
                    \LibraryGame.playTime: .playTime, \LibraryGame.size: .size,
                    \LibraryGame.publisher: .publisher,
                ]
                if let key = keys[first.keyPath] {
                    model.sortKey = key
                    model.sortAscending = first.order == .forward
                }
            })
    }
}

// MARK: - Pieces

private struct Placeholder<Actions: View>: View {
    /// An SF Symbol, "rose" for the brand mark, nil for a progress ring.
    let symbol: String?
    let title: String
    let text: String
    @ViewBuilder let actions: () -> Actions

    init(symbol: String?, title: String, text: String, @ViewBuilder actions: @escaping () -> Actions) {
        self.symbol = symbol
        self.title = title
        self.text = text
        self.actions = actions
    }

    var body: some View {
        VStack(spacing: 14) {
            if symbol == "rose" {
                RoseMark(size: 112).padding(.bottom, 6)
            } else if let symbol {
                Image(systemName: symbol).font(.system(size: 44, weight: .light)).foregroundStyle(.tertiary)
            } else {
                ProgressView().controlSize(.large)
            }
            Text(title).font(.display(24))
            Text(text)
                .font(.system(size: 14))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineSpacing(2)
                .frame(maxWidth: 440)
            actions().padding(.top, 10)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

extension Placeholder where Actions == EmptyView {
    init(symbol: String?, title: String, text: String) {
        self.init(symbol: symbol, title: title, text: text) { EmptyView() }
    }
}

private struct DropHint: View {
    var body: some View {
        RoundedRectangle(cornerRadius: 22, style: .continuous)
            .strokeBorder(Theme.accent, style: StrokeStyle(lineWidth: 2.5, dash: [10, 7]))
            .background(RoundedRectangle(cornerRadius: 22, style: .continuous).fill(.ultraThinMaterial))
            .overlay {
                VStack(spacing: 10) {
                    Image(systemName: "arrow.down.to.line.compact").font(.system(size: 34, weight: .medium))
                    Text("Drop to Add Games").font(.display(20))
                    Text("Files, loose dumps or whole folders").font(.callout).foregroundStyle(.secondary)
                }
                .foregroundStyle(Theme.accent)
            }
            .padding(14)
            .allowsHitTesting(false)
            .transition(.opacity)
    }
}

/// The app's last message (a game was added, a cache was cleared, a boot was refused) as a toast
/// at the bottom of the window; it leaves by itself.
private struct MessageToast: View {
    let state: ShellState

    var body: some View {
        ZStack {
            if !state.message.isEmpty {
                Text(state.message)
                    .font(.system(size: 12.5, weight: .medium))
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .frame(maxWidth: 560)
                    .fixedSize(horizontal: true, vertical: false)
                    .glassEffect(.regular, in: .capsule)
                    .padding(.bottom, 18)
                    .transition(.slide(from: .bottom))
                    .onTapGesture { state.message = "" }
                    .task(id: state.message) {
                        let shown = state.message
                        try? await Task.sleep(for: .seconds(shown.count > 80 ? 9 : 6))
                        if state.message == shown { state.message = "" }
                    }
                    .accessibilityAddTraits(.updatesFrequently)
            }
        }
        .animation(Motion.calm, value: state.message)
    }
}

struct Banner<Actions: View>: View {
    let symbol: String
    var tint: Color = .primary
    let text: String
    @ViewBuilder let actions: () -> Actions

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: symbol).foregroundStyle(tint)
            Text(text).font(.system(size: 13, weight: .medium))
            Spacer()
            actions().controlSize(.small)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).fill(tint.opacity(0.12)))
        .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).strokeBorder(tint.opacity(0.22), lineWidth: 0.5))
        .padding(.horizontal, 16)
        .padding(.top, 8)
    }
}
