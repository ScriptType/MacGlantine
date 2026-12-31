// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The HUD over a running game: performance, shader activity and notices. Each piece has a form
// (off, minimal, detailed) and a position, set in Settings > Overlays (ui.hud_* rows) or Quick
// Settings.
//
// Performance rules: a piece is a small child panel that exists only
// while it has something to show; it is a flat fill, never live glass; it has no timer of its
// own. Performance values arrive with the app's existing 500 ms stats tick (eg_shell_stats, sent
// only while the piece is on), shader counts when they change. Nothing here runs per game frame.

import AppKit
import Observation
import SwiftUI

/// Where a HUD piece sits over the game (Settings::HudPosition).
enum HUDAnchor: Int, CaseIterable {
    case topLeft, top, topRight, left, right, bottomLeft, bottom, bottomRight

    var label: String {
        ["Top left", "Top", "Top right", "Left", "Right", "Bottom left", "Bottom", "Bottom right"][rawValue]
    }

    /// -1 leading, 0 centre, 1 trailing.
    var column: Int {
        switch self {
        case .topLeft, .left, .bottomLeft: -1
        case .top, .bottom: 0
        default: 1
        }
    }

    /// 1 top, 0 middle, -1 bottom.
    var row: Int {
        switch self {
        case .topLeft, .top, .topRight: 1
        case .left, .right: 0
        default: -1
        }
    }

    var unit: UnitPoint {
        [.topLeading, .top, .topTrailing, .leading, .trailing, .bottomLeading, .bottom, .bottomTrailing][rawValue]
    }

    var alignment: Alignment {
        [.topLeading, .top, .topTrailing, .leading, .trailing, .bottomLeading, .bottom, .bottomTrailing][rawValue]
    }
}

@MainActor @Observable
final class HUDModel {
    enum Performance: Int { case off, fps, fpsFrameTime, detailed }
    enum Shaders: Int { case off, dot, pill, detailed }

    static let performanceId = "ui.hud_performance"
    static let shadersId = "ui.hud_shaders"
    static let ids = [performanceId, "ui.hud_performance_position", shadersId, "ui.hud_shaders_position",
                      "ui.hud_notices", "ui.hud_notices_position", "ui.hud_size", "ui.game_bar_position"]

    // Settings
    private(set) var performance = Performance.off
    private(set) var performanceAnchor = HUDAnchor.topLeft
    private(set) var shaders = Shaders.pill
    private(set) var shadersAnchor = HUDAnchor.bottomRight
    private(set) var notices = true
    private(set) var noticesAnchor = HUDAnchor.bottom
    /// 0 small, 1 medium, 2 large.
    private(set) var size = 1
    private(set) var barAtBottom = false

    var scale: CGFloat { [0.85, 1, 1.22][min(max(size, 0), 2)] }

    // Live values
    private(set) var fps = 0.0
    /// nil: no frame finished in the interval (after a stall).
    private(set) var frameMs: Double?
    /// Emulation speed in percent; nil when the app has no measure of it (multicore).
    private(set) var speed: Double?
    /// Frame rates of the last ticks, oldest first (one per 500 ms).
    private(set) var history: [Double] = []
    /// A stats tick arrived since the game started running.
    private(set) var hasStats = false
    static let historyLength = 40

    private(set) var shaderCount = 0
    /// Most shaders building at once since this burst began.
    private(set) var shaderPeak = 0
    /// The shader piece is up (it stays a moment after the last shader).
    var shaderShown = false

    func refreshSettings() {
        let values = SettingsBridge.query(Self.ids)
        func number(_ id: String) -> Int { Int(values[id]?.value ?? "") ?? 0 }
        performance = Performance(rawValue: number(Self.performanceId)) ?? .off
        performanceAnchor = HUDAnchor(rawValue: number("ui.hud_performance_position")) ?? .topLeft
        shaders = values[Self.shadersId].flatMap { Shaders(rawValue: Int($0.value) ?? 2) } ?? .pill
        shadersAnchor = values["ui.hud_shaders_position"].flatMap { HUDAnchor(rawValue: Int($0.value) ?? 7) } ?? .bottomRight
        notices = values["ui.hud_notices"].map { $0.value == "true" } ?? true
        noticesAnchor = values["ui.hud_notices_position"].flatMap { HUDAnchor(rawValue: Int($0.value) ?? 6) } ?? .bottom
        size = values["ui.hud_size"].flatMap { Int($0.value) } ?? 1
        barAtBottom = number("ui.game_bar_position") == 1
        if performance == .off {
            clearStats()
        }
    }

    func stats(fps: Double, frameMs: Double, speed: Double) {
        self.fps = fps.isFinite ? fps : 0
        self.frameMs = frameMs.isFinite ? frameMs : nil
        self.speed = speed.isFinite && speed > 0 ? speed : nil
        history.append(fps)
        if history.count > Self.historyLength {
            history.removeFirst(history.count - Self.historyLength)
        }
        if !hasStats { hasStats = true }
    }

    func clearStats() {
        if hasStats { hasStats = false }
        if !history.isEmpty { history.removeAll() }
    }

    func shaders(building count: Int) {
        if count > 0 && shaderCount == 0 && !shaderShown {
            shaderPeak = 0
        }
        shaderCount = count
        shaderPeak = max(shaderPeak, count)
    }

    /// A new game session: nothing of the last one is left.
    func resetSession() {
        clearStats()
        shaderShown = false
        shaderCount = 0
        shaderPeak = 0
    }

    /// The next performance form (Shift-Cmd-P): off, frame rate, with frame time, detailed.
    func cyclePerformance() {
        SettingsBridge.change(Self.performanceId, "\((performance.rawValue + 1) % 4)")
    }
}

// MARK: - Pieces

/// The flat ground of a HUD piece.
private struct HUDGround<Content: View>: View {
    let scale: CGFloat
    var radius: CGFloat = 12
    @ViewBuilder let content: () -> Content

    var body: some View {
        content()
            .foregroundStyle(.white)
            .padding(.horizontal, 11 * scale)
            .padding(.vertical, 6.5 * scale)
            .background(RoundedRectangle(cornerRadius: radius * scale, style: .continuous).fill(Theme.hudFill))
            .overlay(RoundedRectangle(cornerRadius: radius * scale, style: .continuous)
                .strokeBorder(.white.opacity(0.1), lineWidth: 0.5))
            .environment(\.colorScheme, .dark)
            .fixedSize()
    }
}

/// Frame rate; with frame time; or with speed and the last 20 seconds as bars.
struct PerformanceHUD: View {
    let hud: HUDModel

    var body: some View {
        let s = hud.scale
        // Slower than the game asks for (where the app measures that): the number turns amber.
        let tint: Color = (hud.speed ?? 100) < 92 ? Theme.amber : .white
        HUDGround(scale: s) {
            switch hud.performance {
            case .off:
                EmptyView()
            case .fps:
                rate(s, tint)
            case .fpsFrameTime:
                HStack(alignment: .firstTextBaseline, spacing: 9 * s) {
                    rate(s, tint)
                    value(frameText, "ms", s, width: 34)
                }
            case .detailed:
                VStack(alignment: .leading, spacing: 5 * s) {
                    HStack(alignment: .firstTextBaseline, spacing: 9 * s) {
                        rate(s, tint)
                        value(frameText, "ms", s, width: 34)
                        if let speed = hud.speed {
                            value(String(format: "%.0f", speed), "%", s, width: 28)
                        }
                    }
                    .fixedSize()
                    HistoryStrip(samples: hud.history, tint: tint)
                        .frame(height: 20 * s)
                }
            }
        }
        .accessibilityElement()
        .accessibilityLabel("Performance")
        .accessibilityValue("\(Int(hud.fps.rounded())) frames per second")
    }

    private var frameText: String {
        hud.frameMs.map { String(format: "%.1f", $0) } ?? "\u{2013}"
    }

    private func rate(_ s: CGFloat, _ tint: Color) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 3 * s) {
            Text("\(Int(hud.fps.rounded()))")
                .font(.numeric(15 * s, weight: .bold))
                .foregroundStyle(tint)
                .frame(minWidth: 26 * s, alignment: .trailing)
            Text("FPS").font(.system(size: 9 * s, weight: .bold)).foregroundStyle(.white.opacity(0.6))
                .fixedSize()
        }
    }

    private func value(_ text: String, _ unit: String, _ s: CGFloat, width: CGFloat) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 2.5 * s) {
            Text(text).font(.numeric(12.5 * s, weight: .medium)).frame(minWidth: width * s, alignment: .trailing)
            Text(unit).font(.system(size: 9 * s, weight: .semibold)).foregroundStyle(.white.opacity(0.6))
                .fixedSize()
        }
    }
}

/// The last frame rates as bars (one per 500 ms tick), drawn when a tick arrives.
private struct HistoryStrip: View {
    let samples: [Double]
    let tint: Color

    var body: some View {
        Canvas { context, size in
            let slots = HUDModel.historyLength
            let step = size.width / CGFloat(slots)
            let top = max(60, samples.max() ?? 60)
            for (i, sample) in samples.enumerated() {
                let height = max(1, size.height * CGFloat(sample / top))
                let x = CGFloat(slots - samples.count + i) * step
                let bar = CGRect(x: x, y: size.height - height, width: max(1, step - 1), height: height)
                context.fill(Path(roundedRect: bar, cornerRadius: 0.75),
                             with: .color(tint.opacity(i == samples.count - 1 ? 0.95 : 0.5)))
            }
        }
    }
}

/// Shader activity: a dot, a pill with the count, or the pill with the burst's figures.
struct ShaderHUD: View {
    let hud: HUDModel

    var body: some View {
        let s = hud.scale
        switch hud.shaders {
        case .off:
            EmptyView()
        case .dot:
            glyph(s)
                .padding(6 * s)
                .background(Circle().fill(Theme.hudFill))
                .overlay(Circle().strokeBorder(.white.opacity(0.1), lineWidth: 0.5))
                .fixedSize()
                .help(hud.shaderCount > 0 ? "Building shaders" : "Shaders ready")
        case .pill:
            HUDGround(scale: s, radius: 15) { line(s) }
        case .detailed:
            HUDGround(scale: s) {
                VStack(alignment: .leading, spacing: 3 * s) {
                    line(s)
                    Text("Up to \(hud.shaderPeak) at once")
                        .font(.numeric(10.5 * s, weight: .regular))
                        .foregroundStyle(.white.opacity(0.62))
                        .frame(minWidth: 130 * s, alignment: .leading)
                }
            }
        }
    }

    /// The rose while shaders are built; a tick when the last one is done (the piece then stays
    /// a moment and leaves). One change, no animation: this sits over the running game.
    @ViewBuilder
    private func glyph(_ s: CGFloat) -> some View {
        if hud.shaderCount > 0 {
            ZStack {
                CommandRoseLine()
                    .stroke(Theme.accent, style: StrokeStyle(lineWidth: 1.2 * s, lineCap: .round, lineJoin: .round))
                CommandRoseSeed().fill(Theme.accent)
            }
            .frame(width: 15 * s, height: 15 * s)
        } else {
            Image(systemName: "checkmark")
                .font(.system(size: 10 * s, weight: .bold))
                .foregroundStyle(Theme.leaf)
                .frame(width: 14 * s, height: 14 * s)
        }
    }

    private func line(_ s: CGFloat) -> some View {
        HStack(spacing: 7 * s) {
            glyph(s)
            Text(hud.shaderCount > 0 ? "Building shaders" : "Shaders ready")
                .font(.system(size: 12 * s, weight: .medium))
            if hud.shaderCount > 0 {
                Text("\(hud.shaderCount)")
                    .font(.numeric(12 * s, weight: .bold))
                    .frame(minWidth: 20 * s, alignment: .trailing)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

/// Transient notices: screenshot saved (a click shows it), controller connected, game bar hint.
struct NoticeView: View {
    let state: GameState
    let hud: HUDModel
    var hintOnly = false

    var body: some View {
        let s = hud.scale
        VStack(alignment: hud.noticesAnchor.column < 0 ? .leading : (hud.noticesAnchor.column > 0 ? .trailing : .center),
               spacing: 6) {
            ForEach(state.notices.filter { ($0.kind == .gameBarHint) == hintOnly }) { notice in
                let pill = HUDGround(scale: s, radius: 15) {
                    HStack(spacing: 8 * s) {
                        HStack(spacing: 4 * s) {
                            Image(systemName: notice.symbol)
                            if let second = notice.secondSymbol {
                                Image(systemName: second)
                            }
                        }
                        .font(.system(size: 11.5 * s, weight: .semibold))
                        .foregroundStyle(Theme.accent)
                        .accessibilityHidden(true)
                        Text(notice.text).font(.system(size: 12 * s, weight: .medium)).lineLimit(1)
                    }
                }
                if notice.path.isEmpty {
                    pill
                } else {
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: notice.path)])
                    } label: { pill }
                    .buttonStyle(.plain)
                    .help(notice.path)
                }
            }
        }
        .fixedSize()
    }
}
