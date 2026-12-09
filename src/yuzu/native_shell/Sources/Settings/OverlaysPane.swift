// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings > Overlays: what MacGlantine shows over a running game and where (the HUD of HUD.swift
// and the game bar's edge). A miniature game window shows the real pieces at their places as the
// choices change.

import SwiftUI

struct OverlaysPane: View {
    @Bindable var model: SettingsModel
    let session: SessionModel

    var body: some View {
        let hud = model.hudPreview
        // The preview stays in view while the choices under it scroll: every change is seen at
        // once. In a small window the preview shrinks; the list keeps its room.
        GeometryReader { geometry in
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 14) {
                    PaneHeader(model: model, session: session, title: SettingsPane.overlays.title,
                               subtitle: SettingsPane.overlays.subtitle, scope: false)
                    // About a third of the pane, between 120 and 300 points.
                    HUDMiniature(hud: hud, height: min(300, max(150, geometry.size.height * 0.34)))
                }
                .padding(.horizontal, 28)
                .padding(.top, 8)
                .padding(.bottom, 12)
                .frame(maxWidth: 780, alignment: .leading)
                .frame(maxWidth: .infinity)
                Rectangle().fill(Theme.hairline).frame(height: 1)
                choices(hud)
            }
        }
        .onAppear { model.hudPreview.loadSample() }
    }

    private func choices(_ hud: HUDModel) -> some View {
        SettingsPage(target: model.scrollTarget) {
            piece("Performance", form: "ui.hud_performance", position: "ui.hud_performance_position",
                  labels: ["Off", "FPS", "FPS + ms", "Detailed"], order: 10)
            piece("Shader activity", form: "ui.hud_shaders", position: "ui.hud_shaders_position",
                  labels: ["Off", "Dot", "Pill", "Detailed"], order: 20)
            SettingsSection("Notices") {
                if let item = model.item("ui.hud_notices") {
                    SettingRow(model: model, item: item, gameRunning: session.state.active)
                        .padSetting(model, item.id, order: 30, title: "Notices")
                }
                if let item = model.item("ui.hud_notices_position") {
                    PositionRow(model: model, item: item, enabled: hud.notices)
                        .padSetting(model, item.id, order: 31, title: "Notices: position", enabled: hud.notices)
                }
            }
            SettingsSection("Appearance") {
                if let item = model.item("ui.hud_size") {
                    ChoiceRow(model: model, item: item, title: "Size",
                              detail: "Size of everything shown over the game.", labels: ["Small", "Medium", "Large"])
                        .padSetting(model, item.id, order: 40, title: "Size")
                }
                if let item = model.item("ui.game_bar_position") {
                    ChoiceRow(model: model, item: item, title: "Game bar",
                              detail: "The edge the bar with the game controls appears at when the pointer moves.",
                              labels: ["Top", "Bottom"])
                        .padSetting(model, item.id, order: 41, title: "Game bar edge")
                }
            } footer: {
                Text("Whether the game bar appears at all, and whether it hides again, is in General > Game window.")
            }
        }
    }

    @ViewBuilder
    private func piece(_ title: String, form: String, position: String, labels: [String], order: Int) -> some View {
        SettingsSection(title) {
            if let item = model.item(form) {
                VStack(alignment: .leading, spacing: 10) {
                    ChoiceRow(model: model, item: item, title: "Show", detail: item.info.description, labels: labels)
                        .padSetting(model, form, order: order, title: "\(title): show")
                    if let guide = SettingsGuide.guide(form) {
                        GuideDetail(item: item, guide: guide, developer: false)
                    }
                }
            }
            if let item = model.item(position) {
                PositionRow(model: model, item: item, enabled: (model.item(form)?.shown ?? "0") != "0")
                    .padSetting(model, position, order: order + 1, title: "\(title): position",
                                enabled: (model.item(form)?.shown ?? "0") != "0")
            }
        }
    }
}

/// A row whose few values are all in view (segmented).
private struct ChoiceRow: View {
    let model: SettingsModel
    let item: SettingItem
    let title: String
    let detail: String
    let labels: [String]

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(title).font(.system(size: 13.5, weight: .medium))
                    if item.modified { Circle().fill(Theme.accent).frame(width: 6, height: 6) }
                }
                Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            Picker(title, selection: Binding(get: { item.shown ?? item.defaultValue },
                                             set: { model.set(item, $0) })) {
                ForEach(Array(labels.enumerated()), id: \.offset) { index, label in
                    Text(label).tag("\(index)")
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            .disabled(item.locked)
        }
    }
}

/// Where a piece sits: the eight anchors as a small picture of the screen.
private struct PositionRow: View {
    let model: SettingsModel
    let item: SettingItem
    let enabled: Bool

    var body: some View {
        let current = HUDAnchor(rawValue: Int(item.shown ?? item.defaultValue) ?? 0) ?? .topLeft
        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Position").font(.system(size: 13.5, weight: .medium))
                Text(current.label).font(.system(size: 12)).foregroundStyle(.secondary)
            }
            Spacer()
            AnchorPicker(selection: current) { model.set(item, "\($0.rawValue)") }
                .disabled(item.locked || !enabled)
                .opacity(enabled ? 1 : 0.4)
        }
    }
}

struct AnchorPicker: View {
    let selection: HUDAnchor
    let choose: (HUDAnchor) -> Void

    private static let grid: [[HUDAnchor?]] = [[.topLeft, .top, .topRight], [.left, nil, .right],
                                               [.bottomLeft, .bottom, .bottomRight]]

    var body: some View {
        VStack(spacing: 3) {
            ForEach(0..<3, id: \.self) { row in
                HStack(spacing: 3) {
                    ForEach(0..<3, id: \.self) { column in
                        if let anchor = Self.grid[row][column] {
                            Button { choose(anchor) } label: {
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(anchor == selection ? Theme.accent : Color.primary.opacity(0.12))
                                    .frame(width: 26, height: 16)
                            }
                            .buttonStyle(.plain)
                            .help(anchor.label)
                            .accessibilityLabel(anchor.label)
                            .accessibilityAddTraits(anchor == selection ? .isSelected : [])
                        } else {
                            Color.clear.frame(width: 26, height: 16)
                        }
                    }
                }
            }
        }
        .padding(5)
        .background(RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 1))
    }
}

/// A small game window with the HUD pieces where the settings put them. Pieces that share an
/// anchor stack away from the edge, as over the game.
private struct HUDMiniature: View {
    let hud: HUDModel
    var height: CGFloat = 300

    /// Smaller than life: the miniature stands for a much larger window, and its pieces shrink
    /// with it.
    private var shrink: CGFloat { max(0.5, 0.72 * min(1, height / 300)) }

    var body: some View {
        SamplePicture()
            .overlay {
                ZStack {
                    ForEach(HUDAnchor.allCases, id: \.rawValue) { anchor in
                        stack(at: anchor)
                            .scaleEffect(shrink, anchor: anchor.unit)
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: anchor.alignment)
                    }
                    // The game bar's edge.
                    Capsule().fill(.white.opacity(0.22))
                        .frame(width: 190, height: 5)
                        .frame(maxHeight: .infinity, alignment: hud.barAtBottom ? .bottom : .top)
                        .padding(.vertical, -6)
                }
                .padding(14)
            }
            .aspectRatio(16 / 9, contentMode: .fit)
            .frame(height: height)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 1))
            .shadow(color: .black.opacity(0.3), radius: 18, y: 8)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 4)
            .accessibilityElement()
            .accessibilityLabel("Preview of the overlays over a game")
    }

    /// The pieces at one anchor: performance nearest the edge, then shaders, then notices.
    @ViewBuilder
    private func stack(at anchor: HUDAnchor) -> some View {
        let performance = hud.performance != .off && hud.performanceAnchor == anchor
        let shaders = hud.shaders != .off && hud.shadersAnchor == anchor
        let notices = hud.notices && hud.noticesAnchor == anchor
        if performance || shaders || notices {
            let alignment: HorizontalAlignment = anchor.column < 0 ? .leading : (anchor.column > 0 ? .trailing : .center)
            VStack(alignment: alignment, spacing: 6) {
                if anchor.row >= 0 {
                    if performance { PerformanceHUD(hud: hud) }
                    if shaders { ShaderHUD(hud: hud) }
                    if notices { notice }
                } else {
                    if notices { notice }
                    if shaders { ShaderHUD(hud: hud) }
                    if performance { PerformanceHUD(hud: hud) }
                }
            }
        }
    }

    private var notice: some View {
        Text("Screenshot saved")
            .font(.system(size: 12 * hud.scale, weight: .medium))
            .foregroundStyle(.white)
            .padding(.horizontal, 11 * hud.scale)
            .padding(.vertical, 6.5 * hud.scale)
            .background(Capsule().fill(Theme.hudFill))
    }
}

/// A stand-in for a game's picture (dusk over hills), drawn in code: the ground of the overlay
/// preview.
struct SamplePicture: View {
    var body: some View {
        Canvas { context, size in
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .linearGradient(
                Gradient(colors: [Color(hex: 0x1D2B64), Color(hex: 0xC06C84), Color(hex: 0xF8B195)]),
                startPoint: .zero, endPoint: CGPoint(x: 0, y: size.height * 0.75)))
            let sun = size.height * 0.2
            context.fill(Path(ellipseIn: CGRect(x: size.width * 0.62, y: size.height * 0.36, width: sun, height: sun)),
                         with: .color(Color(hex: 0xFFE8B0)))
            for (i, tone) in [0x4B3F72, 0x352D5B, 0x1F1B3A].enumerated() {
                var hill = Path()
                let base = size.height * (0.62 + Double(i) * 0.1)
                hill.move(to: CGPoint(x: 0, y: size.height))
                hill.addLine(to: CGPoint(x: 0, y: base))
                for step in 0...40 {
                    let x = size.width * Double(step) / 40
                    let y = base + (sin(Double(step) * 0.45 + Double(i) * 1.7) * 0.047
                        + cos(Double(step) * 0.17 + Double(i)) * 0.03) * size.height
                    hill.addLine(to: CGPoint(x: x, y: y))
                }
                hill.addLine(to: CGPoint(x: size.width, y: size.height))
                context.fill(hill, with: .color(Color(hex: UInt32(tone))))
            }
        }
    }
}

extension HUDModel {
    /// Sample values for the overlay preview (the settings are the real ones).
    func loadSample() {
        refreshSettings()
        clearStats()
        for i in 0..<HUDModel.historyLength {
            let fps = 60 - (i % 13 == 7 ? 14 : Double(i % 3))
            stats(fps: fps, frameMs: 1000 / fps, speed: 100)
        }
        shaderShown = false
        shaders(building: 0)
        shaders(building: 18)
        shaders(building: 12)
        shaderShown = true
    }
}
