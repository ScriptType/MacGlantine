// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Chrome over the game window (game bar, Quick Settings, loading view, pause, notices, guest
// error banner): each piece is a borderless, non-activating child panel of the game window with
// SwiftUI content. Performance rule: a hidden piece does not exist. hide() removes the panel from
// its parent, orders it out, closes and releases it, so the window server has nothing left to
// composite over the game; nothing is merely made transparent.

import AppKit
import SwiftUI

/// SwiftUI host that takes the first click even though its panel never becomes key (the game
/// window keeps the keyboard).
final class FirstMouseHostingView<Content: View>: NSHostingView<Content> {
    /// The content's own size is not the one it had at the last layout (a line came or went).
    var sizeChanged: (() -> Void)?
    private var known = NSSize.zero

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func layout() {
        super.layout()
        // (Pieces that fill the game area have no one to tell: nothing is measured for them.)
        guard sizeChanged != nil else { return }
        let size = intrinsicContentSize
        guard size.width > 0, size.height > 0,
              abs(size.width - known.width) > 0.5 || abs(size.height - known.height) > 0.5 else { return }
        known = size
        sizeChanged?()
    }
}

@MainActor
final class OverlayPanel {
    enum Placement: Equatable {
        /// Centred at the top of the game area (game bar, guest error banner).
        case top
        /// Top right, below the bar (Quick Settings).
        case topTrailing
        /// The whole game area (loading, pause).
        case fill
        /// Centred at the bottom (the game bar when it is set to the bottom).
        case bottom
        /// Bottom right, above the bar (Quick Settings with the bar at the bottom).
        case bottomTrailing
        /// A HUD piece at one of the eight anchors.
        case corner(HUDAnchor)
        /// The middle of the game area (the bar's question).
        case center
    }

    let name: String
    var placement: Placement
    /// HUD pieces that share an anchor stack away from the edge by this much.
    var stackOffset: CGFloat = 0
    /// Clicks go through to the game (HUD pieces that only show values).
    let passThrough: Bool
    /// Glass (macOS 26 NSGlassEffectView) behind the content; fill overlays draw their own.
    let glass: Bool
    private(set) var panel: NSPanel?
    /// The content outgrew (or no longer fills) the panel it was placed with: whoever owns the
    /// panels places them again. Without it a piece that gains a line is cut off by its panel
    /// until something else happens to place it.
    var contentResized: (@MainActor () -> Void)?
    private var host: NSView?
    private var fittingSize: () -> NSSize = { .zero }

    /// Height the game bar's row keeps free next to it (the bar and the gap under it).
    static let barRow: CGFloat = 66
    /// Quick Settings: how far it stays from the bar's edge of the window.
    var barClearance: CGFloat = OverlayPanel.barRow

    /// Corner radius of the glass (the bar and the pills are capsules).
    let cornerRadius: CGFloat

    init(_ name: String, placement: Placement, glass: Bool, cornerRadius: CGFloat = 20,
         passThrough: Bool = false) {
        self.name = name
        self.placement = placement
        self.glass = glass
        self.cornerRadius = cornerRadius
        self.passThrough = passThrough
    }

    /// Unwatched script runs only: a run somebody watches shows the real glass.
    static let flatForCapture = AppBridge.quiet

    var isShown: Bool { panel != nil }
    var windowNumber: Int { panel?.windowNumber ?? 0 }
    var frame: NSRect { panel?.frame ?? .zero }

    func show<Content: View>(over parent: NSWindow, _ content: Content) {
        guard panel == nil else { return }
        let view = FirstMouseHostingView(rootView: content)
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 100, height: 100),
                            styleMask: [.borderless, .nonactivatingPanel], backing: .buffered,
                            defer: true)
        panel.isReleasedWhenClosed = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = glass
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.ignoresMouseEvents = passThrough
        // Child windows follow the game window, also into its full-screen Space.
        panel.collectionBehavior = [.fullScreenAuxiliary]
        if glass && Self.flatForCapture {
            // Unwatched UI-script runs: window-only screenshots of off-Space panels have no
            // backdrop for glass to sample, so the chrome gets a flat dark stand-in there. (The
            // stand-in does not grow with its content by itself: contentResized places it.)
            let flat = NSView()
            flat.wantsLayer = true
            flat.layer?.backgroundColor = NSColor(white: 0.12, alpha: 0.92).cgColor
            flat.layer?.cornerRadius = cornerRadius
            view.translatesAutoresizingMaskIntoConstraints = true
            view.autoresizingMask = [.width, .height]
            flat.addSubview(view)
            panel.contentView = flat
            panel.appearance = NSAppearance(named: .darkAqua)
        } else if glass {
            let effect = NSGlassEffectView()
            effect.cornerRadius = cornerRadius
            effect.contentView = view
            panel.contentView = effect
        } else {
            panel.contentView = view
        }
        fittingSize = { [weak view] in view?.fittingSize ?? .zero }
        if placement != .fill {
            view.sizeChanged = { [weak self] in
                // After the layout pass that found it. Also when the panel has the new size
                // already (glass grows by itself, from its top edge): a piece anchored at the
                // bottom has moved then, and pieces placed against this one have to follow.
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.panel != nil else { return }
                        self.contentResized?()
                    }
                }
            }
        }
        self.host = view
        self.panel = panel
        place(over: parent)
        parent.addChildWindow(panel, ordered: .above)
        Log.write("overlay \(name) shown (\(NSStringFromRect(panel.frame)))")
    }

    func hide() {
        guard let panel else { return }
        panel.parent?.removeChildWindow(panel)
        panel.orderOut(nil)
        panel.close()
        self.panel = nil
        host = nil
        fittingSize = { .zero }
        Log.write("overlay \(name) hidden and released")
    }

    /// Size and position after the game window moved, resized or the content changed.
    func place(over parent: NSWindow) {
        guard let panel else { return }
        let content = parent.contentLayoutRect
        let area = NSRect(origin: parent.convertPoint(toScreen: content.origin), size: content.size)
        let inset: CGFloat = 14
        var size = placement == .fill ? area.size : fittingSize()
        if placement != .fill {
            size.width = min(size.width, max(area.width - 2 * inset, 120))
        }
        let origin: NSPoint
        switch placement {
        case .top:
            origin = NSPoint(x: area.midX - size.width / 2, y: area.maxY - size.height - inset)
        case .topTrailing:
            // Below the bar's row.
            origin = NSPoint(x: area.maxX - size.width - inset,
                             y: area.maxY - size.height - inset - barClearance)
        case .fill:
            origin = area.origin
        case .bottom:
            origin = NSPoint(x: area.midX - size.width / 2, y: area.minY + inset)
        case .bottomTrailing:
            origin = NSPoint(x: area.maxX - size.width - inset, y: area.minY + inset + barClearance)
        case let .corner(anchor):
            let x = anchor.column < 0 ? area.minX + inset
                : (anchor.column > 0 ? area.maxX - size.width - inset : area.midX - size.width / 2)
            let y = anchor.row > 0 ? area.maxY - size.height - inset - stackOffset
                : (anchor.row < 0 ? area.minY + inset + stackOffset : area.midY - size.height / 2 - stackOffset)
            origin = NSPoint(x: x, y: y)
        case .center:
            origin = NSPoint(x: area.midX - size.width / 2, y: area.midY - size.height / 2)
        }
        let frame = NSRect(origin: origin, size: size)
        if panel.frame != frame {
            panel.setFrame(frame, display: true)
        }
    }

    /// PNG of the panel's content as AppKit draws it (UI-script marks: window captures of
    /// off-Space windows are unreliable).
    func snapshotPNG() -> Data? {
        guard let view = panel?.contentView, view.bounds.width > 0,
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return nil }
        view.cacheDisplay(in: view.bounds, to: rep)
        return rep.representation(using: .png, properties: [:])
    }

    /// Height of the content as laid out now (stacking of HUD pieces).
    var contentHeight: CGFloat { fittingSize().height }

    /// The content no longer has the size the panel was placed with.
    var needsFit: Bool {
        guard let panel, placement != .fill else { return false }
        let size = fittingSize()
        return abs(size.width - panel.frame.width) > 0.5 || abs(size.height - panel.frame.height) > 0.5
    }

    func contains(_ point: NSPoint) -> Bool {
        panel.map { $0.frame.insetBy(dx: -6, dy: -6).contains(point) } ?? false
    }
}
