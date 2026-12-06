// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The shell's visual language: colours, type, motion, the rose
// (a rhodonea curve drawn from a game's title ID) and the ambient colours a game's own artwork
// gives the window. Everything is drawn in code; there are no image or font assets.

import AppKit
import SwiftUI

enum Theme {
    // The look: no hue of its own. Ivory on warm graphite; all
    // colour comes from the games. (Rose on blue-violet read as a generic "AI" look.)

    /// The one accent (marks, links, selections): ivory, ink on light ground.
    static let accent = Color(dark: 0xEDE6DA, light: 0x2A2724)
    /// Tint of standard controls (switches, sliders): a warm grey, since ivory itself is too
    /// pale to carry a switch.
    static let tint = Color(dark: 0x9A9186, light: 0x6E665C)
    /// Ready, installed, fine.
    static let leaf = Color(hex: 0x6FBF9A)
    /// Needs attention.
    static let amber = Color(hex: 0xDDA858)
    static let danger = Color(hex: 0xFF5A52)

    static let canvas = Color(dark: 0x0D0C0B, light: 0xF5F3EF)
    static let hairline = Color.primary.opacity(0.09)

    /// Flat fill of things that stay over a running game (never live glass, see design.md §5).
    static let hudFill = Color.black.opacity(0.62)

    /// How much of a game's colours the window takes (1 = the full wash), and how saturated.
    static let ambient = 0.6
    static let ambientSaturation = 0.8
    /// Visibility of the large rose line behind the hero.
    static let heroRose = 0.7
    /// Corner radius of covers as a share of their side.
    static let coverRound: CGFloat = 0.16
    /// Colour strength of generated covers.
    static let coverSaturation = 0.7
    static let coverBrightness = 0.85
    /// Raised cards (settings sections, banners, notes).
    static let cardFill = 0.04
    static let cardRadius: CGFloat = 14
    /// Insets inside a card (the "Learn more" detail, a tinted note).
    static let insetRadius: CGFloat = 10
    /// Controls and rows that can be chosen (menus, fields, sidebar rows).
    static let controlRadius: CGFloat = 8

    @MainActor static var spring: Animation { Motion.quick }
}

/// The app's few movements (design.md "Motion"). Small things answer fast and settle with a
/// little spring; whole pages and layouts move calmly, without bounce; light changes slowly.
/// With Reduce Motion, places that move use `fade` and no offset.
@MainActor
enum Motion {
    /// The system's Reduce Motion setting. With it on, the springs below are the plain fade and
    /// places that travel, scale or lean stay where they are (`travel` is 0).
    static var reduced: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    /// Factor for distances and scale changes: 1, or 0 with Reduce Motion.
    static var travel: CGFloat { reduced ? 0 : 1 }

    /// A press going down.
    static let press = Animation.easeOut(duration: 0.11)
    /// Hover, toggles, a star, a tick: short and springy.
    static var quick: Animation { reduced ? fade : .spring(response: 0.32, dampingFraction: 0.72) }
    /// Pages, panes, the inspector, layout: calm, no bounce.
    static var calm: Animation { reduced ? fade : .spring(response: 0.46, dampingFraction: 0.9) }
    /// The Library turning into a game's loading picture.
    static var stage: Animation { reduced ? fade : .spring(response: 0.58, dampingFraction: 0.87) }
    /// The window's light following the game in focus.
    static var ambient: Animation { reduced ? fade : .easeInOut(duration: 0.8) }
    /// Reduce Motion: a plain cross-fade.
    static let fade = Animation.easeOut(duration: 0.2)

    /// The Library window taking the game window's place and coming back (a window's frame is
    /// moved by AppKit, not by SwiftUI): as long as `stage`, starting gently and settling without
    /// a bounce.
    static let roomSeconds: TimeInterval = 0.5
    static var roomCurve: CAMediaTimingFunction { CAMediaTimingFunction(controlPoints: 0.3, 0.0, 0.12, 1.0) }
}

/// A piece on its way in or out: a short distance, through a little blur.
private struct Glide: ViewModifier {
    var offset: CGSize
    var away: Double

    func body(content: Content) -> some View {
        content
            .offset(x: offset.width * away, y: offset.height * away)
            .blur(radius: 5 * away)
            .opacity(1 - away)
    }
}

@MainActor
extension AnyTransition {
    /// Arrives from `x`/`y` points away while it sharpens; leaves by dissolving in place. The way
    /// in says where the piece comes from (the next step, the pane below); the way out is quiet.
    /// A cross-fade with Reduce Motion.
    static func glide(x: CGFloat = 0, y: CGFloat = 0) -> AnyTransition {
        if Motion.reduced { return .opacity }
        return .asymmetric(insertion: .modifier(active: Glide(offset: CGSize(width: x, height: y), away: 1),
                                         identity: Glide(offset: .zero, away: 0)),
                    removal: .modifier(active: Glide(offset: .zero, away: 1), identity: Glide(offset: .zero, away: 0)))
    }

    /// A small mark arriving with a spring from `scale` (a tick, a dot); a fade with Reduce Motion.
    static func pop(from scale: CGFloat = 0.5) -> AnyTransition {
        Motion.reduced ? .opacity : .scale(scale: scale).combined(with: .opacity)
    }

    /// A panel coming in from an edge; a fade with Reduce Motion.
    static func slide(from edge: Edge) -> AnyTransition {
        Motion.reduced ? .opacity : .move(edge: edge).combined(with: .opacity)
    }
}

@MainActor
extension View {
    /// A symbol that answers a change with one small bounce (never repeating; none with Reduce
    /// Motion).
    func pops<Value: Equatable>(on value: Value) -> some View {
        symbolEffect(.bounce, options: .nonRepeating, value: value)
            .symbolEffectsRemoved(Motion.reduced)
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255, opacity: opacity)
    }

    init(dark: UInt32, light: UInt32) {
        self.init(nsColor: NSColor(name: nil) { appearance in
            let hex = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
            return NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                           blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
        })
    }
}

extension Font {
    /// Headers: hero and screen titles, section heads, sheet titles, titles on generated covers.
    /// SF Pro Rounded, semibold, normal width. Body text is the
    /// standard system face.
    static func display(_ size: CGFloat) -> Font {
        .system(size: size, weight: .semibold, design: .rounded)
    }

    /// Numbers that change in place (HUD, counters).
    static func numeric(_ size: CGFloat, weight: Font.Weight = .semibold) -> Font {
        .system(size: size, weight: weight, design: .rounded).monospacedDigit()
    }

    /// Small capitals line over a title or a group.
    static let eyebrow = Font.system(size: 10.5, weight: .semibold, design: .rounded)
}

// MARK: - The rose

/// r = offset + (1 - offset) · cos(n/d · θ): a rose curve. Every game gets its own from its title
/// ID (generated covers, the line behind the hero). The app's own mark is the Command Rose below.
struct Rose: Shape {
    var n = 5
    var d = 1
    /// 0 = petals meet in the centre; larger values open the flower.
    var offset = 0.0
    var rotation = 0.0

    static func seeded(_ seed: String) -> Rose {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in seed.utf8 {
            hash = (hash ^ UInt64(byte)) &* 0x100_0000_01b3
        }
        hash ^= hash >> 29
        let forms: [(Int, Int)] = [(3, 1), (5, 1), (7, 1), (2, 1), (4, 1), (5, 2), (7, 2), (3, 2),
                                   (4, 3), (5, 3), (7, 3), (8, 3), (7, 4), (5, 4), (6, 5), (8, 5)]
        let form = forms[Int(hash % UInt64(forms.count))]
        let offsets = [0.0, 0.0, 0.18, 0.34]
        return Rose(n: form.0, d: form.1, offset: offsets[Int((hash >> 8) % 4)],
                    rotation: Double((hash >> 16) % 360) * .pi / 180)
    }

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let radius = min(rect.width, rect.height) / 2
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let k = Double(n) / Double(d)
        // The curve closes after d turns (half of that when n·d is odd and there is no offset).
        let turns = (offset == 0 && (n * d) % 2 == 1) ? Double(d) / 2 : Double(d)
        let steps = max(240, Int(turns * 220))
        for step in 0...steps {
            let theta = Double(step) / Double(steps) * turns * 2 * .pi
            let r = (offset + (1 - offset) * cos(k * theta)) * radius
            let point = CGPoint(x: center.x + r * cos(theta + rotation), y: center.y + r * sin(theta + rotation))
            if step == 0 { path.move(to: point) } else { path.addLine(to: point) }
        }
        return path
    }
}

// MARK: - The app's name and mark

enum Brand {
    /// The name people see. (Bundle identifier, executable and data folders say "Glantine".)
    static let name = "MacGlantine"
}

/// The Command Rose, the app's mark: a pentagon whose sides run on
/// past every corner into a loop. It is the Command key's sign with five loops instead of four,
/// which makes a five-petalled rose; the seed leans in its middle. The line is one closed
/// stroke, so it can draw itself. The numbers are the logo's own:
/// the app icon's proportions here, the 24-unit glyph's in `Glyph.rose`.
enum CommandRose {
    /// The icon's measures on its 1024 grid: corner radius of the pentagon, loop radius, line
    /// weight, the seed's two radii, and the whole height the mark is fitted by.
    static let pentagon: CGFloat = 122
    static let loop: CGFloat = 84
    static let weight: CGFloat = 46
    static let seed = CGSize(width: 52, height: 34)
    private static let sin54 = sin(54 * CGFloat.pi / 180)
    /// From the pentagon's middle to the top of the line and to its bottom.
    private static var top: CGFloat { pentagon + loop / sin54 + loop + weight / 2 }
    private static var bottom: CGFloat { (pentagon + loop / sin54) * sin54 + loop + weight / 2 }

    /// Points per grid unit when the mark fills a square of `side`.
    static func unit(_ side: CGFloat) -> CGFloat { side / (2 * top) }

    /// How far the pentagon's middle sits under the middle of that square.
    static func sink(_ side: CGFloat) -> CGFloat { (top - bottom) / 2 * unit(side) }

    /// How far the lower loops reach under the pentagon's middle.
    static func below(_ side: CGFloat) -> CGFloat { bottom * unit(side) }

    /// The pentagon's middle in that square (a little under the square's, so the drawing is
    /// centred by its own height).
    static func middle(_ rect: CGRect) -> CGPoint {
        let unit = unit(min(rect.width, rect.height))
        return CGPoint(x: rect.midX, y: rect.midY + (top - bottom) / 2 * unit)
    }

    /// The closed line: `pentagon` is how far the inner pentagon's corners are from `center`,
    /// `loop` the radius of the five loops. It starts left of the top corner and runs clockwise
    /// from side to side, each side ending in the loop around the next corner.
    static func knot(center: CGPoint, pentagon: CGFloat, loop: CGFloat) -> Path {
        func corner(_ k: Int, _ radius: CGFloat) -> CGPoint {
            let angle = (-90 + 72 * CGFloat(k % 5)) * .pi / 180
            return CGPoint(x: center.x + radius * cos(angle), y: center.y + radius * sin(angle))
        }
        // How far a side runs past a corner before it meets the loop.
        let reach = loop / tan(54 * CGFloat.pi / 180)
        let far = pentagon + loop / sin54
        var path = Path()
        for k in 0..<5 {
            let (from, to) = (corner(k, pentagon), corner(k + 1, pentagon))
            let length = hypot(to.x - from.x, to.y - from.y)
            let along = CGPoint(x: (to.x - from.x) / length, y: (to.y - from.y) / length)
            if k == 0 {
                path.move(to: CGPoint(x: from.x - reach * along.x, y: from.y - reach * along.y))
            }
            let end = CGPoint(x: to.x + reach * along.x, y: to.y + reach * along.y)
            path.addLine(to: end)
            // The long way round the corner: 288 degrees, against the clock on screen.
            let around = corner(k + 1, far)
            path.addRelativeArc(center: around, radius: loop,
                                startAngle: .radians(atan2(end.y - around.y, end.x - around.x)),
                                delta: .degrees(-288))
        }
        path.closeSubpath()
        return path
    }

    /// The seed: an oval leaning 35 degrees.
    static func seed(center: CGPoint, radii: CGSize) -> Path {
        Path(ellipseIn: CGRect(x: -radii.width, y: -radii.height, width: 2 * radii.width, height: 2 * radii.height))
            .applying(CGAffineTransform(translationX: center.x, y: center.y).rotated(by: -35 * .pi / 180))
    }
}

/// The Command Rose's line fitted into its frame (a shape, so it can be trimmed while it draws).
struct CommandRoseLine: Shape {
    func path(in rect: CGRect) -> Path {
        let unit = CommandRose.unit(min(rect.width, rect.height))
        return CommandRose.knot(center: CommandRose.middle(rect), pentagon: CommandRose.pentagon * unit,
                                loop: CommandRose.loop * unit)
    }
}

/// Its seed, in the same frame.
struct CommandRoseSeed: Shape {
    func path(in rect: CGRect) -> Path {
        let unit = CommandRose.unit(min(rect.width, rect.height))
        return CommandRose.seed(center: CommandRose.middle(rect),
                                radii: CGSize(width: CommandRose.seed.width * unit, height: CommandRose.seed.height * unit))
    }
}

/// The mark on its own: empty states, the welcome screen, the Overview pane.
struct RoseMark: View {
    var size: CGFloat = 96
    var color = Theme.accent
    /// Draws itself once when it appears (welcome, setup done): the line in one stroke, then the
    /// seed falls into its middle. Whole at once with Reduce Motion.
    var blooms = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private let drawn = State(initialValue: false)
    private let seeded = State(initialValue: false)

    var body: some View {
        let still = !blooms || reduceMotion
        let whole = still || drawn.wrappedValue
        let landed = still || seeded.wrappedValue
        ZStack {
            CommandRoseLine()
                .trim(from: 0, to: whole ? 1 : 0)
                .stroke(color, style: StrokeStyle(lineWidth: CommandRose.weight * CommandRose.unit(size),
                                                  lineCap: .round, lineJoin: .round))
            CommandRoseSeed()
                .fill(color)
                .scaleEffect(landed ? 1 : 0.4)
                .offset(y: landed ? 0 : -size * 0.2)
                .opacity(landed ? 1 : 0)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
        .onAppear {
            guard blooms, !reduceMotion else { return }
            withAnimation(.easeInOut(duration: 1.25)) { drawn.wrappedValue = true }
            withAnimation(Motion.quick.delay(1.1)) { seeded.wrappedValue = true }
        }
    }
}

/// The app's name as a wordmark: SF Pro Rounded Semibold, one unbroken word (never a break
/// after "Mac"), with the i's own dot (no seed in the word).
struct Wordmark: View {
    var size: CGFloat = 34

    var body: some View {
        Text(Brand.name)
            .font(.display(size))
            .lineLimit(1)
            .fixedSize()
            .accessibilityAddTraits(.isHeader)
    }
}

// MARK: - Ambient colours

/// Colours a game gives the interface: taken from its embedded artwork, or from its generated
/// cover when it has none.
struct AmbientPalette: Hashable, Sendable {
    struct RGB: Hashable, Sendable {
        var r, g, b: Double

        var color: Color { Color(.sRGB, red: r, green: g, blue: b, opacity: 1) }

        init(r: Double, g: Double, b: Double) {
            (self.r, self.g, self.b) = (r, g, b)
        }

        init(hue: Double, saturation: Double, brightness: Double) {
            let h = (hue - floor(hue)) * 6
            let c = brightness * saturation
            let x = c * (1 - abs(h.truncatingRemainder(dividingBy: 2) - 1))
            let (r, g, b): (Double, Double, Double) = switch Int(h) {
            case 0: (c, x, 0)
            case 1: (x, c, 0)
            case 2: (0, c, x)
            case 3: (0, x, c)
            case 4: (x, 0, c)
            default: (c, 0, x)
            }
            let m = brightness - c
            self.init(r: r + m, g: g + m, b: b + m)
        }

        var hsb: (h: Double, s: Double, b: Double) {
            let (high, low) = (max(r, g, b), min(r, g, b))
            let delta = high - low
            var hue = 0.0
            if delta > 0.0001 {
                if high == r { hue = ((g - b) / delta).truncatingRemainder(dividingBy: 6) }
                else if high == g { hue = (b - r) / delta + 2 }
                else { hue = (r - g) / delta + 4 }
                hue /= 6
                if hue < 0 { hue += 1 }
            }
            return (hue, high <= 0 ? 0 : delta / high, high)
        }
    }

    /// The artwork's most vivid colour, and a second one from another part of the wheel.
    var primary: RGB
    var secondary: RGB
    /// A light tint of the primary for small text and rings on dark ground.
    var tint: RGB

    /// The app's own light, where no game gives one.
    static let neutral = AmbientPalette(hue: 0.09, saturation: 0.14)

    /// Small text and rings in the game's colour: light on dark ground, deep on light ground.
    func accent(_ scheme: ColorScheme) -> Color {
        if scheme == .dark { return tint.color }
        let h = primary.hsb
        return RGB(hue: h.h, saturation: max(h.s, 0.55), brightness: min(h.b, 0.5)).color
    }

    init(primary: RGB, secondary: RGB, tint: RGB) {
        (self.primary, self.secondary, self.tint) = (primary, secondary, tint)
    }

    init(hue: Double, saturation: Double) {
        primary = RGB(hue: hue, saturation: min(0.8, saturation + 0.1), brightness: 0.74)
        secondary = RGB(hue: hue + 0.09, saturation: saturation, brightness: 0.6)
        tint = RGB(hue: hue, saturation: 0.32, brightness: 1)
    }

    /// From artwork: the hue the picture has most of (weighted by how vivid its pixels are) and
    /// the strongest hue away from it. Runs off the main thread.
    static func from(_ image: CGImage) -> AmbientPalette {
        let side = 24
        // Core Graphics owns the buffer (a Swift array's pointer would only be valid for one call).
        guard let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8,
                                      bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return .neutral }
        context.interpolationQuality = .medium
        context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
        guard let data = context.data else { return .neutral }
        let pixels = UnsafeBufferPointer(start: data.assumingMemoryBound(to: UInt8.self), count: side * side * 4)
        let bins = 12
        var weight = [Double](repeating: 0, count: bins)
        var sum = [(Double, Double, Double)](repeating: (0, 0, 0), count: bins)
        var mean = (0.0, 0.0, 0.0)
        for i in stride(from: 0, to: pixels.count, by: 4) {
            let rgb = RGB(r: Double(pixels[i]) / 255, g: Double(pixels[i + 1]) / 255, b: Double(pixels[i + 2]) / 255)
            mean = (mean.0 + rgb.r, mean.1 + rgb.g, mean.2 + rgb.b)
            let (h, s, v) = rgb.hsb
            guard s > 0.16, v > 0.14 else { continue }
            let bin = min(bins - 1, Int(h * Double(bins)))
            let w = s * v
            weight[bin] += w
            sum[bin] = (sum[bin].0 + rgb.r * w, sum[bin].1 + rgb.g * w, sum[bin].2 + rgb.b * w)
        }
        let count = Double(side * side)
        let average = RGB(r: mean.0 / count, g: mean.1 / count, b: mean.2 / count)
        guard let first = weight.indices.max(by: { weight[$0] < weight[$1] }), weight[first] > 0.5 else {
            // A grey picture: a quiet, barely tinted wash.
            let h = average.hsb
            return AmbientPalette(primary: RGB(hue: h.h, saturation: 0.1, brightness: 0.55),
                                  secondary: RGB(hue: h.h, saturation: 0.08, brightness: 0.4),
                                  tint: RGB(hue: h.h, saturation: 0.06, brightness: 1))
        }
        func color(_ bin: Int) -> RGB {
            RGB(r: sum[bin].0 / weight[bin], g: sum[bin].1 / weight[bin], b: sum[bin].2 / weight[bin])
        }
        func tuned(_ rgb: RGB, brightness: ClosedRange<Double>) -> RGB {
            let h = rgb.hsb
            return RGB(hue: h.h, saturation: min(max(h.s, 0.38), 0.86),
                       brightness: min(max(h.b, brightness.lowerBound), brightness.upperBound))
        }
        let primary = tuned(color(first), brightness: 0.5...0.86)
        let far = weight.indices.filter { bin in
            let distance = abs(bin - first)
            return min(distance, bins - distance) >= 2 && weight[bin] > weight[first] * 0.12
        }.max(by: { weight[$0] < weight[$1] })
        let secondary = far.map { tuned(color($0), brightness: 0.42...0.78) }
            ?? RGB(hue: primary.hsb.h + 0.08, saturation: primary.hsb.s * 0.9, brightness: primary.hsb.b * 0.75)
        return AmbientPalette(primary: primary, secondary: secondary,
                              tint: RGB(hue: primary.hsb.h, saturation: 0.3, brightness: 1))
    }
}

/// The window's ground: one light in the colour of the game in focus (or the app's own), coming
/// from the upper left and fading into the canvas. One hue only; a second colour made it a
/// two-tone gradient, the look of generated art. Static (it only changes when the focus does).
struct AmbientBackdrop: View {
    let palette: AmbientPalette
    /// 1 = the Library's hero; the loading view uses more, surfaces that hold text less.
    var strength = 1.0
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let dark = scheme == .dark
        let light = palette.primary.color
        // The same hue, deeper: the light falls off, it does not change colour.
        let h = palette.primary.hsb
        let deep = AmbientPalette.RGB(hue: h.h, saturation: min(1, h.s * 1.05), brightness: h.b * 0.62).color
        ZStack {
            Theme.canvas
            MeshGradient(width: 3, height: 3,
                         points: [[0, 0], [0.5, 0], [1, 0],
                                  [0, 0.42], [0.62, 0.34], [1, 0.5],
                                  [0, 1], [0.5, 1], [1, 1]],
                         colors: [light, light.opacity(0.7), deep.opacity(0.75),
                                  light.opacity(0.4), deep.opacity(0.42), deep.opacity(0.22),
                                  .clear, .clear, .clear])
                .saturation(Theme.ambientSaturation)
                .opacity((dark ? 0.62 : 0.42) * strength * Theme.ambient)
            // Keeps text readable on any artwork colour.
            LinearGradient(colors: [Theme.canvas.opacity(dark ? 0.25 : 0.1), Theme.canvas.opacity(0)],
                           startPoint: .top, endPoint: .center)
        }
        .ignoresSafeArea()
    }
}

extension View {
    /// The ground every window and sheet of the app stands on: the canvas with one quiet light.
    /// The Library uses the focused game's light at full strength; Settings, sheets and setup
    /// screens use this (the game's light for a game's own sheet, else the app's).
    func surface(_ palette: AmbientPalette = .neutral, strength: Double = 0.45) -> some View {
        background(AmbientBackdrop(palette: palette, strength: strength))
    }
}

// MARK: - Icons

/// The app's icon language: a glyph on a soft tile. The glyphs of the Settings panes and setup
/// steps are the app's own set (the "Briarcut" set in its second
/// draft), drawn here from its outlines on a 24-unit grid. Each drawing lives in one place
/// (`Glyph.art`), so one can be exchanged without touching anything else. The rose of Overview
/// is the app's own mark, the Command Rose. Any other name
/// is a system symbol in its rounded design.
///
/// The set's rules: one stroke weight (1.65 of 24) with round ends and joins; about 3 units of
/// air around each drawing; housings with radii of 2.3 to 3; the tile is never part of the
/// drawing. Its signature is the seed, a small filled oval leaning 35 degrees, and it appears
/// only where it has a job (the heart of the rose, a controller's buttons, a slider's knob).
struct GlyphTile: View {
    let name: String
    var side: CGFloat = 24
    /// The tile carries the accent (the chosen pane, a step's own mark).
    var filled = false
    /// The glyph alone at this size, without its tile.
    var bare = false

    init(_ name: String, side: CGFloat = 24, filled: Bool = false, bare: Bool = false) {
        self.name = name
        self.side = side
        self.filled = filled
        self.bare = bare
    }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: side * 0.3, style: .continuous)
        // Drawn in solid ink and made quieter as a whole, so strokes that cross do not add up.
        let ink = filled ? AnyShapeStyle(Theme.canvas) : AnyShapeStyle(Color.primary)
        // On a tile the drawing takes 70 % of the side; alone it is the whole size.
        let box = bare ? side : side * 0.7
        ZStack {
            if !bare {
                shape.fill(filled ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(Color.primary.opacity(0.07)))
                shape.strokeBorder(Color.primary.opacity(filled ? 0 : 0.08), lineWidth: 1)
            }
            Group {
                if let glyph = Glyph(rawValue: name) {
                    Canvas { context, _ in glyph.art.draw(in: &context, box: box, ink: ink) }
                        .frame(width: box, height: box)
                } else {
                    Image(systemName: name)
                        .font(.system(size: side * 0.5, weight: .semibold, design: .rounded))
                        .symbolRenderingMode(.monochrome)
                        .foregroundStyle(ink)
                }
            }
            .opacity(filled ? 1 : 0.82)
        }
        .frame(width: side, height: side)
        .accessibilityHidden(true)
    }
}

/// One drawing on the 24-unit grid.
struct GlyphArt {
    /// Outlines as path data (absolute M, L, H, V, C, Q and Z, as in an SVG path).
    var strokes: [String] = []
    /// Outlines that are built, not written (the Command Rose's line).
    var lines: [Path] = []
    /// Outlined rounded boxes: x, y, width, height, radius, and a turn in degrees about their middle.
    var boxes: [(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat, r: CGFloat, turn: Double)] = []
    /// Seeds: filled ovals leaning 35 degrees (centre and the two radii).
    var seeds: [(x: CGFloat, y: CGFloat, rx: CGFloat, ry: CGFloat)] = []
    /// Filled round dots (centre, radius).
    var dots: [(x: CGFloat, y: CGFloat, r: CGFloat)] = []

    static let weight: CGFloat = 1.65

    func draw(in context: inout GraphicsContext, box: CGFloat, ink: AnyShapeStyle) {
        let unit = box / 24
        var context = context
        context.scaleBy(x: unit, y: unit)
        // Never thinner than about a point, whatever the size.
        let line = StrokeStyle(lineWidth: max(Self.weight, 1.05 / unit), lineCap: .round, lineJoin: .round)
        for data in strokes {
            context.stroke(Self.path(data), with: .style(ink), style: line)
        }
        for path in lines {
            context.stroke(path, with: .style(ink), style: line)
        }
        for box in boxes {
            let rect = CGRect(x: box.x, y: box.y, width: box.w, height: box.h)
            var path = Path(roundedRect: rect, cornerRadius: box.r, style: .circular)
            if box.turn != 0 {
                path = path.applying(CGAffineTransform(translationX: rect.midX, y: rect.midY)
                    .rotated(by: box.turn * .pi / 180).translatedBy(x: -rect.midX, y: -rect.midY))
            }
            context.stroke(path, with: .style(ink), style: line)
        }
        for seed in seeds {
            let oval = Path(ellipseIn: CGRect(x: -seed.rx, y: -seed.ry, width: 2 * seed.rx, height: 2 * seed.ry))
            context.fill(oval.applying(CGAffineTransform(translationX: seed.x, y: seed.y).rotated(by: -35 * .pi / 180)),
                         with: .style(ink))
        }
        for dot in dots {
            context.fill(Path(ellipseIn: CGRect(x: dot.x - dot.r, y: dot.y - dot.r, width: 2 * dot.r, height: 2 * dot.r)),
                         with: .style(ink))
        }
    }

    /// Path data to a path: absolute commands only (M, L, H, V, C, Q, Z), numbers separated by
    /// spaces, commas or their own signs.
    static func path(_ data: String) -> Path {
        var path = Path()
        var command: Character = "M"
        var numbers: [CGFloat] = []
        var current = CGPoint.zero
        func flush() {
            var values = numbers[...]
            func next() -> CGFloat { values.popFirst() ?? 0 }
            while !values.isEmpty {
                switch command {
                case "M":
                    current = CGPoint(x: next(), y: next())
                    path.move(to: current)
                    command = "L" // further pairs are lines
                case "L":
                    current = CGPoint(x: next(), y: next())
                    path.addLine(to: current)
                case "H":
                    current.x = next()
                    path.addLine(to: current)
                case "V":
                    current.y = next()
                    path.addLine(to: current)
                case "C":
                    let (a, b) = (CGPoint(x: next(), y: next()), CGPoint(x: next(), y: next()))
                    current = CGPoint(x: next(), y: next())
                    path.addCurve(to: current, control1: a, control2: b)
                case "Q":
                    let a = CGPoint(x: next(), y: next())
                    current = CGPoint(x: next(), y: next())
                    path.addQuadCurve(to: current, control: a)
                default:
                    values = []
                }
            }
            numbers = []
        }
        var token = ""
        func number() {
            if let value = Double(token) { numbers.append(CGFloat(value)) }
            token = ""
        }
        for character in data {
            if character.isLetter {
                number()
                flush()
                if character == "Z" { path.closeSubpath() } else { command = character }
            } else if character == " " || character == "," {
                number()
            } else if character == "-", !token.isEmpty {
                number()
                token = "-"
            } else {
                token.append(character)
            }
        }
        number()
        flush()
        return path
    }
}

/// The drawn glyphs of the Settings panes and setup steps.
enum Glyph: String, CaseIterable {
    case rose = "glyph.rose"
    case display = "glyph.display"
    case speaker = "glyph.speaker"
    case controller = "glyph.controller"
    case overlay = "glyph.overlay"
    case chip = "glyph.chip"
    case key = "glyph.key"
    case people = "glyph.people"
    case shelf = "glyph.shelf"
    case gear = "glyph.gear"
    case keycap = "glyph.keycap"
    case sliders = "glyph.sliders"
    case lifebuoy = "glyph.lifebuoy"

    var art: GlyphArt {
        switch self {
        case .rose:
            // Overview: the app's mark, the Command Rose, in its glyph measures (mark-A of the
            // logo: pentagon 3.7, loops 2.35, the seed 1.5 by 1, standing at 12 / 12.63).
            return GlyphArt(lines: [CommandRose.knot(center: CGPoint(x: 12, y: 12.63), pentagon: 3.7, loop: 2.35)],
                            seeds: [(12, 12.63, 1.5, 1)])
        case .display:
            // Graphics. A display on its foot, with a rising line.
            return GlyphArt(strokes: ["M6.7 13.4L9.7 10.4H13.4V8H17.1M12 17.3V20.2M8.7 20.2H15.3"],
                            boxes: [(3.2, 4.6, 17.6, 12.7, 2.6, 0)])
        case .speaker:
            // Audio.
            return GlyphArt(strokes: [
                "M4.6 9H7.4C10 9 10.9 6.1 14.4 4.6C13.3 8.9 13.3 15.1 14.4 19.4C11 17.9 10 15 7.4 15H4.6Q3.4 15 3.4 13.8V10.2Q3.4 9 4.6 9Z",
                "M17.9 7.6C20.7 9.9 20.7 14.1 17.9 16.4",
            ])
        case .controller:
            // Input. The seeds are its buttons.
            return GlyphArt(strokes: [
                "M3.3 14.9L4.2 9.7C4.8 6.5 7.2 5.2 10.2 6.6C11.3 7.1 12.7 7.1 13.8 6.6C16.8 5.2 19.2 6.5 19.8 9.7L20.7 14.9C21.5 19.2 18.7 20.1 16.3 17.3L14.9 15.7C14 14.6 10 14.6 9.1 15.7L7.7 17.3C5.3 20.1 2.5 19.2 3.3 14.9Z",
                "M6.4 10.7H9.8M8.1 9V12.4",
            ], seeds: [(14.6, 11.9, 1.2, 0.95), (17.2, 9.6, 1.2, 0.95)])
        case .overlay:
            // Overlays. A game picture (two paddles and a ball) with two readout lines in its corner.
            return GlyphArt(strokes: ["M6.3 7.8H12.6M6.3 10.7H9.2", "M6.5 13.6V16.6M17.5 10.4V13.4"],
                            boxes: [(2.75, 4.35, 18.5, 15.3, 2.7, 0)], dots: [(12.4, 13.7, 1.15)])
        case .chip:
            // System.
            return GlyphArt(strokes: [
                "M8.3 5.8H15.2L18.2 8.8V15.7Q18.2 18.2 15.7 18.2H8.3Q5.8 18.2 5.8 15.7V8.3Q5.8 5.8 8.3 5.8Z",
                "M9.3 5.8V3.3M13.9 5.8V3.3M18.2 10H20.7M18.2 14.7H20.7M14.4 18.2V20.7M9.6 18.2V20.7M5.8 14.7H3.3M5.8 9.6H3.3",
            ], boxes: [(9.6, 9.6, 4.8, 4.8, 1, 0)])
        case .key:
            // Firmware. A key first (bow, shaft, bit), lying across; the tray it belongs in is
            // only a corner under it. The seed is the hole in its bow.
            return GlyphArt(strokes: [
                "M11.39 7.95L20.3 12.49 18.4 16.23 16.18 16.84 14.93 16.2 16.09 13.93 13.33 12.52 12.24 14.66 10.45 13.75 11.59 11.53 9.99 10.71C8.32 11.99 6.75 12.2 5.33 11.48C3.19 10.39 2.49 8.24 3.67 5.92C4.9 3.51 7.27 2.82 9.59 4C11.02 4.72 11.59 6.25 11.39 7.95Z",
                "M14.4 20.2H18.8Q20.7 20.2 20.7 18.3V17.7",
            ], seeds: [(7.42, 7.16, 1.35, 0.95)])
        case .people:
            // Profiles. A head in profile over its shoulders.
            return GlyphArt(strokes: [
                "M7.3 8.4C7.3 5.4 9.4 3.5 12.2 3.5C14.7 3.5 16.3 5.1 16.4 7.7L18.3 10.1L16.4 10.7V11.6C16.4 13.1 15.3 13.9 13.8 13.9H12C9.3 13.9 7.3 11.6 7.3 8.4Z",
                "M3.5 20.4C3.6 17.5 6.4 15.7 8.6 15.6C10.8 17.7 13.7 18.1 16.2 15.8C18.8 16.3 20.4 17.8 20.5 20.4Z",
            ])
        case .shelf:
            // Library & Data. An open folder.
            return GlyphArt(strokes: [
                "M5.7 10.5V6.5Q5.7 5.2 7 5.2H10.5L12.5 7H17.1Q18.3 7 18.3 8.2V10.5",
                "M3.7 10.5H20.3L19.3 17.4Q19 19.5 16.8 19.5H7.2Q5 19.5 4.7 17.4Z",
                "M10 14.4H14",
            ])
        case .gear:
            // General. A window with one slider; the seed is its knob.
            return GlyphArt(strokes: ["M4.4 8.8H19.6M7.9 14.1H16.1"], boxes: [(4.4, 4.5, 15.2, 15, 3, 0)],
                            seeds: [(13.6, 14.1, 2.4, 1.65)])
        case .keycap:
            // Shortcuts. A keyboard with a path across its keys.
            return GlyphArt(strokes: [
                "M4.9 13.7L3.8 16.8Q3.1 19.6 6.3 19.6H17.7Q20.9 19.6 20.2 16.8L19.1 13.7M7.6 8.9H9.6L12.1 12.4H16M13 8.9H16",
            ], boxes: [(4.7, 4.6, 14.6, 11.6, 2.3, 0)])
        case .sliders:
            // Advanced. Two faders.
            return GlyphArt(strokes: ["M8 3.4V6.7M8 10.3V20.6M16 3.4V13.7M16 17.3V20.6"],
                            boxes: [(4.8, 6.8, 6.4, 3.4, 1.7, -25), (12.8, 13.8, 6.4, 3.4, 1.7, -25)])
        case .lifebuoy:
            // Help. An open book.
            return GlyphArt(strokes: [
                "M12 7.6C9.4 5.6 6.6 5.3 3.5 5.8V17.1C6.5 16.6 9.5 17 12 19.1C14.2 17.2 17 15.8 20.5 15.6V3.9C17.1 4.2 14.3 5.4 12 7.6Z",
                "M12 7.6V19.1M6.5 10.3Q7.9 10.3 9 10.9",
            ])
        }
    }
}

// MARK: - Controls

/// The one prominent action of a screen (Play, Continue): a solid capsule that reads on any
/// ambient colour.
struct ProminentButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    @Environment(\.colorScheme) private var scheme
    var compact = false

    func makeBody(configuration: Configuration) -> some View {
        let dark = scheme == .dark
        let height: CGFloat = compact ? 30 : 46
        let shape = Capsule()
        configuration.label
            .font(.system(size: compact ? 13 : 16, weight: .semibold))
            .foregroundStyle(dark ? Color.black : Color.white)
            .padding(.horizontal, compact ? 16 : 26)
            .frame(height: height)
            .background(shape.fill(dark ? Color(white: 0.96) : Color(hex: 0x16161C)))
            .opacity(enabled ? (configuration.isPressed ? 0.86 : 1) : 0.38)
            // Goes down at once, comes back with a little spring.
            .scaleEffect(configuration.isPressed ? 1 - 0.04 * Motion.travel : 1)
            .animation(configuration.isPressed ? Motion.press : Motion.quick, value: configuration.isPressed)
            .contentShape(shape)
    }
}

/// Round glass button next to the prominent one (favourite, settings, more).
struct GlassCircleButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    var side: CGFloat = 46
    /// What the button shows is open (the inspector): its glass is lit.
    var active = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: side * 0.36, weight: active ? .bold : .medium))
            .frame(width: side, height: side)
            .glassEffect(active ? .regular.tint(Color.primary.opacity(0.26)).interactive() : .regular.interactive(),
                         in: .circle)
            .overlay { Circle().strokeBorder(Color.primary.opacity(active ? 0.6 : 0), lineWidth: 1.5) }
            .scaleEffect(configuration.isPressed ? 1 - 0.07 * Motion.travel : 1)
            .animation(configuration.isPressed ? Motion.press : Motion.quick, value: configuration.isPressed)
            .opacity(enabled ? 1 : 0.4)
            .contentShape(Circle())
    }
}
