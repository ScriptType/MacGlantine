// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Game artwork: the picture the library hands over (the user's cover, the icon in the game
// files, or the automatic cover from the first session; Covers.swift), or a generated cover when
// there is none (common on Switch 2: the MKW dump and Pokopia have no icon).
// The generated cover takes its colour and its rose (Theme.swift) from the title ID and sets the
// title in type, so it reads as a deliberate cover, not a missing image.

import AppKit
import SwiftUI

/// Square artwork of `side` points with the badges of the game's state.
struct GameArtwork: View {
    let game: LibraryGame
    let artwork: ArtworkCache
    let side: CGFloat
    var badges = true

    private var radius: CGFloat { Self.radius(side) }

    static func radius(_ side: CGFloat) -> CGFloat { max(4, side * Theme.coverRound) }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        ZStack {
            if let image = artwork.image(for: game) {
                Image(nsImage: image)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fill)
            } else {
                GeneratedCover(game: game, side: side)
            }
        }
        .frame(width: side, height: side)
        .clipShape(shape)
        .overlay(shape.strokeBorder(.white.opacity(0.12), lineWidth: 0.5))
        .saturation(game.canPlay ? 1 : 0.2)
        .opacity(game.canPlay ? 1 : 0.7)
        .overlay(alignment: .bottomTrailing) {
            if badges, let badge = stateBadge {
                Badge(symbol: badge.symbol, tint: badge.tint, side: side)
                    .padding(side * 0.05)
                    .help(game.statusReason.isEmpty ? game.stateText : game.statusReason)
            }
        }
        .overlay(alignment: .topLeading) {
            if badges && game.favorite && side >= 64 {
                Badge(symbol: "star.fill", tint: Theme.amber, side: side)
                    .padding(side * 0.05)
            }
        }
    }

    private var stateBadge: (symbol: String, tint: Color)? {
        switch game.state {
        case .needsKeys: return ("key.fill", .orange)
        case .unreadable: return ("exclamationmark.triangle.fill", .red)
        case .missing: return ("questionmark.folder.fill", .orange)
        case .offline: return ("externaldrive.badge.xmark", .orange)
        case .ok:
            if !game.otherPaths.isEmpty && side >= 64 { return ("square.stack.fill", .white) }
            return nil
        }
    }
}

private struct Badge: View {
    let symbol: String
    let tint: Color
    let side: CGFloat

    var body: some View {
        let size = min(26, max(14, side * 0.16))
        Image(systemName: symbol)
            .font(.system(size: size * 0.55, weight: .semibold))
            .foregroundStyle(tint)
            .frame(width: size, height: size)
            .background(Circle().fill(.black.opacity(0.55)))
            .overlay(Circle().strokeBorder(.white.opacity(0.25), lineWidth: 0.5))
    }
}

/// Cover for a game without an embedded icon.
struct GeneratedCover: View {
    let game: LibraryGame
    let side: CGFloat

    var body: some View {
        let seed = Self.seed(game)
        let tone = Self.palette[Self.index(seed)]
        ZStack(alignment: .topLeading) {
            let (strength, light) = (Theme.coverSaturation, Theme.coverBrightness)
            LinearGradient(colors: [Color(hue: tone.hue, saturation: tone.saturation * strength,
                                          brightness: tone.brightness * light),
                                    Color(hue: (tone.hue + 0.05).truncatingRemainder(dividingBy: 1),
                                          saturation: min(1, tone.saturation + 0.18) * strength,
                                          brightness: tone.brightness * 0.42 * light)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
            RadialGradient(colors: [.white.opacity(0.2), .clear], center: .topLeading,
                           startRadius: 0, endRadius: side * 0.9)
            if side >= 40 {
                // The game's own rose, large and cut by the lower right corner (an overlay, so it
                // does not widen the cover's layout).
                Color.clear.overlay(alignment: .topLeading) {
                    Rose.seeded(seed)
                        .stroke(.white.opacity(0.26), style: StrokeStyle(lineWidth: max(0.75, side * 0.007), lineJoin: .round))
                        .frame(width: side * 1.18, height: side * 1.18)
                        .offset(x: side * 0.2, y: side * 0.24)
                }
            }
            if side < 56 {
                Text(initials)
                    .font(.display(side * 0.4))
                    .foregroundStyle(.white.opacity(0.95))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    titleText
                    Spacer(minLength: side * 0.04)
                    if !game.platformName.isEmpty {
                        Text(game.platformName.uppercased())
                            .font(.system(size: side * 0.05, weight: .semibold))
                            .tracking(side * 0.014)
                            .foregroundStyle(.white.opacity(0.7))
                    }
                }
                .padding(side * 0.1)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }
        }
        .frame(width: side, height: side)
    }

    /// What the cover's colour and rose are drawn from: the title ID, else the name.
    static func seed(_ game: LibraryGame) -> String {
        game.hasProgramId ? game.programId : game.displayTitle
    }

    /// The cover's colours as an ambient palette (the window takes them when the game is in focus).
    static func ambient(_ game: LibraryGame) -> AmbientPalette {
        let tone = palette[index(seed(game))]
        return AmbientPalette(hue: tone.hue, saturation: tone.saturation)
    }

    @ViewBuilder private var titleText: some View {
        if game.isIdOnly, let id = game.idLabel {
            // No name at all: "Untitled", with the title ID small beneath.
            VStack(alignment: .leading, spacing: side * 0.02) {
                Text("Untitled")
                    .font(.display(side * 0.112))
                    .foregroundStyle(.white.opacity(0.92))
                Text(id)
                    .font(.system(size: side * 0.05, weight: .medium, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.6))
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
            }
        } else {
            Text(game.displayTitle)
                .font(.display(side * 0.112))
                .foregroundStyle(.white)
                .lineLimit(4)
                .minimumScaleFactor(0.55)
                .multilineTextAlignment(.leading)
                .shadow(color: .black.opacity(0.22), radius: side * 0.012, y: side * 0.006)
        }
    }

    private var initials: String {
        if game.isIdOnly { return "?" }
        let words = game.displayTitle.split(whereSeparator: { $0.isWhitespace || $0 == ":" || $0 == "-" })
        return String(words.prefix(2).compactMap(\.first)).uppercased()
    }

    /// Cover colours: distinct, all dark enough for white type.
    static let palette: [(hue: Double, saturation: Double, brightness: Double)] = [
        (0.01, 0.62, 0.82), (0.07, 0.70, 0.85), (0.12, 0.70, 0.80), (0.36, 0.52, 0.62),
        (0.47, 0.60, 0.62), (0.58, 0.62, 0.80), (0.66, 0.50, 0.78), (0.75, 0.45, 0.72),
        (0.86, 0.48, 0.74), (0.60, 0.18, 0.55),
    ]

    /// FNV-1a of the title ID with a final mix: the same game always gets the same colour,
    /// similar IDs get different ones.
    static func index(_ seed: String) -> Int {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in seed.utf8 {
            hash = (hash ^ UInt64(byte)) &* 0x100_0000_01b3
        }
        hash ^= hash >> 33
        hash = hash &* 0xff51_afd7_ed55_8ccd
        hash ^= hash >> 33
        return Int(hash % UInt64(palette.count))
    }
}
