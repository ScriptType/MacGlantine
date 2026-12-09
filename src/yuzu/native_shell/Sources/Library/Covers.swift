// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Covers the user gives a game (Choose Cover…, an image dropped on its tile, Use Last Picture),
// and the automatic one: a game with neither a cover of its own nor one from the user gets its
// first session picture (save history) once, and keeps it. Images are decoded, centre-cropped
// to a square and downscaled here (ImageIO); the library only stores the JPEG bytes, by title
// ID, in <data dir>/game_library/covers (eg_library_set_cover).
// The generated cover (GameArtwork.swift) is also rendered to a PNG once per game, for the
// places that need a file: the Dock menu and Spotlight.

import AppKit
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

enum Covers {
    /// Pixel side of a stored cover (the largest tile is 256 points, 512 pixels on Retina).
    static let side = 512

    /// Images a cover can be made from (drops onto a tile, the open panel).
    static func isImage(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.contentTypeKey]).contentType)?.conforms(to: .image) == true
    }

    /// A square sRGB JPEG of the image at `url`: the centre of the image, at most `side` pixels.
    nonisolated static func squareJPEG(_ url: URL) -> Data? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0
        else { return nil }
        // Decode at the size the crop needs: its short side at least `side` pixels.
        let scale = Double(side) / Double(min(width, height))
        let longest = Int((Double(max(width, height)) * min(1, scale)).rounded(.up))
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(longest, 1),
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { return nil }
        let crop = min(image.width, image.height)
        let rect = CGRect(x: (image.width - crop) / 2, y: (image.height - crop) / 2,
                          width: crop, height: crop)
        guard let square = image.cropping(to: rect) else { return nil }
        // Drawn into 8-bit sRGB: wide-gamut and HDR sources are mapped into SDR, as the tiles
        // show them.
        let out = min(side, crop)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: out, height: out, bitsPerComponent: 8,
                                      bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }
        context.interpolationQuality = .high
        context.draw(square, in: CGRect(x: 0, y: 0, width: out, height: out))
        guard let result = context.makeImage() else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData,
                                                                 UTType.jpeg.identifier as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(destination, result,
                                   [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        return CGImageDestinationFinalize(destination) ? data as Data : nil
    }

    /// Makes the image at `url` the game's cover (off the main thread); `automatic`: the first
    /// session picture, which a cover the user chooses replaces.
    static func set(_ game: LibraryGame, from url: URL, automatic: Bool = false,
                    done: (@MainActor (Bool) -> Void)? = nil) {
        let programId = game.programId
        Task.detached(priority: .userInitiated) {
            var ok = false
            if let data = squareJPEG(url) {
                let file = FileManager.default.temporaryDirectory
                    .appendingPathComponent("cover-\(programId)-\(UUID().uuidString).jpg")
                if (try? data.write(to: file)) != nil {
                    // The library reads the file before the call returns.
                    ok = LibraryBridge.setCover(programId: programId, path: file.path, automatic: automatic)
                    try? FileManager.default.removeItem(at: file)
                }
            }
            if let done {
                await MainActor.run { done(ok) }
            }
        }
    }

    /// Takes the game's custom cover away: the user's (back to the automatic one or the game's
    /// own), else the automatic one (back to the generated cover; no new automatic one follows).
    static func remove(_ game: LibraryGame) {
        _ = LibraryBridge.setCover(programId: game.programId, path: "",
                                   automatic: game.iconSource == "auto")
    }

    /// Gives every game that still may get one its automatic cover: no cover of its own, none
    /// from the user, a session picture, and session pictures on.
    @MainActor static func makeAutomatic(_ games: [LibraryGame]) {
        guard SettingsBridge.bool("ui.save_history_pictures") else { return }
        for game in games where game.coverAutoAllowed && game.iconPath.isEmpty
            && !game.lastPicture.isEmpty && !pending.contains(game.programId) {
            pending.insert(game.programId)
            set(game, from: URL(fileURLWithPath: game.lastPicture), automatic: true) { _ in
                pending.remove(game.programId)
            }
        }
    }

    @MainActor private static var pending: Set<String> = []
}

// MARK: - Generated cover as a file

/// The generated cover rendered to a PNG once per title and look, for surfaces that take a file
/// (Dock menu, Spotlight). Kept in the app's caches folder.
@MainActor
enum GeneratedCoverFile {
    private static var made: [String: String] = [:]

    static func path(_ game: LibraryGame) -> String {
        let key = "\(game.programId)-\(game.displayTitle)".data(using: .utf8)!
            .reduce(UInt64(14_695_981_039_346_656_037)) { ($0 ^ UInt64($1)) &* 1_099_511_628_211 }
        let name = String(format: "%016llx.png", key)
        if let path = made[name] { return path }
        guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
        else { return "" }
        let dir = caches.appendingPathComponent("Glantine/generated_covers", isDirectory: true)
        let file = dir.appendingPathComponent(name)
        if !FileManager.default.fileExists(atPath: file.path) {
            let renderer = ImageRenderer(content: GeneratedCover(game: game, side: 256))
            renderer.scale = 2
            guard let image = renderer.cgImage,
                  let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
            else { return "" }
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            guard (try? png.write(to: file, options: .atomic)) != nil else { return "" }
        }
        made[name] = file.path
        return file.path
    }
}
