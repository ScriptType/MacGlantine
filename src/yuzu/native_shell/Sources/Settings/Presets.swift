// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Picture & Performance presets (Settings > Overview): the default path to a good picture. A
// preset is nothing but values of ordinary rows for all games (resolution, scaling filter,
// anti-aliasing, texture filtering); changing one of those rows by hand turns it into "Custom".
// Values are the rows' own values (the enum numbers the config stores), never picker labels.

import SwiftUI

struct PicturePreset: Identifiable {
    var id: String
    var name: String
    var symbol: String
    var summary: String
    var points: [String]
    /// Row id -> value (Settings enum number); rows not named go back to their default.
    var options: [String: String]
    /// A line over the name (LowMemory.swift: "Recommended for this Mac").
    var badge: String? = nil

    /// The rows a preset owns.
    static let rows = ["resolution_setup", "scaling_filter", "anti_aliasing", "max_anisotropy",
                       "fsr_sharpening_slider", "memory_profile"]

    /// The cards: the picture presets and Low memory (LowMemory.swift).
    static let all = cards(picture)

    static let picture = [
        PicturePreset(id: "balanced", name: "Balanced", symbol: "circle.lefthalf.filled",
                      summary: "The picture as the console draws it. The right start on every Mac.",
                      points: ["1X resolution", "No extra smoothing", "Recommended"],
                      options: [:]),
        PicturePreset(id: "sharp", name: "Sharp", symbol: "sparkles",
                      summary: "Twice the resolution with smooth edges. For fast Macs and large displays.",
                      points: ["2X resolution", "SMAA smoothing", "16x texture filtering"],
                      // ResolutionSetup::Res2X, AntiAliasing::Smaa, AnisotropyMode::X16
                      options: ["resolution_setup": "6", "anti_aliasing": "2", "max_anisotropy": "5"]),
        // No "Fast" preset for now (decided 2026-12-04): 0.75X changes the work the renderer does
        // (measured earlier: more copy passes), so it is not simply faster, and at 1X none of
        // these rows makes a game quicker than Balanced. It comes back with a bundle that was
        // measured on real games.
    ]
}

extension SettingsModel {
    /// The value a preset gives a row, or the row's default. nil: this build's row does not
    /// offer the value (the preset then cannot be applied or matched).
    private func value(of preset: PicturePreset, for item: SettingItem) -> String? {
        guard let wanted = preset.options[item.id] else { return item.defaultValue }
        return item.info.options.contains { $0.value == wanted } ? wanted : nil
    }

    /// Every row of the preset exists with the value it needs. (A row this build lacks is no
    /// obstacle only for a preset that leaves it alone.)
    func available(_ preset: PicturePreset) -> Bool {
        PicturePreset.rows.allSatisfy { id in
            item(id).map { value(of: preset, for: $0) != nil } ?? (preset.options[id] == nil)
        }
    }

    /// The preset the picture rows match now; nil = Custom.
    var currentPreset: PicturePreset? {
        PicturePreset.all.first { preset in
            PicturePreset.rows.allSatisfy { id in
                guard let item = item(id) else { return preset.options[id] == nil }
                return (item.shown ?? item.defaultValue) == value(of: preset, for: item)
            }
        }
    }

    /// Writes the preset's rows for all games (queued like any change while a game runs); one
    /// Undo takes all of them back.
    func apply(_ preset: PicturePreset) {
        guard available(preset) else { return }
        group("\(preset.name) preset") {
            for id in PicturePreset.rows {
                guard let item = item(id), !item.locked, let wanted = value(of: preset, for: item) else { continue }
                if (item.shown ?? item.defaultValue) != wanted {
                    set(item, wanted)
                }
            }
        }
        Log.write("preset \(preset.id) applied")
    }
}
