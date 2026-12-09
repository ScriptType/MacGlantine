// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Move-in: finds the data of other Switch emulators on this Mac (Ryujinx, yuzu, Citron, Sudachi,
// Suyu, Eden) and copies it over (move_in_copy.cpp). A source is only read: no file of it is
// opened for writing, renamed or deleted. Sources are probed under EDEN_NX2_MOVEIN_ROOT (registry test row:
// a fake home folder) when it is set, else under the home folder.

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace MoveIn {

/// A profile of the source emulator.
struct User {
    std::string id;   ///< The source's own id (Ryujinx: its user_id; yuzu-likes: the save folder name)
    std::string name; ///< "" when the source keeps no name for it
};

struct Save {
    u64 program_id{};
    std::string title;      ///< Our library's title, else the source's, else ""
    std::string user;       ///< User::id of its owner; "" for a device save
    bool device{};
    std::filesystem::path dir; ///< The save's root folder in the source (its files are the save)
    u64 bytes{};
    bool conflict{};        ///< This Mac's current user already has a save of the game here
};

struct PlayTime {
    u64 program_id{};
    std::string title;
    u64 seconds{};
    s64 last_played{}; ///< Unix seconds; 0 = not known
};

struct Source {
    std::string id;   ///< "ryujinx", "yuzu", "citron", "sudachi", "suyu", "eden"
    std::string name; ///< As the user knows it ("Ryujinx", "yuzu", ...)
    std::filesystem::path root;
    bool running{};   ///< Its app is open now (its saves may be half-written: quit it first)
    std::filesystem::path keys; ///< Its prod.keys ("" none); title.keys may sit next to it
    /// Its installed firmware: each entry is an .nca file, or (Ryujinx) an .nca folder whose
    /// parts 00, 01, ... are the file.
    std::vector<std::filesystem::path> firmware;
    std::string firmware_version; ///< "" when unknown (no firmware, or our keys cannot read it)
    std::vector<User> users;
    std::string last_user;        ///< User::id the source used last ("" unknown)
    std::vector<Save> saves;
    std::vector<PlayTime> play_time;
    std::vector<std::filesystem::path> game_folders; ///< Existing folders only

    bool Empty() const {
        return keys.empty() && firmware.empty() && saves.empty() && play_time.empty() &&
               game_folders.empty();
    }
};

/// What the scan needs from the app (each may be empty).
struct Context {
    /// Our library's title of a game ("" unknown).
    std::function<std::string(u64 program_id)> title;
    /// This Mac's current user (or the device, for a device save) has a save of the game.
    std::function<bool(u64 program_id, bool device)> have_save;
};

/// EDEN_NX2_MOVEIN_ROOT, else the home folder.
std::filesystem::path ProbeRoot();

/// Every source under `home` that has something to bring over, in a fixed order. Read-only.
std::vector<Source> Scan(const std::filesystem::path& home, const Context& context);

/// Where this Mac keeps the game's save of the current user (`device`: the device save), as the
/// game would open it; "" when there is no current user.
std::filesystem::path OurSaveDir(Core::System& system, u64 program_id, bool device);

/// Display version of the firmware in `ncas` (Source::firmware), read with our keys; "" when it
/// cannot be read.
std::string FirmwareVersion(const std::vector<std::filesystem::path>& ncas);

// ---- Copy (manifest, undo, recovery) -----------------------------------------------------------
// A move-in runs as a list of actions recorded in <EdenDir>/move-in/<id>/manifest.json. Each
// action is written durably before it runs ("intent") and after ("done"), so a crash between the
// two is rolled back at the next start (RecoverAtStart). Every action can be undone. Only paths
// in our data folder are ever written, renamed or removed; the source is only read.

/// What the user chose to bring over from one source.
struct Choice {
    std::string source; ///< Source::id
    /// Source user whose account saves are copied into this Mac's current user ("": the source's
    /// last used profile, else its only one). Device saves are always copied.
    std::string user;
    bool keys = true;
    bool firmware = true;
    bool saves = true;
    bool play_time = true;
    bool game_folders = true;
};

/// What the copy needs from the app. Called on the thread that runs Run/Undo/RecoverAtStart.
struct Target {
    std::function<bool()> have_keys;
    /// Installs prod.keys (title.keys next to it too); "" on success, else the reason.
    std::function<std::string(const std::filesystem::path& prod_keys)> install_keys;
    /// Key files were removed or put back: read the keys again.
    std::function<void()> keys_changed;
    std::function<bool()> have_firmware;
    /// Installs the .nca files of `folder` as the system firmware; "" on success, else the reason.
    std::function<std::string(const std::filesystem::path& folder)> install_firmware;
    /// Firmware files were removed: the file system factories are recreated.
    std::function<void()> firmware_changed;
    /// Before an existing save is replaced: a before-image in the save history (kind
    /// before_move_in); "" on success, else the reason (the save is then skipped). Empty: none.
    std::function<std::string(u64 program_id, const std::string& title)> snapshot;
    std::function<std::filesystem::path(u64 program_id, bool device)> save_dir;
    std::function<u64(u64 program_id)> play_time;
    std::function<void(u64 program_id, u64 seconds)> set_play_time;
    std::function<s64(u64 program_id)> last_played;
    std::function<void(u64 program_id, s64 unix_seconds)> set_last_played;
    std::function<std::vector<std::string>()> game_folders;
    /// Replaces the library's folders (saved); false when they could not be saved.
    std::function<bool(const std::vector<std::string>& folders)> set_game_folders;
    /// Progress (`fraction` 0-1 of the whole run, `detail` what happens now); true = cancel
    /// after the current action.
    std::function<bool(double fraction, const std::string& detail)> progress;
};

struct Outcome {
    bool ok{};        ///< Ran to the end (some items may have been skipped: `notes`)
    bool cancelled{}; ///< Stopped early; what was copied stays (and can be undone)
    std::string id;   ///< The manifest ("" when nothing was started)
    std::string summary; ///< One sentence for the user
    std::vector<std::string> notes; ///< Skipped items and why
};

/// Copies what `choice` names from the source (scanned again here). Refuses a source whose app
/// runs.
Outcome Run(const Choice& choice, const Context& context, const Target& target);

/// Undoes the newest move-in that is not undone yet (`id` "") or the named one. "" on success,
/// else the reason. `kept`: saves played since the move-in, which stay (one sentence each).
std::string Undo(const Target& target, std::vector<std::string>* kept = nullptr,
                 const std::string& id = {});

/// The newest manifest as JSON text: {"id", "source", "name", "root", "state":
/// "running"|"done"|"cancelled"|"interrupted"|"undone", "started", "undoable": bool,
/// "actions": [{"kind", "state", ...}]}; "{}" when there is none.
std::string StateJson();

/// At app start, before anything can boot: an action left as "intent" by a crash is undone and
/// its manifest marked "interrupted" (the user may undo the rest or keep it). Leftover staging
/// folders are removed. Returns a message for the user ("" when nothing was interrupted).
std::string RecoverAtStart(const Target& target);

} // namespace MoveIn
