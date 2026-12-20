// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_types.h"

namespace Core {
class System;
}

namespace FileSys {
class NCA;
}

namespace PlayTime {
class PlayTimeManager;
}

/// Toolkit-independent game library: one record per game file, extracted once through the
/// AppLoader and kept in a JSON store in the cache directory. Frontends (the Qt game list today,
/// a native library view later) render GameEntry values and never parse game files themselves.
namespace GameLibrary {

enum class Platform : u8 { Unknown, Switch, Switch2 };

enum class Status : u8 {
    Ok,
    NeedsKeys,  ///< Encrypted format (NSP/XCI/NCA...) and the console keys are missing
    Unreadable, ///< Recognised game file the loader rejected; status_reason says why
    Missing,    ///< The file (or the drive holding it) is not reachable right now
};

/// Where GameEntry::title came from, best first.
enum class TitleSource : u8 {
    Embedded,    ///< Control data (NACP) or the NUP title record
    PackageName, ///< NUP name record 0x0008 (packer-chosen name, may be short)
    FileName,    ///< Cleaned file name
    FolderName,  ///< Game folder of a loose dump
};

enum class AddOnKind : u8 { Update, DLC, Mod, Cheats };

struct AddOn {
    AddOnKind kind{};
    std::string name;
    std::string version; ///< Display version for updates, content types for mods
    bool enabled = true;
    bool included = false; ///< Stored inside the game file itself (NUP update, packed XCI update)
};

struct GameEntry {
    std::string path;                     ///< File the game boots from (main for loose dumps)
    std::vector<std::string> other_paths; ///< Further files of the same title (grouped)
    u64 program_id{};

    std::string title; ///< Best title from the game files (see title_source); never empty
    TitleSource title_source{TitleSource::FileName};
    std::string user_title; ///< Name set by the user (Store user titles); overrides title
    std::string publisher;
    std::string display_version; ///< As stored in the game; empty when the game has none
    Platform platform{};
    u64 edition_program_id{}; ///< Verified guest alias, never a second library row.
    bool boots_installed_update{}; ///< Packed programs only; extracted NSPs use their own ExeFS.
    std::string format; ///< "NSP", "XCI", "NUP", "Loose dump", ...
    u64 size{};         ///< Bytes on disk (ExeFS + RomFS for loose dumps)
    std::string icon_key; ///< Store::IconPath(icon_key) holds the original icon bytes

    Status status{};
    std::string status_reason; ///< English text for NeedsKeys/Unreadable/Missing

    std::vector<AddOn> addons; ///< Included add-ons plus updates/DLC/mods found by PatchManager

    // Refreshed on every scan, not persisted.
    u64 play_time{}; ///< Seconds
    s64 last_played{}; ///< Unix seconds, 0 when never launched
    u64 launch_count{};

    const std::string& DisplayTitle() const {
        return user_title.empty() ? title : user_title;
    }

    /// Version the game runs at: the enabled update's version, else display_version.
    std::string CurrentVersion() const;
};

/// Size and modification times of a game file; a changed fingerprint triggers a re-read.
struct Fingerprint {
    u64 size{};
    s64 mtime{};
    s64 aux_mtime{}; ///< Loose dumps: newest of the ExeFS, RomFS and game folders
    u64 sidecars{};  ///< Loose dumps: hash of the control package files beside them

    bool operator==(const Fingerprint&) const = default;
};

struct FileRecord {
    std::string path;
    std::string root; ///< Game directory it was found under, empty for individually added files
    Fingerprint fingerprint;
    std::vector<GameEntry> entries; ///< Empty: not a game (update/DLC container, other file)
};

/// Persistent record store, keyed by path. Thread-safe. Extracted records live in
/// <cache dir>/game_library (library.json, icons/); the names users gave games live in
/// <data dir>/game_library/user_titles.json, so clearing caches never loses them.
class Store {
public:
    Store();
    Store(std::filesystem::path cache_dir, std::filesystem::path user_dir);

    /// Unreadable records are skipped; an unreadable file is kept as <name>.bad.
    void Load();
    /// Writes library.json atomically (temp file, F_FULLFSYNC, rename).
    bool Save();

    /// Records come back with their entries' user_title filled in.
    std::optional<FileRecord> Find(const std::string& path) const;
    /// Inserts or replaces a record (its user_title fields are ignored).
    void Put(FileRecord record);
    /// Changes only the game directory a record belongs to.
    void SetRoot(const std::string& path, const std::string& root);
    void Erase(const std::string& path);
    std::vector<FileRecord> Records() const;

    enum class TitleSave {
        Saved,      ///< Set, and the file written holds it (persist=false: set in memory).
        NotSaved,   ///< Not written: the names were put back as they were (unless newer).
        Superseded, ///< Set; a newer snapshot holding it was written by another save.
        Stale,      ///< Not set: newer edits (generations) named every one of these paths.
    };
    /// Names one game (all its file paths); an empty title clears the name. Works with or
    /// without a record (installed titles, missing files). Writes user_titles.json (flushed)
    /// before returning, so call it off the UI thread. generation (0: unordered) orders the
    /// edits per path: a path a newer edit already named is left alone. A failed write undoes
    /// the edit before returning, so a later save cannot persist it.
    TitleSave SetUserTitles(const std::vector<std::string>& paths, u64 program_id,
                            const std::string& title, bool persist = true, u64 generation = 0);
    std::string GetUserTitle(const std::string& path, u64 program_id) const;
    /// Why names cannot be saved (empty when they can).
    std::string UserTitlesProblem() const;

    /// Forces every record to be re-read on the next scan (user titles stay).
    void Invalidate();

    /// Covers by title ID in <user dir>/covers, never touched by cache clears or PruneIcons:
    /// the user's (<TITLE ID>.jpg|png) and the automatic one (<TITLE ID>.auto.jpg|png), which a
    /// user cover wins over; <TITLE ID>.auto.off once the automatic one was removed.
    struct Cover {
        std::filesystem::path path;
        s64 mtime{};
    };
    std::optional<Cover> FindCover(u64 program_id, bool automatic) const;
    /// No cover yet and none removed: the game may still get its automatic cover.
    bool AutoCoverAllowed(u64 program_id) const;
    /// Stores the image bytes (atomically, flushed) as the cover; empty bytes remove it (the
    /// automatic one: for good). False when it could not be written or removed.
    bool SetCover(u64 program_id, std::span<const u8> bytes, bool automatic);

    /// Stores icon bytes unchanged (atomically) and returns their key.
    std::string AddIcon(std::span<const u8> bytes);
    std::filesystem::path IconPath(const std::string& key) const;
    /// Deletes icon files no record references.
    void PruneIcons();

private:
    /// Called with mutex held; releases it before writing.
    TitleSave SaveUserTitles(std::unique_lock<std::mutex>& lk);
    void ApplyUserTitles(FileRecord& record) const;

    std::filesystem::path dir;
    std::filesystem::path user_dir;
    mutable std::mutex mutex;
    std::map<std::string, FileRecord> records;
    std::map<std::string, std::string> user_titles; ///< "<title id>|<path>" -> name
    std::map<std::string, u64> title_generations;   ///< Same key -> last applied generation
    std::vector<std::string> user_title_extras;     ///< Unreadable records, written back as-is
    bool user_titles_writable = true;               ///< False after a failed load
    std::string user_titles_problem;
    bool dirty = false;

    /// Writes run outside mutex, one at a time, newest snapshot wins.
    std::mutex write_mutex;
    u64 library_sequence = 0;
    u64 library_written = 0;
    u64 titles_sequence = 0;
    u64 titles_written = 0;
};

/// Fingerprint of a game file; nullopt when it does not exist.
std::optional<Fingerprint> ComputeFingerprint(const std::filesystem::path& path);

/// Reads a game file through the AppLoader. Never throws; files that are not games produce a
/// record without entries.
FileRecord ExtractFile(Core::System& system, const FileSys::VirtualFilesystem& vfs,
                       const std::string& path, Store& store);

/// Entry of a title installed to NAND/SD (program NCA plus its control NCA, if any).
GameEntry ExtractInstalledTitle(Core::System& system, const FileSys::VirtualFile& program_file,
                                u64 program_id, const std::shared_ptr<FileSys::NCA>& control,
                                Store& store);

/// Fills the per-scan fields: PatchManager add-ons, play time, last played and launch count.
void RefreshLiveFields(GameEntry& entry, Core::System& system,
                       const PlayTime::PlayTimeManager* play_time_manager);

/// Merges entries of the same title into one (the others go to other_paths).
std::vector<GameEntry> GroupByTitle(std::vector<GameEntry> entries);

/// "[Game] Pokemon Pokopia (v2.0.1)[0400A3A01EE4C000]" -> "Pokemon Pokopia".
std::string CleanFileName(std::string_view stem);

/// A picked ExeFS folder, `main` file or content folder of a loose dump (the one holding exefs/
/// and romfs/) -> the dump's main file; empty when the path is not a loose dump.
std::filesystem::path ResolveLooseDump(const std::filesystem::path& path);

/// Game folder of a loose dump main (<game>/exefs/main -> <game>).
std::filesystem::path LooseDumpRoot(const std::filesystem::path& main_path);

/// A loose dump's name from its folders: the game folder above base/ and updates/<title id>/,
/// cleaned like file names (<game>/updates/<tid>/exefs/main -> "<game>").
std::string LooseDumpName(const std::filesystem::path& main_path);

/// File extensions (lower case, no dot) the library treats as game files.
bool IsGameFileExtension(std::string_view extension);

struct ScanLimits {
    int max_depth = 6;
    std::size_t max_dirs = 4000;
};

struct ScanResult {
    /// False when a folder could not be listed, the folder limit was hit or the scan was
    /// stopped: files not reported may still exist.
    bool complete = true;
    std::string error; ///< The root itself could not be listed
};

/// Walks a game directory and reports game file candidates and visited directories. Shallow
/// scans look one level deep plus the standard loose dump layouts; deep scans recurse up to
/// the limits but never into loose dumps, .app bundles or hidden directories.
ScanResult ScanDirectory(const std::filesystem::path& root, bool deep,
                         const std::function<void(const std::filesystem::path&)>& on_candidate,
                         const std::function<void(const std::filesystem::path&)>& on_dir,
                         const std::atomic_bool* stop, ScanLimits limits = {});

/// One-line JSON of an entry (the store's fields plus path and the per-scan fields).
std::string ToJson(const GameEntry& entry);

std::string_view PlatformName(Platform platform);
std::string_view StatusName(Status status);

} // namespace GameLibrary
