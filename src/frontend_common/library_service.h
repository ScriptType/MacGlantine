// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// The game library as an app sees it, without a UI toolkit: the rows a library view shows, the
// scans that fill them, and the rules that keep a scan away from a game that boots or runs (the
// boot fence, content staging, suspended scans). A port of the earlier Qt game list model and
// its worker (qt_common/game_list), step for step; what were signals are callbacks.
//
// Everything here runs on the main thread except the scan itself, which reports through
// MainLoop::post.

#pragma once

#include <chrono>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "frontend_common/game_library.h"

namespace Core {
class System;
}
namespace FileSys {
class ManualContentProvider;
class VfsFilesystem;
} // namespace FileSys
namespace PlayTime {
class PlayTimeManager;
}

namespace FrontendCommon {

/// The app's event loop, as the library needs it.
struct MainLoop {
    /// Runs the work on the main thread in a later pass, in the order of the calls.
    std::function<void(std::function<void()>)> post;
    /// The same, not before `milliseconds` have passed.
    std::function<void(int milliseconds, std::function<void()>)> post_after;
};

/// Watches folders and files; reports a path (on the main thread) when it changed.
class PathWatcher {
public:
    virtual ~PathWatcher() = default;
    /// Replaces the watched paths. A path that stays keeps its watch.
    virtual void SetPaths(const std::vector<std::string>& paths) = 0;
    virtual std::vector<std::string> Paths() const = 0;
};
using PathWatcherFactory =
    std::function<std::unique_ptr<PathWatcher>(std::function<void(const std::string&)> changed)>;

class LibraryScan;
struct LibraryContentCommit;

class LibraryService {
public:
    struct Game {
        GameLibrary::GameEntry entry; ///< user_title is the name shown now (a rename included)
        std::string folder;           ///< Game folder it was found in; "" for added games
    };

    struct Events {
        /// Rows changed, or a scan started or ended.
        std::function<void()> changed;
        std::function<void(const std::string& title, const std::string& reason)> title_not_saved;
        /// Writes the config file; false when that failed.
        std::function<bool()> save_config;
    };

    LibraryService(std::shared_ptr<FileSys::VfsFilesystem> vfs,
                   FileSys::ManualContentProvider* provider,
                   const PlayTime::PlayTimeManager& play_time_manager, Core::System& system,
                   std::shared_ptr<GameLibrary::Store> store, MainLoop loop,
                   const PathWatcherFactory& make_watcher, Events events);
    ~LibraryService();

    const std::shared_ptr<GameLibrary::Store>& Store() const {
        return library;
    }

    /// Shows the stored library at once (when the folders changed) and starts a scan of the
    /// game folders and added games (ShellSettings). While a game boots or runs, or scans are
    /// suspended, the scan waits.
    void Populate();
    /// Stops a running scan and waits for it. shutdown: quitting, the partial library is not
    /// saved.
    void StopScan(bool shutdown = false);

    /// Raises the boot fence (no provider swap, factory recreation or scan until OnBootEnded)
    /// and stops a running scan. refresh_provider: when the registered game folder content is
    /// not known to be current (content epoch outstanding), registers it now (synchronously).
    void OnBootStarted(bool refresh_provider);
    /// Lowers the fence after emulation stopped (or a boot was abandoned) and reloads.
    void OnBootEnded();
    /// The emulation thread had to be abandoned: the fence stays up. release_when_off: the
    /// thread is known to be gone, so the next reload releases the fence once the core is found
    /// off; otherwise it stays up for good (what the session left may still be in use).
    void OnBootOrphaned(bool release_when_off);

    /// While suspended (installers recreating file system factories) no scan runs; one reload
    /// requested meanwhile runs on the last ResumeScans.
    void SuspendScans();
    void ResumeScans();
    bool ScansSuspended() const {
        return suspend_depth > 0;
    }
    class Suspension {
    public:
        explicit Suspension(LibraryService& service_) : service{service_} {
            service.SuspendScans();
        }
        ~Suspension() {
            service.ResumeScans();
        }
        Suspension(const Suspension&) = delete;
        Suspension& operator=(const Suspension&) = delete;

    private:
        LibraryService& service;
    };

    /// A scan runs (not counting one deferred by the boot fence or a suspension).
    bool IsScanning() const {
        return current_scan != nullptr;
    }

    /// The games: folder by folder in the folders' order, then the added games; a file shown
    /// under a folder is not repeated.
    std::vector<Game> Games() const;
    /// Program id of the game booted from `path` (0 when not in the library).
    u64 ProgramId(const std::string& path) const;
    /// Title shown for the game booted from `path` ("" when not in the library).
    std::string Title(const std::string& path) const;

    /// Sets (or with an empty name clears) the name the user gave a game.
    void SetUserTitle(const std::string& path, u64 program_id, const std::string& title);
    void ToggleFavorite(u64 program_id);

    enum class AddResult { Unchanged, Added, NotSaved };
    /// Game files, loose dumps (any of their folders) and folders of games; saves the config
    /// and rescans. NotSaved: the config could not be written and nothing was added.
    AddResult AddGames(const std::vector<std::string>& paths);
    bool IsAddedGame(const std::string& path) const;
    /// False when the config could not be saved (the game stays).
    bool RemoveAddedGame(const std::string& path);
    /// Once: the added games start with the recent files (games opened before the library kept
    /// individual files).
    static void SeedAddedGames();

    /// The game folders (or installed keys or firmware) changed: reload, with the file system
    /// factories recreated first.
    void RefreshGameDirectory();
    void RefreshExternalContent();
    void ResetExternalWatcher();

private:
    friend class LibraryScan;

    struct Row {
        std::string key;
        GameLibrary::GameEntry entry;
    };
    struct Group {
        std::string name;   ///< DirGroup(path) or AddedGamesGroup
        std::string folder; ///< "" for the added games
        std::list<Row> rows;
    };
    using RowRef = std::pair<Group*, std::list<Row>::iterator>;

    static std::string DirGroup(const std::string& path);
    static std::string RowKey(const std::string& group, const GameLibrary::GameEntry& entry);

    void UpsertEntries(const std::string& group, const std::vector<GameLibrary::GameEntry>& rows);
    /// Removes the group's rows whose keys were not reported by a complete scan.
    void FinishGroup(const std::string& group, const std::vector<std::string>& keys);
    void DonePopulating(const std::vector<std::string>& watch_list,
                        const std::vector<s64>& mtimes);

    void Repopulate();
    void StartScan();
    /// The registered content may no longer match the files (folders changed, a reload was
    /// requested, a boot added its own file): the next boot refreshes it unless a scan
    /// committed the newer epoch first.
    void MarkContentStale();
    bool ContentStale() const;
    void ReleaseOrphanedFence();
    void OnScanEvents(u64 scan_id);
    void OnScanFinished(u64 scan_id);
    static u64 ConfigHash();
    void ResetRows();
    void ShowStoredLibrary();
    Group* FindGroup(const std::string& name);
    void OnPathChanged(const std::string& path);
    void Changed() const;
    /// Posts work that is dropped when this object is gone by then.
    void Post(std::function<void()> work);
    void PostAfter(int milliseconds, std::function<void()> work);

    std::shared_ptr<FileSys::VfsFilesystem> vfs;
    FileSys::ManualContentProvider* provider;
    const PlayTime::PlayTimeManager& play_time_manager;
    Core::System& system;
    std::shared_ptr<GameLibrary::Store> library;
    MainLoop loop;
    Events events;
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);

    std::unique_ptr<LibraryScan> current_scan;
    u64 next_scan_id = 1;
    bool restart_pending = false;
    bool recreate_factories = false;

    /// Group rows the current layout was built for (the game folder paths).
    std::vector<std::string> layout_key;
    bool layout_built = false;
    std::list<Group> groups;
    std::unordered_map<std::string, RowRef> game_rows; ///< RowKey -> row

    struct FreshWatch {
        s64 listed_mtime;
        std::chrono::steady_clock::time_point added;
    };
    std::unordered_map<std::string, FreshWatch> fresh_watches; ///< First report pending
    int suspend_depth = 0;
    bool orphaned_fence = false; ///< Fence of an abandoned emulation thread
    bool orphaned_for_good = false; ///< ... that is never released
    u64 title_generation = 0;    ///< Last edit number handed out (all games)
    std::unordered_map<std::string, u64> title_edits; ///< "<title id>|<path>" -> latest edit
    /// Bumped whenever the content may have changed; a scan commits the epoch it started with
    /// (and the folder configuration) after a successful provider swap.
    u64 content_epoch = 1;
    std::shared_ptr<LibraryContentCommit> content_commit;

    std::unique_ptr<PathWatcher> watcher;
    std::unique_ptr<PathWatcher> external_watcher;
    u64 refresh_debounce = 0; ///< Number of the last change; an older timer does nothing

    class TitleWriter;
    std::unique_ptr<TitleWriter> title_writer; ///< One thread: name saves run in edit order
};

} // namespace FrontendCommon
