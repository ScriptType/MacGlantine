// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

#include <fmt/format.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/registered_cache.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/launch_timestamp_cache.h"
#include "core/loader/loader.h"
#include "frontend_common/library_service.h"
#include "frontend_common/play_time_manager.h"
#include "frontend_common/shell_settings.h"

namespace FrontendCommon {

namespace {

namespace fs = std::filesystem;

/// Library group of the individually added games.
const std::string AddedGamesGroup = "added:";

fs::path ToPath(const std::string& utf8) {
    return Common::FS::ToU8String(utf8);
}

std::string ToUtf8(const fs::path& path) {
    return Common::FS::PathToUTF8String(path);
}

bool Contains(const std::vector<std::string>& list, const std::string& value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

bool IsInstalledDir(const std::string& path) {
    return path == "SDMC" || path == "UserNAND" || path == "SysNAND";
}

// Same file however it was spelled or linked.
std::string Canonical(const std::string& path) {
    std::error_code ec;
    const auto canonical = fs::weakly_canonical(ToPath(path), ec);
    return ec ? path : ToUtf8(canonical);
}

GameLibrary::GameEntry MissingEntry(const fs::path& path) {
    GameLibrary::GameEntry entry;
    entry.path = ToUtf8(path);
    if (path.filename() == "main") {
        entry.title = ToUtf8(GameLibrary::LooseDumpRoot(path).filename());
        entry.title_source = GameLibrary::TitleSource::FolderName;
    } else {
        entry.title = GameLibrary::CleanFileName(ToUtf8(path.stem()));
    }
    return entry;
}

s64 ModifiedTime(const fs::path& path, std::error_code& ec) {
    const auto time = fs::last_write_time(path, ec);
    return ec ? 0 : static_cast<s64>(time.time_since_epoch().count());
}

// Added games are stored as files or as a loose dump's folder; the row's path is the file or
// the dump's main. Matched by what is stored, so an offline game can still be removed.
std::string AddedGameItem(const std::string& path) {
    const fs::path row_path = ToPath(path);
    for (const std::string& item : ShellSettings::values.added_games) {
        const fs::path item_path = ToPath(item);
        if (row_path == item_path || row_path == item_path / "main" ||
            row_path == item_path / "exefs" / "main") {
            return item;
        }
    }
    return {};
}

std::string Trimmed(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::string TitleKey(u64 program_id, const std::string& path) {
    return fmt::format("{:016x}|{}", program_id, path);
}

} // namespace

/// What the content provider was last built from: the service's content epoch at the start of
/// the scan that replaced it, and the game folder configuration (hash).
struct LibraryContentCommit {
    void Commit(u64 epoch_, u64 config_) {
        std::scoped_lock lk{mutex};
        if (epoch_ >= epoch) { // An older scan finishing late does not go back.
            epoch = epoch_;
            config = config_;
        }
    }
    bool Matches(u64 epoch_, u64 config_) const {
        std::scoped_lock lk{mutex};
        return epoch == epoch_ && config == config_;
    }

private:
    mutable std::mutex mutex;
    u64 epoch = 0;
    u64 config = 0;
};

/// One thread that runs the name saves in the order they were made.
class LibraryService::TitleWriter {
public:
    TitleWriter() : thread{[this] { Run(); }} {}

    ~TitleWriter() {
        {
            std::scoped_lock lk{mutex};
            quit = true;
        }
        cv.notify_all();
        thread.join(); // What was queued is still written.
    }

    void Add(std::function<void()> job) {
        {
            std::scoped_lock lk{mutex};
            jobs.push_back(std::move(job));
        }
        cv.notify_all();
    }

private:
    void Run() {
        std::unique_lock lk{mutex};
        for (;;) {
            cv.wait(lk, [this] { return quit || !jobs.empty(); });
            if (jobs.empty()) {
                return;
            }
            auto job = std::move(jobs.front());
            jobs.pop_front();
            lk.unlock();
            job();
            lk.lock();
        }
    }

    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool quit = false;
    std::thread thread;
};

/// Scans the game directories and added games on a thread of its own, reads changed files into
/// the game library and reports rows to the service through queued events.
class LibraryScan {
public:
    LibraryScan(u64 id_, LibraryService& service_, std::shared_ptr<FileSys::VfsFilesystem> vfs_,
                FileSys::ManualContentProvider* provider_,
                std::vector<ShellSettings::GameDir> game_dirs_,
                std::vector<std::string> added_games_,
                std::shared_ptr<GameLibrary::Store> library_,
                const PlayTime::PlayTimeManager& play_time_manager_, Core::System& system_,
                u64 content_epoch_, u64 config_hash_,
                std::shared_ptr<LibraryContentCommit> content_commit_)
        : id{id_}, service{service_}, vfs{std::move(vfs_)}, provider{provider_},
          game_dirs{std::move(game_dirs_)}, added_games{std::move(added_games_)},
          library{std::move(library_)}, play_time_manager{play_time_manager_}, system{system_},
          use_cache{ShellSettings::values.cache_game_list.GetValue()},
          content_epoch{content_epoch_}, config_hash{config_hash_},
          content_commit{std::move(content_commit_)} {}

    ~LibraryScan() {
        Stop();
    }

    /// Starts the scan on its thread. `events` and `finished` are called on that thread and
    /// post to the main thread.
    void Start(std::function<void()> events_, std::function<void()> finished_) {
        notify_events = std::move(events_);
        notify_finished = std::move(finished_);
        thread = std::thread{[this] { Run(); }};
    }

    /// Asks the scan to stop soon and drops its pending events; does not wait.
    void Cancel() {
        stop_requested = true;
        std::scoped_lock lk(lock);
        queued_events.clear();
    }

    /// Cancels and blocks until the scan has returned. At shutdown the library is not saved (a
    /// stalled volume must not hold up quitting further).
    void Stop(bool shutdown = false) {
        if (shutdown) {
            skip_save = true;
        }
        Cancel();
        if (thread.joinable()) {
            thread.join();
        }
    }

    /// Synchronously processes any events queued by the scan (main thread).
    ///
    /// UpsertEntries is called on the service for every discovered game (and again with the
    /// grouped titles per library group), FinishGroup once a group was scanned completely and
    /// DonePopulating when processing completes.
    void ProcessEvents() {
        events_posted = false;
        while (service.current_scan.get() == this && !stop_requested) {
            std::function<void(LibraryService&)> func;
            {
                // Lock queue to protect concurrent modification.
                std::scoped_lock lk(lock);

                // If we can't pop a function, return.
                if (queued_events.empty()) {
                    return;
                }

                // Pop a function.
                func = std::move(queued_events.back());
                queued_events.pop_back();
            }

            // Run the function.
            func(service);
        }
    }

    /// Runs only the content provider step on the calling thread, behind the boot fence (the
    /// scan is never started then). True when the provider was replaced.
    bool RefreshProviderForBoot() {
        std::vector<PendingRoot> pending;
        return ProviderStage(pending, true);
    }

    const u64 id;

private:
    struct PendingRoot {
        ShellSettings::GameDir game_dir;
        std::vector<std::string> candidates;
        bool complete = false;      ///< Every folder listed: missing files can be pruned
        std::string offline_reason; ///< Root not reachable or not readable
    };

    template <typename F>
    void RecordEvent(F&& func) {
        {
            // Lock queue to protect concurrent modification.
            std::scoped_lock lk(lock);
            if (stop_requested) {
                return;
            }

            // Add the function into the front of the queue.
            queued_events.emplace_front(std::move(func));
        }

        // Data now available (one notification covers everything queued until it is handled).
        if (!events_posted.exchange(true)) {
            notify_events();
        }
    }

    std::vector<GameLibrary::GameEntry> LoadOrExtract(const std::string& path,
                                                      const std::string& root) {
        const auto fingerprint = GameLibrary::ComputeFingerprint(ToPath(path));
        if (auto record = library->Find(path);
            use_cache && record && fingerprint && record->fingerprint == *fingerprint &&
            std::all_of(record->entries.begin(), record->entries.end(), [](const auto& entry) {
                // A key-less or unreadable file is checked again: keys may have been installed.
                return entry.status == GameLibrary::Status::Ok;
            })) {
            library->SetRoot(path, root);
            return record->entries;
        }

        auto record = GameLibrary::ExtractFile(system, vfs, path, *library);
        ++files_read;
        record.root = root;
        library->Put(std::move(record));
        return library->Find(path)->entries;
    }

    void Refresh(std::vector<GameLibrary::GameEntry>& entries) {
        for (auto& entry : entries) {
            GameLibrary::RefreshLiveFields(entry, system, &play_time_manager);
        }
    }

    void Publish(const std::string& group, std::vector<GameLibrary::GameEntry> entries,
                 bool finish) {
        if (finish) {
            entries = GameLibrary::GroupByTitle(std::move(entries));
        }
        RecordEvent([group, rows = std::move(entries), finish](LibraryService& model) {
            model.UpsertEntries(group, rows);
            if (finish) {
                std::vector<std::string> keys;
                for (const auto& row : rows) {
                    keys.push_back(LibraryService::RowKey(group, row));
                }
                model.FinishGroup(group, keys);
            }
        });
    }

    void FillManualContentProvider(FileSys::ManualContentProvider& staging,
                                   const std::vector<std::string>& paths) {
        // Only NCAs and NSP/XCI containers register content (updates and DLC beside the games).
        for (const auto& path : paths) {
            if (stop_requested) {
                return;
            }
            const auto extension = Common::ToLower(std::string(
                Common::FS::GetExtensionFromFilename(ToUtf8(ToPath(path).filename()))));
            const bool is_nca = extension == "nca";
            const bool is_container = extension == "nsp" || extension == "nsz" ||
                                      extension == "xci" || extension == "xcz";
            if (!is_nca && !is_container) {
                continue;
            }
            const auto file = vfs->OpenFile(path, FileSys::OpenMode::Read);
            if (file == nullptr) {
                continue;
            }
            const auto file_type = Loader::IdentifyFile(file);
            if (file_type == Loader::FileType::NCA) {
                auto loader = Loader::GetLoader(system, file);
                u64 program_id = 0;
                if (loader != nullptr &&
                    loader->ReadProgramId(program_id) == Loader::ResultStatus::Success) {
                    staging.AddEntry(FileSys::TitleType::Application,
                                     FileSys::GetCRTypeFromNCAType(FileSys::NCA{file}.GetType()),
                                     program_id, file);
                }
            } else if (Settings::values.ext_content_from_game_dirs.GetValue() &&
                       (file_type == Loader::FileType::XCI || file_type == Loader::FileType::XCZ ||
                        file_type == Loader::FileType::NSP ||
                        file_type == Loader::FileType::NSZ)) {
                void(staging.AddEntriesFromContainer(file));
            }
        }
    }

    void ScanInstalledTitles(const ShellSettings::GameDir& game_dir) {
        using namespace FileSys;

        const auto& cache = system.GetContentProviderUnion();
        const auto slot = game_dir.path == "SDMC"       ? ContentProviderUnionSlot::SDMC
                          : game_dir.path == "UserNAND" ? ContentProviderUnionSlot::UserNAND
                                                        : ContentProviderUnionSlot::SysNAND;
        const auto installed_games = cache.ListEntriesFilterOrigin(slot, TitleType::Application,
                                                                   ContentRecordType::Program);

        std::vector<GameLibrary::GameEntry> entries;
        for (const auto& [entry_slot, game] : installed_games) {
            if (stop_requested) {
                return;
            }
            const auto file = cache.GetEntryUnparsed(game.title_id, game.type);
            if (file == nullptr) {
                continue;
            }
            const std::string path = file->GetFullPath();
            const auto fingerprint = GameLibrary::ComputeFingerprint(ToPath(path));
            if (auto record = library->Find(path);
                use_cache && record && fingerprint && record->fingerprint == *fingerprint) {
                seen.insert(path);
                entries.insert(entries.end(), record->entries.begin(), record->entries.end());
                continue;
            }
            const auto loader = Loader::GetLoader(system, file);
            u64 program_id = 0;
            if (loader == nullptr ||
                loader->ReadProgramId(program_id) != Loader::ResultStatus::Success) {
                continue;
            }
            // Stored like game files, so its icon is kept and the user can name it.
            GameLibrary::FileRecord record{.path = path, .root = game_dir.path};
            if (fingerprint) {
                record.fingerprint = *fingerprint;
            }
            record.entries.push_back(GameLibrary::ExtractInstalledTitle(
                system, file, program_id,
                cache.GetEntry(game.title_id, ContentRecordType::Control), *library));
            ++files_read;
            library->Put(std::move(record));
            seen.insert(path);
            const auto stored = library->Find(path)->entries;
            entries.insert(entries.end(), stored.begin(), stored.end());
        }
        complete_roots.push_back(game_dir.path);
        Refresh(entries);
        Publish(LibraryService::DirGroup(game_dir.path), std::move(entries), true);
    }

    std::vector<GameLibrary::GameEntry> MissingRootEntries(const std::string& root,
                                                           const std::string& reason) {
        std::vector<GameLibrary::GameEntry> entries;
        for (const auto& record : library->Records()) {
            if (record.root != root) {
                continue;
            }
            for (auto entry : record.entries) {
                entry.status = GameLibrary::Status::Missing;
                entry.status_reason = reason;
                entries.push_back(std::move(entry));
            }
        }
        Refresh(entries);
        return entries;
    }

    void ListGameDirectory(PendingRoot& pending) {
        const fs::path root = ToPath(pending.game_dir.path);
        std::error_code ec;
        if (!fs::is_directory(root, ec)) {
            pending.offline_reason = "The folder is not reachable (drive disconnected?).";
            return;
        }
        const auto result = GameLibrary::ScanDirectory(
            root, pending.game_dir.deep_scan,
            [&pending](const fs::path& path) { pending.candidates.push_back(ToUtf8(path)); },
            [this](const fs::path& dir) { Watch(dir); }, &stop_requested);
        if (!result.error.empty()) {
            pending.offline_reason = "The folder cannot be read: " + result.error;
            pending.candidates.clear();
            return;
        }
        pending.complete = result.complete;
    }

    void ScanGameDirectory(const PendingRoot& pending) {
        const std::string group = LibraryService::DirGroup(pending.game_dir.path);
        if (!pending.offline_reason.empty()) {
            // Unplugged drive or unreadable folder: keep its games visible as missing.
            Publish(group, MissingRootEntries(pending.game_dir.path, pending.offline_reason),
                    true);
            return;
        }

        std::vector<GameLibrary::GameEntry> entries;
        for (const auto& path : pending.candidates) {
            if (stop_requested) {
                return;
            }
            auto file_entries = LoadOrExtract(path, pending.game_dir.path);
            seen.insert(path);
            seen_canonical.insert(Canonical(path));
            if (!file_entries.empty()) {
                Refresh(file_entries);
                Publish(group, file_entries, false);
                entries.insert(entries.end(), file_entries.begin(), file_entries.end());
            }
        }
        if (pending.complete) {
            complete_roots.push_back(pending.game_dir.path);
        }
        Publish(group, std::move(entries), true);
    }

    void Watch(const fs::path& path) {
        // The mtime as listed, so the service can tell a real change from a report sent right
        // after watching starts.
        std::error_code ec;
        const s64 time = ModifiedTime(path, ec);
        const std::string watched = ToUtf8(path);
        if (watched_set.insert(watched).second) {
            watch_list.push_back(watched);
            watch_mtimes.push_back(time);
        }
    }

    void WatchNearestExisting(const fs::path& path) {
        // Not above a volume or the home folder: /, /Volumes, /Users and $HOME change all the
        // time. A game on a disconnected drive is then picked up by the next reload instead.
        const fs::path home = Common::FS::GetHomeDirectory();
        const auto too_broad = [&home](const fs::path& dir) {
            if (dir == dir.root_path() || dir == fs::path{"/Volumes"}) {
                return true;
            }
            // dir is home or one of its parents.
            return !home.empty() &&
                   std::mismatch(dir.begin(), dir.end(), home.begin(), home.end()).first ==
                       dir.end();
        };
        std::error_code ec;
        for (fs::path dir = path.parent_path(); !dir.empty(); dir = dir.parent_path()) {
            if (fs::is_directory(dir, ec)) {
                if (!too_broad(dir)) {
                    Watch(dir);
                }
                return;
            }
            if (dir == dir.parent_path()) {
                return;
            }
        }
    }

    void ResolveAddedGames() {
        for (const auto& item : added_games) {
            const fs::path path = ToPath(item);
            std::error_code ec;
            if (fs::is_directory(path, ec)) {
                // The dump's own folder and its ExeFS, not the folder holding it (e.g.
                // Downloads).
                if (const auto main = GameLibrary::ResolveLooseDump(path); !main.empty()) {
                    added_files.push_back(ToUtf8(main));
                    Watch(path);
                    Watch(main.parent_path());
                } else {
                    added_missing.push_back(path / "exefs" / "main");
                    Watch(path);
                }
            } else if (fs::exists(path, ec)) {
                added_files.push_back(ToUtf8(path));
                Watch(path); // The file itself.
            } else {
                // A dump folder was stored as its content folder, a file as itself. Watching
                // the nearest folder that exists brings it back when its drive is reconnected.
                added_missing.push_back(path.has_extension() ? path : path / "exefs" / "main");
                WatchNearestExisting(path);
            }
        }
    }

    void ScanAddedGames() {
        std::vector<GameLibrary::GameEntry> entries;
        for (const auto& path : added_files) {
            if (stop_requested) {
                return;
            }
            added_paths.insert(path);
            if (seen_canonical.contains(Canonical(path))) {
                continue; // Already listed under its game directory.
            }
            auto file_entries = LoadOrExtract(path, {});
            entries.insert(entries.end(), file_entries.begin(), file_entries.end());
        }
        for (const auto& path : added_missing) {
            const auto path_utf8 = ToUtf8(path);
            added_paths.insert(path_utf8);
            auto record = library->Find(path_utf8);
            auto file_entries = std::vector<GameLibrary::GameEntry>{MissingEntry(path)};
            if (record && !record->entries.empty()) {
                file_entries = record->entries;
            } else {
                file_entries.front().user_title = library->GetUserTitle(path_utf8, 0);
            }
            for (auto& entry : file_entries) {
                entry.status = GameLibrary::Status::Missing;
                entry.status_reason = "The file is not reachable (moved, deleted or on a "
                                      "disconnected drive).";
            }
            entries.insert(entries.end(), file_entries.begin(), file_entries.end());
        }
        Refresh(entries);
        Publish(AddedGamesGroup, std::move(entries), true);
    }

    void PruneLibrary() {
        std::set<std::string> configured_roots;
        for (const auto& game_dir : game_dirs) {
            configured_roots.insert(game_dir.path);
        }
        for (const auto& record : library->Records()) {
            bool keep;
            if (record.root.empty()) {
                keep = added_paths.contains(record.path);
            } else if (!configured_roots.contains(record.root)) {
                keep = false;
            } else if (Contains(complete_roots, record.root)) {
                keep = seen.contains(record.path);
            } else {
                keep = true; // Offline, unreadable or partly scanned root: keep what we knew.
            }
            // Names the user gave are kept separately (Store user titles) and never pruned.
            if (!keep) {
                library->Erase(record.path);
            }
        }
    }

    bool ProviderStage(std::vector<PendingRoot>& pending, bool fence_owner) {
        // Entries added after this (a boot registering its file) make the staged set stale.
        const u64 provider_generation = provider->Generation();

        // List everything first and build the content provider entries (updates and DLC in the
        // game folders) on the side; the shared provider is replaced in one step.
        std::vector<std::string> provider_candidates;
        for (const auto& game_dir : game_dirs) {
            if (stop_requested) {
                return false;
            }
            if (IsInstalledDir(game_dir.path)) {
                continue;
            }
            auto& root = pending.emplace_back(PendingRoot{.game_dir = game_dir});
            ListGameDirectory(root);
            provider_candidates.insert(provider_candidates.end(), root.candidates.begin(),
                                       root.candidates.end());
        }
        ResolveAddedGames();
        provider_candidates.insert(provider_candidates.end(), added_files.begin(),
                                   added_files.end());
        // A file listed twice (an added game inside a game folder, a symlink) registers once.
        std::set<std::string> unique_candidates;
        std::erase_if(provider_candidates, [&unique_candidates](const std::string& path) {
            return !unique_candidates.insert(Canonical(path)).second;
        });

        // A game booting or running keeps the content it booted with: a scan stages nothing
        // then, and ReplaceEntries checks the fence again under the provider lock. Only the
        // boot itself (fence_owner) refreshes the provider behind the fence.
        if (stop_requested || (!fence_owner && provider->IsBootFenced())) {
            return false;
        }
        FileSys::ManualContentProvider staging;
        FillManualContentProvider(staging, provider_candidates);
        if (stop_requested) {
            return false;
        }
        if (!provider->ReplaceEntries(staging, provider_generation, fence_owner)) {
            LOG_INFO(Frontend, "Game folder content not replaced (game booting or provider "
                               "changed during the scan)");
            return false;
        }
        content_commit->Commit(content_epoch, config_hash);
        return true;
    }

    void Run() {
        Common::SetCurrentThreadName("LibraryScan");
        const auto begin = std::chrono::steady_clock::now();
        if (!stop_requested) {
            std::vector<PendingRoot> pending;
            ProviderStage(pending, false);

            std::size_t next_pending = 0;
            for (const auto& game_dir : game_dirs) {
                if (stop_requested) {
                    break;
                }
                if (IsInstalledDir(game_dir.path)) {
                    ScanInstalledTitles(game_dir);
                } else if (next_pending < pending.size()) {
                    ScanGameDirectory(pending[next_pending++]);
                }
            }
            if (!stop_requested) {
                ScanAddedGames();
            }
            if (!stop_requested) {
                PruneLibrary();
                library->PruneIcons();
            }
            if (!skip_save) {
                library->Save();
            }
            LOG_INFO(Frontend, "Game library scan: {} files, {} read, {} ms{}",
                     seen.size() + added_paths.size(), files_read,
                     std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - begin)
                         .count(),
                     stop_requested ? " (cancelled)" : "");

            RecordEvent([watched = watch_list, mtimes = watch_mtimes](LibraryService& model) {
                model.DonePopulating(watched, mtimes);
            });
        }

        notify_finished();
    }

    LibraryService& service;
    std::shared_ptr<FileSys::VfsFilesystem> vfs;
    FileSys::ManualContentProvider* provider;
    const std::vector<ShellSettings::GameDir> game_dirs;
    const std::vector<std::string> added_games;
    std::shared_ptr<GameLibrary::Store> library;
    const PlayTime::PlayTimeManager& play_time_manager;
    Core::System& system;
    const bool use_cache;
    const u64 content_epoch;
    const u64 config_hash;
    std::shared_ptr<LibraryContentCommit> content_commit; ///< Set on a successful swap

    std::vector<std::string> watch_list;
    std::vector<s64> watch_mtimes; ///< mtime when listed, per watch_list entry
    std::set<std::string> watched_set;
    std::atomic_bool skip_save = false;
    std::set<std::string> seen;           ///< Files listed by a game directory or NAND scan
    std::set<std::string> seen_canonical; ///< The same, canonical (added-games dedupe)
    std::set<std::string> added_paths;    ///< Files the added games resolved to
    std::vector<std::string> added_files;
    std::vector<fs::path> added_missing;
    std::vector<std::string> complete_roots; ///< Roots whose vanished files may be pruned
    std::size_t files_read = 0;

    std::mutex lock;
    std::deque<std::function<void(LibraryService&)>> queued_events;
    std::atomic_bool stop_requested = false;
    std::atomic_bool events_posted = false;
    std::function<void()> notify_events;
    std::function<void()> notify_finished;
    std::thread thread;
};

LibraryService::LibraryService(std::shared_ptr<FileSys::VfsFilesystem> vfs_,
                               FileSys::ManualContentProvider* provider_,
                               const PlayTime::PlayTimeManager& play_time_manager_,
                               Core::System& system_, std::shared_ptr<GameLibrary::Store> store,
                               MainLoop loop_, const PathWatcherFactory& make_watcher,
                               Events events_)
    : vfs{std::move(vfs_)}, provider{provider_}, play_time_manager{play_time_manager_},
      system{system_}, library{std::move(store)}, loop{std::move(loop_)},
      events{std::move(events_)}, content_commit{std::make_shared<LibraryContentCommit>()},
      title_writer{std::make_unique<TitleWriter>()} {
    watcher = make_watcher([this](const std::string& path) { OnPathChanged(path); });
    external_watcher = make_watcher([this](const std::string&) { RefreshExternalContent(); });
    ResetExternalWatcher();
}

LibraryService::~LibraryService() {
    *alive = false;
    StopScan(true);
}

void LibraryService::Post(std::function<void()> work) {
    loop.post([token = std::weak_ptr<bool>{alive}, work = std::move(work)] {
        if (const auto here = token.lock(); here && *here) {
            work();
        }
    });
}

void LibraryService::PostAfter(int milliseconds, std::function<void()> work) {
    loop.post_after(milliseconds, [token = std::weak_ptr<bool>{alive}, work = std::move(work)] {
        if (const auto here = token.lock(); here && *here) {
            work();
        }
    });
}

void LibraryService::Changed() const {
    if (events.changed) {
        events.changed();
    }
}

void LibraryService::OnPathChanged(const std::string& path) {
    // A watcher may report a folder once right after watching starts although nothing changed:
    // only that first report, shortly after the folder was added and with the mtime the scan
    // listed, is ignored.
    if (const auto it = fresh_watches.find(path); it != fresh_watches.end()) {
        const auto fresh = it->second;
        fresh_watches.erase(it);
        std::error_code ec;
        const s64 mtime = ModifiedTime(ToPath(path), ec);
        if (!ec && std::chrono::steady_clock::now() - fresh.added < std::chrono::seconds{5} &&
            mtime == fresh.listed_mtime) {
            return;
        }
    }
    // Stale at once: a boot before the debounced reload refreshes the content itself.
    MarkContentStale();
    // Copying or unpacking a game changes its folder many times; reload once it settles.
    PostAfter(1500, [this, change = ++refresh_debounce] {
        if (change == refresh_debounce) {
            RefreshGameDirectory();
        }
    });
}

void LibraryService::StopScan(bool shutdown) {
    restart_pending = false;
    if (current_scan != nullptr) {
        current_scan->Stop(shutdown);
        current_scan.reset();
    }
}

std::string LibraryService::DirGroup(const std::string& path) {
    return "dir:" + path;
}

std::string LibraryService::RowKey(const std::string& group, const GameLibrary::GameEntry& entry) {
    return entry.program_id != 0 ? fmt::format("{}|{:016x}", group, entry.program_id)
                                 : fmt::format("{}|path:{}", group, entry.path);
}

void LibraryService::Populate() {
    Changed(); // A scan is asked for.
    MarkContentStale();

    std::vector<std::string> key;
    for (const auto& game_dir : ShellSettings::values.game_dirs) {
        key.push_back(game_dir.path);
    }
    if (!layout_built || key != layout_key) {
        layout_key = key;
        layout_built = true;
        ResetRows();
        ShowStoredLibrary();
        Changed();
    }

    if (current_scan != nullptr) {
        // Let the running scan wind down off the main thread; it starts the next one when done.
        current_scan->Cancel();
        restart_pending = true;
        return;
    }
    StartScan();
}

u64 LibraryService::ConfigHash() {
    // Everything that decides which files register content: game folders (and their scan
    // depth), the added games and whether game folders provide updates/DLC at all.
    std::string parts{Settings::values.ext_content_from_game_dirs.GetValue() ? "1" : "0"};
    for (const auto& game_dir : ShellSettings::values.game_dirs) {
        parts.push_back('\0');
        parts += game_dir.path;
        if (game_dir.deep_scan) {
            parts += "|deep";
        }
    }
    for (const auto& added : ShellSettings::values.added_games) {
        parts.push_back('\0');
        parts += added;
    }
    return static_cast<u64>(std::hash<std::string>{}(parts)) | 1; // Never 0 ("nothing committed").
}

void LibraryService::MarkContentStale() {
    ++content_epoch;
}

bool LibraryService::ContentStale() const {
    return !content_commit->Matches(content_epoch, ConfigHash());
}

void LibraryService::ReleaseOrphanedFence() {
    // Only once the core is off: until then the abandoned session may still use the content.
    if (orphaned_fence && !orphaned_for_good && !system.IsPoweredOn()) {
        orphaned_fence = false;
        provider->SetBootFence(false);
        LOG_INFO(Frontend, "Core powered off: game list reloads again");
    }
}

void LibraryService::StartScan() {
    ReleaseOrphanedFence();
    if (provider->IsBootFenced() || suspend_depth > 0) {
        // A game is booting or running, or an installer is at work: run afterwards.
        restart_pending = true;
        return;
    }
    restart_pending = false;
    if (recreate_factories) {
        // No scan is running now, so nothing reads the old factories; a game booting in the
        // meantime keeps them (checked under the provider lock).
        if (provider->RunIfNotFenced(
                [this] { system.GetFileSystemController().CreateFactories(*vfs); })) {
            recreate_factories = false;
        }
    }

    const u64 id = next_scan_id++;
    current_scan = std::make_unique<LibraryScan>(
        id, *this, vfs, provider, ShellSettings::values.game_dirs,
        ShellSettings::values.added_games, library, play_time_manager, system, content_epoch,
        ConfigHash(), content_commit);
    // StopScan may delete the scan while its calls are still queued: they carry its number.
    const auto to_main = [token = std::weak_ptr<bool>{alive}, post = loop.post,
                          this](void (LibraryService::*method)(u64), u64 scan_id) {
        post([token, this, method, scan_id] {
            if (const auto here = token.lock(); here && *here) {
                (this->*method)(scan_id);
            }
        });
    };
    current_scan->Start([to_main, id] { to_main(&LibraryService::OnScanEvents, id); },
                        [to_main, id] { to_main(&LibraryService::OnScanFinished, id); });
}

void LibraryService::OnBootStarted(bool refresh_provider) {
    // From here until emulation has stopped the content provider and the file system factories
    // stay as the game booted with them, and no scan runs next to the game.
    provider->SetBootFence(true);
    StopScan();
    // The boot registers its own file: afterwards the content is no longer what a scan
    // committed, whatever happens here.
    SCOPE_EXIT {
        MarkContentStale();
    };
    // Restart / ExecuteProgram keep the session's factories and provider; nothing is touched
    // while an abandoned session may still use them (the frontend refuses such boots anyway).
    if (!refresh_provider || orphaned_fence) {
        return;
    }
    // The previous session has stopped and no scan runs: factory recreation deferred by a
    // reload (installed keys or firmware, changed folders) happens now, before the provider
    // refresh.
    if (recreate_factories) {
        LOG_INFO(Frontend, "Recreating the file system factories before the boot");
        system.GetFileSystemController().CreateFactories(*vfs);
        recreate_factories = false;
    }
    if (!ContentStale()) {
        return;
    }
    // No scan registered the updates and DLC of the game folders since the content may have
    // changed (first scan still running or cancelled, folders changed, a previous boot added
    // its file): do that step here, synchronously.
    LOG_INFO(Frontend, "Registering game folder content before the boot");
    LibraryScan stage{0,
                      *this,
                      vfs,
                      provider,
                      ShellSettings::values.game_dirs,
                      ShellSettings::values.added_games,
                      library,
                      play_time_manager,
                      system,
                      content_epoch,
                      ConfigHash(),
                      content_commit};
    stage.RefreshProviderForBoot();
}

void LibraryService::OnBootEnded() {
    if (orphaned_for_good) {
        return;
    }
    provider->SetBootFence(false);
    orphaned_fence = false;
    // Play times changed and reloads were deferred while the game ran.
    Populate();
}

void LibraryService::OnBootOrphaned(bool release_when_off) {
    orphaned_fence = true;
    orphaned_for_good = orphaned_for_good || !release_when_off;
    MarkContentStale();
    ReleaseOrphanedFence();
    if (!provider->IsBootFenced()) {
        Populate();
    }
}

void LibraryService::SuspendScans() {
    if (suspend_depth++ == 0) {
        const bool was_scanning = current_scan != nullptr || restart_pending;
        StopScan();
        restart_pending = was_scanning;
    }
}

void LibraryService::ResumeScans() {
    if (--suspend_depth == 0 && restart_pending) {
        Populate();
    }
}

void LibraryService::OnScanFinished(u64 scan_id) {
    if (current_scan == nullptr || current_scan->id != scan_id) {
        return; // Stopped and deleted meanwhile.
    }
    current_scan->ProcessEvents();
    // The scan's thread has made its last call: joining it does not wait.
    current_scan.reset();
    if (restart_pending) {
        StartScan();
    }
    if (current_scan == nullptr) {
        Changed(); // No scan runs any more.
    }
}

void LibraryService::OnScanEvents(u64 scan_id) {
    if (current_scan != nullptr && current_scan->id == scan_id) {
        current_scan->ProcessEvents();
    }
}

void LibraryService::ResetRows() {
    groups.clear();
    game_rows.clear();
    for (const auto& game_dir : ShellSettings::values.game_dirs) {
        groups.push_back({DirGroup(game_dir.path), game_dir.path, {}});
    }
    groups.push_back({AddedGamesGroup, {}, {}});
}

LibraryService::Group* LibraryService::FindGroup(const std::string& name) {
    for (auto& group : groups) {
        if (group.name == name) {
            return &group;
        }
    }
    return nullptr;
}

void LibraryService::ShowStoredLibrary() {
    // The stored records are shown right away; the scan then refreshes them in place.
    std::unordered_map<std::string, std::vector<GameLibrary::GameEntry>> stored;
    std::set<std::string> dir_roots;
    for (const auto& game_dir : ShellSettings::values.game_dirs) {
        dir_roots.insert(game_dir.path);
    }
    for (const auto& record : library->Records()) {
        std::string group;
        if (record.root.empty()) {
            group = AddedGamesGroup;
        } else if (dir_roots.contains(record.root)) {
            group = DirGroup(record.root);
        } else {
            continue;
        }
        for (auto entry : record.entries) {
            if (entry.program_id != 0) {
                entry.play_time = play_time_manager.GetPlayTime(entry.program_id);
                entry.last_played = Core::LaunchTimestampCache::GetLastLaunched(entry.program_id);
                entry.launch_count = Core::LaunchTimestampCache::GetLaunchCount(entry.program_id);
            }
            stored[group].push_back(std::move(entry));
        }
    }
    for (auto& [group, entries] : stored) {
        UpsertEntries(group, GameLibrary::GroupByTitle(std::move(entries)));
    }
}

void LibraryService::UpsertEntries(const std::string& group,
                                   const std::vector<GameLibrary::GameEntry>& rows) {
    for (auto entry : rows) {
        // The scan may have copied the entry before the user renamed it: the store decides.
        entry.user_title = library->GetUserTitle(entry.path, entry.program_id);
        for (const auto& other : entry.other_paths) {
            if (!entry.user_title.empty()) {
                break;
            }
            entry.user_title = library->GetUserTitle(other, entry.program_id);
        }
        const std::string key = RowKey(group, entry);
        if (const auto it = game_rows.find(key); it != game_rows.end()) {
            it->second.second->entry = std::move(entry);
            continue;
        }
        Group* const parent = FindGroup(group);
        if (parent == nullptr) {
            continue; // A folder that is no longer configured.
        }
        parent->rows.push_back({key, std::move(entry)});
        game_rows.emplace(key, RowRef{parent, std::prev(parent->rows.end())});
    }
    Changed();
}

void LibraryService::FinishGroup(const std::string& group, const std::vector<std::string>& keys) {
    const std::set<std::string> keep{keys.begin(), keys.end()};
    const std::string prefix = group + '|';
    for (auto it = game_rows.begin(); it != game_rows.end();) {
        if (!it->first.starts_with(prefix) || keep.contains(it->first)) {
            ++it;
            continue;
        }
        it->second.first->rows.erase(it->second.second);
        it = game_rows.erase(it);
    }
    Changed();
}

void LibraryService::DonePopulating(const std::vector<std::string>& watch_list,
                                    const std::vector<s64>& mtimes) {
    // Folders watched from now on get their first, possibly spurious report filtered.
    const auto watched_paths = watcher->Paths();
    const std::set<std::string> watched{watched_paths.begin(), watched_paths.end()};
    // A bound on the watches (each holds a file descriptor).
    constexpr std::size_t LimitWatches = 5000;
    std::vector<std::string> watch{watch_list.begin(),
                                   watch_list.begin() + static_cast<std::ptrdiff_t>((std::min)(
                                                            watch_list.size(), LimitWatches))};
    for (std::size_t i = 0; i < watch.size(); ++i) {
        if (!watched.contains(watch[i])) {
            fresh_watches[watch[i]] =
                FreshWatch{i < mtimes.size() ? mtimes[i] : 0, std::chrono::steady_clock::now()};
        }
    }
    // Paths not in the new list are no longer watched, new ones are.
    watcher->SetPaths(watch);
    Changed();
}

std::vector<LibraryService::Game> LibraryService::Games() const {
    std::vector<Game> games;
    std::set<std::string> seen;
    for (const auto& group : groups) {
        for (const auto& row : group.rows) {
            if (!seen.insert(row.entry.path).second) {
                continue;
            }
            games.push_back({row.entry, group.folder});
        }
    }
    return games;
}

u64 LibraryService::ProgramId(const std::string& path) const {
    for (const auto& group : groups) {
        for (const auto& row : group.rows) {
            if (row.entry.path == path) {
                return row.entry.program_id;
            }
        }
    }
    return 0;
}

std::string LibraryService::Title(const std::string& path) const {
    for (const auto& group : groups) {
        for (const auto& row : group.rows) {
            if (row.entry.path == path) {
                return row.entry.DisplayTitle();
            }
        }
    }
    return {};
}

void LibraryService::ToggleFavorite(u64 program_id) {
    auto& favorites = ShellSettings::values.favorited_ids;
    if (const auto it = std::find(favorites.begin(), favorites.end(), program_id);
        it == favorites.end()) {
        favorites.push_back(program_id);
    } else {
        favorites.erase(it);
    }
    if (events.save_config) {
        events.save_config();
    }
}

void LibraryService::SetUserTitle(const std::string& path, u64 program_id,
                                  const std::string& title) {
    const std::string name = Trimmed(title);
    std::vector<std::string> paths{path};
    std::vector<std::string> row_keys;
    for (const auto& [key, ref] : game_rows) {
        const auto& entry = ref.second->entry;
        if (entry.path != path || entry.program_id != program_id) {
            continue;
        }
        row_keys.push_back(key);
        // The name belongs to the title: set or clear it for every file of the row, so an old
        // name on another file does not come back.
        paths.insert(paths.end(), entry.other_paths.begin(), entry.other_paths.end());
    }
    const std::string key = TitleKey(program_id, path);
    // One number series for all edits: the store leaves a path alone that a newer edit named.
    const u64 generation = ++title_generation;
    title_edits[key] = generation;

    const auto show = [this, row_keys](const std::string& shown) {
        for (const auto& row_key : row_keys) {
            if (const auto it = game_rows.find(row_key); it != game_rows.end()) {
                it->second.second->entry.user_title = shown; // (A removed row is skipped.)
            }
        }
        Changed();
    };
    show(name);

    // Saving flushes the file to the disk: off the main thread, on one thread so the saves run
    // in the order of the edits. A failed save has already been undone in the store; the row
    // shows the store's name again unless a newer edit of the game is under way.
    using TitleSave = GameLibrary::Store::TitleSave;
    title_writer->Add([this, token = std::weak_ptr<bool>{alive}, post = loop.post,
                       store = library, paths, program_id, key, generation, name, show] {
        const TitleSave result = store->SetUserTitles(paths, program_id, name, true, generation);
        post([this, token, store, result, paths, program_id, key, generation, name, show] {
            const auto here = token.lock();
            if (!here || !*here) {
                return;
            }
            const auto edit = title_edits.find(key);
            if (result != TitleSave::NotSaved || edit == title_edits.end() ||
                edit->second != generation) {
                return;
            }
            show(store->GetUserTitle(paths.front(), program_id));
            if (events.title_not_saved) {
                events.title_not_saved(name, store->UserTitlesProblem());
            }
        });
    });
}

LibraryService::AddResult LibraryService::AddGames(const std::vector<std::string>& paths) {
    auto& values = ShellSettings::values;
    const auto previous_added = values.added_games;
    const auto previous_dirs = values.game_dirs;
    bool changed = false;
    for (const std::string& item : paths) {
        const fs::path path = ToPath(item);
        std::error_code ec;
        if (!fs::exists(path, ec)) {
            continue;
        }
        const std::string absolute = ToUtf8(fs::absolute(path, ec).lexically_normal());
        if (const auto main = GameLibrary::ResolveLooseDump(path); !main.empty()) {
            // A picked ExeFS folder or main file stands for the whole dump.
            const std::string root = ToUtf8(GameLibrary::LooseDumpRoot(main));
            if (!Contains(values.added_games, root)) {
                values.added_games.push_back(root);
                changed = true;
            }
        } else if (fs::is_directory(path, ec)) {
            // A folder of games: scanned with its subfolders (bounded, see ScanDirectory).
            std::string folder = absolute;
            while (folder.size() > 1 && folder.back() == '/') {
                folder.pop_back();
            }
            const ShellSettings::GameDir game_dir{folder, true, true};
            if (std::find(values.game_dirs.begin(), values.game_dirs.end(), game_dir) ==
                values.game_dirs.end()) {
                values.game_dirs.push_back(game_dir);
                changed = true;
            }
        } else if (std::string extension = ToUtf8(path.extension());
                   !extension.empty() && GameLibrary::IsGameFileExtension(extension.substr(1))) {
            if (!Contains(values.added_games, absolute)) {
                values.added_games.push_back(absolute);
                changed = true;
            }
        } else {
            LOG_WARNING(Frontend, "Not a game file, not added: {}", item);
        }
    }
    if (!changed) {
        return AddResult::Unchanged;
    }
    if (events.save_config && !events.save_config()) {
        values.added_games = previous_added;
        values.game_dirs = previous_dirs;
        // Put the previous lists back into the in-memory config too, so a later save of any
        // setting cannot publish the failed change (this tries to write the old state).
        events.save_config();
        return AddResult::NotSaved;
    }
    // While a game runs the scan is deferred until it has stopped (boot fence).
    Populate();
    return AddResult::Added;
}

bool LibraryService::IsAddedGame(const std::string& path) const {
    return !AddedGameItem(path).empty();
}

bool LibraryService::RemoveAddedGame(const std::string& path) {
    const std::string item = AddedGameItem(path);
    if (item.empty()) {
        return true;
    }
    auto& added = ShellSettings::values.added_games;
    const auto previous = added;
    std::erase(added, item);
    if (events.save_config && !events.save_config()) {
        added = previous;
        events.save_config(); // The in-memory config gets the previous list back too.
        return false;
    }
    Populate();
    return true;
}

void LibraryService::SeedAddedGames() {
    auto& values = ShellSettings::values;
    if (values.added_games_seeded) {
        return;
    }
    // Games opened before the library kept individual files: start the list with them.
    for (const std::string& file : values.recent_files) {
        const fs::path path = ToPath(file);
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) {
            continue;
        }
        std::string item = file;
        if (const auto main = GameLibrary::ResolveLooseDump(path); !main.empty()) {
            item = ToUtf8(GameLibrary::LooseDumpRoot(main));
        } else if (const std::string extension = ToUtf8(path.extension());
                   extension.empty() || !GameLibrary::IsGameFileExtension(extension.substr(1))) {
            continue;
        }
        if (!Contains(values.added_games, item)) {
            values.added_games.push_back(item);
        }
    }
    values.added_games_seeded = true;
}

void LibraryService::Repopulate() {
    // CreateFactories replaces the content providers a running game reads from: while a game
    // boots or runs the reload (with the factories) is kept pending and OnBootEnded runs it.
    recreate_factories = true;
    MarkContentStale();
    ReleaseOrphanedFence();
    if (provider->IsBootFenced() || suspend_depth > 0) {
        LOG_INFO(Frontend, "Game list reload deferred until the {} ends",
                 suspend_depth > 0 ? "installation" : "game");
        restart_pending = true;
        return;
    }
    Populate();
}

void LibraryService::RefreshGameDirectory() {
    ResetExternalWatcher();
    if (!ShellSettings::values.game_dirs.empty() && layout_built) {
        LOG_INFO(Frontend, "Change detected in the games directory. Reloading game list.");
        Repopulate();
    }
}

void LibraryService::RefreshExternalContent() {
    if (!ShellSettings::values.game_dirs.empty() && layout_built) {
        // Updates and DLC are looked up again on every scan.
        LOG_INFO(Frontend, "External content directory changed. Reloading game list.");
        Repopulate();
    }
}

void LibraryService::ResetExternalWatcher() {
    external_watcher->SetPaths(Settings::values.external_content_dirs);
}

} // namespace FrontendCommon
