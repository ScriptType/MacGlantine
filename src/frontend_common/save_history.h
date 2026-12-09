// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Save history: copies of a game's save kept in a vault, so an earlier save can be brought back.
//
// Vault: <root>/<TID16>/<id>/ with save/<the save folders' paths below the NAND root> and
// meta.json, which is written last: a folder without it is incomplete and never listed. While a
// copy is made the folder is <id>.partial. A restore replaces the live save folders by atomic
// swaps (renamex_np RENAME_SWAP) under a durable journal (<root>/restore-journal.json); an
// interrupted restore is rolled back by RecoverAtStart, which runs before any game can start.
// While a journal exists nothing else changes the vault or the title's save (and the host does
// not start that game).
//
// Not thread-safe: the host runs every call on one serial queue. Only the account save of the
// user who played and the device save of a title are kept: every path must be one of that
// title's save folders in the classic or the newer layout (ValidSavePath).

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace FileSys {
class VfsDirectory;
}

namespace FrontendCommon::SaveHistory {

enum class Kind { Session, BeforeRestore, BeforeMoveIn };

struct Meta {
    Kind kind{Kind::Session};
    u64 program_id{};
    /// Order of the title's copies (1, 2, ...): newest = highest, whatever the clock said.
    u64 seq{};
    std::string title;
    std::string user_uuid;
    std::string user_name;
    s64 started{};
    s64 ended{};
    u64 played_seconds{};
    /// Save folders kept in save/ (relative to the NAND root).
    std::vector<std::string> paths;
    /// Save folders that did not exist when the copy was taken (a restore removes them).
    std::vector<std::string> absent;
    u64 bytes{};
    /// Contents of save/ (TreeHash): what a restore checks its staged copy against.
    std::string tree_hash;
    /// What the copy stands for: tree_hash, the absent folders and the user (dedupe).
    std::string state_hash;
    /// Sizes, dates and file ids of the live folders when they were last seen equal to this
    /// copy: a game start compares this first and hashes only when it differs.
    std::string stat_sig;
    std::string picture;
    std::string app_version;
    /// Taken at a game start, not at a clean stop (the last session may have ended in a crash).
    bool unclean{};
    /// Kind::BeforeRestore: the copy that was restored over the save kept here.
    std::string restored;
};

struct Entry {
    std::string id;
    Meta meta;
};

/// What a new copy is taken of, and its record.
struct Source {
    Kind kind{Kind::Session};
    u64 program_id{};
    std::string title;
    std::string user_uuid;
    std::string user_name;
    s64 started{};
    s64 ended{};
    u64 played_seconds{};
    /// The title's save folders (relative to the NAND root), present or not.
    std::vector<std::string> paths;
    std::string app_version;
    bool unclean{};
    /// A picture of the session's last moment (a JPEG in the vault, PendingPicture): moved to
    /// the copy it belongs to (a new one, or the last one when the game did not save), or to
    /// LatestOf's latest.jpg when the title has no save. "" = none.
    std::filesystem::path picture;
    /// Kind::BeforeRestore: Meta::restored.
    std::string restored;
};

enum class SnapshotResult {
    Failed,  ///< Nothing kept (logged); the live save is never touched.
    NoSave,  ///< The title has no save folder: nothing to keep.
    Same,    ///< Equal to the newest copy (a game start: or to the copy last restored).
    Made,
};

class Vault {
public:
    /// root: <EdenDir>/sessions; nand: the NAND folder the save paths are relative to.
    Vault(std::filesystem::path root, std::filesystem::path nand);

    /// Kind::Session at a clean stop: equal to the newest copy -> its record is updated (ended,
    /// played_seconds added, picture). Kind::Session with `unclean` (game start): nothing
    /// happens when the newest copy, or the copy restored last, has the same contents. Other
    /// kinds always make a copy (also of a title without save folders: the record lists them as
    /// absent). Session copies prune the title. Refused while a restore journal exists.
    SnapshotResult Snapshot(const Source& source, std::string* made_id = nullptr);

    /// The title's complete copies, newest first.
    std::vector<Entry> List(u64 program_id) const;
    /// Titles with a folder in the vault.
    std::vector<u64> Titles() const;

    /// Where the picture of the running session goes until a copy takes it.
    std::filesystem::path PendingPicture(u64 program_id) const;
    /// The picture of a kept copy ("" when it has none).
    std::filesystem::path PictureOf(u64 program_id, const Entry& entry) const;

    struct Latest {
        s64 ended{};          ///< End of the newest session copy (0: none)
        u64 played_seconds{}; ///< Its play time
        std::filesystem::path picture; ///< The newest picture of the title ("" = none)
    };
    Latest LatestOf(u64 program_id) const;

    /// Replaces the live save folders with copy `id`; the save it replaces is kept first as a
    /// Kind::BeforeRestore copy (the undo). `current_paths`: the title's save folders as the
    /// game reads them now (SavePaths for the copy's user): a copy taken in the other layout
    /// goes to these. "" on success, else the reason (English).
    /// `all_layouts`: the same saves in every layout the game could read (AllSavePaths): a save
    /// the copy did not have is removed from all of them, so no older layout shows through.
    std::string Restore(u64 program_id, const std::string& id,
                        const std::vector<std::string>& current_paths,
                        const std::vector<std::string>& all_layouts, s64 now,
                        const std::string& app_version);
    /// The copy Undo restores: the newest Kind::BeforeRestore copy (nothing when there is none).
    const Entry* UndoEntry(const std::vector<Entry>& entries) const;
    /// Deletes every copy of the title; the live save is not touched. "" or the reason.
    std::string Clear(u64 program_id);

    /// Deletes copies the retention rule does not keep (PruneSelection).
    void Prune(u64 program_id, s64 now);

    struct Recovery {
        bool rolled_back{}; ///< An interrupted restore was undone: the save is as before it.
        bool failed{};      ///< It could not be undone: journal and staging kept (Pending).
        bool finished{};    ///< It was committed already: it stands, its leftovers were tidied.
        u64 program_id{};   ///< The title of the interrupted restore
    };
    /// At app start, before any game can start: rolls an interrupted restore back and removes
    /// leftovers (.partial, .trash-*, the restore staging folder, folders without meta.json).
    /// Fails closed: on any error the journal and staging stay and Pending names the title.
    Recovery RecoverAtStart();
    /// The title of a restore journal that is still there (0: none). Its game must not start.
    u64 Pending() const;
    /// After a failed recovery, at the user's word: the save stays as it is on disk; the journal
    /// and the staging folder (which may hold the earlier save) are moved aside, never deleted
    /// (<root>/kept-<stamp>.json, <NAND>/user/.glantine-kept-<stamp>). "" or the reason.
    std::string KeepAsIs();

    const std::filesystem::path& Root() const {
        return root;
    }

private:
    std::filesystem::path TitleDir(u64 program_id) const;
    std::filesystem::path JournalPath() const;
    std::filesystem::path StagingRoot() const;
    std::string NewId(const std::filesystem::path& title_dir, s64 when) const;
    u64 NextSeq(u64 program_id) const;
    /// Snapshot without the journal check; `forced_id`: the folder name (a restore's undo).
    SnapshotResult Take(const Source& source, std::string* made_id, const std::string& forced_id);
    bool RemoveEntry(const std::filesystem::path& title_dir, const std::string& id);
    /// A committed restore's journal: removed, then (once that is flushed) its staging folder.
    /// False: the journal is still there (Pending; the next start tries again).
    bool FinishCommitted(const std::string& undo_id);

    std::filesystem::path root;
    std::filesystem::path nand;
};

/// Ids of `entries` (one title) the retention rule does not keep at `now`. "Recent" = ended on
/// one of the last 30 local calendar days (today included):
/// - the 10 newest session copies, and the newest session copy of each recent day;
/// - the newest before-restore copy (the undo), and the recent others;
/// - recent before-move-in copies;
/// - never the newest copy of any kind.
std::vector<std::string> PruneSelection(const std::vector<Entry>& entries, s64 now);

/// sha256 (hex) over the sorted entries of the folders (relative path, type, size, contents or
/// link target; length-prefixed records), each folder under its `rel` name. Links are never
/// followed. "" on any read error.
std::string TreeHash(const std::vector<std::pair<std::string, std::filesystem::path>>& folders,
                     u64* bytes = nullptr);

/// One of the title's save folders, relative to the NAND root:
///   user/save/0000000000000000/<user, 32 hex>/<TID>       (classic; user 0 = device save)
///   user/save/account/<user uuid, 32 hex>/<TID & ~0xFF>/0 (newer layout)
///   user/save/device/<TID & ~0xFF>/0
bool ValidSavePath(std::string_view rel, u64 program_id);
/// The account save (true) or the device save (false) of a ValidSavePath.
bool IsAccountSave(std::string_view rel);
/// A vault folder id ("YYYYMMDD-HHMMSS-xxxx").
bool ValidId(std::string_view id);

std::string_view KindName(Kind kind);

/// EDEN_NX2_HISTORY_FAULT=<step> (tests): the process ends at that step.
void FaultPoint(std::string_view step);
/// EDEN_NX2_HISTORY_FAULT=<step> (tests): true = that step is to fail (a write, a remove).
bool FaultFails(std::string_view step);

// ---- Save paths (save_history_paths.cpp) ----------------------------------------------------
// The paths the core uses for a title's saves (SaveDataFactory::GetFullPath: the newer
// account/<uuid>/ and device/ layout when it exists, else the classic one), relative to the
// NAND root ("user/save/..."). `save_dir` is the NAND root as a VFS folder.

std::string AccountSavePath(const std::shared_ptr<FileSys::VfsDirectory>& save_dir, u64 program_id,
                            u128 user);
std::string DeviceSavePath(const std::shared_ptr<FileSys::VfsDirectory>& save_dir, u64 program_id);
/// The account save of `user` (none when `user` is zero) and the device save.
std::vector<std::string> SavePaths(const std::shared_ptr<FileSys::VfsDirectory>& save_dir,
                                   u64 program_id, u128 user);
/// The account save of `user` and the device save in both layouts, present or not.
std::vector<std::string> AllSavePaths(u64 program_id, u128 user);

} // namespace FrontendCommon::SaveHistory
