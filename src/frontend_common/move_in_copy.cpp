// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Move-in copy: manifest, actions, undo and recovery (move_in.h, "Copy").
//
// Safety rules of this file:
// - A source is only read: its files are cloned or read through descriptors opened read-only
//   without following links; nothing else touches it.
// - Every write, rename, swap or removal goes through the helpers below, which refuse any path
//   outside our data, NAND and save folders (Ours).
// - A save is replaced by an atomic swap (renamex_np RENAME_SWAP) of a staged copy on the same
//   volume; the swapped-out save stays as the undo image until the move-in is undone.
// - Undo and recovery find out from the file system what has happened (content hashes), so a
//   crash in the middle of either can simply be followed by another run.
// - A save played since the move-in is never removed by Undo: it stays, with the undo image.

#include "frontend_common/move_in.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>

#include <copyfile.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <stdio.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/cityhash.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "frontend_common/atomic_file.h"

namespace MoveIn {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr const char* KeyFiles[] = {"prod.keys", "title.keys", "key_retail.bin"};
constexpr int MaxNcaParts = 64;

fs::path DataDir() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir);
}
fs::path NandDir() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir);
}
fs::path SaveDir() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::SaveDir);
}
fs::path ManifestsDir() {
    return DataDir() / "move-in";
}
/// Staged copies and undo images of saves: on the saves' volume, so the swap is a rename.
fs::path StagingDir() {
    return SaveDir() / "user" / ".glantine-movein";
}
/// The firmware is staged next to the NAND it goes to.
fs::path FirmwareStagingDir() {
    return NandDir() / "user" / ".glantine-movein";
}
fs::path RegisteredDir() {
    return NandDir() / "system" / "Contents" / "registered";
}

std::string Utf8(const fs::path& path) {
    return Common::FS::PathToUTF8String(path);
}

std::string Hex(u64 value) {
    return fmt::format("{:016X}", value);
}

// Manifest fields: read without throwing (a damaged manifest must not stop the app).
std::string Str(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->get<std::string>() : std::string{};
}
u64 U64(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_number_unsigned() ? it->get<u64>() : 0;
}
s64 S64(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_number_integer() ? it->get<s64>() : 0;
}
bool Bool(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_boolean() && it->get<bool>();
}
std::vector<std::string> Strings(const json& object, const char* key) {
    std::vector<std::string> out;
    const auto it = object.find(key);
    if (it != object.end() && it->is_array()) {
        for (const auto& item : *it) {
            if (item.is_string()) {
                out.push_back(item.get<std::string>());
            }
        }
    }
    return out;
}
u64 ProgramId(const json& action) {
    return std::strtoull(Str(action, "program_id").c_str(), nullptr, 16);
}

bool Exists(const fs::path& path) {
    std::error_code ec;
    return fs::exists(fs::symlink_status(path, ec)) && !ec;
}

bool IsDir(const fs::path& path) {
    std::error_code ec;
    return fs::is_directory(fs::symlink_status(path, ec)) && !ec;
}

bool IsFile(const fs::path& path) {
    std::error_code ec;
    return fs::is_regular_file(fs::symlink_status(path, ec)) && !ec;
}

bool NonEmptyDir(const fs::path& path) {
    std::error_code ec;
    return IsDir(path) && !fs::is_empty(path, ec) && !ec;
}

/// `path` lies strictly inside `root`, both resolved (links of their existing part followed).
bool Within(const fs::path& path, const fs::path& root) {
    if (path.empty() || !path.is_absolute() || root.empty()) {
        return false;
    }
    std::error_code ec;
    const auto resolved = fs::weakly_canonical(path, ec);
    const auto base = ec ? fs::path{} : fs::weakly_canonical(root, ec);
    if (ec || base.empty()) {
        return false;
    }
    const auto [end, _] = std::mismatch(base.begin(), base.end(), resolved.begin(), resolved.end());
    return end == base.end() && resolved != base;
}

// ---- Guarded destructive calls -------------------------------------------------------------------

/// Inside our data folder, our NAND or our save folder (both may be set elsewhere).
bool Ours(const fs::path& path) {
    return Within(path, DataDir()) || Within(path, NandDir()) || Within(path, SaveDir());
}

bool Refused(std::string_view what, const fs::path& path) {
    LOG_CRITICAL(Frontend, "Move-in: refused to {} {}: not inside the data folder", what, Utf8(path));
    return false;
}

bool Remove(const fs::path& path) {
    if (!Ours(path)) {
        return Refused("remove", path);
    }
    std::error_code ec;
    fs::remove_all(path, ec);
    if (ec) {
        LOG_ERROR(Frontend, "Move-in: cannot remove {}: {}", Utf8(path), ec.message());
    }
    return !ec;
}

bool Rename(const fs::path& from, const fs::path& to) {
    if (!Ours(from) || !Ours(to)) {
        return Refused("rename", !Ours(from) ? from : to);
    }
    if (std::rename(from.c_str(), to.c_str()) != 0) {
        LOG_ERROR(Frontend, "Move-in: cannot rename {} to {}: {}", Utf8(from), Utf8(to),
                  std::strerror(errno));
        return false;
    }
    return true;
}

/// Atomic exchange of two folders on one volume. errno is kept for the caller.
bool Swap(const fs::path& a, const fs::path& b) {
    if (!Ours(a) || !Ours(b)) {
        return Refused("swap", !Ours(a) ? a : b);
    }
    if (renamex_np(a.c_str(), b.c_str(), RENAME_SWAP) != 0) {
        const int error = errno;
        LOG_ERROR(Frontend, "Move-in: cannot swap {} and {}: {}", Utf8(a), Utf8(b),
                  std::strerror(error));
        errno = error;
        return false;
    }
    return true;
}

bool MakeDirs(const fs::path& path) {
    if (!Ours(path)) {
        return Refused("create", path);
    }
    std::error_code ec;
    fs::create_directories(path, ec);
    return !ec;
}

/// Flushes a file or folder to the disk.
void Sync(const fs::path& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        if (fcntl(fd, F_FULLFSYNC) != 0) {
            fsync(fd);
        }
        close(fd);
    }
}

/// Clone (on another volume: a copy) of one regular file. The source is never followed through
/// a link; the copy gets plain permissions and no flags of the source. `durable`: flushed.
bool CopyFile(const fs::path& from, const fs::path& to, bool durable) {
    if (!Ours(to)) {
        return Refused("write", to);
    }
    if (clonefile(from.c_str(), to.c_str(), CLONE_NOFOLLOW | CLONE_NOOWNERCOPY) != 0) {
        if (errno != EXDEV && errno != ENOTSUP) {
            LOG_ERROR(Frontend, "Move-in: cannot copy {}: {}", Utf8(from), std::strerror(errno));
            return false;
        }
        const int in = open(from.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        const int out = in < 0 ? -1
                               : open(to.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                                      0644);
        const bool copied = out >= 0 && fcopyfile(in, out, nullptr, COPYFILE_DATA) == 0;
        const int error = errno;
        if (in >= 0) {
            close(in);
        }
        if (out >= 0) {
            close(out);
        }
        if (!copied) {
            LOG_ERROR(Frontend, "Move-in: cannot copy {}: {}", Utf8(from), std::strerror(error));
            return false;
        }
    }
    // A link swapped in for the file after it was listed was cloned as a link: not taken.
    struct stat info {};
    if (lstat(to.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) {
        LOG_ERROR(Frontend, "Move-in: {} is not a plain file; left out", Utf8(from));
        Remove(to);
        return false;
    }
    lchflags(to.c_str(), 0);
    chmod(to.c_str(), 0644);
    if (durable) {
        Sync(to);
    }
    return true;
}

/// Copies the folder `from` (files and folders; links and anything else are left out, so nothing
/// of ours ever points into a source) to the new folder `to`.
bool CopyTree(const fs::path& from, const fs::path& to, bool durable) {
    if (!MakeDirs(to)) {
        return false;
    }
    std::error_code ec;
    for (fs::directory_iterator it{from, ec}, end; !ec && it != end; it.increment(ec)) {
        const auto status = it->symlink_status(ec);
        const fs::path target = to / it->path().filename();
        if (fs::is_directory(status)) {
            if (!CopyTree(it->path(), target, durable)) {
                return false;
            }
        } else if (fs::is_regular_file(status)) {
            if (!CopyFile(it->path(), target, durable)) {
                return false;
            }
        } else {
            LOG_WARNING(Frontend, "Move-in: left out {} (not a file or folder)", Utf8(it->path()));
        }
    }
    if (ec) {
        LOG_ERROR(Frontend, "Move-in: cannot read {}: {}", Utf8(from), ec.message());
    }
    if (durable) {
        Sync(to);
    }
    return !ec;
}

std::optional<std::string> ReadAll(const fs::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return std::nullopt;
    }
    std::ostringstream data;
    data << file.rdbuf();
    return data.str();
}

std::string FileHash(const fs::path& path) {
    const auto data = ReadAll(path);
    return data ? Hex(Common::CityHash64(data->data(), data->size())) : std::string{};
}

/// Content hash of a folder (sorted relative paths, sizes and file hashes); "" when it is not a
/// folder. Tells which save sits where.
std::string TreeHash(const fs::path& dir) {
    if (!IsDir(dir)) {
        return {};
    }
    std::vector<std::string> lines;
    std::error_code ec;
    for (fs::recursive_directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec) && !it->is_symlink(ec)) {
            lines.push_back(fmt::format("{} {} {}", Utf8(fs::relative(it->path(), dir, ec)),
                                        it->file_size(ec), FileHash(it->path())));
        }
    }
    std::ranges::sort(lines);
    std::string text;
    for (const auto& line : lines) {
        text += line;
        text += '\n';
    }
    return Hex(Common::CityHash64(text.data(), text.size()));
}

/// EDEN_NX2_HISTORY_FAULT (registry test row): the process ends at the named step, so the
/// recovery at the next start can be checked.
void Fault(std::string_view step) {
    const char* fault = std::getenv("EDEN_NX2_HISTORY_FAULT");
    if (fault != nullptr && step == fault) {
        LOG_CRITICAL(Frontend, "Move-in: EDEN_NX2_HISTORY_FAULT={}: ending the process", step);
        Common::Log::Stop();
        std::fprintf(stderr, "Move-in: EDEN_NX2_HISTORY_FAULT=%s: ending the process\n",
                     std::string{step}.c_str());
        std::_Exit(75);
    }
}

std::string NewId() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    std::random_device random;
    return fmt::format("{}-{:04x}", stamp, random() & 0xFFFF);
}

// ---- Manifests -------------------------------------------------------------------------------------

struct Manifest {
    fs::path dir;
    json data;

    std::string Id() const {
        return Str(data, "id");
    }
    std::string State() const {
        return Str(data, "state");
    }
    json& Actions() {
        return data["actions"];
    }
    /// Durable write; false when it could not be written (the caller stops).
    bool Save() {
        const auto result = FrontendCommon::WriteFileAtomically(dir / "manifest.json",
                                                                data.dump(1), true);
        if (result == FrontendCommon::WriteResult::Failed) {
            LOG_ERROR(Frontend, "Move-in: cannot write {}", Utf8(dir / "manifest.json"));
            return false;
        }
        return true;
    }
};

/// nullopt for a missing or damaged manifest (then nothing of that move-in is touched).
std::optional<Manifest> LoadManifest(const std::string& id) {
    Manifest manifest{ManifestsDir() / id, {}};
    const auto text = ReadAll(manifest.dir / "manifest.json");
    if (!text) {
        return std::nullopt;
    }
    manifest.data = json::parse(*text, nullptr, false);
    const bool valid = manifest.data.is_object() && manifest.Id() == id &&
                       manifest.data.contains("actions") && manifest.data["actions"].is_array() &&
                       std::ranges::all_of(manifest.data["actions"],
                                           [](const json& action) { return action.is_object(); });
    if (!valid) {
        LOG_ERROR(Frontend, "Move-in: {} is damaged; that move-in is left as it is",
                  Utf8(manifest.dir / "manifest.json"));
        return std::nullopt;
    }
    return manifest;
}

/// Manifest ids, oldest first (ids start with the time).
std::vector<std::string> ManifestIds() {
    std::vector<std::string> ids;
    std::error_code ec;
    for (fs::directory_iterator it{ManifestsDir(), ec}, end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec) && Exists(it->path() / "manifest.json")) {
            ids.push_back(it->path().filename().string());
        }
    }
    std::ranges::sort(ids);
    return ids;
}

bool HasAction(const json& data, std::string_view state) {
    const auto actions = data.find("actions");
    return actions != data.end() && actions->is_array() &&
           std::ranges::any_of(*actions, [state](const json& action) {
               return action.is_object() && Str(action, "state") == state;
           });
}

bool Undoable(const json& data) {
    const auto state = Str(data, "state");
    return state != "undone" && state != "running" &&
           (HasAction(data, "done") || HasAction(data, "intent"));
}

// ---- Undo of one action ----------------------------------------------------------------------------
// `done`: the action finished. Otherwise it was cut short at an unknown point after its intent was
// written: each undo finds out what happened from the file system. Every undo may run again after
// a crash in the middle of it.

enum class Undone { Ok, Kept, Failed };

Undone Result(bool ok) {
    return ok ? Undone::Ok : Undone::Failed;
}

Undone UndoKeys(const Manifest& manifest, const json& action, bool done, const Target& target) {
    const auto keys_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::KeysDir);
    const json none = json::object();
    const auto before_it = action.find("before");
    const json& before = before_it != action.end() && before_it->is_object() ? *before_it : none;
    const auto hashes_it = action.find("hashes");
    const json& hashes = hashes_it != action.end() && hashes_it->is_object() ? *hashes_it : none;
    bool ok = true;
    for (const char* name : KeyFiles) {
        const fs::path file = keys_dir / name;
        if (Bool(before, name)) {
            // It was there before: put the old one back.
            const auto data = ReadAll(manifest.dir / "keys-before" / name);
            ok = data && Ours(file) &&
                 FrontendCommon::WriteFileAtomically(file, *data, true) !=
                     FrontendCommon::WriteResult::Failed && ok;
            continue;
        }
        if (!Exists(file)) {
            continue;
        }
        // Ours since the move-in: removed only while it is still the file it installed.
        const auto installed = Str(hashes, name);
        if (!done || installed.empty() || FileHash(file) == installed) {
            ok = Remove(file) && ok;
        } else {
            LOG_INFO(Frontend, "Move-in: {} changed since the move-in; it stays", name);
        }
    }
    if (target.keys_changed) {
        target.keys_changed();
    }
    return Result(ok);
}

Undone UndoFirmware(const json& action, bool done, const Target& target) {
    // Done: the files it installed. Cut short: whatever was not there before.
    const auto before = Strings(action, "before");
    const auto added = Strings(action, "added");
    bool ok = true;
    std::error_code ec;
    for (fs::directory_iterator it{RegisteredDir(), ec}, end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        const bool installed = done ? std::ranges::find(added, name) != added.end()
                                    : std::ranges::find(before, name) == before.end();
        if (installed) {
            ok = Remove(it->path()) && ok;
        }
    }
    if (target.firmware_changed) {
        target.firmware_changed();
    }
    return Result(ok && !ec);
}

Undone UndoSave(const Manifest& manifest, const json& action, bool done) {
    const fs::path live{Str(action, "live")};
    const fs::path staged{Str(action, "staged")};
    // Only paths this move-in can have written (a damaged manifest cannot steer the removals).
    if (!Within(live, SaveDir() / "user" / "save") || !Within(staged, StagingDir() / manifest.Id())) {
        LOG_ERROR(Frontend, "Move-in {}: a save action names paths outside the saves", manifest.Id());
        return Undone::Failed;
    }
    const auto live_hash = Str(action, "live_hash");
    const auto copied_hash = Str(action, "copied_hash");
    const auto now = TreeHash(live);
    if (Bool(action, "created")) {
        if (Exists(staged)) {
            // Not renamed into place: the partial copy goes.
            return Result(Remove(staged));
        }
        if (now.empty()) {
            return Undone::Ok;
        }
        if (done && now != copied_hash) {
            return Undone::Kept; // Played since: that save stays.
        }
        return Result(Remove(live));
    }
    if (now == live_hash) {
        // The save that was here is in place (not swapped yet, or swapped back already).
        return Result(!Exists(staged) || Remove(staged));
    }
    if (done && now != copied_hash) {
        return Undone::Kept; // Played since: it stays, the earlier save stays as undo image.
    }
    if (!IsDir(staged)) {
        LOG_ERROR(Frontend, "Move-in {}: the earlier save is missing at {}", manifest.Id(),
                  Utf8(staged));
        return Undone::Failed;
    }
    if (!IsDir(live)) {
        return Result(Rename(staged, live));
    }
    if (!Swap(staged, live)) {
        return Undone::Failed;
    }
    Fault("movein_undo_after_swap");
    return Result(Remove(staged));
}

Undone UndoPlayTime(Manifest& manifest, json& action, bool done, const Target& target) {
    const u64 program_id = ProgramId(action);
    const u64 before = U64(action, "before");
    const u64 added = U64(action, "added");
    const u64 now = target.play_time(program_id);
    if (!done) {
        if (now == before + added) {
            target.set_play_time(program_id, before);
        }
        return Undone::Ok;
    }
    // Played since: that time stays. The value is recorded first, so a second undo after a crash
    // does not subtract twice.
    if (!action.contains("undo_to")) {
        action["undo_to"] = now >= added ? now - added : before;
        if (!manifest.Save()) {
            return Undone::Failed;
        }
    }
    target.set_play_time(program_id, U64(action, "undo_to"));
    return Undone::Ok;
}

Undone UndoLastPlayed(const json& action, const Target& target) {
    const u64 program_id = ProgramId(action);
    if (target.last_played(program_id) == S64(action, "after")) {
        target.set_last_played(program_id, S64(action, "before"));
    }
    return Undone::Ok;
}

Undone UndoGameFolder(const json& action, const Target& target) {
    auto folders = target.game_folders();
    if (std::erase(folders, Str(action, "path")) == 0) {
        return Undone::Ok;
    }
    return Result(target.set_game_folders(folders));
}

Undone UndoAction(Manifest& manifest, json& action, const Target& target) {
    const auto kind = Str(action, "kind");
    const bool done = Str(action, "state") == "done";
    if (kind == "keys") {
        return UndoKeys(manifest, action, done, target);
    }
    if (kind == "firmware") {
        return UndoFirmware(action, done, target);
    }
    if (kind == "save") {
        return UndoSave(manifest, action, done);
    }
    if (kind == "play_time") {
        return UndoPlayTime(manifest, action, done, target);
    }
    if (kind == "last_played") {
        return UndoLastPlayed(action, target);
    }
    if (kind == "game_folder") {
        return UndoGameFolder(action, target);
    }
    LOG_ERROR(Frontend, "Move-in: unknown action {}", kind);
    return Undone::Failed;
}

/// Undoes the actions cut short (intent) and, with `done_too`, the finished ones, newest first;
/// each is marked as it goes. False when one failed (it keeps its state, so another run tries it
/// again).
bool UndoActions(Manifest& manifest, const Target& target, bool done_too) {
    auto& actions = manifest.Actions();
    bool ok = true;
    for (auto it = actions.rbegin(); it != actions.rend(); ++it) {
        const auto state = Str(*it, "state");
        if (state != "intent" && !(done_too && state == "done")) {
            continue;
        }
        switch (UndoAction(manifest, *it, target)) {
        case Undone::Ok:
            (*it)["state"] = state == "done" ? "undone" : "rolled_back";
            break;
        case Undone::Kept:
            (*it)["state"] = "kept";
            manifest.data["notes"].push_back(fmt::format(
                "{}: played since the move-in, so that save stays.",
                Str(*it, "title").empty() ? Str(*it, "program_id") : Str(*it, "title")));
            break;
        case Undone::Failed:
            ok = false;
            LOG_WARNING(Frontend, "Move-in {}: {} action not undone", manifest.Id(), Str(*it, "kind"));
            continue;
        }
        if (!manifest.Save()) {
            return false;
        }
    }
    return ok;
}

// ---- The run ---------------------------------------------------------------------------------------

class Runner {
public:
    Runner(Manifest manifest_, const Source& source_, const Target& target_)
        : manifest{std::move(manifest_)}, source{source_}, target{target_} {}

    Manifest manifest;
    std::vector<std::string> notes;

    /// Appends the action as intent (durable). False: the manifest cannot be written.
    bool Intent(json action) {
        action["state"] = "intent";
        manifest.Actions().push_back(std::move(action));
        return manifest.Save();
    }
    json& Current() {
        return manifest.Actions().back();
    }
    bool Finish(std::string_view state = "done") {
        Current()["state"] = state;
        return manifest.Save();
    }
    /// The action failed and its partial work was undone.
    bool Failed(Undone undone) {
        return Finish(undone == Undone::Ok ? "failed" : "intent");
    }

    bool Keys() {
        const auto keys_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::KeysDir);
        json before = json::object();
        for (const char* name : KeyFiles) {
            const bool there = Exists(keys_dir / name);
            before[name] = there;
            if (there && !(MakeDirs(manifest.dir / "keys-before") &&
                           CopyFile(keys_dir / name, manifest.dir / "keys-before" / name, true))) {
                notes.push_back("The keys were not copied: the current key files could not be kept "
                                "for Undo.");
                return true;
            }
        }
        if (!Intent({{"kind", "keys"}, {"from", Utf8(source.keys)}, {"before", before}})) {
            return false;
        }
        if (const auto error = target.install_keys(source.keys); !error.empty()) {
            notes.push_back(fmt::format("Keys: {}", error));
            return Failed(UndoKeys(manifest, Current(), false, target));
        }
        json hashes = json::object();
        for (const char* name : KeyFiles) {
            if (Exists(keys_dir / name)) {
                hashes[name] = FileHash(keys_dir / name);
            }
        }
        Current()["hashes"] = hashes;
        Fault("movein_after_keys");
        return Finish();
    }

    bool Firmware() {
        if (!target.have_keys()) {
            notes.push_back("The firmware was not copied: it needs the keys first.");
            return true;
        }
        // Files that are there but not readable as firmware: replacing them could not be undone.
        if (NonEmptyDir(RegisteredDir())) {
            notes.push_back("The firmware was not copied: firmware files are here already. Install "
                            "the firmware in Settings to replace them.");
            return true;
        }
        // Ryujinx keeps each .nca as a folder of parts (00, 01, ...): staged as plain files.
        const fs::path stage = FirmwareStagingDir() / manifest.Id() / "firmware";
        bool staged = MakeDirs(stage);
        for (const auto& entry : source.firmware) {
            if (!staged) {
                break;
            }
            const fs::path to = stage / entry.filename();
            if (!IsDir(entry)) {
                staged = CopyFile(entry, to, false);
            } else if (!Exists(entry / "01")) {
                staged = CopyFile(entry / "00", to, false);
            } else {
                staged = Concatenate(entry, to);
            }
        }
        if (!staged) {
            Remove(stage);
            notes.push_back("The firmware was not copied: its files could not be read.");
            return true;
        }
        if (!Intent({{"kind", "firmware"}, {"files", source.firmware.size()}, {"before", json::array()}})) {
            Remove(stage);
            return false;
        }
        const auto error = target.install_firmware(stage);
        Remove(stage);
        if (!error.empty()) {
            notes.push_back(fmt::format("Firmware: {}", error));
            return Failed(UndoFirmware(Current(), false, target));
        }
        json added = json::array();
        std::error_code ec;
        for (fs::directory_iterator it{RegisteredDir(), ec}, end; !ec && it != end; it.increment(ec)) {
            added.push_back(it->path().filename().string());
        }
        Current()["added"] = added;
        // Read again: the keys may have arrived with this move-in.
        Current()["version"] = FirmwareVersion(source.firmware);
        Fault("movein_after_firmware");
        return Finish();
    }

    bool CopySave(const Save& save, std::size_t index) {
        const fs::path live = target.save_dir(save.program_id, save.device);
        const std::string title = save.title.empty() ? Hex(save.program_id) : save.title;
        if (live.empty() || !Within(live, SaveDir() / "user" / "save")) {
            notes.push_back(fmt::format("{}: no user on this Mac to copy the save to.", title));
            return true;
        }
        const bool exists = IsDir(live);
        const auto live_hash = TreeHash(live);
        if (exists && live_hash == TreeHash(save.dir)) {
            return true; // Here already (an earlier move-in).
        }
        if (NonEmptyDir(live) && target.snapshot) {
            if (const auto error = target.snapshot(save.program_id, save.title); !error.empty()) {
                notes.push_back(fmt::format("{}: the save here could not be kept first ({}), so it "
                                            "was not replaced.",
                                            title, error));
                return true;
            }
        }
        const fs::path staged = StagingDir() / manifest.Id() / fmt::format("save-{}", index);
        if (!Intent({{"kind", "save"},
                     {"program_id", Hex(save.program_id)},
                     {"title", save.title},
                     {"device", save.device},
                     {"from", Utf8(save.dir)},
                     {"live", Utf8(live)},
                     {"staged", Utf8(staged)},
                     {"created", !exists},
                     {"live_hash", live_hash},
                     {"bytes", save.bytes}})) {
            return false;
        }
        if (!CopyTree(save.dir, staged, true)) {
            notes.push_back(fmt::format("{}: the save could not be copied.", title));
            return Failed(UndoSave(manifest, Current(), false));
        }
        Current()["copied_hash"] = TreeHash(staged);
        if (!manifest.Save()) {
            return false;
        }
        bool placed = false;
        if (!exists) {
            placed = MakeDirs(live.parent_path()) && Rename(staged, live);
        } else {
            placed = Swap(staged, live);
            if (!placed && (errno == ENOTSUP || errno == EXDEV)) {
                notes.push_back(fmt::format("{}: replacing a save needs the save folder on an APFS "
                                            "volume.",
                                            title));
            } else if (!placed) {
                notes.push_back(fmt::format("{}: the save could not be put in place.", title));
            }
        }
        if (!placed) {
            if (!exists) {
                notes.push_back(fmt::format("{}: the save could not be put in place.", title));
            }
            return Failed(UndoSave(manifest, Current(), false));
        }
        Sync(live.parent_path());
        Fault("movein_after_save");
        return Finish();
    }

    bool AddPlayTime(const PlayTime& entry) {
        const u64 before = target.play_time(entry.program_id);
        if (!Intent({{"kind", "play_time"},
                     {"program_id", Hex(entry.program_id)},
                     {"title", entry.title},
                     {"before", before},
                     {"added", entry.seconds}})) {
            return false;
        }
        target.set_play_time(entry.program_id, before + entry.seconds);
        Fault("movein_after_play_time");
        return Finish();
    }

    bool LastPlayed(const PlayTime& entry) {
        const s64 before = target.last_played(entry.program_id);
        if (entry.last_played <= before) {
            return true;
        }
        if (!Intent({{"kind", "last_played"},
                     {"program_id", Hex(entry.program_id)},
                     {"title", entry.title},
                     {"before", before},
                     {"after", entry.last_played}})) {
            return false;
        }
        target.set_last_played(entry.program_id, entry.last_played);
        return Finish();
    }

    bool GameFolder(const fs::path& folder) {
        auto folders = target.game_folders();
        const auto path = Utf8(folder);
        if (std::ranges::find(folders, path) != folders.end()) {
            return true;
        }
        if (!Intent({{"kind", "game_folder"}, {"path", path}})) {
            return false;
        }
        folders.push_back(path);
        if (!target.set_game_folders(folders)) {
            notes.push_back(fmt::format("The game folder {} could not be added.", path));
            return Failed(UndoGameFolder(Current(), target));
        }
        Fault("movein_after_folder");
        return Finish();
    }

private:
    /// A Ryujinx .nca folder of several plain-file parts, joined into one file.
    bool Concatenate(const fs::path& parts, const fs::path& to) {
        if (!Ours(to)) {
            return Refused("write", to);
        }
        std::ofstream out{to, std::ios::binary | std::ios::trunc};
        for (int part = 0; part < MaxNcaParts && out; ++part) {
            const fs::path file = parts / fmt::format("{:02}", part);
            if (!Exists(file)) {
                return part > 0 && static_cast<bool>(out.flush());
            }
            std::ifstream in{file, std::ios::binary};
            if (!IsFile(file) || !in) {
                return false;
            }
            out << in.rdbuf();
        }
        return false;
    }

    const Source& source;
    const Target& target;
};

/// Program ids whose play time this source's earlier move-ins (not undone) added already.
std::vector<u64> PlayTimeAddedBefore(const Source& source) {
    std::vector<u64> out;
    for (const auto& id : ManifestIds()) {
        auto manifest = LoadManifest(id);
        if (!manifest || manifest->State() == "undone" || Str(manifest->data, "source") != source.id ||
            Str(manifest->data, "root") != Utf8(source.root)) {
            continue;
        }
        for (const auto& action : manifest->Actions()) {
            if (Str(action, "kind") == "play_time" && Str(action, "state") == "done") {
                out.push_back(ProgramId(action));
            }
        }
    }
    return out;
}

/// The source user whose account saves are copied: the chosen one, else the profile the source
/// used last. Never guessed: "" (account saves are left out, with a note) otherwise.
std::string PickUser(const Source& source, const std::string& chosen) {
    return chosen.empty() ? source.last_user : chosen;
}

Outcome RunChecked(const Choice& choice, const Context& context, const Target& target) {
    Outcome outcome;
    const auto sources = Scan(ProbeRoot(), context);
    const auto it = std::ranges::find(sources, choice.source, &Source::id);
    if (it == sources.end()) {
        outcome.summary = "Nothing to bring over was found.";
        return outcome;
    }
    const Source& source = *it;
    if (source.running) {
        outcome.summary = fmt::format("Quit {} first, so its saves are complete.", source.name);
        return outcome;
    }

    // What is new here, in the order it runs.
    const bool keys = choice.keys && !source.keys.empty() && !target.have_keys();
    const bool firmware = choice.firmware && !source.firmware.empty() && !target.have_firmware();
    std::vector<const Save*> saves;
    std::vector<std::string> notes;
    if (choice.saves) {
        const auto user = PickUser(source, choice.user);
        for (const auto& save : source.saves) {
            const bool duplicate = std::ranges::any_of(saves, [&](const Save* other) {
                return other->program_id == save.program_id && other->device == save.device;
            });
            if (!duplicate && (save.device || (!user.empty() && save.user == user))) {
                saves.push_back(&save);
            }
        }
        if (std::ranges::any_of(source.saves, [&](const Save& save) {
                return !save.device && save.user != user;
            }) && std::ranges::none_of(source.saves, [&](const Save& save) {
                return !save.device && save.user == user;
            })) {
            notes.push_back(fmt::format("Saves of {}: choose whose saves to copy.", source.name));
        }
    }
    std::vector<const PlayTime*> play_time;
    std::vector<const PlayTime*> last_played;
    if (choice.play_time) {
        const auto added_before = PlayTimeAddedBefore(source);
        for (const auto& entry : source.play_time) {
            if (entry.last_played > target.last_played(entry.program_id)) {
                last_played.push_back(&entry);
            }
            if (entry.seconds == 0) {
                continue;
            }
            if (std::ranges::find(added_before, entry.program_id) != added_before.end()) {
                notes.push_back(fmt::format("{}: play time from {} was added before.",
                                            entry.title.empty() ? Hex(entry.program_id) : entry.title,
                                            source.name));
            } else {
                play_time.push_back(&entry);
            }
        }
    }
    std::vector<fs::path> folders;
    if (choice.game_folders) {
        const auto ours = target.game_folders();
        for (const auto& folder : source.game_folders) {
            if (std::ranges::find(ours, Utf8(folder)) == ours.end()) {
                folders.push_back(folder);
            }
        }
    }
    const std::size_t total = (keys ? 1 : 0) + (firmware ? 1 : 0) + saves.size() +
                              play_time.size() + last_played.size() + folders.size();
    if (total == 0) {
        outcome.ok = true;
        outcome.notes = std::move(notes);
        outcome.summary = fmt::format("Everything from {} is here already.", source.name);
        return outcome;
    }

    Manifest manifest{ManifestsDir() / NewId(), {}};
    const auto id = manifest.dir.filename().string();
    manifest.data = {{"v", 1},
                     {"id", id},
                     {"source", source.id},
                     {"name", source.name},
                     {"root", Utf8(source.root)},
                     {"started", static_cast<s64>(std::time(nullptr))},
                     {"state", "running"},
                     {"notes", json::array()},
                     {"actions", json::array()}};
    if (!MakeDirs(manifest.dir) || !manifest.Save()) {
        outcome.summary = "Move-in could not start: the data folder cannot be written.";
        return outcome;
    }
    outcome.id = id;
    LOG_INFO(Frontend,
             "Move-in {} from {}: keys {}, firmware {}, {} saves, {} play times, {} last played, "
             "{} folders",
             id, source.name, keys, firmware, saves.size(), play_time.size(), last_played.size(),
             folders.size());

    Runner run{std::move(manifest), source, target};
    run.notes = std::move(notes);
    std::size_t step = 0;
    bool written = true;
    const auto next = [&](const std::string& detail) {
        return target.progress && target.progress(static_cast<double>(step++) /
                                                      static_cast<double>(total),
                                                  detail);
    };
    const auto steps = [&] {
        if (keys && (next("Copying the keys…") || !(written = run.Keys()))) {
            return false;
        }
        if (firmware && (next("Copying the firmware…") || !(written = run.Firmware()))) {
            return false;
        }
        for (std::size_t i = 0; i < saves.size(); ++i) {
            const auto& save = *saves[i];
            if (next(fmt::format("Copying the save of {}…",
                                 save.title.empty() ? Hex(save.program_id) : save.title)) ||
                !(written = run.CopySave(save, i))) {
                return false;
            }
        }
        for (const auto* entry : play_time) {
            if (next("Adding play time…") || !(written = run.AddPlayTime(*entry))) {
                return false;
            }
        }
        for (const auto* entry : last_played) {
            if (next("Adding play time…") || !(written = run.LastPlayed(*entry))) {
                return false;
            }
        }
        for (const auto& folder : folders) {
            if (next("Adding game folders…") || !(written = run.GameFolder(folder))) {
                return false;
            }
        }
        return true;
    };
    const bool completed = steps();
    outcome.cancelled = !completed && written;
    run.manifest.data["state"] = completed ? "done" : (written ? "cancelled" : "interrupted");
    run.manifest.data["ended"] = static_cast<s64>(std::time(nullptr));
    run.manifest.data["notes"] = run.notes;
    run.manifest.Save();
    if (target.progress) {
        target.progress(1.0, "");
    }

    std::size_t copied_saves = 0;
    u64 added_seconds = 0;
    for (const auto& action : run.manifest.Actions()) {
        if (Str(action, "state") != "done") {
            continue;
        }
        if (Str(action, "kind") == "save") {
            ++copied_saves;
        } else if (Str(action, "kind") == "play_time") {
            added_seconds += U64(action, "added");
        }
    }
    outcome.ok = completed;
    outcome.notes = run.notes;
    outcome.summary = fmt::format(
        "{} from {}: {} save{}, {} h {} min of play time{}.",
        completed ? "Moved in" : (written ? "Stopped" : "Stopped (the data folder cannot be written)"),
        source.name, copied_saves, copied_saves == 1 ? "" : "s", added_seconds / 3600,
        (added_seconds / 60) % 60, run.notes.empty() ? "" : " (see the notes)");
    LOG_INFO(Frontend, "Move-in {}: {}", id, outcome.summary);
    return outcome;
}

/// Removes the staging folder of a move-in once nothing in it is needed: the firmware stage
/// always; the save undo images when the move-in is undone and no save of it was kept.
void CleanStaging(const std::string& id, const std::optional<Manifest>& manifest) {
    for (const auto& root : {StagingDir(), FirmwareStagingDir()}) {
        const fs::path stage = root / id;
        if (!Exists(stage)) {
            continue;
        }
        if (Exists(stage / "firmware")) {
            Remove(stage / "firmware");
        }
        std::error_code ec;
        const bool finished = manifest && manifest->State() == "undone" && !HasAction(manifest->data, "kept");
        if (finished || (fs::is_empty(stage, ec) && !ec)) {
            Remove(stage);
        }
        if (IsDir(root) && fs::is_empty(root, ec) && !ec) {
            Remove(root);
        }
    }
}

} // namespace

Outcome Run(const Choice& choice, const Context& context, const Target& target) {
    try {
        return RunChecked(choice, context, target);
    } catch (const std::exception& error) {
        LOG_ERROR(Frontend, "Move-in failed: {}", error.what());
        return {.summary = "Move-in stopped with an error; what was copied can be undone."};
    }
}

std::string Undo(const Target& target, std::vector<std::string>* kept, const std::string& id) {
    try {
        std::optional<Manifest> manifest;
        if (!id.empty()) {
            manifest = LoadManifest(id);
        } else {
            const auto ids = ManifestIds();
            for (auto it = ids.rbegin(); it != ids.rend() && !manifest; ++it) {
                if (auto candidate = LoadManifest(*it); candidate && Undoable(candidate->data)) {
                    manifest = std::move(candidate);
                }
            }
        }
        if (!manifest || !Undoable(manifest->data)) {
            return "There is no move-in to undo.";
        }
        manifest->data["state"] = "undoing";
        if (!manifest->Save()) {
            return "The move-in could not be undone: the data folder cannot be written.";
        }
        const auto notes_before = manifest->data["notes"].is_array() ? manifest->data["notes"].size() : 0;
        const bool ok = UndoActions(*manifest, target, true);
        if (kept != nullptr && manifest->data["notes"].is_array()) {
            for (std::size_t i = notes_before; i < manifest->data["notes"].size(); ++i) {
                kept->push_back(manifest->data["notes"][i].get<std::string>());
            }
        }
        if (!ok) {
            return "Some of the move-in could not be undone. Try again, or see the log.";
        }
        manifest->data["state"] = "undone";
        manifest->Save();
        CleanStaging(manifest->Id(), manifest);
        LOG_INFO(Frontend, "Move-in {} undone", manifest->Id());
        return {};
    } catch (const std::exception& error) {
        LOG_ERROR(Frontend, "Move-in undo failed: {}", error.what());
        return "The move-in could not be undone; see the log.";
    }
}

std::string StateJson() {
    try {
        // The one Undo takes (the newest not undone yet); else the newest at all.
        const auto ids = ManifestIds();
        std::optional<Manifest> newest;
        for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
            auto manifest = LoadManifest(*it);
            if (!manifest) {
                continue;
            }
            if (Undoable(manifest->data)) {
                manifest->data["undoable"] = true;
                return manifest->data.dump(-1, ' ', false, json::error_handler_t::replace);
            }
            if (!newest) {
                newest = std::move(manifest);
            }
        }
        if (!newest) {
            return "{}";
        }
        newest->data["undoable"] = false;
        return newest->data.dump(-1, ' ', false, json::error_handler_t::replace);
    } catch (const std::exception& error) {
        LOG_ERROR(Frontend, "Move-in state: {}", error.what());
        return "{}";
    }
}

std::string RecoverAtStart(const Target& target) {
    std::string message;
    try {
        std::vector<std::string> known;
        for (const auto& id : ManifestIds()) {
            known.push_back(id);
            auto manifest = LoadManifest(id);
            if (!manifest) {
                continue;
            }
            const bool running = manifest->State() == "running";
            if (HasAction(manifest->data, "intent")) {
                const bool ok = UndoActions(*manifest, target, false);
                LOG_WARNING(Frontend, "Move-in {}: actions a crash cut short {}", id,
                            ok ? "rolled back" : "NOT all rolled back (tried again at the next start)");
            }
            if (running) {
                manifest->data["state"] = "interrupted";
                manifest->Save();
                message = fmt::format("A move-in from {} was interrupted. What was copied before "
                                      "stays; Settings > Overview can undo it.",
                                      Str(manifest->data, "name"));
            }
            CleanStaging(id, manifest);
        }
        // Staging folders without a manifest folder at all (it was never written) hold no undo
        // image: the manifest is written before any save is placed.
        for (const auto& root : {StagingDir(), FirmwareStagingDir()}) {
            std::error_code ec;
            for (fs::directory_iterator it{root, ec}, end; !ec && it != end; it.increment(ec)) {
                const auto name = it->path().filename().string();
                if (std::ranges::find(known, name) == known.end() &&
                    !Exists(ManifestsDir() / name)) {
                    Remove(it->path());
                }
            }
        }
    } catch (const std::exception& error) {
        LOG_ERROR(Frontend, "Move-in recovery: {}", error.what());
    }
    return message;
}

} // namespace MoveIn
