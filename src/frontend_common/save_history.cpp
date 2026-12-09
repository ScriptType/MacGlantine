// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "frontend_common/save_history.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>

#include <CommonCrypto/CommonDigest.h>
#include <copyfile.h>
#include <fcntl.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/logging.h"
#include "frontend_common/atomic_file.h"

namespace FrontendCommon::SaveHistory {

namespace fs = std::filesystem;

namespace {

constexpr std::size_t keep_sessions = 10;
constexpr int keep_days = 30;
constexpr const char* meta_name = "meta.json";
constexpr const char* journal_name = "restore-journal.json";
constexpr const char* partial_suffix = ".partial";
constexpr const char* trash_prefix = ".trash-";
constexpr const char* picture_name = "frame.jpg";
constexpr const char* pending_name = "pending.jpg";
constexpr const char* latest_name = "latest.jpg";

std::string TitleName(u64 program_id) {
    return fmt::format("{:016X}", program_id);
}

std::string PathText(const fs::path& path) {
    return path.string();
}

bool AllHex(std::string_view text, std::size_t size, bool upper_only) {
    return text.size() == size && std::all_of(text.begin(), text.end(), [upper_only](char c) {
               return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') ||
                      (!upper_only && c >= 'a' && c <= 'f');
           });
}

/// Flushes a folder entry to the disk (after a rename or remove in it).
bool SyncDir(const fs::path& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) {
        return false;
    }
    const bool ok = ::fcntl(fd, F_FULLFSYNC) == 0 || ::fsync(fd) == 0;
    ::close(fd);
    if (!ok) {
        LOG_ERROR(Frontend, "Save history: cannot flush {} ({})", PathText(dir),
                  std::strerror(errno));
    }
    return ok;
}

/// The file id (not following a link); nothing when it does not exist. Only the inode: the
/// device number of a volume can change across a reboot.
std::optional<u64> InoOf(const fs::path& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) {
        return std::nullopt;
    }
    return static_cast<u64>(st.st_ino);
}

std::optional<u64> DevOf(const fs::path& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) {
        return std::nullopt;
    }
    return static_cast<u64>(st.st_dev);
}

enum class Presence { Missing, Folder, Other };

/// An error reading the entry counts as Other (never as missing: nothing is created over it).
Presence PresenceOf(const fs::path& path) {
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (status.type() == fs::file_type::not_found) {
        return Presence::Missing;
    }
    if (ec) {
        return Presence::Other;
    }
    return status.type() == fs::file_type::directory ? Presence::Folder : Presence::Other;
}

/// Every folder between `base` and `rel`'s leaf is a real folder or does not exist (no link
/// leads a save path out of the NAND folder).
bool RealParents(const fs::path& base, std::string_view rel) {
    fs::path at = base;
    const fs::path relative{std::string{rel}};
    for (auto it = relative.begin(); it != relative.end(); ++it) {
        if (std::next(it) == relative.end()) {
            break;
        }
        at /= *it;
        const auto presence = PresenceOf(at);
        if (presence == Presence::Missing) {
            return true;
        }
        if (presence != Presence::Folder) {
            return false;
        }
    }
    return true;
}

/// One entry of a folder, without exceptions; false at the end or on an error (`ec`).
template <typename Iterator>
std::vector<fs::path> ChildrenOf(const fs::path& dir, std::error_code& ec) {
    std::vector<fs::path> out;
    for (Iterator it(dir, ec); !ec && it != Iterator{}; it.increment(ec)) {
        out.push_back(it->path());
    }
    return out;
}

/// A link anywhere in the folder (a game makes none; only a changed vault could hold one).
bool HasLinks(const fs::path& dir) {
    std::error_code ec;
    for (const auto& path : ChildrenOf<fs::recursive_directory_iterator>(dir, ec)) {
        if (PresenceOf(path) == Presence::Other && fs::is_symlink(fs::symlink_status(path, ec))) {
            return true;
        }
    }
    return ec.operator bool();
}

/// Clones the folder tree (APFS block clone; a real copy on other file systems). Links are
/// copied as links. On failure nothing is left at dst.
bool CloneTree(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    fs::create_directories(dst.parent_path(), ec);
    if (::clonefile(src.c_str(), dst.c_str(), CLONE_NOFOLLOW) == 0) {
        return true;
    }
    const int clone_error = errno;
    if (clone_error != ENOTSUP && clone_error != EXDEV) {
        LOG_ERROR(Frontend, "Save history: cannot clone {} ({})", PathText(src),
                  std::strerror(clone_error));
        fs::remove_all(dst, ec);
        return false;
    }
    if (::copyfile(src.c_str(), dst.c_str(), nullptr,
                   COPYFILE_ALL | COPYFILE_RECURSIVE | COPYFILE_NOFOLLOW) == 0) {
        return true;
    }
    LOG_ERROR(Frontend, "Save history: cannot copy {} ({})", PathText(src), std::strerror(errno));
    fs::remove_all(dst, ec);
    return false;
}

std::string Hex(const unsigned char* data, std::size_t size) {
    std::string out;
    out.reserve(size * 2);
    for (std::size_t i = 0; i < size; ++i) {
        out += fmt::format("{:02x}", data[i]);
    }
    return out;
}

class Sha256 {
public:
    Sha256() {
        CC_SHA256_Init(&ctx);
    }
    void Add(const void* data, std::size_t size) {
        CC_SHA256_Update(&ctx, data, static_cast<CC_LONG>(size));
    }
    /// A length-prefixed field: records cannot run into each other.
    void Field(std::string_view text) {
        const u64 size = text.size();
        Add(&size, sizeof(size));
        Add(text.data(), text.size());
    }
    std::string Hex() {
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
        CC_SHA256_Final(digest.data(), &ctx);
        return SaveHistory::Hex(digest.data(), digest.size());
    }

private:
    CC_SHA256_CTX ctx;
};

/// sha256 of a file's contents; nothing on a read error.
std::optional<std::string> FileHash(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        return std::nullopt;
    }
    Sha256 hash;
    std::vector<unsigned char> buffer(1 << 16);
    while (true) {
        const ssize_t got = ::read(fd, buffer.data(), buffer.size());
        if (got == 0) {
            break;
        }
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            return std::nullopt;
        }
        hash.Add(buffer.data(), static_cast<std::size_t>(got));
    }
    ::close(fd);
    return hash.Hex();
}

std::optional<std::string> ReadSmallFile(const fs::path& path) {
    if (PresenceOf(path) != Presence::Other) {
        return std::nullopt;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

/// The folder entries' sizes, dates and file ids (no contents): changes whenever a game
/// writes. "" on an error.
std::string StatSignature(const std::vector<std::pair<std::string, fs::path>>& folders) {
    std::vector<std::pair<std::string, std::string>> records;
    for (const auto& [rel, abs] : folders) {
        std::error_code ec;
        std::vector<fs::path> items{abs};
        const auto children = ChildrenOf<fs::recursive_directory_iterator>(abs, ec);
        if (ec) {
            return {};
        }
        items.insert(items.end(), children.begin(), children.end());
        for (const auto& item : items) {
            struct stat st {};
            if (::lstat(item.c_str(), &st) != 0) {
                return {};
            }
            records.emplace_back(rel + "/" + item.lexically_relative(abs).generic_string(),
                                 fmt::format("{} {} {}:{} {}.{} {}.{}", st.st_mode, st.st_size,
                                             st.st_dev, st.st_ino, st.st_mtimespec.tv_sec,
                                             st.st_mtimespec.tv_nsec, st.st_ctimespec.tv_sec,
                                             st.st_ctimespec.tv_nsec));
        }
    }
    std::sort(records.begin(), records.end());
    Sha256 hash;
    for (const auto& [path, record] : records) {
        hash.Field(path);
        hash.Field(record);
    }
    return hash.Hex();
}

std::string StateHash(const std::string& tree_hash, const std::vector<std::string>& absent,
                      const std::string& user_uuid) {
    Sha256 hash;
    hash.Field(tree_hash);
    hash.Field(user_uuid);
    auto sorted = absent;
    std::sort(sorted.begin(), sorted.end());
    for (const auto& rel : sorted) {
        hash.Field(rel);
    }
    return hash.Hex();
}

/// No duplicates, none inside another.
bool DistinctPaths(const std::vector<std::string>& paths) {
    for (std::size_t i = 0; i < paths.size(); ++i) {
        for (std::size_t j = 0; j < paths.size(); ++j) {
            if (i != j && (paths[i] == paths[j] || paths[j].starts_with(paths[i] + "/"))) {
                return false;
            }
        }
    }
    return true;
}

std::optional<Kind> KindFromName(std::string_view name) {
    if (name == "session") {
        return Kind::Session;
    }
    if (name == "before_restore") {
        return Kind::BeforeRestore;
    }
    if (name == "before_move_in") {
        return Kind::BeforeMoveIn;
    }
    return std::nullopt;
}

nlohmann::json ToJson(const Meta& meta) {
    return {
        {"v", 2},
        {"kind", KindName(meta.kind)},
        {"program_id", TitleName(meta.program_id)},
        {"seq", meta.seq},
        {"title", meta.title},
        {"user_uuid", meta.user_uuid},
        {"user_name", meta.user_name},
        {"started", meta.started},
        {"ended", meta.ended},
        {"played_seconds", meta.played_seconds},
        {"paths", meta.paths},
        {"absent", meta.absent},
        {"bytes", meta.bytes},
        {"tree_hash", meta.tree_hash},
        {"state_hash", meta.state_hash},
        {"stat_sig", meta.stat_sig},
        {"picture", meta.picture},
        {"app_version", meta.app_version},
        {"unclean", meta.unclean},
        {"restored", meta.restored},
    };
}

std::optional<Meta> MetaFromJson(const nlohmann::json& json, u64 program_id) {
    try {
        if (!json.is_object() || !json.at("v").is_number_unsigned() || json.at("v").get<u64>() != 2 ||
            !json.at("seq").is_number_unsigned() || !json.at("ended").is_number_integer() ||
            (json.contains("started") && !json.at("started").is_number_integer()) ||
            (json.contains("played_seconds") && !json.at("played_seconds").is_number_unsigned()) ||
            (json.contains("bytes") && !json.at("bytes").is_number_unsigned())) {
            return std::nullopt;
        }
        Meta meta;
        const auto kind = KindFromName(json.at("kind").get<std::string>());
        if (!kind) {
            return std::nullopt;
        }
        meta.kind = *kind;
        meta.program_id = std::stoull(json.at("program_id").get<std::string>(), nullptr, 16);
        meta.seq = json.at("seq").get<u64>();
        meta.title = json.value("title", std::string{});
        meta.user_uuid = json.value("user_uuid", std::string{});
        meta.user_name = json.value("user_name", std::string{});
        meta.started = json.value("started", s64{});
        meta.ended = json.at("ended").get<s64>();
        meta.played_seconds = json.value("played_seconds", u64{});
        meta.paths = json.at("paths").get<std::vector<std::string>>();
        meta.absent = json.value("absent", std::vector<std::string>{});
        meta.bytes = json.value("bytes", u64{});
        meta.tree_hash = json.at("tree_hash").get<std::string>();
        meta.state_hash = json.at("state_hash").get<std::string>();
        meta.stat_sig = json.value("stat_sig", std::string{});
        meta.picture = json.value("picture", std::string{});
        meta.app_version = json.value("app_version", std::string{});
        meta.unclean = json.value("unclean", false);
        meta.restored = json.value("restored", std::string{});
        if (meta.program_id != program_id || (!meta.picture.empty() && meta.picture != picture_name) ||
            (!meta.restored.empty() && !ValidId(meta.restored))) {
            return std::nullopt;
        }
        std::vector<std::string> all = meta.paths;
        all.insert(all.end(), meta.absent.begin(), meta.absent.end());
        for (const auto& rel : all) {
            if (!ValidSavePath(rel, program_id)) {
                return std::nullopt;
            }
        }
        if (!DistinctPaths(all)) {
            return std::nullopt;
        }
        return meta;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<Meta> ReadMeta(const fs::path& dir, u64 program_id) {
    const auto text = ReadSmallFile(dir / meta_name);
    if (!text) {
        return std::nullopt;
    }
    return MetaFromJson(nlohmann::json::parse(*text, nullptr, false), program_id);
}

/// Durable or nothing: a write that may not survive a crash counts as failed.
/// Failed: the old file is as it was. NotDurable: the new file has replaced it, but the
/// folder entry may not survive a crash (either version can be found afterwards).
WriteResult WriteJsonResult(const fs::path& path, const nlohmann::json& json) {
    if (PresenceOf(path) == Presence::Folder ||
        (PresenceOf(path) == Presence::Other && fs::is_symlink(fs::symlink_status(path)))) {
        LOG_ERROR(Frontend, "Save history: {} is not a plain file", PathText(path));
        return WriteResult::Failed;
    }
    // Tests: the file is replaced, its folder is not flushed.
    if (path.filename() == journal_name && json.value("phase", std::string{}) == "committed" &&
        FaultFails("fail_commit_flush")) {
        (void)WriteFileAtomically(path, json.dump(1), false);
        return WriteResult::NotDurable;
    }
    const auto result = WriteFileAtomically(path, json.dump(1), true);
    if (result != WriteResult::Written) {
        LOG_ERROR(Frontend, "Save history: {} could not be written durably", PathText(path));
    }
    return result;
}

/// Durable or nothing: a write that may not survive a crash counts as failed.
bool WriteJson(const fs::path& path, const nlohmann::json& json) {
    return WriteJsonResult(path, json) == WriteResult::Written;
}

/// Titles whose restore ended in a commit that may or may not be on the disk (the journal was
/// replaced, its folder not flushed): neither rolling back nor finishing is safe in this run;
/// the game does not start until the next start has decided (process-wide, history queue).
std::set<u64>& Unsettled() {
    static std::set<u64> titles;
    return titles;
}

// ---- Restore journal ----------------------------------------------------------------------

enum class SwapOp { Swap, Create, Remove };

struct SwapStep {
    SwapOp op{};
    std::string rel; ///< Live save folder (relative to the NAND root)
    u32 n{};         ///< <staging>/<n>
    u64 live{};      ///< Swap, Remove: the live folder's inode before
    u64 staged{};    ///< Swap, Create: the staged copy's inode
};

struct Journal {
    /// "intent": nothing swapped yet (no swaps listed); "swaps": the list is final, swaps may
    /// have happened (an interruption rolls back); "committed": every swap is on the disk, the
    /// restore stands (an interruption finishes it).
    enum class Phase { Intent, Swaps, Committed } phase{Phase::Intent};
    u64 program_id{};
    std::string id;      ///< The copy being restored
    std::string undo_id; ///< The before-restore copy of the save it replaces (also the staging name)
    std::vector<SwapStep> swaps;
};

std::string_view OpName(SwapOp op) {
    switch (op) {
    case SwapOp::Swap:
        return "swap";
    case SwapOp::Create:
        return "create";
    case SwapOp::Remove:
        return "remove";
    }
    return "swap";
}

nlohmann::json ToJson(const Journal& journal) {
    auto swaps = nlohmann::json::array();
    for (const auto& step : journal.swaps) {
        swaps.push_back({{"op", OpName(step.op)},
                         {"rel", step.rel},
                         {"n", step.n},
                         {"live_ino", step.live},
                         {"staged_ino", step.staged}});
    }
    return {{"v", 2},
            {"phase", journal.phase == Journal::Phase::Intent  ? "intent"
                      : journal.phase == Journal::Phase::Swaps ? "swaps"
                                                               : "committed"},
            {"program_id", TitleName(journal.program_id)},
            {"id", journal.id},
            {"undo_id", journal.undo_id},
            {"swaps", swaps}};
}

/// A JSON unsigned integer (no float, no negative, no other type), at most `max`.
std::optional<u64> Unsigned(const nlohmann::json& value, u64 max = ~u64{0}) {
    if (!value.is_number_unsigned() && !(value.is_number_integer() && value.get<s64>() >= 0)) {
        return std::nullopt;
    }
    const u64 number = value.get<u64>();
    return number <= max ? std::optional<u64>{number} : std::nullopt;
}

std::optional<Journal> JournalFromJson(const nlohmann::json& json) {
    try {
        if (!json.is_object() || Unsigned(json.at("v")) != u64{2}) {
            return std::nullopt;
        }
        Journal journal;
        const auto phase = json.at("phase").get<std::string>();
        if (phase == "intent") {
            journal.phase = Journal::Phase::Intent;
        } else if (phase == "swaps") {
            journal.phase = Journal::Phase::Swaps;
        } else if (phase == "committed") {
            journal.phase = Journal::Phase::Committed;
        } else {
            return std::nullopt;
        }
        const auto program_text = json.at("program_id").get<std::string>();
        if (!AllHex(program_text, 16, true)) {
            return std::nullopt;
        }
        journal.program_id = std::stoull(program_text, nullptr, 16);
        journal.id = json.at("id").get<std::string>();
        journal.undo_id = json.at("undo_id").get<std::string>();
        const auto& swaps = json.at("swaps");
        if (journal.program_id == 0 || journal.id == journal.undo_id || !ValidId(journal.id) ||
            !ValidId(journal.undo_id) || !swaps.is_array() || swaps.size() > 64 ||
            (journal.phase == Journal::Phase::Intent && !swaps.empty()) || json.size() != 6) {
            return std::nullopt;
        }
        std::vector<std::string> rels;
        std::set<u32> numbers;
        for (const auto& item : swaps) {
            if (!item.is_object() || item.size() != 5) {
                return std::nullopt;
            }
            SwapStep step;
            const auto op = item.at("op").get<std::string>();
            if (op == "swap") {
                step.op = SwapOp::Swap;
            } else if (op == "create") {
                step.op = SwapOp::Create;
            } else if (op == "remove") {
                step.op = SwapOp::Remove;
            } else {
                return std::nullopt;
            }
            step.rel = item.at("rel").get<std::string>();
            const auto n = Unsigned(item.at("n"), 63);
            const auto live = Unsigned(item.at("live_ino"));
            const auto staged = Unsigned(item.at("staged_ino"));
            if (!n || !live || !staged) {
                return std::nullopt;
            }
            step.n = static_cast<u32>(*n);
            step.live = *live;
            step.staged = *staged;
            const bool shape = step.op == SwapOp::Create   ? step.live == 0 && step.staged != 0
                               : step.op == SwapOp::Remove ? step.staged == 0 && step.live != 0
                                                           : step.live != 0 && step.staged != 0 &&
                                                                 step.live != step.staged;
            if (!shape) {
                return std::nullopt;
            }
            if (!ValidSavePath(step.rel, journal.program_id) || !numbers.insert(step.n).second) {
                return std::nullopt;
            }
            rels.push_back(step.rel);
            journal.swaps.push_back(std::move(step));
        }
        if (!DistinctPaths(rels)) {
            return std::nullopt;
        }
        return journal;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

/// The restore staging folder of a journal, relative to the NAND root.
std::string StagingRel(const std::string& undo_id) {
    return "user/.glantine-restore/" + undo_id;
}

/// Undoes the journal's swaps that took place, by the folders' inodes: safe to run again after
/// an interruption. False: a folder is in a state the journal does not explain (nothing of it
/// is touched then), or a rename or flush failed.
bool RollBack(const Journal& journal, const fs::path& nand) {
    bool ok = true;
    std::set<fs::path> parents;
    const std::string staging_rel = StagingRel(journal.undo_id);
    const fs::path staging = nand / staging_rel;
    for (auto it = journal.swaps.rbegin(); it != journal.swaps.rend(); ++it) {
        const fs::path live = nand / it->rel;
        const fs::path staged = staging / std::to_string(it->n);
        // No link on the way to either folder (nothing outside the NAND folder is renamed).
        if (!RealParents(nand, it->rel) || !RealParents(nand, staging_rel + "/" + std::to_string(it->n))) {
            LOG_CRITICAL(Frontend, "Save history: a link on the way to {}; not rolled back", it->rel);
            ok = false;
            continue;
        }
        const auto live_now = InoOf(live);
        const auto staged_now = InoOf(staged);
        int rc = 0;
        bool known = true;
        switch (it->op) {
        case SwapOp::Swap:
            if (live_now == it->staged && staged_now == it->live) {
                rc = ::renamex_np(staged.c_str(), live.c_str(), RENAME_SWAP);
            } else if (live_now != it->live) {
                known = false;
            }
            break;
        case SwapOp::Create:
            if (live_now == it->staged && !staged_now) {
                rc = ::rename(live.c_str(), staged.c_str());
            } else if (live_now.has_value()) {
                known = false;
            }
            break;
        case SwapOp::Remove:
            if (!live_now && staged_now == it->live) {
                rc = ::rename(staged.c_str(), live.c_str());
            } else if (live_now != it->live) {
                known = false;
            }
            break;
        }
        if (!known) {
            LOG_CRITICAL(Frontend, "Save history: {} is not as the restore journal knows it",
                         it->rel);
            ok = false;
        } else if (rc != 0) {
            LOG_CRITICAL(Frontend, "Save history: rolling back {} failed ({})", it->rel,
                         std::strerror(errno));
            ok = false;
        }
        parents.insert(live.parent_path());
    }
    for (const auto& parent : parents) {
        ok = SyncDir(parent) && ok;
    }
    if (fs::exists(staging)) {
        ok = SyncDir(staging) && ok;
    }
    return ok && !FaultFails("fail_rollback");
}

/// Local midnight starting the day `days` before the one `now` falls on.
s64 DayStart(s64 now, int days) {
    const std::time_t time = static_cast<std::time_t>(now);
    std::tm tm{};
    localtime_r(&time, &tm);
    tm.tm_mday -= days;
    tm.tm_hour = 0;
    tm.tm_min = 0;
    tm.tm_sec = 0;
    tm.tm_isdst = -1;
    return static_cast<s64>(std::mktime(&tm));
}

int LocalDay(s64 when) {
    const std::time_t time = static_cast<std::time_t>(when);
    std::tm tm{};
    localtime_r(&time, &tm);
    return (tm.tm_year + 1900) * 10000 + (tm.tm_mon + 1) * 100 + tm.tm_mday;
}

/// Newest first: by the commit order, the clock only between copies that have none.
bool Newer(const Entry& a, const Entry& b) {
    if (a.meta.seq != b.meta.seq) {
        return a.meta.seq > b.meta.seq;
    }
    return a.meta.ended != b.meta.ended ? a.meta.ended > b.meta.ended : a.id > b.id;
}

std::vector<std::string_view> Split(std::string_view rel, char separator = '/') {
    std::vector<std::string_view> parts;
    std::size_t start = 0;
    while (true) {
        const auto end = rel.find(separator, start);
        parts.push_back(rel.substr(start, end == rel.npos ? rel.npos : end - start));
        if (end == rel.npos) {
            return parts;
        }
        start = end + 1;
    }
}

} // namespace

// ---- Free functions ----------------------------------------------------------------------------

std::string_view KindName(Kind kind) {
    switch (kind) {
    case Kind::Session:
        return "session";
    case Kind::BeforeRestore:
        return "before_restore";
    case Kind::BeforeMoveIn:
        return "before_move_in";
    }
    return "session";
}

bool ValidSavePath(std::string_view rel, u64 program_id) {
    const auto parts = Split(rel);
    if (parts.size() < 5 || parts[0] != "user" || parts[1] != "save") {
        return false;
    }
    const std::string tid = TitleName(program_id);
    const std::string base_tid = TitleName(program_id & ~u64{0xFF});
    if (parts.size() == 5 && parts[2] == "0000000000000000") {
        return AllHex(parts[3], 32, true) && parts[4] == tid;
    }
    if (parts.size() == 6 && parts[2] == "account") {
        return AllHex(parts[3], 32, false) && parts[4] == base_tid && parts[5] == "0";
    }
    if (parts.size() == 5 && parts[2] == "device") {
        return parts[3] == base_tid && parts[4] == "0";
    }
    return false;
}

bool IsAccountSave(std::string_view rel) {
    const auto parts = Split(rel);
    if (parts.size() > 3 && parts[2] == "account") {
        return true;
    }
    return parts.size() > 3 && parts[2] == "0000000000000000" &&
           parts[3] != "00000000000000000000000000000000";
}

bool ValidId(std::string_view id) {
    // YYYYMMDD-HHMMSS-xxxx
    if (id.size() != 20 || id[8] != '-' || id[15] != '-') {
        return false;
    }
    for (std::size_t i = 0; i < id.size(); ++i) {
        if (i == 8 || i == 15) {
            continue;
        }
        const char c = id[i];
        const bool digit = c >= '0' && c <= '9';
        const bool hex = digit || (c >= 'a' && c <= 'f');
        if (i < 15 ? !digit : !hex) {
            return false;
        }
    }
    return true;
}

namespace {
/// EDEN_NX2_HISTORY_FAULT holds `step` (one name, or several separated by commas).
bool FaultNamed(std::string_view step) {
    const char* fault = std::getenv("EDEN_NX2_HISTORY_FAULT");
    if (fault == nullptr) {
        return false;
    }
    for (const auto part : Split(fault, ',')) {
        if (part == step) {
            return true;
        }
    }
    return false;
}
} // namespace

void FaultPoint(std::string_view step) {
    if (!FaultNamed(step)) {
        return;
    }
    LOG_CRITICAL(Frontend, "Save history: EDEN_NX2_HISTORY_FAULT={}: the process ends here", step);
    std::fprintf(stderr, "save history: fault %.*s, the process ends\n",
                 static_cast<int>(step.size()), step.data());
    std::fflush(stderr);
    std::_Exit(86);
}

bool FaultFails(std::string_view step) {
    if (!FaultNamed(step)) {
        return false;
    }
    LOG_CRITICAL(Frontend, "Save history: EDEN_NX2_HISTORY_FAULT={}: this step fails", step);
    return true;
}

std::string TreeHash(const std::vector<std::pair<std::string, fs::path>>& folders, u64* bytes) {
    // (relative path, type, absolute path)
    std::vector<std::tuple<std::string, char, fs::path>> items;
    for (const auto& [rel, abs] : folders) {
        if (PresenceOf(abs) != Presence::Folder) {
            return {};
        }
        items.emplace_back(rel, 'd', abs);
        std::error_code ec;
        for (const auto& path : ChildrenOf<fs::recursive_directory_iterator>(abs, ec)) {
            std::error_code type_ec;
            const auto status = fs::symlink_status(path, type_ec);
            if (type_ec) {
                ec = type_ec;
                break;
            }
            const char type = status.type() == fs::file_type::directory ? 'd'
                              : status.type() == fs::file_type::regular ? 'f'
                              : status.type() == fs::file_type::symlink ? 'l'
                                                                        : 'o';
            items.emplace_back(rel + "/" + path.lexically_relative(abs).generic_string(), type,
                               path);
        }
        if (ec) {
            LOG_ERROR(Frontend, "Save history: cannot read {} ({})", PathText(abs), ec.message());
            return {};
        }
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    Sha256 hash;
    u64 total = 0;
    for (const auto& [rel, type, abs] : items) {
        hash.Field(std::string_view{&type, 1});
        hash.Field(rel);
        std::error_code ec;
        if (type == 'f') {
            const u64 size = fs::file_size(abs, ec);
            const auto contents = ec ? std::nullopt : FileHash(abs);
            if (!contents) {
                LOG_ERROR(Frontend, "Save history: cannot read {}", PathText(abs));
                return {};
            }
            total += size;
            hash.Field(std::to_string(size));
            hash.Field(*contents);
        } else if (type == 'l') {
            const auto target = fs::read_symlink(abs, ec);
            if (ec) {
                LOG_ERROR(Frontend, "Save history: cannot read the link {}", PathText(abs));
                return {};
            }
            hash.Field(target.string());
        }
    }
    if (bytes != nullptr) {
        *bytes = total;
    }
    return hash.Hex();
}

std::vector<std::string> PruneSelection(const std::vector<Entry>& entries, s64 now) {
    std::vector<const Entry*> sorted;
    for (const auto& entry : entries) {
        sorted.push_back(&entry);
    }
    std::sort(sorted.begin(), sorted.end(), [](const Entry* a, const Entry* b) { return Newer(*a, *b); });
    std::set<std::string> keep;
    std::set<Kind> newest_seen;
    std::set<int> days_seen;
    std::size_t sessions = 0;
    const s64 recent_from = DayStart(now, keep_days - 1);
    for (const Entry* entry : sorted) {
        const auto& meta = entry->meta;
        const bool newest_of_kind = newest_seen.insert(meta.kind).second;
        const bool recent = meta.ended >= recent_from;
        bool kept = newest_of_kind;
        switch (meta.kind) {
        case Kind::Session:
            if (sessions++ < keep_sessions) {
                kept = true;
            }
            if (recent && days_seen.insert(LocalDay(meta.ended)).second) {
                kept = true;
            }
            break;
        case Kind::BeforeRestore:
        case Kind::BeforeMoveIn:
            kept = kept || recent;
            break;
        }
        if (kept) {
            keep.insert(entry->id);
        }
    }
    std::vector<std::string> drop;
    for (const Entry* entry : sorted) {
        if (!keep.contains(entry->id)) {
            drop.push_back(entry->id);
        }
    }
    return drop;
}

// ---- Vault -------------------------------------------------------------------------------------

Vault::Vault(fs::path root_, fs::path nand_) : root{std::move(root_)}, nand{std::move(nand_)} {}

fs::path Vault::TitleDir(u64 program_id) const {
    return root / TitleName(program_id);
}

fs::path Vault::JournalPath() const {
    return root / journal_name;
}

fs::path Vault::StagingRoot() const {
    return nand / "user" / ".glantine-restore";
}

std::string Vault::NewId(const fs::path& title_dir, s64 when) const {
    const std::time_t time = static_cast<std::time_t>(when);
    std::tm tm{};
    localtime_r(&time, &tm);
    std::array<char, 32> stamp{};
    std::strftime(stamp.data(), stamp.size(), "%Y%m%d-%H%M%S", &tm);
    while (true) {
        const std::string id = fmt::format("{}-{:04x}", stamp.data(), ::arc4random_uniform(0x10000));
        if (PresenceOf(title_dir / id) == Presence::Missing &&
            PresenceOf(title_dir / (id + partial_suffix)) == Presence::Missing) {
            return id;
        }
    }
}

u64 Vault::NextSeq(u64 program_id) const {
    u64 seq = 0;
    for (const auto& entry : List(program_id)) {
        seq = std::max(seq, entry.meta.seq);
    }
    return seq + 1;
}

std::vector<Entry> Vault::List(u64 program_id) const {
    std::vector<Entry> out;
    const fs::path dir = TitleDir(program_id);
    if (PresenceOf(dir) != Presence::Folder) {
        return out;
    }
    std::error_code ec;
    for (const auto& path : ChildrenOf<fs::directory_iterator>(dir, ec)) {
        const std::string name = path.filename().string();
        if (!ValidId(name) || PresenceOf(path) != Presence::Folder) {
            continue;
        }
        if (auto meta = ReadMeta(path, program_id)) {
            out.push_back(Entry{name, std::move(*meta)});
        }
    }
    std::sort(out.begin(), out.end(), Newer);
    return out;
}

std::vector<u64> Vault::Titles() const {
    std::vector<u64> out;
    std::error_code ec;
    for (const auto& path : ChildrenOf<fs::directory_iterator>(root, ec)) {
        const std::string name = path.filename().string();
        if (AllHex(name, 16, true) && PresenceOf(path) == Presence::Folder) {
            out.push_back(std::stoull(name, nullptr, 16));
        }
    }
    return out;
}

fs::path Vault::PendingPicture(u64 program_id) const {
    return TitleDir(program_id) / pending_name;
}

fs::path Vault::PictureOf(u64 program_id, const Entry& entry) const {
    if (entry.meta.picture.empty()) {
        return {};
    }
    return TitleDir(program_id) / entry.id / entry.meta.picture;
}

Vault::Latest Vault::LatestOf(u64 program_id) const {
    Latest latest;
    std::error_code ec;
    fs::file_time_type picture_time{};
    for (const auto& entry : List(program_id)) {
        if (entry.meta.kind != Kind::Session) {
            continue;
        }
        if (latest.ended == 0) {
            latest.ended = entry.meta.ended;
            latest.played_seconds = entry.meta.played_seconds;
        }
        if (const auto picture = PictureOf(program_id, entry); !picture.empty()) {
            const auto time = fs::last_write_time(picture, ec);
            if (!ec) {
                latest.picture = picture;
                picture_time = time;
                break;
            }
        }
    }
    // A title without a save keeps its picture apart; the newer one wins.
    const fs::path loose = TitleDir(program_id) / latest_name;
    const auto loose_time = fs::last_write_time(loose, ec);
    if (!ec && PresenceOf(loose) == Presence::Other &&
        (latest.picture.empty() || loose_time > picture_time)) {
        latest.picture = loose;
    }
    return latest;
}

u64 Vault::Pending() const {
    if (!Unsettled().empty()) {
        return *Unsettled().begin();
    }
    if (PresenceOf(JournalPath()) == Presence::Missing) {
        return 0;
    }
    const auto text = ReadSmallFile(JournalPath());
    const auto journal =
        text ? JournalFromJson(nlohmann::json::parse(*text, nullptr, false)) : std::nullopt;
    // A journal that cannot be read blocks every title: which one it is for is not known. A
    // committed one blocks nothing: its restore stands, only tidying up is left.
    if (!journal) {
        return ~u64{0};
    }
    // A committed journal is trusted only once the vault folder is flushed: its rename may not
    // be on the disk yet.
    if (journal->phase == Journal::Phase::Committed && !FaultFails("fail_trust_flush") &&
        SyncDir(root)) {
        return 0;
    }
    return journal->program_id;
}

bool Vault::RemoveEntry(const fs::path& title_dir, const std::string& id) {
    // Renamed first, so an interruption leaves trash (removed at the next start), never a
    // half-deleted copy that would still be listed.
    const fs::path trash = title_dir / (trash_prefix + id);
    std::error_code ec;
    fs::rename(title_dir / id, trash, ec);
    if (ec) {
        LOG_ERROR(Frontend, "Save history: cannot remove {} ({})", id, ec.message());
        return false;
    }
    SyncDir(title_dir);
    FaultPoint("prune_trash");
    fs::remove_all(trash, ec);
    if (ec) {
        LOG_ERROR(Frontend, "Save history: {} only partly removed ({})", id, ec.message());
        return false;
    }
    return true;
}

SnapshotResult Vault::Snapshot(const Source& source, std::string* made_id) {
    if (Pending() != 0) {
        LOG_ERROR(Frontend, "Save history: a restore journal is pending; no copy taken");
        return SnapshotResult::Failed;
    }
    return Take(source, made_id, {});
}

SnapshotResult Vault::Take(const Source& source, std::string* made_id,
                           const std::string& forced_id) {
    if (!DistinctPaths(source.paths)) {
        LOG_ERROR(Frontend, "Save history: save paths overlap; no copy taken");
        return SnapshotResult::Failed;
    }
    std::vector<std::pair<std::string, fs::path>> present;
    std::vector<std::string> absent;
    for (const auto& rel : source.paths) {
        if (!ValidSavePath(rel, source.program_id) || !RealParents(nand, rel)) {
            LOG_ERROR(Frontend, "Save history: not a save path of {:016X}: {}", source.program_id,
                      rel);
            return SnapshotResult::Failed;
        }
        const fs::path live = nand / rel;
        switch (PresenceOf(live)) {
        case Presence::Folder:
            present.emplace_back(rel, live);
            break;
        case Presence::Missing:
            absent.push_back(rel);
            break;
        case Presence::Other:
            LOG_WARNING(Frontend, "Save history: {} is not a folder (a link?); not kept", rel);
            return SnapshotResult::Failed;
        }
    }
    const fs::path title_dir = TitleDir(source.program_id);
    // Moves the session's picture to `to` (atomic replace); false when there is none.
    const auto take_picture = [&source](const fs::path& to) {
        if (source.picture.empty() || PresenceOf(source.picture) != Presence::Other) {
            return false;
        }
        std::error_code ec;
        fs::rename(source.picture, to, ec);
        if (ec) {
            LOG_WARNING(Frontend, "Save history: picture not kept ({})", ec.message());
        }
        return !ec;
    };
    if (present.empty() && source.kind == Kind::Session) {
        if (!source.unclean) {
            take_picture(title_dir / latest_name);
        }
        return SnapshotResult::NoSave;
    }

    const auto entries = List(source.program_id);
    const Entry* newest = entries.empty() ? nullptr : &entries.front();
    const std::string stat_sig = StatSignature(present);
    // A game start compares the cheap signature first: the save is unchanged since the copy.
    if (source.kind == Kind::Session && source.unclean && newest != nullptr &&
        !stat_sig.empty() && newest->meta.stat_sig == stat_sig &&
        newest->meta.user_uuid == source.user_uuid) {
        return SnapshotResult::Same;
    }
    u64 bytes = 0;
    const std::string tree_hash = TreeHash(present, &bytes);
    if (tree_hash.empty()) {
        return SnapshotResult::Failed;
    }
    const std::string state_hash = StateHash(tree_hash, absent, source.user_uuid);

    if (source.kind == Kind::Session && newest != nullptr) {
        // The copy restored last stands for the save too until the next copy.
        const Entry* restored = nullptr;
        if (newest->meta.kind == Kind::BeforeRestore) {
            for (const auto& entry : entries) {
                if (entry.id == newest->meta.restored) {
                    restored = &entry;
                }
            }
        }
        const Entry* same = newest->meta.state_hash == state_hash ? newest
                            : restored != nullptr && restored->meta.state_hash == state_hash
                                ? restored
                                : nullptr;
        if (source.unclean && same != nullptr) {
            return SnapshotResult::Same;
        }
        if (!source.unclean && newest->meta.kind == Kind::Session && same == newest) {
            // The game did not save: the last copy stands for this session too.
            Meta meta = newest->meta;
            meta.ended = std::max(meta.ended, source.ended);
            meta.played_seconds += source.played_seconds;
            meta.stat_sig = stat_sig;
            if (take_picture(title_dir / newest->id / picture_name)) {
                meta.picture = picture_name;
            }
            if (!WriteJson(title_dir / newest->id / meta_name, ToJson(meta))) {
                LOG_ERROR(Frontend, "Save history: cannot update {}", newest->id);
            }
            if (made_id != nullptr) {
                *made_id = newest->id;
            }
            Prune(source.program_id, source.ended);
            return SnapshotResult::Same;
        }
    }

    const std::string id = forced_id.empty() ? NewId(title_dir, source.ended) : forced_id;
    const fs::path partial = title_dir / (id + partial_suffix);
    std::error_code ec;
    fs::remove_all(partial, ec);
    fs::create_directories(partial / "save", ec);
    if (ec || PresenceOf(title_dir) != Presence::Folder) {
        LOG_ERROR(Frontend, "Save history: cannot create {} ({})", PathText(partial),
                  ec.message());
        return SnapshotResult::Failed;
    }
    const auto fail = [&] {
        std::error_code ignored;
        fs::remove_all(partial, ignored);
        return SnapshotResult::Failed;
    };
    std::vector<std::pair<std::string, fs::path>> copies;
    for (const auto& [rel, live] : present) {
        const fs::path copy = partial / "save" / rel;
        if (!CloneTree(live, copy)) {
            return fail();
        }
        copies.emplace_back(rel, copy);
    }
    if (TreeHash(copies) != tree_hash) {
        LOG_ERROR(Frontend, "Save history: the copy of {:016X} differs from the save; not kept",
                  source.program_id);
        return fail();
    }
    FaultPoint("snapshot_copy");

    Meta meta;
    meta.kind = source.kind;
    meta.program_id = source.program_id;
    meta.seq = NextSeq(source.program_id);
    meta.title = source.title;
    meta.user_uuid = source.user_uuid;
    meta.user_name = source.user_name;
    meta.started = source.started;
    meta.ended = source.ended;
    meta.played_seconds = source.played_seconds;
    for (const auto& item : present) {
        meta.paths.push_back(item.first);
    }
    meta.absent = absent;
    meta.bytes = bytes;
    meta.tree_hash = tree_hash;
    meta.state_hash = state_hash;
    meta.stat_sig = stat_sig;
    meta.app_version = source.app_version;
    meta.unclean = source.unclean;
    meta.restored = source.restored;
    if (take_picture(partial / picture_name)) {
        meta.picture = picture_name;
    }
    if (!WriteJson(partial / meta_name, ToJson(meta))) {
        return fail();
    }
    fs::rename(partial, title_dir / id, ec);
    if (ec || !SyncDir(title_dir)) {
        LOG_ERROR(Frontend, "Save history: cannot complete {} ({})", id, ec.message());
        std::error_code ignored;
        fs::remove_all(title_dir / id, ignored);
        return fail();
    }
    LOG_INFO(Frontend, "Save history: kept {:016X} as {} ({}, {} bytes{})", source.program_id, id,
             KindName(source.kind), bytes, source.unclean ? ", at game start" : "");
    if (made_id != nullptr) {
        *made_id = id;
    }
    if (source.kind == Kind::Session) {
        Prune(source.program_id, source.ended);
    }
    return SnapshotResult::Made;
}

void Vault::Prune(u64 program_id, s64 now) {
    const fs::path title_dir = TitleDir(program_id);
    std::size_t removed = 0;
    for (const auto& id : PruneSelection(List(program_id), now)) {
        removed += RemoveEntry(title_dir, id) ? 1 : 0;
    }
    if (removed != 0) {
        LOG_INFO(Frontend, "Save history: {} older copies of {:016X} removed", removed,
                 program_id);
    }
}

const Entry* Vault::UndoEntry(const std::vector<Entry>& entries) const {
    for (const auto& entry : entries) {
        if (entry.meta.kind == Kind::BeforeRestore) {
            return &entry;
        }
    }
    return nullptr;
}

std::string Vault::Restore(u64 program_id, const std::string& id,
                           const std::vector<std::string>& current_paths,
                           const std::vector<std::string>& all_layouts, s64 now,
                           const std::string& app_version) {
    if (Pending() != 0) {
        return "An earlier restore was interrupted. Restart MacGlantine first.";
    }
    if (PresenceOf(JournalPath()) != Presence::Missing) {
        // A committed restore's journal left behind: tidied up first (its staging goes only
        // once the journal's removal is on the disk).
        const auto text = ReadSmallFile(JournalPath());
        const auto old = text ? JournalFromJson(nlohmann::json::parse(*text, nullptr, false))
                              : std::nullopt;
        if (!old || !FinishCommitted(old->undo_id) || PresenceOf(JournalPath()) != Presence::Missing) {
            return "An earlier restore is still being tidied up. Restart MacGlantine first.";
        }
    }
    const auto entries = List(program_id);
    const auto found = std::find_if(entries.begin(), entries.end(),
                                    [&](const Entry& e) { return e.id == id; });
    if (!ValidId(id) || found == entries.end()) {
        return "This saved copy no longer exists.";
    }
    const Meta& meta = found->meta;
    const fs::path title_dir = TitleDir(program_id);

    // Each kept folder goes where the game reads that save now (the layout may have changed),
    // unless the copy holds that very folder too (then every folder goes back where it was).
    std::vector<std::string> recorded = meta.paths;
    recorded.insert(recorded.end(), meta.absent.begin(), meta.absent.end());
    const auto target_of = [&](const std::string& rel) {
        for (const auto& current : current_paths) {
            if (ValidSavePath(current, program_id) && IsAccountSave(current) == IsAccountSave(rel) &&
                std::find(recorded.begin(), recorded.end(), current) == recorded.end()) {
                return current;
            }
        }
        return rel;
    };
    // targets: meta.paths (staged), then the folders an absent save must not leave behind: the
    // save in every layout the game could fall back to.
    std::vector<std::string> targets;
    for (const auto& rel : meta.paths) {
        targets.push_back(target_of(rel));
    }
    const std::size_t kept_count = targets.size();
    for (const auto& rel : meta.absent) {
        std::vector<std::string> gone{target_of(rel), rel};
        for (const auto& other : all_layouts) {
            if (ValidSavePath(other, program_id) && IsAccountSave(other) == IsAccountSave(rel)) {
                gone.push_back(other);
            }
        }
        for (const auto& path : gone) {
            if (std::find(targets.begin(), targets.end(), path) == targets.end()) {
                targets.push_back(path);
            }
        }
    }
    if (!DistinctPaths(targets)) {
        return "This saved copy does not fit the save folders of the game.";
    }
    const auto staging_dev = DevOf(nand / "user");
    for (const auto& rel : targets) {
        if (!ValidSavePath(rel, program_id) || !RealParents(nand, rel) ||
            PresenceOf(nand / rel) == Presence::Other) {
            return "The save folder is a link or a file, so it was left as it is.";
        }
    }
    for (const auto& rel : meta.paths) {
        if (!RealParents(title_dir / id, "save/" + rel) ||
            PresenceOf(title_dir / id / "save" / rel) != Presence::Folder) {
            return "This saved copy is damaged, so nothing was changed.";
        }
    }

    Journal journal{Journal::Phase::Intent, program_id, id, NewId(title_dir, now), {}};
    const std::string staging_rel = StagingRel(journal.undo_id);
    const fs::path staging = nand / staging_rel;
    if (!RealParents(nand, staging_rel + "/0")) {
        return "The save folder is a link or a file, so it was left as it is.";
    }
    // Nothing of the live save is changed (any more): the journal goes first, durably; only
    // then the undo copy and the staged folders.
    const auto clean_up = [&] {
        std::error_code ignored;
        fs::remove(JournalPath(), ignored);
        if (!SyncDir(root)) {
            LOG_ERROR(Frontend, "Save history: journal removal not flushed; staging kept");
            return;
        }
        fs::remove_all(title_dir / journal.undo_id, ignored);
        fs::remove_all(title_dir / (journal.undo_id + partial_suffix), ignored);
        fs::remove_all(staging, ignored);
        fs::remove(StagingRoot(), ignored); // Only when empty
    };
    std::error_code ec;
    fs::create_directories(root, ec);
    if (FaultFails("fail_journal_intent") || !WriteJson(JournalPath(), ToJson(journal))) {
        clean_up();
        return "The save history folder cannot be written.";
    }

    // 1. The save that is replaced is kept first: the undo (under the journal, which names it).
    Source undo;
    undo.kind = Kind::BeforeRestore;
    undo.program_id = program_id;
    undo.title = meta.title;
    undo.user_uuid = meta.user_uuid;
    undo.user_name = meta.user_name;
    undo.started = now;
    undo.ended = now;
    undo.paths = targets;
    undo.app_version = app_version;
    undo.restored = id;
    if (Take(undo, nullptr, journal.undo_id) != SnapshotResult::Made) {
        clean_up();
        return "Your current save could not be kept, so nothing was changed.";
    }
    FaultPoint("after_undo");

    // 2. The copy is staged next to the live save (same volume: the swaps are renames).
    fs::create_directories(staging, ec);
    if (ec || DevOf(staging) != staging_dev) {
        clean_up();
        return "The saved copy could not be prepared. Nothing was changed.";
    }
    std::vector<std::pair<std::string, fs::path>> staged;
    for (u32 n = 0; n < meta.paths.size(); ++n) {
        const fs::path dst = staging / std::to_string(n);
        if (!CloneTree(title_dir / id / "save" / meta.paths[n], dst)) {
            clean_up();
            return "The saved copy could not be prepared (is the disk full?). Nothing was changed.";
        }
        staged.emplace_back(meta.paths[n], dst);
    }
    const bool links = std::any_of(staged.begin(), staged.end(),
                                   [](const auto& item) { return HasLinks(item.second); });
    if (links || TreeHash(staged) != meta.tree_hash) {
        clean_up();
        return "This saved copy is damaged, so nothing was changed.";
    }
    std::set<fs::path> parents;
    for (u32 n = 0; n < targets.size(); ++n) {
        const bool kept = n < kept_count;
        const fs::path live = nand / targets[n];
        const auto live_ino = InoOf(live);
        SwapStep step{SwapOp::Swap, targets[n], n, live_ino.value_or(0), 0};
        if (kept) {
            step.staged = InoOf(staging / std::to_string(n)).value_or(0);
            if (!live_ino) {
                step.op = SwapOp::Create;
                fs::create_directories(live.parent_path(), ec);
            }
        } else if (live_ino) {
            step.op = SwapOp::Remove;
        } else {
            continue; // Absent then and now.
        }
        if (DevOf(live.parent_path()) != staging_dev) {
            clean_up();
            return "Restore needs the save folders on one volume. Nothing was changed.";
        }
        parents.insert(live.parent_path());
        journal.swaps.push_back(std::move(step));
    }
    journal.phase = Journal::Phase::Swaps;
    if (!SyncDir(staging) || FaultFails("fail_journal_swaps") ||
        !WriteJson(JournalPath(), ToJson(journal))) {
        clean_up();
        return "The save history folder cannot be written.";
    }
    FaultPoint("after_stage");

    // 3. The swaps, each checked against the journal's inodes first.
    const auto undo_now = [&](const char* why) {
        if (!RollBack(journal, nand)) {
            LOG_CRITICAL(Frontend, "Save history: restore of {:016X} failed ({}) and could not be "
                                   "undone; the journal stays", program_id, why);
            return std::string{"The restore failed and could not be undone. Restart MacGlantine."};
        }
        clean_up();
        return std::string{};
    };
    for (std::size_t i = 0; i < journal.swaps.size(); ++i) {
        const auto& step = journal.swaps[i];
        const fs::path live = nand / step.rel;
        const fs::path dst = staging / std::to_string(step.n);
        const auto live_now = InoOf(live);
        const auto staged_now = InoOf(dst);
        int rc = 0;
        bool expected = true;
        switch (step.op) {
        case SwapOp::Swap:
            expected = live_now == step.live && staged_now == step.staged;
            rc = expected ? ::renamex_np(dst.c_str(), live.c_str(), RENAME_SWAP) : 0;
            break;
        case SwapOp::Create:
            expected = !live_now && staged_now == step.staged;
            rc = expected ? ::rename(dst.c_str(), live.c_str()) : 0;
            break;
        case SwapOp::Remove:
            expected = live_now == step.live && !staged_now;
            rc = expected ? ::rename(live.c_str(), dst.c_str()) : 0;
            break;
        }
        if (!expected || rc != 0) {
            const int error = errno;
            LOG_ERROR(Frontend, "Save history: restoring {} failed ({})", step.rel,
                      expected ? std::strerror(error) : "changed meanwhile");
            if (auto reason = undo_now("swap"); !reason.empty()) {
                return reason;
            }
            return expected && (error == ENOTSUP || error == EXDEV)
                       ? "Restore needs the save folder on an APFS volume. Nothing was changed."
                       : "The save could not be replaced. Nothing was changed.";
        }
        FaultPoint(fmt::format("after_swap_{}", i + 1));
    }
    FaultPoint("after_swaps");
    // 4. Protocol: (1) both sides of the renames on the disk (the live parents and the staging
    // folder); (2) the journal durably rewritten as "committed" - until then a failure rolls
    // back with the journal intact; (3) the journal unlinked and the vault flushed - a journal
    // that comes back after a crash says "committed" and is finished forward, never rolled
    // back; (4) the staging deleted only after (3)'s flush.
    bool flushed = !FaultFails("fail_parent_flush");
    for (const auto& parent : parents) {
        flushed = SyncDir(parent) && flushed;
    }
    flushed = SyncDir(staging) && flushed;
    if (flushed) {
        FaultPoint("after_flush");
    }
    journal.phase = Journal::Phase::Committed;
    const WriteResult commit = !flushed || FaultFails("fail_commit_write")
                                   ? WriteResult::Failed
                                   : WriteJsonResult(JournalPath(), ToJson(journal));
    if (commit == WriteResult::NotDurable) {
        // The disk may hold "swaps" or "committed": nothing is rolled back, unlinked or
        // removed; the next start decides by what it finds (both sides are flushed, so either
        // way is safe then).
        Unsettled().insert(program_id);
        LOG_CRITICAL(Frontend, "Save history: the commit of {:016X} may not be on the disk; "
                               "journal and staging kept for the next start", program_id);
        return "Finishing this restore needs a restart of MacGlantine.";
    }
    if (commit != WriteResult::Written) {
        journal.phase = Journal::Phase::Swaps;
        if (auto reason = undo_now("finish"); !reason.empty()) {
            return reason;
        }
        return "The restore could not be completed. Nothing was changed.";
    }
    FaultPoint("after_commit");
    // Committed: the restore stands; what is left is tidying up, and an interruption from here
    // on is finished at the next start (RecoverAtStart).
    // (A committed journal left behind blocks nothing; the next start tidies it up.)
    (void)FinishCommitted(journal.undo_id);
    LOG_INFO(Frontend, "Save history: {:016X} restored from {} (undo {})", program_id, id,
             journal.undo_id);
    Prune(program_id, now);
    return {};
}

bool Vault::FinishCommitted(const std::string& undo_id) {
    // Never through a link (the staging root or the user folder): checked before the journal
    // goes, so such a state stays as it is, recoverable by hand.
    if (!RealParents(nand, StagingRel(undo_id) + "/0")) {
        LOG_CRITICAL(Frontend, "Save history: the restore folder is behind a link; left as it is");
        return false;
    }
    // The "committed" journal is trusted only once it is on the disk.
    if (FaultFails("fail_trust_flush") || !SyncDir(root)) {
        LOG_ERROR(Frontend, "Save history: the committed journal could not be flushed; left for the next start");
        return false;
    }
    std::error_code ec;
    if (FaultFails("fail_journal_remove")) {
        ec = std::make_error_code(std::errc::io_error);
    } else {
        fs::remove(JournalPath(), ec);
    }
    if (ec) {
        LOG_ERROR(Frontend, "Save history: the committed journal could not be removed ({})",
                  ec.message());
        return false;
    }
    // The staging folder holds the replaced save (also in the undo copy). It goes only once the
    // journal's removal is on the disk.
    if (FaultFails("fail_root_flush") || !SyncDir(root)) {
        LOG_WARNING(Frontend, "Save history: journal removal not flushed; staging kept until the next start");
        return true;
    }
    FaultPoint("after_unlink");
    if (RealParents(nand, StagingRel(undo_id) + "/0")) {
        fs::remove_all(nand / StagingRel(undo_id), ec);
        fs::remove(StagingRoot(), ec);
    }
    return true;
}

std::string Vault::Clear(u64 program_id) {
    if (Pending() != 0) {
        return "An earlier restore was interrupted. Restart MacGlantine first.";
    }
    const fs::path title_dir = TitleDir(program_id);
    bool ok = true;
    for (const auto& entry : List(program_id)) {
        ok = RemoveEntry(title_dir, entry.id) && ok;
    }
    std::error_code ec;
    if (PresenceOf(title_dir / latest_name) == Presence::Other) {
        fs::remove(title_dir / latest_name, ec);
        ok = !ec && ok;
    }
    LOG_INFO(Frontend, "Save history: copies of {:016X} cleared{}", program_id,
             ok ? "" : " (some only partly)");
    return ok ? std::string{} : "Some saved copies could not be removed.";
}

Vault::Recovery Vault::RecoverAtStart() {
    Recovery recovery;
    std::error_code ec;
    if (PresenceOf(JournalPath()) != Presence::Missing) {
        const auto text = ReadSmallFile(JournalPath());
        const auto journal =
            text ? JournalFromJson(nlohmann::json::parse(*text, nullptr, false)) : std::nullopt;
        if (!journal) {
            LOG_CRITICAL(Frontend, "Save history: the restore journal cannot be read; left as it is");
            recovery.failed = true;
            recovery.program_id = ~u64{0};
            return recovery;
        }
        recovery.program_id = journal->program_id;
        if (journal->phase == Journal::Phase::Committed) {
            // Every swap was on the disk: the restore stands, only the tidying up is left.
            if (!FinishCommitted(journal->undo_id)) {
                recovery.failed = true;
                return recovery;
            }
            recovery.finished = true;
            LOG_WARNING(Frontend, "Save history: an interrupted restore of {:016X} was finished",
                        journal->program_id);
            return recovery;
        }
        if (!RollBack(*journal, nand)) {
            LOG_CRITICAL(Frontend, "Save history: an interrupted restore could not be rolled back; "
                                   "journal and staging folder kept");
            recovery.failed = true;
            return recovery;
        }
        fs::remove(JournalPath(), ec);
        if (ec || !SyncDir(root)) {
            recovery.failed = true;
            return recovery;
        }
        const fs::path title_dir = TitleDir(journal->program_id);
        if (PresenceOf(title_dir) == Presence::Folder) { // never through a linked title folder
            fs::remove_all(title_dir / journal->undo_id, ec);
            fs::remove_all(title_dir / (journal->undo_id + partial_suffix), ec);
            SyncDir(title_dir);
        }
        recovery.rolled_back = true;
        LOG_WARNING(Frontend, "Save history: an interrupted restore of {:016X} was rolled back",
                    journal->program_id);
    }
    // No restore is under way: leftovers of interrupted work go (never through a link).
    if (RealParents(nand, "user/.glantine-restore/0")) {
        fs::remove_all(StagingRoot(), ec);
    }
    for (const u64 title : Titles()) {
        const fs::path dir = TitleDir(title);
        std::error_code inner;
        for (const auto& path : ChildrenOf<fs::directory_iterator>(dir, inner)) {
            const std::string child = path.filename().string();
            if (child.ends_with(partial_suffix) || child.starts_with(trash_prefix) ||
                (ValidId(child) && PresenceOf(path / meta_name) == Presence::Missing)) {
                LOG_INFO(Frontend, "Save history: removing leftover {}", PathText(path));
                std::error_code removed;
                fs::remove_all(path, removed);
            }
        }
        RemoveStaleTempFiles(dir);
    }
    RemoveStaleTempFiles(root);
    return recovery;
}

std::string Vault::KeepAsIs() {
    if (PresenceOf(JournalPath()) == Presence::Missing) {
        return {};
    }
    // One name for both halves, the same on every try: the restore's own id, or (a journal
    // that cannot be read) a digest of the journal's bytes, which do not change between tries.
    const auto text = ReadSmallFile(JournalPath());
    if (!text) {
        return "The restore journal cannot be read.";
    }
    const auto journal = JournalFromJson(nlohmann::json::parse(*text, nullptr, false));
    std::string name;
    if (journal) {
        name = journal->undo_id;
    } else {
        Sha256 digest;
        digest.Add(text->data(), text->size());
        name = "journal-" + digest.Hex().substr(0, 16);
    }
    const fs::path user = nand / "user";
    if (!RealParents(nand, "user/.glantine-restore/0")) {
        return "The restore folder is behind a link, so it was left as it is.";
    }
    // The first free name of name, name-2, ... (the same on a retry: a folder moved by the
    // first try without its archive yet is taken up again), checked before anything moves.
    const bool staged = PresenceOf(StagingRoot()) != Presence::Missing;
    fs::path kept;
    fs::path archive;
    for (int n = 1;; ++n) {
        const std::string candidate = n == 1 ? name : fmt::format("{}-{}", name, n);
        kept = user / fmt::format(".glantine-kept-{}", candidate);
        archive = root / fmt::format("kept-{}.json", candidate);
        const bool kept_there = PresenceOf(kept) != Presence::Missing;
        if (PresenceOf(archive) == Presence::Missing && (!kept_there || !staged)) {
            name = candidate;
            break;
        }
    }
    std::error_code ec;
    if (staged) {
        fs::rename(StagingRoot(), kept, ec);
        if (ec) {
            return fmt::format("The restore folder could not be moved aside ({}).", ec.message());
        }
    }
    // The staged folders are in their new place on the disk before the journal goes (also on a
    // second try, when the first one moved them already).
    if (FaultFails("fail_kept_flush") || !SyncDir(user)) {
        return "The restore folder could not be moved aside for good. Try again.";
    }
    fs::rename(JournalPath(), archive, ec);
    if (ec || !SyncDir(root)) {
        return "The restore journal could not be moved aside.";
    }
    // Nothing can roll back or finish any more: the save on disk is the one kept.
    Unsettled().clear();
    LOG_WARNING(Frontend, "Save history: interrupted restore left as it is on disk (kept-{})", name);
    return {};
}

} // namespace FrontendCommon::SaveHistory
