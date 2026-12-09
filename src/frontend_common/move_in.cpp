// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "frontend_common/move_in.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>

#include <SimpleIni.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#ifdef __APPLE__
#include <libproc.h>
#include <unistd.h>
#endif

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/uuid.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/savedata_factory.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/set/settings_types.h"
#include "core/loader/loader.h"

namespace MoveIn {

namespace fs = std::filesystem;

namespace {

constexpr u64 SystemVersionTitleId = 0x0100000000000809;

// A source's own entries are taken as they are: a link is neither a folder nor a file here, so
// nothing is ever read through a link out of the source.
bool IsDir(const fs::path& path) {
    std::error_code ec;
    return fs::is_directory(fs::symlink_status(path, ec)) && !ec;
}

bool IsFile(const fs::path& path) {
    std::error_code ec;
    return fs::is_regular_file(fs::symlink_status(path, ec)) && !ec;
}

/// A game folder the source lists (the library may reach it through a link).
bool IsFolder(const fs::path& path) {
    std::error_code ec;
    return path.is_absolute() && fs::is_directory(path, ec);
}

std::string Lower(std::string text) {
    std::ranges::transform(text, text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
}

/// The file's bytes (at most `limit`); nullopt when it cannot be read.
std::optional<std::string> ReadFile(const fs::path& path, std::size_t limit = 16 << 20) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return std::nullopt;
    }
    std::string data(limit, '\0');
    file.read(data.data(), static_cast<std::streamsize>(limit));
    data.resize(static_cast<std::size_t>(file.gcount()));
    return data;
}

std::optional<nlohmann::json> ReadJson(const fs::path& path) {
    const auto text = ReadFile(path);
    if (!text) {
        return std::nullopt;
    }
    auto value = nlohmann::json::parse(*text, nullptr, false);
    if (value.is_discarded()) {
        LOG_WARNING(Frontend, "Move-in: {} is not valid JSON", Common::FS::PathToUTF8String(path));
        return std::nullopt;
    }
    return value;
}

std::string JsonString(const nlohmann::json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

/// Hex program id or save id ("010052002750a000"); nullopt for anything else.
std::optional<u64> ParseHex64(std::string_view text) {
    if (text.empty() || text.size() > 16) {
        return std::nullopt;
    }
    u64 value = 0;
    for (const char c : text) {
        const int digit = std::isdigit(static_cast<unsigned char>(c))
                              ? c - '0'
                              : (std::isxdigit(static_cast<unsigned char>(c))
                                     ? std::tolower(static_cast<unsigned char>(c)) - 'a' + 10
                                     : -1);
        if (digit < 0) {
            return std::nullopt;
        }
        value = (value << 4) | static_cast<u64>(digit);
    }
    return value;
}

/// Total size of the regular files below `dir`. Links are not followed.
u64 TreeBytes(const fs::path& dir) {
    u64 bytes = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it{dir, fs::directory_options::skip_permission_denied, ec},
         end;
         !ec && it != end; it.increment(ec)) {
        std::error_code status_ec;
        if (it->is_regular_file(status_ec) && !it->is_symlink(status_ec)) {
            bytes += it->file_size(status_ec);
        }
    }
    return bytes;
}

/// The folder's entries, sorted by name (a stable scan order).
std::vector<fs::path> Entries(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (fs::directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        out.push_back(it->path());
    }
    std::ranges::sort(out);
    return out;
}

/// .NET TimeSpan text ("[d.]hh:mm:ss[.fffffff]") in whole seconds.
u64 ParseTimeSpan(std::string_view text) {
    u64 days = 0;
    if (const auto dot = text.find('.'); dot != std::string_view::npos && dot < text.find(':')) {
        days = std::strtoull(std::string{text.substr(0, dot)}.c_str(), nullptr, 10);
        text.remove_prefix(dot + 1);
    }
    unsigned hours = 0, minutes = 0;
    double seconds = 0;
    if (std::sscanf(std::string{text}.c_str(), "%u:%u:%lf", &hours, &minutes, &seconds) != 3 ||
        !(seconds >= 0 && seconds < 60) || hours > 23 || minutes > 59 || days > 100000) {
        return 0;
    }
    return days * 86400 + hours * 3600ULL + minutes * 60ULL + static_cast<u64>(seconds);
}

/// ISO 8601 UTC ("2026-12-08T20:30:58.999889Z") in Unix seconds; 0 when it does not parse.
s64 ParseUtc(const std::string& text) {
    std::tm tm{};
    if (std::sscanf(text.c_str(), "%d-%d-%dT%d:%d:%d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday,
                    &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6) {
        return 0;
    }
    tm.tm_year -= 1900;
    tm.tm_mon -= 1;
    return static_cast<s64>(timegm(&tm));
}

/// A folder that holds or lies in our data, NAND or save folder is never a source (our NAND may
/// be set to another emulator's).
bool IsOurs(const fs::path& path) {
    std::error_code ec;
    const auto candidate = fs::weakly_canonical(path, ec);
    if (ec) {
        return true;
    }
    const auto within = [](const fs::path& inner, const fs::path& outer) {
        const auto [end, _] = std::mismatch(outer.begin(), outer.end(), inner.begin(), inner.end());
        return end == outer.end();
    };
    using Common::FS::EdenPath;
    for (const auto which : {EdenPath::EdenDir, EdenPath::NANDDir, EdenPath::SaveDir}) {
        const auto ours = fs::weakly_canonical(Common::FS::GetEdenPath(which), ec);
        if (!ec && !ours.empty() && (within(candidate, ours) || within(ours, candidate))) {
            return true;
        }
    }
    return false;
}

/// An app with this executable name runs (Eden only as Eden.app: the harness's own builds are
/// named eden too). Never this process.
bool AppRunning(const std::string& executable) {
#ifdef __APPLE__
    // proc_listallpids takes the buffer size in bytes and returns the number of pids.
    const int estimate = proc_listallpids(nullptr, 0);
    if (estimate <= 0) {
        return false;
    }
    std::vector<pid_t> pids(static_cast<std::size_t>(estimate) + 64);
    const int count = proc_listallpids(pids.data(), static_cast<int>(pids.size() * sizeof(pid_t)));
    if (count <= 0) {
        return false;
    }
    pids.resize(std::min(pids.size(), static_cast<std::size_t>(count)));
    const pid_t self = getpid();
    std::array<char, PROC_PIDPATHINFO_MAXSIZE> buffer{};
    for (const pid_t pid : pids) {
        if (pid <= 0 || pid == self || proc_pidpath(pid, buffer.data(), buffer.size()) <= 0) {
            continue;
        }
        const std::string path = Lower(buffer.data());
        const auto slash = path.rfind('/');
        if (path.substr(slash + 1) != executable) {
            continue;
        }
        if (executable == "eden" && path.find("/eden.app/") == std::string::npos) {
            continue;
        }
        return true;
    }
#else
    (void)executable;
#endif
    return false;
}

/// The .nca entries of a registered-content folder (files, or Ryujinx's folders of parts).
std::vector<fs::path> FirmwareEntries(const fs::path& registered) {
    std::vector<fs::path> out;
    for (const auto& entry : Entries(registered)) {
        if (Lower(entry.extension().string()) != ".nca") {
            continue;
        }
        if (IsFile(entry) || IsFile(entry / "00")) {
            out.push_back(entry);
        }
    }
    return out;
}

std::string TitleOf(const Context& context, u64 program_id, const std::string& fallback) {
    if (context.title) {
        if (auto title = context.title(program_id); !title.empty()) {
            return title;
        }
    }
    return fallback;
}

bool HaveSave(const Context& context, u64 program_id, bool device) {
    return context.have_save && context.have_save(program_id, device);
}

// ---- Ryujinx -----------------------------------------------------------------------------------

/// One Ryujinx save folder (bis/user/save/<save id>): its SaveDataAttribute from ExtraData0
/// (ExtraData1 when that is unreadable). Only account and device saves of games.
std::optional<Save> RyujinxSave(const fs::path& folder) {
    std::optional<std::string> extra;
    for (const char* name : {"ExtraData0", "ExtraData1"}) {
        extra = ReadFile(folder / name, 0x200);
        if (extra && extra->size() >= 0x40) {
            break;
        }
        extra.reset();
    }
    if (!extra) {
        return std::nullopt;
    }
    u64 program_id{}, user_high{}, user_low{};
    std::memcpy(&program_id, extra->data() + 0x00, 8);
    std::memcpy(&user_high, extra->data() + 0x08, 8);
    std::memcpy(&user_low, extra->data() + 0x10, 8);
    const u8 type = static_cast<u8>((*extra)[0x20]);
    constexpr u8 Account = 1;
    constexpr u8 Device = 3;
    if (program_id == 0 || (type != Account && type != Device)) {
        return std::nullopt;
    }
    // "0" is the committed save; "1" the working copy of a write in progress.
    const fs::path committed = folder / "0";
    if (!IsDir(committed)) {
        return std::nullopt;
    }
    Save save;
    save.program_id = program_id;
    save.device = type == Device;
    if (!save.device) {
        // Ryujinx writes a UserId as its high then its low half (Profiles.json user_id).
        save.user = fmt::format("{:016x}{:016x}", user_high, user_low);
    }
    save.dir = committed;
    return save;
}

std::optional<Source> ScanRyujinx(const fs::path& home, const Context& context) {
    const fs::path root = home / "Library" / "Application Support" / "Ryujinx";
    if (!IsDir(root) || IsOurs(root)) {
        return std::nullopt;
    }
    Source source;
    source.id = "ryujinx";
    source.name = "Ryujinx";
    source.root = root;
    source.running = AppRunning("ryujinx");
    for (const auto& keys : {root / "system" / "prod.keys", home / ".switch" / "prod.keys"}) {
        if (IsFile(keys)) {
            source.keys = keys;
            break;
        }
    }
    source.firmware = FirmwareEntries(root / "bis" / "system" / "Contents" / "registered");

    if (const auto profiles = ReadJson(root / "system" / "Profiles.json"); profiles && profiles->is_object()) {
        if (const auto list = profiles->find("profiles"); list != profiles->end() && list->is_array()) {
            for (const auto& profile : *list) {
                if (profile.is_object() && !JsonString(profile, "user_id").empty()) {
                    source.users.push_back({Lower(JsonString(profile, "user_id")),
                                            JsonString(profile, "name")});
                }
            }
        }
        source.last_user = Lower(JsonString(*profiles, "last_opened"));
    }

    // Per-game metadata: title, play time, last played.
    std::vector<std::pair<u64, std::string>> titles;
    for (const auto& game : Entries(root / "games")) {
        const auto program_id = ParseHex64(game.filename().string());
        const auto meta = program_id ? ReadJson(game / "gui" / "metadata.json") : std::nullopt;
        if (!meta || !meta->is_object()) {
            continue;
        }
        const std::string title = JsonString(*meta, "title");
        titles.emplace_back(*program_id, title);
        const u64 seconds = ParseTimeSpan(JsonString(*meta, "timespan_played"));
        if (seconds > 0) {
            source.play_time.push_back({*program_id, TitleOf(context, *program_id, title), seconds,
                                        ParseUtc(JsonString(*meta, "last_played_utc"))});
        }
    }
    const auto source_title = [&titles](u64 program_id) {
        const auto it = std::ranges::find(titles, program_id, &std::pair<u64, std::string>::first);
        return it != titles.end() ? it->second : std::string{};
    };

    for (const auto& folder : Entries(root / "bis" / "user" / "save")) {
        auto save = RyujinxSave(folder);
        if (!save) {
            continue;
        }
        save->title = TitleOf(context, save->program_id, source_title(save->program_id));
        save->bytes = TreeBytes(save->dir);
        save->conflict = HaveSave(context, save->program_id, save->device);
        source.saves.push_back(std::move(*save));
    }

    if (const auto config = ReadJson(root / "Config.json"); config && config->is_object()) {
        if (const auto dirs = config->find("game_dirs"); dirs != config->end() && dirs->is_array()) {
            for (const auto& dir : *dirs) {
                if (dir.is_string() && IsFolder(fs::path{dir.get<std::string>()})) {
                    source.game_folders.emplace_back(dir.get<std::string>());
                }
            }
        }
    }
    return source;
}

// ---- yuzu and its forks (same NAND layout as ours) ----------------------------------------------

struct YuzuLike {
    const char* id;
    const char* name;
};
constexpr std::array YuzuLikes{
    YuzuLike{"yuzu", "yuzu"},       YuzuLike{"citron", "Citron"}, YuzuLike{"sudachi", "Sudachi"},
    YuzuLike{"suyu", "Suyu"},       YuzuLike{"eden", "Eden"},
};

/// profiles.dat: 0x10 header, then 8 entries of 0xC8 bytes (uuid, uuid2, timestamp, name[0x20],
/// extra data).
std::vector<std::pair<Common::UUID, std::string>> YuzuProfiles(const fs::path& nand) {
    std::vector<std::pair<Common::UUID, std::string>> out;
    const auto data = ReadFile(nand / "system" / "save" / "8000000000000010" / "su" / "avators" /
                                   "profiles.dat",
                               0x650);
    if (!data || data->size() < 0x650) {
        return out;
    }
    for (std::size_t i = 0; i < 8; ++i) {
        const char* entry = data->data() + 0x10 + i * 0xC8;
        Common::UUID uuid;
        std::memcpy(uuid.uuid.data(), entry, 16);
        if (uuid.IsInvalid()) {
            continue;
        }
        const char* name = entry + 0x28;
        out.emplace_back(uuid, std::string{name, strnlen(name, 0x20)});
    }
    return out;
}

/// The save folder name of a user in the layout we share: nand/user/save/0000000000000000/<this>.
std::string LegacyUserFolder(const Common::UUID& uuid) {
    const u128 value = uuid.AsU128();
    return fmt::format("{:016X}{:016X}", value[1], value[0]);
}

std::optional<Source> ScanYuzuLike(const YuzuLike& kind, const fs::path& home,
                                   const Context& context) {
    // Data under ~/.local/share/<name> (XDG, as yuzu builds for macOS do) or Application Support.
    fs::path root;
    for (const auto& candidate : {home / ".local" / "share" / kind.id,
                                  home / "Library" / "Application Support" / kind.id}) {
        if (IsDir(candidate / "nand") && !IsOurs(candidate)) {
            root = candidate;
            break;
        }
    }
    if (root.empty()) {
        return std::nullopt;
    }
    Source source;
    source.id = kind.id;
    source.name = kind.name;
    source.root = root;
    source.running = AppRunning(kind.id);
    const fs::path nand = root / "nand";
    if (IsFile(root / "keys" / "prod.keys")) {
        source.keys = root / "keys" / "prod.keys";
    }
    source.firmware = FirmwareEntries(nand / "system" / "Contents" / "registered");

    const auto profiles = YuzuProfiles(nand);
    for (const auto& [uuid, name] : profiles) {
        source.users.push_back({LegacyUserFolder(uuid), name});
    }

    // The config: its game folders and the profile it used last.
    CSimpleIniA ini;
    ini.SetUnicode(true);
    for (const auto& config : {root / "config" / "qt-config.ini",
                               home / ".config" / kind.id / "qt-config.ini"}) {
        if (IsFile(config) && ini.LoadFile(config.c_str()) >= 0) {
            break;
        }
    }
    const long current = ini.GetLongValue("System", "current_user", 0);
    if (current >= 0 && static_cast<std::size_t>(current) < profiles.size()) {
        source.last_user = LegacyUserFolder(profiles[static_cast<std::size_t>(current)].first);
    }
    const long folders = ini.GetLongValue("UI", "Paths\\gamedirs\\size", 0);
    for (long i = 1; i <= std::min(folders, 64L); ++i) {
        const char* path = ini.GetValue("UI", fmt::format("Paths\\gamedirs\\{}\\path", i).c_str(), "");
        // SDMC, UserNAND and SysNAND are the emulator's own entries, not folders.
        if (path != nullptr && *path == '/' && IsFolder(fs::path{path})) {
            source.game_folders.emplace_back(path);
        }
    }

    // Play time: play_time/*.bin, pairs of (u64 program id, u64 seconds); one file per user in
    // yuzu, playtime.bin in Eden. The sum of all of them.
    std::map<u64, u64> seconds;
    for (const auto& file : Entries(root / "play_time")) {
        if (Lower(file.extension().string()) != ".bin") {
            continue;
        }
        const auto data = ReadFile(file);
        for (std::size_t at = 0; data && at + 16 <= data->size(); at += 16) {
            u64 program_id{}, value{};
            std::memcpy(&program_id, data->data() + at, 8);
            std::memcpy(&value, data->data() + at + 8, 8);
            if (program_id == 0 || value == 0) {
                continue;
            }
            seconds[program_id] += std::min<u64>(value, 1ULL << 40);
        }
    }
    for (const auto& [program_id, value] : seconds) {
        source.play_time.push_back({program_id, TitleOf(context, program_id, ""), value, 0});
    }

    // Saves: user/save/0000000000000000/<user folder>/<program id> (the zero user: device saves),
    // and the newer layout user/save/account/<uuid>/<program id>/0 and device/<program id>/0.
    const auto add_save = [&](const fs::path& dir, u64 program_id, std::string user, bool device) {
        if (!IsDir(dir) || Entries(dir).empty()) {
            return;
        }
        Save save;
        save.program_id = program_id;
        save.title = TitleOf(context, program_id, "");
        save.user = std::move(user);
        save.device = device;
        save.dir = dir;
        save.bytes = TreeBytes(dir);
        save.conflict = HaveSave(context, program_id, device);
        source.saves.push_back(std::move(save));
    };
    const fs::path saves = nand / "user" / "save";
    for (const auto& user : Entries(saves / "account")) {
        // The newer layout names the user by its raw UUID: the legacy folder name is the user id.
        std::string id = user.filename().string();
        for (const auto& [uuid, name] : profiles) {
            if (Lower(uuid.RawString()) == Lower(id)) {
                id = LegacyUserFolder(uuid);
            }
        }
        for (const auto& game : Entries(user)) {
            if (const auto program_id = ParseHex64(game.filename().string()); program_id && *program_id != 0) {
                add_save(game / "0", *program_id, id, false);
            }
        }
    }
    for (const auto& game : Entries(saves / "device")) {
        if (const auto program_id = ParseHex64(game.filename().string()); program_id && *program_id != 0) {
            add_save(game / "0", *program_id, {}, true);
        }
    }
    // The core opens the newer layout first when both exist: listed first, it is the one copied.
    for (const auto& user : Entries(saves / "0000000000000000")) {
        const std::string folder = user.filename().string();
        if (folder.size() != 32 || !ParseHex64(folder.substr(0, 16)) || !ParseHex64(folder.substr(16))) {
            continue;
        }
        const bool device = folder == std::string(32, '0');
        for (const auto& game : Entries(user)) {
            const auto program_id = ParseHex64(game.filename().string());
            if (program_id && *program_id != 0) {
                add_save(game, *program_id, device ? std::string{} : folder, device);
            }
        }
    }
    return source;
}

} // namespace

fs::path ProbeRoot() {
    // Registry row EDEN_NX2_MOVEIN_ROOT (test tier): a fake home folder for lane checks.
    if (const char* root = std::getenv("EDEN_NX2_MOVEIN_ROOT"); root != nullptr && *root != '\0') {
        return fs::path{root};
    }
    return Common::FS::GetHomeDirectory();
}

std::vector<Source> Scan(const fs::path& home, const Context& context) {
    std::vector<Source> out;
    if (auto source = ScanRyujinx(home, context); source && !source->Empty()) {
        out.push_back(std::move(*source));
    }
    for (const auto& kind : YuzuLikes) {
        if (auto source = ScanYuzuLike(kind, home, context); source && !source->Empty()) {
            out.push_back(std::move(*source));
        }
    }
    for (auto& source : out) {
        source.firmware_version = FirmwareVersion(source.firmware);
        LOG_INFO(Frontend,
                 "Move-in: {} at {}: keys {}, firmware {} files ({}), {} saves, {} play times, "
                 "{} game folders{}",
                 source.name, Common::FS::PathToUTF8String(source.root), !source.keys.empty(),
                 source.firmware.size(), source.firmware_version, source.saves.size(),
                 source.play_time.size(), source.game_folders.size(),
                 source.running ? ", running" : "");
    }
    return out;
}

fs::path OurSaveDir(Core::System& system, u64 program_id, bool device) {
    u128 user{};
    if (!device) {
        const auto uuid = system.GetProfileManager().GetUser(
            static_cast<std::size_t>(std::max(Settings::values.current_user.GetValue(), 0)));
        if (!uuid) {
            return {};
        }
        user = uuid->AsU128();
    }
    const auto nand = Common::FS::GetEdenPath(Common::FS::EdenPath::SaveDir);
    // Read-only view of the NAND: GetFullPath only looks whether the newer layout exists.
    const auto dir = system.GetFilesystem()->OpenDirectory(Common::FS::PathToUTF8String(nand),
                                                           FileSys::OpenMode::Read);
    if (dir == nullptr) {
        return {};
    }
    const auto relative = FileSys::SaveDataFactory::GetFullPath(
        {}, dir, FileSys::SaveDataSpaceId::User,
        device ? FileSys::SaveDataType::Device : FileSys::SaveDataType::Account, program_id, user, 0);
    return Common::FS::ConcatPathSafe(nand, relative);
}

std::string FirmwareVersion(const std::vector<fs::path>& ncas) {
    if (ncas.empty()) {
        return {};
    }
    // Read-only: the real file system opened for reading. The system version archive is small,
    // so larger files are skipped without opening them as NCAs.
    const auto vfs = std::make_shared<FileSys::RealVfsFilesystem>();
    for (const auto& entry : ncas) {
        const fs::path file = IsFile(entry) ? entry : entry / "00";
        std::error_code ec;
        if (fs::file_size(file, ec) > (1 << 20) || ec) {
            continue;
        }
        const auto vfile = vfs->OpenFile(Common::FS::PathToUTF8String(file), FileSys::OpenMode::Read);
        if (vfile == nullptr) {
            continue;
        }
        const FileSys::NCA nca{vfile};
        if (nca.GetStatus() != Loader::ResultStatus::Success ||
            nca.GetTitleId() != SystemVersionTitleId || nca.GetType() != FileSys::NCAContentType::Data) {
            continue;
        }
        const auto romfs = nca.GetRomFS();
        const auto dir = romfs != nullptr ? FileSys::ExtractRomFS(romfs) : nullptr;
        const auto version = dir != nullptr ? dir->GetFile("file") : nullptr;
        if (version == nullptr) {
            continue;
        }
        const auto bytes = version->ReadAllBytes();
        Service::Set::FirmwareVersionFormat format{};
        if (bytes.size() != sizeof(format)) {
            continue;
        }
        std::memcpy(&format, bytes.data(), sizeof(format));
        return std::string{format.display_version.data(),
                           strnlen(format.display_version.data(), format.display_version.size())};
    }
    return {};
}

} // namespace MoveIn
