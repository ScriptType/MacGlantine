// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "frontend_common/game_library.h"
#include "frontend_common/atomic_file.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cerrno>
#include <fstream>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>
#include <set>
#include <sstream>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/crypto/key_manager.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/nup_container.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/program_metadata.h"
#include "core/file_sys/submission_package.h"
#include "core/file_sys/card_image.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/launch_timestamp_cache.h"
#include "core/loader/deconstructed_rom_directory.h"
#include "core/loader/loader.h"
#include "core/loader/nup.h"
#include "frontend_common/play_time_manager.h"

namespace GameLibrary {

namespace fs = std::filesystem;

namespace {

constexpr int StoreVersion = 3; // 3: selected NUP platform and installed update eligibility

bool EqualsIgnoreCase(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) ==
                      std::tolower(static_cast<unsigned char>(y));
           });
}

std::string Lower(std::string_view s) {
    std::string out{s};
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string PathString(const fs::path& path) {
    return Common::FS::PathToUTF8String(path);
}

fs::path ToPath(const std::string& utf8) {
    return Common::FS::ToU8String(utf8);
}

s64 MTime(const fs::path& path) {
    std::error_code ec;
    const auto time = fs::last_write_time(path, ec);
    return ec ? 0 : static_cast<s64>(time.time_since_epoch().count());
}

bool IsDir(const fs::path& path) {
    std::error_code ec;
    return fs::is_directory(path, ec);
}

bool IsFile(const fs::path& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

// A loose dump's main: <dir>/main with main.npdm next to it.
bool IsLooseMain(const fs::path& path) {
    return path.filename() == "main" && IsFile(path) && IsFile(path.parent_path() / "main.npdm");
}

// Storage levels sit between the game folder and its content directories of a loose dump:
// <game>/exefs/main, <game>/base/exefs/main, <game>/updates/<title id>/exefs/main. The same rule
// as the loader's sidecar search.
bool IsStorageLevel(const fs::path& dir) {
    return Loader::IsLooseDumpStorageLevel(PathString(dir.filename()),
                                           PathString(dir.parent_path().filename()));
}

bool IsUpdateLevel(std::string_view name) {
    return EqualsIgnoreCase(name, "update") || EqualsIgnoreCase(name, "updates");
}

// The dump's own folder: the one holding exefs/ (and romfs/), or the folder holding main
// directly in a flat dump (<game>/main + main.npdm).
fs::path ContentRoot(const fs::path& main_path) {
    const auto exefs = main_path.parent_path();
    return EqualsIgnoreCase(PathString(exefs.filename()), "exefs") ? exefs.parent_path() : exefs;
}

u64 DirectorySize(const fs::path& dir) {
    u64 total{};
    std::error_code ec;
    for (fs::recursive_directory_iterator it{dir, fs::directory_options::skip_permission_denied,
                                             ec};
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code entry_ec;
        if (it->is_regular_file(entry_ec)) {
            const auto size = it->file_size(entry_ec);
            if (!entry_ec) {
                total += size;
            }
        }
    }
    return total;
}

// A loose dump's own size: its ExeFS plus the RomFS next to it.
u64 LooseDumpSize(const fs::path& main_path) {
    const auto exefs_dir = main_path.parent_path();
    u64 total = DirectorySize(exefs_dir);
    if (const auto romfs_dir = exefs_dir.parent_path() / "romfs"; IsDir(romfs_dir)) {
        total += DirectorySize(romfs_dir);
    }
    return total;
}

// Loose dumps have no title of their own, so name them after their game folder.
std::string LooseDumpFolderName(const fs::path& main_path, bool& is_update) {
    is_update = false;
    fs::path dir = ContentRoot(main_path);
    while (!dir.empty() && IsStorageLevel(dir)) {
        is_update |= IsUpdateLevel(PathString(dir.filename()));
        if (dir == dir.parent_path()) {
            break;
        }
        dir = dir.parent_path();
    }
    return CleanFileName(PathString(dir.filename()));
}

std::string FileTypeName(Loader::FileType type) {
    if (type == Loader::FileType::DeconstructedRomDirectory) {
        return "Loose dump";
    }
    return Loader::GetFileTypeString(type);
}

bool IsKeyedType(Loader::FileType type) {
    switch (type) {
    case Loader::FileType::NCA:
    case Loader::FileType::NSP:
    case Loader::FileType::NSZ:
    case Loader::FileType::XCI:
    case Loader::FileType::XCZ:
    case Loader::FileType::NAX:
        return true;
    default:
        return false;
    }
}

bool IsContainerWithPrograms(Loader::FileType type) {
    return type == Loader::FileType::NSP || type == Loader::FileType::NSZ ||
           type == Loader::FileType::XCI || type == Loader::FileType::XCZ;
}

bool HasHeaderKey() {
    return Core::Crypto::KeyManager::Instance().HasKey(Core::Crypto::S256KeyType::Header);
}

Platform PlatformFromNpdm(const FileSys::VirtualFile& npdm) {
    if (npdm == nullptr) {
        return Platform::Unknown;
    }
    FileSys::ProgramMetadata metadata;
    if (metadata.Load(npdm) != Loader::ResultStatus::Success) {
        return Platform::Unknown;
    }
    return metadata.IsSwitch2() ? Platform::Switch2 : Platform::Switch;
}

FileSys::VirtualFile ProgramNpdm(const FileSys::VirtualFile& file, Loader::FileType type,
                                 u64 program_id, bool& boots_update) {
    const auto from_nca = [&](const std::shared_ptr<FileSys::NCA>& nca) -> FileSys::VirtualFile {
        boots_update = true;
        if (nca == nullptr || nca->GetStatus() != Loader::ResultStatus::Success) {
            return nullptr;
        }
        const auto exefs = nca->GetExeFS();
        return exefs != nullptr ? exefs->GetFile("main.npdm") : nullptr;
    };
    const auto from_nsp = [&](const std::shared_ptr<FileSys::NSP>& nsp) -> FileSys::VirtualFile {
        if (nsp == nullptr || nsp->GetStatus() != Loader::ResultStatus::Success) {
            return nullptr;
        }
        if (nsp->IsExtractedType()) {
            const auto exefs = nsp->GetExeFS();
            return exefs != nullptr ? exefs->GetFile("main.npdm") : nullptr;
        }
        return from_nca(nsp->GetNCA(program_id, FileSys::ContentRecordType::Program));
    };

    switch (type) {
    case Loader::FileType::DeconstructedRomDirectory:
        return file->GetContainingDirectory()->GetFile("main.npdm");
    case Loader::FileType::NCA:
        return from_nca(std::make_shared<FileSys::NCA>(file));
    case Loader::FileType::NSP:
    case Loader::FileType::NSZ:
        return from_nsp(std::make_shared<FileSys::NSP>(file, program_id));
    case Loader::FileType::XCI:
    case Loader::FileType::XCZ: {
        FileSys::XCI xci{file, program_id};
        if (xci.GetStatus() == Loader::ResultStatus::Success) {
            return from_nsp(xci.GetSecurePartitionNSP());
        }
        return type == Loader::FileType::XCZ
                   ? from_nsp(std::make_shared<FileSys::NSP>(file, program_id))
                   : nullptr;
    }
    default:
        return nullptr;
    }
}

void FillNupFields(GameEntry& entry, const Loader::AppLoader_NUP& loader) {
    const auto& selected = loader.GetProgram();
    if (!selected) {
        return;
    }
    const auto& packages = loader.GetContainer().GetPackages();
    entry.edition_program_id = loader.HasEditionAlias() ? selected->program_id : 0;
    const auto program_index = selected->identity_package;
    const auto* program = &packages[program_index];
    const auto base_index = selected->base;
    const auto update_index = selected->update;
    if (selected->switch2) {
        entry.platform = *selected->switch2 ? Platform::Switch2 : Platform::Switch;
    }

    // Only versions the packer wrote: the package's own version field is a title version, not
    // a display version.
    if (update_index && !packages[*update_index].display_version.empty()) {
        entry.display_version = packages[*update_index].display_version;
    } else if (!program->display_version.empty()) {
        entry.display_version = program->display_version;
    }

    if (entry.title_source != TitleSource::Embedded) {
        for (const auto* package :
             {program, base_index ? &packages[*base_index] : nullptr,
              update_index ? &packages[*update_index] : nullptr}) {
            if (package != nullptr && !package->package_name.empty()) {
                entry.title = package->package_name;
                entry.title_source = TitleSource::PackageName;
                break;
            }
        }
    }

    if (update_index && *update_index != program_index) {
        entry.addons.push_back({.kind = AddOnKind::Update,
                                .name = "Update",
                                .version = packages[*update_index].display_version,
                                .enabled = true,
                                .included = true});
    }
    for (const auto& package : packages) {
        if (package.kind == FileSys::NupContainer::PackageKind::Addon) {
            // Ordinary add-ons are not mounted as separate storage.
            entry.addons.push_back({.kind = AddOnKind::DLC,
                                    .name = fmt::format("Add-on {:016X}", package.title_id),
                                    .version = {},
                                    .enabled = false,
                                    .included = true});
        }
    }
}

std::string IconExtension(std::span<const u8> bytes) {
    if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
        return "jpg";
    }
    if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' &&
        bytes[3] == 'G') {
        return "png";
    }
    if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M') {
        return "bmp";
    }
    return "bin";
}

GameEntry ExtractProgram(Loader::AppLoader& loader, Loader::FileType type,
                         const FileSys::VirtualFile& file, const fs::path& path, u64 program_id,
                         Store& store) {
    GameEntry entry;
    entry.path = PathString(path);
    entry.program_id = program_id;
    entry.format = FileTypeName(type);

    if (std::string title; loader.ReadTitle(title) == Loader::ResultStatus::Success &&
                           !title.empty() && title != " ") {
        entry.title = title;
        entry.title_source = TitleSource::Embedded;
    }

    if (FileSys::NACP nacp; loader.ReadControlData(nacp) == Loader::ResultStatus::Success) {
        entry.publisher = nacp.GetDeveloperName();
    }

    if (type == Loader::FileType::NUP) {
        FillNupFields(entry, static_cast<Loader::AppLoader_NUP&>(loader));
    } else {
        if (std::string version; loader.ReadDisplayVersion(version) ==
                                     Loader::ResultStatus::Success) {
            entry.display_version = version;
        }
        entry.platform = PlatformFromNpdm(
            ProgramNpdm(file, type, program_id, entry.boots_installed_update));
    }

    if (entry.title.empty()) {
        if (type == Loader::FileType::DeconstructedRomDirectory) {
            bool is_update = false;
            entry.title = LooseDumpFolderName(path, is_update);
            if (const auto folder = Lower(entry.title);
                folder.empty() || folder == "exefs" || folder == "main" || folder == "/") {
                // No game folder to name it after: the title ID (shown as "Untitled Game").
                entry.title = fmt::format("{:016X}", program_id);
                entry.title_source = TitleSource::FileName;
            } else {
                if (is_update && folder.find("update") == std::string::npos) {
                    entry.title += " (update)";
                }
                entry.title_source = TitleSource::FolderName;
            }
        }
        if (entry.title.empty()) {
            entry.title = CleanFileName(PathString(path.stem()));
            entry.title_source = TitleSource::FileName;
        }
    }

    if (std::vector<u8> icon; loader.ReadIcon(icon) == Loader::ResultStatus::Success &&
                              !icon.empty()) {
        entry.icon_key = store.AddIcon(icon);
    }

    if (FileSys::VirtualFile update_raw;
        loader.ReadUpdateRaw(update_raw) == Loader::ResultStatus::Success &&
        update_raw != nullptr) {
        entry.addons.push_back({.kind = AddOnKind::Update,
                                .name = "Update",
                                .version = {},
                                .enabled = true,
                                .included = true});
    }

    std::error_code ec;
    entry.size = type == Loader::FileType::DeconstructedRomDirectory
                     ? LooseDumpSize(path)
                     : static_cast<u64>(fs::file_size(path, ec));
    return entry;
}

Loader::ResultStatus ContainerStatus(Loader::AppLoader* loader, const FileSys::VirtualFile& file,
                                     Loader::FileType type) {
    switch (type) {
    case Loader::FileType::NUP:
        return static_cast<Loader::AppLoader_NUP*>(loader)->GetContainer().GetStatus();
    case Loader::FileType::NSP:
    case Loader::FileType::NSZ:
        return FileSys::NSP{file}.GetStatus();
    case Loader::FileType::XCI:
    case Loader::FileType::XCZ:
        if (const FileSys::XCI xci{file}; xci.GetStatus() == Loader::ResultStatus::Success ||
                                          type == Loader::FileType::XCI) {
            return xci.GetStatus();
        }
        return FileSys::NSP{file}.GetStatus(); // PFS0-shaped .xcz
    default:
        return Loader::ResultStatus::Success;
    }
}

GameEntry UnreadableEntry(const fs::path& path, Loader::FileType type, Status status,
                          std::string reason) {
    GameEntry entry;
    entry.path = PathString(path);
    entry.title = CleanFileName(PathString(path.stem()));
    entry.title_source = TitleSource::FileName;
    entry.format = type == Loader::FileType::Unknown || type == Loader::FileType::Error
                       ? Lower(PathString(path.extension()).substr(path.has_extension() ? 1 : 0))
                       : FileTypeName(type);
    std::transform(entry.format.begin(), entry.format.end(), entry.format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    std::error_code ec;
    entry.size = static_cast<u64>(fs::file_size(path, ec));
    entry.status = status;
    entry.status_reason = std::move(reason);
    return entry;
}

// --- JSON ------------------------------------------------------------------------------------

std::string_view TitleSourceName(TitleSource source) {
    switch (source) {
    case TitleSource::Embedded:
        return "embedded";
    case TitleSource::PackageName:
        return "package_name";
    case TitleSource::FileName:
        return "file_name";
    case TitleSource::FolderName:
        return "folder_name";
    }
    return "file_name";
}

std::string_view AddOnKindName(AddOnKind kind) {
    switch (kind) {
    case AddOnKind::Update:
        return "update";
    case AddOnKind::DLC:
        return "dlc";
    case AddOnKind::Mod:
        return "mod";
    case AddOnKind::Cheats:
        return "cheats";
    }
    return "mod";
}

template <typename E, std::size_t N>
E FromName(const std::string& name, const std::array<E, N>& values,
           std::string_view (*to_name)(E)) {
    for (const auto value : values) {
        if (to_name(value) == name) {
            return value;
        }
    }
    return values[0];
}

// Exactly 1-16 hex digits; throws a json exception otherwise (std::stoull's exceptions are not
// caught reliably across the libc++ dylib boundary in this build, and it accepts junk).
u64 ParseTitleId(const std::string& text) {
    u64 value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.empty() || text.size() > 16 || error != std::errc{} ||
        end != text.data() + text.size()) {
        throw nlohmann::json::type_error::create(302, "bad title ID: " + text, nullptr);
    }
    return value;
}

nlohmann::json EntryToJson(const GameEntry& entry) {
    nlohmann::json addons = nlohmann::json::array();
    for (const auto& addon : entry.addons) {
        addons.push_back({{"kind", AddOnKindName(addon.kind)},
                          {"name", addon.name},
                          {"version", addon.version},
                          {"enabled", addon.enabled},
                          {"included", addon.included}});
    }
    return {{"program_id", fmt::format("{:016X}", entry.program_id)},
            {"title", entry.title},
            {"title_source", TitleSourceName(entry.title_source)},
            {"publisher", entry.publisher},
            {"display_version", entry.display_version},
            {"platform", PlatformName(entry.platform)},
            {"boots_update", entry.boots_installed_update},
            {"edition_program_id", fmt::format("{:016X}", entry.edition_program_id)},
            {"format", entry.format},
            {"size", entry.size},
            {"icon", entry.icon_key},
            {"status", StatusName(entry.status)},
            {"status_reason", entry.status_reason},
            {"addons", addons}};
}

GameEntry EntryFromJson(const nlohmann::json& json, const std::string& path) {
    static constexpr std::array TitleSources{TitleSource::FileName, TitleSource::Embedded,
                                             TitleSource::PackageName, TitleSource::FolderName};
    static constexpr std::array Platforms{Platform::Unknown, Platform::Switch, Platform::Switch2};
    static constexpr std::array Statuses{Status::Ok, Status::NeedsKeys, Status::Unreadable,
                                         Status::Missing};
    static constexpr std::array Kinds{AddOnKind::Mod, AddOnKind::Update, AddOnKind::DLC,
                                      AddOnKind::Cheats};
    GameEntry entry;
    entry.path = path;
    entry.program_id = ParseTitleId(json.value("program_id", std::string{"0"}));
    entry.title = json.value("title", std::string{});
    entry.title_source = FromName(json.value("title_source", std::string{}), TitleSources,
                                  &TitleSourceName);
    entry.publisher = json.value("publisher", std::string{});
    entry.display_version = json.value("display_version", std::string{});
    entry.platform = FromName(json.value("platform", std::string{}), Platforms, &PlatformName);
    entry.boots_installed_update = json.value("boots_update", false);
    entry.edition_program_id = ParseTitleId(json.value("edition_program_id", std::string{"0"}));
    entry.format = json.value("format", std::string{});
    entry.size = json.value("size", u64{});
    entry.icon_key = json.value("icon", std::string{});
    entry.status = FromName(json.value("status", std::string{}), Statuses, &StatusName);
    entry.status_reason = json.value("status_reason", std::string{});
    if (const auto it = json.find("addons"); it != json.end() && it->is_array()) {
        for (const auto& addon : *it) {
            entry.addons.push_back(
                {.kind = FromName(addon.value("kind", std::string{}), Kinds, &AddOnKindName),
                 .name = addon.value("name", std::string{}),
                 .version = addon.value("version", std::string{}),
                 .enabled = addon.value("enabled", true),
                 .included = addon.value("included", false)});
        }
    }
    return entry;
}

} // namespace

std::string ToJson(const GameEntry& entry) {
    auto json = EntryToJson(entry);
    json["path"] = entry.path;
    json["user_title"] = entry.user_title;
    json["other_paths"] = entry.other_paths;
    json["play_time"] = entry.play_time;
    json["last_played"] = entry.last_played;
    json["launch_count"] = entry.launch_count;
    return json.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string GameEntry::CurrentVersion() const {
    for (const auto& addon : addons) {
        if (addon.kind == AddOnKind::Update && addon.enabled && !addon.version.empty()) {
            return addon.version;
        }
    }
    return display_version;
}

std::string_view PlatformName(Platform platform) {
    switch (platform) {
    case Platform::Unknown:
        return "unknown";
    case Platform::Switch:
        return "switch";
    case Platform::Switch2:
        return "switch2";
    }
    return "unknown";
}

std::string_view StatusName(Status status) {
    switch (status) {
    case Status::Ok:
        return "ok";
    case Status::NeedsKeys:
        return "needs_keys";
    case Status::Unreadable:
        return "unreadable";
    case Status::Missing:
        return "missing";
    }
    return "ok";
}

// --- Store -----------------------------------------------------------------------------------

namespace {

enum class ReadStatus { Ok, Missing, Failed };

// Missing and unreadable are different: an unreadable file must not be replaced by an empty one.
ReadStatus ReadFile(const fs::path& path, std::string& out) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return ec ? ReadStatus::Failed : ReadStatus::Missing;
    }
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return ReadStatus::Failed;
    }
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return ReadStatus::Failed;
    }
    out.assign(static_cast<std::size_t>(size), '\0');
    file.read(out.data(), static_cast<std::streamsize>(size));
    if (static_cast<u64>(file.gcount()) != size) {
        return ReadStatus::Failed;
    }
    return ReadStatus::Ok;
}

// Keeps a copy of a store file that could not be used, for inspection.
void KeepBadCopy(const fs::path& path, std::string_view reason) {
    std::error_code ec;
    fs::copy_file(path, path.string() + ".bad", fs::copy_options::overwrite_existing, ec);
    LOG_WARNING(Frontend, "{} is unusable ({}), copied to {}.bad", PathString(path), reason,
                PathString(path.filename()));
}

std::string UserTitleKey(const std::string& path, u64 program_id) {
    return fmt::format("{:016X}|{}", program_id, path);
}

} // namespace

Store::Store()
    : Store(Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "game_library",
            Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "game_library") {}

Store::Store(fs::path dir_, fs::path user_dir_) : dir{std::move(dir_)}, user_dir{std::move(user_dir_)} {}

void Store::Load() {
    std::scoped_lock lk{mutex};
    records.clear();
    user_titles.clear();
    user_title_extras.clear();
    user_titles_writable = true;
    user_titles_problem.clear();
    for (const auto& folder : {dir, dir / "icons", user_dir}) {
        FrontendCommon::RemoveStaleTempFiles(folder);
    }

    // library.json is a cache: an unusable file is set aside and rebuilt by the next scan.
    const auto library_path = dir / "library.json";
    std::string data;
    if (const auto status = ReadFile(library_path, data); status == ReadStatus::Ok) {
        try {
            const auto json = nlohmann::json::parse(data);
            if (json.value("version", 0) != StoreVersion) {
                throw nlohmann::json::other_error::create(501, "unknown store version", nullptr);
            }
            std::size_t skipped = 0;
            for (const auto& item : json.at("records")) {
                // One damaged record costs only that record.
                try {
                    FileRecord record;
                    record.path = item.at("path").get<std::string>();
                    record.root = item.value("root", std::string{});
                    record.fingerprint = {.size = item.value("size", u64{}),
                                          .mtime = item.value("mtime", s64{}),
                                          .aux_mtime = item.value("aux_mtime", s64{}),
                                          .sidecars = item.value("sidecars", u64{})};
                    for (const auto& entry : item.at("entries")) {
                        record.entries.push_back(EntryFromJson(entry, record.path));
                    }
                    records.insert_or_assign(record.path, std::move(record));
                } catch (...) {
                    ++skipped;
                }
            }
            if (skipped != 0) {
                LOG_WARNING(Frontend, "Game library: skipped {} unreadable records", skipped);
            }
        } catch (const std::exception& e) {
            records.clear();
            KeepBadCopy(library_path, e.what());
        }
    } else if (status == ReadStatus::Failed) {
        LOG_WARNING(Frontend, "Game library: cannot read {}", PathString(library_path));
    }

    // user_titles.json holds what users typed: never overwrite it after a failed load, and keep
    // records this version cannot read.
    const auto titles_path = user_dir / "user_titles.json";
    data.clear();
    const auto status = ReadFile(titles_path, data);
    if (status == ReadStatus::Failed) {
        user_titles_writable = false;
        user_titles_problem = PathString(titles_path) + " cannot be read.";
        LOG_ERROR(Frontend, "Game library: cannot read {}; names will not be saved",
                  PathString(titles_path));
        return;
    }
    if (status == ReadStatus::Missing) {
        return;
    }
    try {
        const auto json = nlohmann::json::parse(data);
        for (const auto& item : json.at("titles")) {
            try {
                const auto path = item.at("path").get<std::string>();
                const auto program_id = ParseTitleId(item.at("program_id").get<std::string>());
                user_titles.insert_or_assign(UserTitleKey(path, program_id),
                                             item.at("title").get<std::string>());
            } catch (...) {
                user_title_extras.push_back(item.dump());
                LOG_WARNING(Frontend, "Game library: kept an unreadable user title record");
            }
        }
    } catch (const std::exception& e) {
        user_titles.clear();
        user_titles_writable = false;
        user_titles_problem = PathString(titles_path) + " is damaged (a copy is in " +
                              PathString(titles_path.filename()) + ".bad).";
        KeepBadCopy(titles_path, e.what());
        LOG_ERROR(Frontend, "Game library: names will not be saved until {} is fixed",
                  PathString(titles_path));
    }
}

bool Store::Save() {
    // Snapshot under the lock, write outside it; writes happen in snapshot order.
    std::map<std::string, FileRecord> snapshot;
    u64 sequence;
    {
        std::scoped_lock lk{mutex};
        if (!dirty) {
            return true;
        }
        snapshot = records;
        sequence = ++library_sequence;
        dirty = false;
    }

    nlohmann::json list = nlohmann::json::array();
    for (const auto& [path, record] : snapshot) {
        nlohmann::json entries = nlohmann::json::array();
        for (const auto& entry : record.entries) {
            entries.push_back(EntryToJson(entry));
        }
        list.push_back({{"path", record.path},
                        {"root", record.root},
                        {"size", record.fingerprint.size},
                        {"mtime", record.fingerprint.mtime},
                        {"aux_mtime", record.fingerprint.aux_mtime},
                        {"sidecars", record.fingerprint.sidecars},
                        {"entries", entries}});
    }
    const nlohmann::json json{{"version", StoreVersion}, {"records", list}};
    const auto text = json.dump(1, '\t', false, nlohmann::json::error_handler_t::replace);

    std::scoped_lock write_lk{write_mutex};
    if (sequence < library_written) {
        return true; // A newer snapshot is already on disk.
    }
    const auto result = FrontendCommon::WriteFileAtomically(dir / "library.json", text, true);
    if (result == FrontendCommon::WriteResult::NotDurable) {
        LOG_WARNING(Frontend, "Game library store written, but its folder was not flushed");
    }
    if (result == FrontendCommon::WriteResult::Failed) {
        LOG_WARNING(Frontend, "Cannot write the game library store");
        std::scoped_lock lk{mutex};
        dirty = true;
        return false;
    }
    library_written = sequence;
    return true;
}

Store::TitleSave Store::SaveUserTitles(std::unique_lock<std::mutex>& lk) {
    if (!user_titles_writable) {
        return TitleSave::NotSaved;
    }
    nlohmann::json list = nlohmann::json::array();
    for (const auto& [key, title] : user_titles) {
        const auto separator = key.find('|');
        list.push_back({{"program_id", key.substr(0, separator)},
                        {"path", key.substr(separator + 1)},
                        {"title", title}});
    }
    for (const auto& extra : user_title_extras) {
        list.push_back(nlohmann::json::parse(extra, nullptr, false));
    }
    const nlohmann::json json{{"version", 1}, {"titles", list}};
    const auto text = json.dump(1, '\t', false, nlohmann::json::error_handler_t::replace);
    const u64 sequence = ++titles_sequence;
    lk.unlock();

    std::scoped_lock write_lk{write_mutex};
    if (sequence < titles_written) {
        return TitleSave::Superseded;
    }
    const auto result =
        FrontendCommon::WriteFileAtomically(user_dir / "user_titles.json", text, true);
    if (result == FrontendCommon::WriteResult::Failed) {
        LOG_WARNING(Frontend, "Cannot write the game library user titles");
        return TitleSave::NotSaved;
    }
    if (result == FrontendCommon::WriteResult::NotDurable) {
        LOG_WARNING(Frontend, "Game library user titles written, but their folder was not "
                              "flushed");
    }
    titles_written = sequence;
    return TitleSave::Saved;
}

void Store::ApplyUserTitles(FileRecord& record) const {
    for (auto& entry : record.entries) {
        const auto it = user_titles.find(UserTitleKey(record.path, entry.program_id));
        entry.user_title = it != user_titles.end() ? it->second : std::string{};
    }
}

std::optional<FileRecord> Store::Find(const std::string& path) const {
    std::scoped_lock lk{mutex};
    const auto it = records.find(path);
    if (it == records.end()) {
        return std::nullopt;
    }
    auto record = it->second;
    ApplyUserTitles(record);
    return record;
}

void Store::Put(FileRecord record) {
    std::scoped_lock lk{mutex};
    for (auto& entry : record.entries) {
        entry.user_title.clear(); // Kept in user_titles only.
    }
    records.insert_or_assign(record.path, std::move(record));
    dirty = true;
}

void Store::SetRoot(const std::string& path, const std::string& root) {
    std::scoped_lock lk{mutex};
    if (const auto it = records.find(path); it != records.end() && it->second.root != root) {
        it->second.root = root;
        dirty = true;
    }
}

void Store::Erase(const std::string& path) {
    std::scoped_lock lk{mutex};
    dirty |= records.erase(path) != 0;
}

std::vector<FileRecord> Store::Records() const {
    std::scoped_lock lk{mutex};
    std::vector<FileRecord> out;
    out.reserve(records.size());
    for (const auto& [path, record] : records) {
        out.push_back(record);
        ApplyUserTitles(out.back());
    }
    return out;
}

Store::TitleSave Store::SetUserTitles(const std::vector<std::string>& paths, u64 program_id,
                                      const std::string& title, bool persist, u64 generation) {
    std::unique_lock lk{mutex};
    if (!user_titles_writable && persist) {
        return TitleSave::NotSaved;
    }
    // Per path: one a newer edit already named keeps that name. What this edit replaced is kept
    // so a failed save can be undone before anything else snapshots the names.
    struct Previous {
        std::string key;
        std::optional<std::string> title;
        std::optional<u64> generation;
    };
    std::vector<Previous> previous;
    std::set<std::string> seen_keys; // A path listed twice must not record the new name as old.
    for (const auto& path : paths) {
        const auto key = UserTitleKey(path, program_id);
        if (!seen_keys.insert(key).second) {
            continue;
        }
        const auto gen_it = title_generations.find(key);
        if (generation != 0 && gen_it != title_generations.end() && gen_it->second > generation) {
            continue;
        }
        const auto title_it = user_titles.find(key);
        previous.push_back(
            {key,
             title_it != user_titles.end() ? std::optional{title_it->second} : std::nullopt,
             gen_it != title_generations.end() ? std::optional{gen_it->second} : std::nullopt});
        if (generation != 0) {
            title_generations.insert_or_assign(key, generation);
        }
        if (title.empty()) {
            user_titles.erase(key);
        } else {
            user_titles.insert_or_assign(key, title);
        }
    }
    if (previous.empty()) {
        return TitleSave::Stale;
    }
    if (!persist) {
        return TitleSave::Saved;
    }
    const TitleSave result = SaveUserTitles(lk);
    if (result != TitleSave::NotSaved) {
        return result;
    }
    // Not written: the names go back to what was saved, unless a newer edit changed them since.
    if (!lk.owns_lock()) {
        lk.lock();
    }
    for (const auto& entry : previous) {
        if (const auto it = title_generations.find(entry.key);
            generation != 0 && it != title_generations.end() && it->second != generation) {
            continue;
        }
        if (entry.title) {
            user_titles.insert_or_assign(entry.key, *entry.title);
        } else {
            user_titles.erase(entry.key);
        }
        if (entry.generation) {
            title_generations.insert_or_assign(entry.key, *entry.generation);
        } else {
            title_generations.erase(entry.key);
        }
    }
    return TitleSave::NotSaved;
}

std::string Store::UserTitlesProblem() const {
    std::scoped_lock lk{mutex};
    return user_titles_problem;
}

std::string Store::GetUserTitle(const std::string& path, u64 program_id) const {
    std::scoped_lock lk{mutex};
    const auto it = user_titles.find(UserTitleKey(path, program_id));
    return it != user_titles.end() ? it->second : std::string{};
}

void Store::Invalidate() {
    std::scoped_lock lk{mutex};
    for (auto& [path, record] : records) {
        record.fingerprint = {};
    }
    dirty = true;
}

std::string Store::AddIcon(std::span<const u8> bytes) {
    // FNV-1a: a stable content key, so identical icons share one file.
    u64 hash = 0xcbf29ce484222325ULL;
    for (const u8 byte : bytes) {
        hash = (hash ^ byte) * 0x100000001b3ULL;
    }
    const std::string key = fmt::format("{:016x}.{}", hash, IconExtension(bytes));
    const auto path = IconPath(key);
    if (std::error_code ec; fs::file_size(path, ec) == bytes.size() && !ec) {
        return key;
    }
    // Icons are a cache (re-read from the game file when missing): atomic, not flushed.
    const std::string_view data{reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    return FrontendCommon::WriteFileAtomically(path, data, false) !=
                   FrontendCommon::WriteResult::Failed
               ? key
               : std::string{};
}

namespace {
fs::path CoverFile(const fs::path& user_dir, u64 program_id, bool automatic, std::string_view ext) {
    return user_dir / "covers" /
           fmt::format("{:016X}{}.{}", program_id, automatic ? ".auto" : "", ext);
}
} // namespace

std::optional<Store::Cover> Store::FindCover(u64 program_id, bool automatic) const {
    if (program_id == 0) {
        return std::nullopt;
    }
    for (const std::string_view ext : {"jpg", "png"}) {
        const auto path = CoverFile(user_dir, program_id, automatic, ext);
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            return Cover{path, MTime(path)};
        }
    }
    return std::nullopt;
}

bool Store::AutoCoverAllowed(u64 program_id) const {
    std::error_code ec;
    return program_id != 0 && !FindCover(program_id, false) && !FindCover(program_id, true) &&
           !fs::exists(CoverFile(user_dir, program_id, true, "off"), ec);
}

bool Store::SetCover(u64 program_id, std::span<const u8> bytes, bool automatic) {
    if (program_id == 0) {
        return false;
    }
    std::error_code ec;
    fs::create_directories(user_dir / "covers", ec);
    // One cover per kind: the other format's file goes.
    const std::string ext = bytes.empty() ? std::string{} : IconExtension(bytes);
    if (!bytes.empty() && ext != "jpg" && ext != "png") {
        return false;
    }
    if (!bytes.empty()) {
        const std::string_view data{reinterpret_cast<const char*>(bytes.data()), bytes.size()};
        if (FrontendCommon::WriteFileAtomically(CoverFile(user_dir, program_id, automatic, ext),
                                                data, true) == FrontendCommon::WriteResult::Failed) {
            return false;
        }
    }
    bool removed = true;
    for (const std::string_view other : {"jpg", "png"}) {
        if (other != ext) {
            std::error_code remove_ec;
            fs::remove(CoverFile(user_dir, program_id, automatic, other), remove_ec);
            removed &= !remove_ec;
        }
    }
    if (bytes.empty() && automatic) {
        // The automatic cover never comes back by itself.
        return FrontendCommon::WriteFileAtomically(CoverFile(user_dir, program_id, true, "off"),
                                                   "", true) !=
                   FrontendCommon::WriteResult::Failed &&
               removed;
    }
    return removed;
}

fs::path Store::IconPath(const std::string& key) const {
    return dir / "icons" / key;
}

void Store::PruneIcons() {
    std::set<std::string> used;
    {
        std::scoped_lock lk{mutex};
        for (const auto& [path, record] : records) {
            for (const auto& entry : record.entries) {
                used.insert(entry.icon_key);
            }
        }
    }
    std::error_code ec;
    for (fs::directory_iterator it{dir / "icons", ec}; !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        const auto name = PathString(it->path().filename());
        // Leave other writers' temporary files alone.
        if (!used.contains(name) && name.find(".tmp.") == std::string::npos) {
            std::error_code remove_ec;
            fs::remove(it->path(), remove_ec);
        }
    }
}

// --- Extraction ------------------------------------------------------------------------------

std::optional<Fingerprint> ComputeFingerprint(const fs::path& path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::nullopt;
    }
    Fingerprint fingerprint{.size = static_cast<u64>(size), .mtime = MTime(path)};
    if (path.filename() == "main") {
        const auto exefs = path.parent_path();
        const auto content_root = exefs.parent_path();
        fingerprint.aux_mtime = std::max({MTime(exefs), MTime(path.parent_path() / "main.npdm"),
                                          MTime(content_root / "romfs"), MTime(content_root)});
        // The control package files the loader takes from these folders (its FindSidecarDirs:
        // the ExeFS, its parent and up through base/, updates/<title id>/): names, sizes and
        // times, so adding, removing or replacing one in place re-reads the game.
        std::vector<fs::path> sidecar_dirs{exefs, content_root};
        for (auto dir = content_root; sidecar_dirs.size() < 4 && IsStorageLevel(dir);) {
            dir = dir.parent_path();
            sidecar_dirs.push_back(dir);
        }
        u64 hash = 14695981039346656037ULL; // FNV-1a
        const auto mix = [&hash](std::string_view bytes) {
            for (const char c : bytes) {
                hash = (hash ^ static_cast<u8>(c)) * 1099511628211ULL;
            }
        };
        for (const auto& dir : sidecar_dirs) {
            std::error_code ec;
            for (fs::directory_iterator it{dir, ec}; !ec && it != fs::directory_iterator();
                 it.increment(ec)) {
                const auto name = PathString(it->path().filename());
                std::error_code file_ec;
                if (!Loader::IsLooseDumpSidecarFile(name) || !it->is_regular_file(file_ec)) {
                    continue;
                }
                const auto file_size = it->file_size(file_ec);
                mix(fmt::format("{}|{}|{}|{};", PathString(dir), name, file_ec ? 0 : file_size,
                                MTime(it->path())));
            }
        }
        fingerprint.sidecars = hash;
    }
    return fingerprint;
}

FileRecord ExtractFile(Core::System& system, const FileSys::VirtualFilesystem& vfs,
                       const std::string& path_utf8, Store& store) {
    const fs::path path = ToPath(path_utf8);
    FileRecord record;
    record.path = path_utf8;
    if (const auto fingerprint = ComputeFingerprint(path)) {
        record.fingerprint = *fingerprint;
    }

    const auto file = vfs->OpenFile(path_utf8, FileSys::OpenMode::Read);
    if (file == nullptr) {
        record.entries.push_back(UnreadableEntry(path, Loader::FileType::Unknown,
                                                 Status::Unreadable, "The file cannot be opened."));
        return record;
    }

    // GetLoader falls back to the file extension; a file whose structure is not recognised is
    // damaged (or misnamed), not a game.
    const auto identified = Loader::IdentifyFile(file);
    auto loader = identified == Loader::FileType::Unknown || identified == Loader::FileType::Error
                      ? nullptr
                      : Loader::GetLoader(system, file);
    const auto type = loader != nullptr ? loader->GetFileType() : Loader::FileType::Unknown;
    if (loader == nullptr || type == Loader::FileType::Unknown || type == Loader::FileType::Error) {
        if (IsGameFileExtension(Lower(PathString(path.extension()).substr(
                path.has_extension() ? 1 : 0)))) {
            record.entries.push_back(UnreadableEntry(path, type, Status::Unreadable,
                                                     "The file is damaged or not a game."));
        }
        return record;
    }

    const bool keyed = IsKeyedType(type);
    if (keyed && !HasHeaderKey()) {
        record.entries.push_back(UnreadableEntry(path, type, Status::NeedsKeys,
                                                 "Console keys (prod.keys) are missing."));
        return record;
    }

    if ((IsContainerWithPrograms(type) || type == Loader::FileType::NUP) &&
        !Loader::IsBootableGameContainer(file, type)) {
        // A container that parses but has no program is an update or DLC package (shown as an
        // add-on of its game); one that does not parse is damaged.
        if (const auto status = ContainerStatus(loader.get(), file, type);
            status != Loader::ResultStatus::Success) {
            record.entries.push_back(UnreadableEntry(path, type, Status::Unreadable,
                                                     Loader::GetResultStatusString(status)));
        }
        return record;
    }
    if (type == Loader::FileType::NCA &&
        FileSys::NCA{file}.GetType() != FileSys::NCAContentType::Program) {
        return record;
    }

    u64 program_id{};
    const auto id_result = loader->ReadProgramId(program_id);
    if (id_result != Loader::ResultStatus::Success) {
        record.entries.push_back(UnreadableEntry(path, type,
                                                 keyed ? Status::NeedsKeys : Status::Unreadable,
                                                 Loader::GetResultStatusString(id_result)));
        return record;
    }

    std::vector<u64> program_ids;
    loader->ReadProgramIds(program_ids);
    if (program_ids.size() > 1 && IsContainerWithPrograms(type)) {
        for (const auto id : program_ids) {
            // Sub-programs of a multi-program title are launched by the game itself.
            if ((id & 0xFFF) != 0) {
                continue;
            }
            auto sub_loader = Loader::GetLoader(system, file, id);
            if (sub_loader != nullptr) {
                record.entries.push_back(
                    ExtractProgram(*sub_loader, type, file, path, id, store));
            }
        }
    } else {
        record.entries.push_back(
            ExtractProgram(*loader, type, file, path, program_id, store));
    }
    return record;
}

GameEntry ExtractInstalledTitle(Core::System& system, const FileSys::VirtualFile& program_file,
                                u64 program_id, const std::shared_ptr<FileSys::NCA>& control,
                                Store& store) {
    GameEntry entry;
    entry.path = program_file->GetFullPath();
    entry.program_id = program_id;
    entry.format = "Installed";
    entry.size = program_file->GetSize();
    if (control != nullptr) {
        const FileSys::PatchManager patch_manager{program_id, system.GetFileSystemController(),
                                                  system.GetContentProvider()};
        const auto [nacp, icon_file] = patch_manager.ParseControlNCA(*control);
        if (nacp != nullptr) {
            entry.title = nacp->GetApplicationName();
            entry.publisher = nacp->GetDeveloperName();
            entry.display_version = nacp->GetVersionString();
        }
        if (icon_file != nullptr) {
            const auto icon = icon_file->ReadAllBytes();
            if (!icon.empty()) {
                entry.icon_key = store.AddIcon(icon);
            }
        }
    }
    if (!entry.title.empty()) {
        entry.title_source = TitleSource::Embedded;
    } else {
        entry.title = fmt::format("{:016X}", program_id);
        entry.title_source = TitleSource::FileName;
    }
    entry.platform = PlatformFromNpdm(ProgramNpdm(program_file, Loader::FileType::NCA, program_id,
                                                   entry.boots_installed_update));
    return entry;
}

void RefreshLiveFields(GameEntry& entry, Core::System& system,
                       const PlayTime::PlayTimeManager* play_time_manager) {
    if (entry.program_id == 0) {
        return;
    }
    std::erase_if(entry.addons, [](const AddOn& addon) { return !addon.included; });

    const FileSys::PatchManager patch_manager{entry.program_id, system.GetFileSystemController(),
                                              system.GetContentProvider()};
    // The cached entry describes the base. Updates can be installed, removed or disabled
    // without changing its fingerprint; classify the display copy on every refresh.
    if (entry.boots_installed_update) {
        entry.edition_program_id = 0;
        if (const auto platform = patch_manager.GetUpdatePlatform(&entry.edition_program_id)) {
            entry.platform = *platform ? Platform::Switch2 : Platform::Switch;
        }
    }
    for (const auto& patch : patch_manager.GetPatches()) {
        AddOn addon{.name = patch.name, .version = patch.version, .enabled = patch.enabled};
        switch (patch.type) {
        case FileSys::PatchType::Update:
            addon.kind = AddOnKind::Update;
            break;
        case FileSys::PatchType::DLC:
            addon.kind = AddOnKind::DLC;
            break;
        case FileSys::PatchType::Mod:
            addon.kind = patch.version == "Cheats" ? AddOnKind::Cheats : AddOnKind::Mod;
            break;
        }
        entry.addons.push_back(std::move(addon));
    }

    if (play_time_manager != nullptr) {
        entry.play_time = play_time_manager->GetPlayTime(entry.program_id);
    }
    entry.last_played = Core::LaunchTimestampCache::GetLastLaunched(entry.program_id);
    entry.launch_count = Core::LaunchTimestampCache::GetLaunchCount(entry.program_id);
}

std::vector<GameEntry> GroupByTitle(std::vector<GameEntry> entries) {
    // Best file first: readable, base content before loose update dumps, then shorter paths.
    const auto rank = [](const GameEntry& entry) {
        const bool is_update_dump = entry.path.find("/updates/") != std::string::npos ||
                                    entry.path.find("/update/") != std::string::npos;
        return std::make_tuple(entry.status != Status::Ok, is_update_dump,
                               entry.title_source != TitleSource::Embedded, entry.path.size(),
                               entry.path);
    };
    std::stable_sort(entries.begin(), entries.end(),
                     [&](const GameEntry& a, const GameEntry& b) { return rank(a) < rank(b); });

    std::vector<GameEntry> out;
    for (auto& entry : entries) {
        const auto group = entry.program_id == 0
                               ? out.end()
                               : std::find_if(out.begin(), out.end(), [&](const GameEntry& e) {
                                     return e.program_id == entry.program_id;
                                 });
        if (group == out.end()) {
            out.push_back(std::move(entry));
            continue;
        }
        group->other_paths.push_back(entry.path);
        if (group->icon_key.empty()) {
            group->icon_key = entry.icon_key;
        }
        if (group->publisher.empty()) {
            group->publisher = entry.publisher;
        }
        if (group->user_title.empty()) {
            group->user_title = entry.user_title;
        }
    }
    return out;
}

std::string CleanFileName(std::string_view stem) {
    std::string out;
    int depth = 0;
    for (const char c : stem) {
        if (c == '[' || c == '(' || c == '{') {
            ++depth;
        } else if ((c == ']' || c == ')' || c == '}') && depth > 0) {
            --depth;
        } else if (depth == 0) {
            out.push_back(c == '_' ? ' ' : c);
        }
    }
    // Collapse whitespace.
    std::string collapsed;
    for (const char c : out) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!collapsed.empty() && collapsed.back() != ' ') {
                collapsed.push_back(' ');
            }
        } else {
            collapsed.push_back(c);
        }
    }
    while (!collapsed.empty() && (collapsed.back() == ' ' || collapsed.back() == '-')) {
        collapsed.pop_back();
    }
    return collapsed.empty() ? std::string{stem} : collapsed;
}

fs::path ResolveLooseDump(const fs::path& path) {
    if (IsLooseMain(path)) {
        return path;
    }
    if (!IsDir(path)) {
        return {};
    }
    for (const auto& candidate : {path / "main", path / "exefs" / "main"}) {
        if (IsLooseMain(candidate)) {
            return candidate;
        }
    }
    return {};
}

fs::path LooseDumpRoot(const fs::path& main_path) {
    return ContentRoot(main_path);
}

std::string LooseDumpName(const fs::path& main_path) {
    bool is_update = false;
    return LooseDumpFolderName(main_path, is_update);
}

bool IsGameFileExtension(std::string_view extension) {
    static constexpr std::array<std::string_view, 9> Extensions{"nro", "nso", "nca", "xci", "xcz",
                                                                "nsp", "nsz", "nup", "kip"};
    return std::find(Extensions.begin(), Extensions.end(), Lower(extension)) != Extensions.end();
}

ScanResult ScanDirectory(const fs::path& root, bool deep,
                         const std::function<void(const fs::path&)>& on_candidate,
                         const std::function<void(const fs::path&)>& on_dir,
                         const std::atomic_bool* stop, ScanLimits limits) {
    ScanResult result;
    bool depth_limited = false;
    std::set<fs::path> reported;
    const auto report = [&](const fs::path& candidate) {
        if (reported.insert(candidate).second) {
            on_candidate(candidate);
        }
    };
    const auto stopped = [stop] { return stop != nullptr && stop->load(); };

    // Standard loose dump layouts below a folder; true when the folder is a dump.
    const auto probe_dump = [&](const fs::path& dir) {
        bool found = false;
        for (const auto& content_root : {dir, dir / "base"}) {
            if (const auto main = content_root / "exefs" / "main"; IsLooseMain(main)) {
                report(main);
                found = true;
            }
            std::error_code ec;
            for (fs::directory_iterator it{content_root / "updates", ec};
                 !ec && it != fs::directory_iterator(); it.increment(ec)) {
                if (const auto main = it->path() / "exefs" / "main"; IsLooseMain(main)) {
                    report(main);
                    found = true;
                }
            }
            if (ec && ec != std::errc::no_such_file_or_directory &&
                ec != std::errc::not_a_directory) {
                result.complete = false;
                LOG_WARNING(Frontend, "Game library: cannot list {}: {}",
                            PathString(content_root / "updates"), ec.message());
            }
        }
        return found;
    };

    std::size_t dirs_visited = 0;
    std::function<void(const fs::path&, int)> walk = [&](const fs::path& dir, int depth) {
        if (stopped()) {
            result.complete = false;
            return;
        }
        if (dirs_visited++ >= limits.max_dirs) {
            result.complete = false;
            return;
        }
        on_dir(dir);
        // A dump's own folders are not searched further, but game files beside it still count.
        const bool is_dump = probe_dump(dir);
        std::vector<fs::path> subdirs;
        std::error_code ec;
        // No skip_permission_denied: a folder that cannot be read must make the scan incomplete.
        for (fs::directory_iterator it{dir, ec}; !ec && it != fs::directory_iterator();
             it.increment(ec)) {
            if (stopped()) {
                result.complete = false;
                return;
            }
            const auto& entry_path = it->path();
            const std::string name = PathString(entry_path.filename());
            if (name.empty() || name.front() == '.') {
                continue;
            }
            std::error_code type_ec;
            const bool is_directory = it->is_directory(type_ec);
            if (type_ec && type_ec != std::errc::no_such_file_or_directory) {
                result.complete = false;
            }
            if (is_directory) {
                if (!is_dump && !EqualsIgnoreCase(PathString(entry_path.extension()), ".app")) {
                    subdirs.push_back(entry_path);
                }
                continue;
            }
            const std::string extension =
                Lower(PathString(entry_path.extension()).substr(entry_path.has_extension() ? 1 : 0));
            if (IsGameFileExtension(extension) || IsLooseMain(entry_path)) {
                report(entry_path);
            }
        }
        if (ec) {
            // A folder that cannot be listed (permissions, I/O error, drive gone) makes the
            // scan incomplete, so nothing found earlier is taken as deleted.
            result.complete = false;
            if (depth == 0) {
                result.error = ec.message();
            }
            LOG_WARNING(Frontend, "Game library: cannot list {}: {}", PathString(dir), ec.message());
        }
        for (const auto& subdir : subdirs) {
            if (deep && depth < limits.max_depth) {
                walk(subdir, depth + 1);
            } else if (!stopped() && dirs_visited < limits.max_dirs) {
                // Shallow scans still find dumps one level down.
                depth_limited |= deep;
                on_dir(subdir);
                probe_dump(subdir);
            }
        }
    };
    walk(root, 0);
    if (dirs_visited > limits.max_dirs) {
        LOG_WARNING(Frontend, "Game library: stopped scanning {} after {} folders",
                    PathString(root), limits.max_dirs);
    }
    if (depth_limited) {
        LOG_INFO(Frontend, "Game library: {} has folders deeper than {} levels, not scanned",
                 PathString(root), limits.max_depth);
    }
    return result;
}

} // namespace GameLibrary
