// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/loader/nup.h"

#include <algorithm>
#include <cstring>

#include "common/logging.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/nup_container.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/romfs_factory.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/loader/deconstructed_rom_directory.h"

namespace Loader {

namespace {

using FileSys::NupContainer;

// NACP stores 16 uncompressed language entries; map BCP-47 tags onto them.
struct LanguageSlot {
    std::string_view tag;
    std::size_t index;
};

constexpr std::array<LanguageSlot, 18> LanguageSlots{{
    {"en-us", 0},   {"en-gb", 1},  {"ja", 2},     {"fr", 3},     {"de", 4},
    {"es-419", 5},  {"es", 6},     {"it", 7},     {"nl", 8},     {"fr-ca", 9},
    {"pt", 10},     {"ru", 11},    {"ko", 12},    {"zh-hant", 13}, {"zh-hans", 14},
    {"pt-br", 15},  {"pl", 16},    {"th", 17},
}};

void CopyNameToEntry(FileSys::LanguageEntry& entry, std::string_view name) {
    const std::size_t length = std::min(name.size(), entry.application_name.size() - 1);
    std::memcpy(entry.application_name.data(), name.data(), length);
    entry.application_name[length] = '\0';
}

std::unique_ptr<FileSys::NACP> BuildNacp(const NupContainer::PackageInfo& base,
                                         const std::string& version) {
    if (base.title_name.empty() && base.localized_titles.empty() && version.empty()) {
        return nullptr;
    }
    auto nacp = std::make_unique<FileSys::NACP>();
    nacp->raw.supported_languages = static_cast<FileSys::SupportedLanguage>(0x3FFFF);

    for (const auto& [lang, name] : base.localized_titles) {
        for (const auto& slot : LanguageSlots) {
            // The uncompressed RawNACP only stores 16 entries; Polish/Thai exist
            // only in the compressed format, so they fall back to the default.
            if (slot.index < 16 && slot.tag == lang) {
                CopyNameToEntry(nacp->raw.language_entries.language_entries[slot.index], name);
            }
        }
    }
    if (!base.title_name.empty()) {
        CopyNameToEntry(nacp->raw.language_entries.language_entries[0], base.title_name);
    }
    if (!version.empty()) {
        const std::size_t length = std::min(version.size(), nacp->raw.version_string.size() - 1);
        std::memcpy(nacp->raw.version_string.data(), version.data(), length);
        nacp->raw.version_string[length] = '\0';
    }
    nacp->raw.save_data_owner_id = base.title_id;

    nacp->language_entries.resize(16);
    std::memcpy(nacp->language_entries.data(), nacp->raw.language_entries.language_entries.data(),
                sizeof(nacp->raw.language_entries.language_entries));
    return nacp;
}

bool DlcEnabledFor(u64 id) {
    const auto& disabled = Settings::values.disabled_addons;
    const auto it = disabled.find(id);
    return it == disabled.end() || std::ranges::find(it->second, "DLC") == it->second.end();
}

/// The version of an installed add-on: from its provider, else from its content meta.
std::optional<u32> InstalledVersion(const FileSys::ContentProvider& provider, u64 id) {
    if (const auto version = provider.GetEntryVersion(id)) {
        return version;
    }
    const auto meta = provider.GetEntry(id, FileSys::ContentRecordType::Meta);
    if (meta == nullptr || meta->GetSubdirectories().empty()) {
        return std::nullopt;
    }
    for (const auto& file : meta->GetSubdirectories()[0]->GetFiles()) {
        if (file->GetExtension() == "cnmt") {
            return FileSys::CNMT(file).GetTitleVersion();
        }
    }
    return std::nullopt;
}

std::string DecodeVersion(u32 version) {
    if (version == 0) {
        return {};
    }
    return fmt::format("{}.{}.{}", version >> 16, (version >> 8) & 0xFF, version & 0xFF);
}

} // namespace

AppLoader_NUP::AppLoader_NUP(FileSys::VirtualFile file_)
    : AppLoader(std::move(file_)), nup(std::make_unique<NupContainer>(file)) {
    if (nup->GetStatus() != ResultStatus::Success) {
        return;
    }

    selected = nup->SelectProgram();
    if (!selected) {
        LOG_ERROR(Loader, "NUP container has no matching program with a usable ExeFS");
        return;
    }
    const auto& program = nup->GetPackages()[selected->identity_package];
    base_title_id = program.title_id;
    secondary_loader =
        std::make_unique<AppLoader_DeconstructedRomDirectory>(
            selected->exefs, true, false, HasEditionAlias() ? FileSys::GetProgramFromPatchId(base_title_id) : 0);
    const auto update_index = selected->update;
    if (update_index) {
        const auto& update = nup->GetPackages()[*update_index];
        display_version = update.display_version.empty() ? DecodeVersion(update.version)
                                                         : update.display_version;
    } else {
        display_version = program.display_version.empty() ? DecodeVersion(program.version)
                                                          : program.display_version;
    }
    // The authored control of the program that runs: its own package's; for an update without one,
    // that of the base it patches. A data-only overlay of another program never supplies it. Only
    // without one is the control synthesized from the package metadata.
    const auto& packages = nup->GetPackages();
    const std::vector<u8>* control = nullptr;
    if (const auto run = selected->executable) {
        const auto& base = selected->base;
        if (!packages[*run].nacp.empty()) {
            control = &packages[*run].nacp;
        } else if (run == selected->update && base && !packages[*base].nacp.empty() &&
                   FileSys::GetProgramFromPatchId(packages[*run].title_id) == packages[*base].title_id) {
            control = &packages[*base].nacp;
        }
    }
    nacp_file = control != nullptr
                    ? std::make_unique<FileSys::NACP>(
                          std::make_shared<FileSys::VectorVfsFile>(*control, "control.nacp"))
                    : BuildNacp(program, display_version);
    // The library and window title: the package's (with its localized names), as without a control.
    if (control != nullptr) {
        title_nacp = BuildNacp(program, display_version);
    }
    if (nacp_file != nullptr && !program.icon.empty()) {
        icon_file = std::make_shared<FileSys::VectorVfsFile>(program.icon, "icon.dat");
    } else if (nacp_file != nullptr) {
        for (const auto& [lang, icon] : program.localized_icons) {
            if (lang == "en-us") {
                icon_file = std::make_shared<FileSys::VectorVfsFile>(icon, "icon_" + lang + ".dat");
                break;
            }
        }
        if (icon_file == nullptr && !program.localized_icons.empty()) {
            icon_file = std::make_shared<FileSys::VectorVfsFile>(
                program.localized_icons.front().second, "icon.dat");
        }
    }
}

AppLoader_NUP::~AppLoader_NUP() = default;

FileType AppLoader_NUP::IdentifyType(const FileSys::VirtualFile& nup_file) {
    return FileSys::NupContainer::IsNupFile(nup_file) ? FileType::NUP : FileType::Error;
}

AppLoader::LoadResult AppLoader_NUP::Load(Kernel::KProcess& process, Core::System& system) {
    if (is_loaded) {
        return {ResultStatus::ErrorAlreadyLoaded, {}};
    }
    if (nup->GetStatus() != ResultStatus::Success) {
        return {nup->GetStatus(), {}};
    }
    if (!selected || secondary_loader == nullptr) {
        return {ResultStatus::ErrorNUPNoBasePackage, {}};
    }

    const auto result = secondary_loader->Load(process, system);
    if (result.first != ResultStatus::Success) {
        return result;
    }

    // Before the services start: aoc:u lists these and fsp opens them by their data ID.
    ReadAddOnContent(system.GetContentProvider(), add_on_content);

    system.GetFileSystemController().RegisterProcess(
        process.GetProcessId(), HasEditionAlias() ? selected->program_id : base_title_id,
        std::make_shared<FileSys::RomFSFactory>(*this, system.GetContentProvider(),
                                                system.GetFileSystemController()));

    is_loaded = true;
    return result;
}

ResultStatus AppLoader_NUP::VerifyIntegrity(
    std::function<bool(size_t, size_t)> progress_callback) {
    if (nup->GetStatus() != ResultStatus::Success) {
        return nup->GetStatus();
    }
    return nup->VerifyIntegrity(std::move(progress_callback));
}

ResultStatus AppLoader_NUP::ReadRomFS(FileSys::VirtualFile& out_file) {
    if (!selected) {
        return ResultStatus::ErrorNotInitialized;
    }
    const auto merged = nup->GetProgramRomFS(*selected, DlcEnabled());
    if (merged == nullptr) {
        return ResultStatus::ErrorNoRomFS;
    }
    out_file = FileSys::CreateRomFS(merged);
    if (out_file == nullptr) {
        return ResultStatus::ErrorNoRomFS;
    }
    return ResultStatus::Success;
}

bool AppLoader_NUP::HasEditionAlias() const {
    if (!selected || selected->switch2 != true || base_title_id == selected->program_id) {
        return false;
    }
    const auto& original = nup->GetPackages()[selected->identity_package];
    const auto legacy = FileSys::GetSwitch1ApplicationID(base_title_id);
    // Some multi-program packages label the original, legacy executable with the
    // native program-0 ID. Never alias ordinary native sub-programs on that basis alone.
    if (selected->legacy_base && FileSys::IsEditionPair(legacy, selected->program_id)) {
        return true;
    }
    // An update-only package can retain the original update ID (bit 11 set).
    return original.kind == NupContainer::PackageKind::Update &&
           FileSys::IsEditionPair(FileSys::GetProgramFromPatchId(base_title_id), selected->program_id);
}

bool AppLoader_NUP::IsEditionProgram() const {
    if (!selected || selected->switch2 != true) {
        return false;
    }
    if (HasEditionAlias()) {
        return true;
    }
    // Some packages list the Edition first, so the public and executable IDs already
    // agree. Require its matching legacy program, not just another native subprogram.
    const u64 guest = selected->program_id;
    if ((guest >> 56) != 4 || guest != FileSys::GetBaseTitleIDWithProgramIndex(guest, 1)) {
        return false;
    }
    if (selected->embedded_romfs || nup->FindUpgradePack(guest)) {
        return true;
    }
    for (std::size_t i = 0; i < nup->GetPackages().size(); ++i) {
        if (nup->IsLegacyBase(i, guest)) {
            return true;
        }
    }
    return false;
}

void AppLoader_NUP::ReadSiblingRomFS(std::unordered_map<u64, FileSys::VirtualFile>& files) {
    if (!selected || selected->switch2 != true) {
        return;
    }
    const auto& packages = nup->GetPackages();
    for (std::size_t i = 0; i < packages.size(); ++i) {
        if (const auto dir = nup->GetSiblingRomFS(*selected, i)) {
            const u64 id = FileSys::GetBaseTitleID(selected->program_id) + (packages[i].title_id & 0xFF);
            if (auto romfs = FileSys::CreateRomFS(dir)) {
                files.try_emplace(id, std::move(romfs));
            }
        }
    }
}

std::vector<AppLoader_NUP::AddOnPackage> AppLoader_NUP::GetSeparateAddOns() const {
    std::vector<AddOnPackage> add_ons;
    if (!selected || add_on_content.empty()) {
        return add_ons;
    }
    const auto& packages = nup->GetPackages();
    // As GetProgramRomFS merges it.
    const auto merged =
        selected->switch2 == true ? nup->FindUpgradePack(selected->program_id) : std::nullopt;
    for (const auto& [id, romfs] : add_on_content) {
        u32 version{};
        for (const auto& package : packages) {
            if (package.kind == FileSys::NupContainer::PackageKind::Addon && package.title_id == id) {
                version = (std::max)(version, package.version);
            }
        }
        if (!merged || packages[*merged].title_id != id || packages[*merged].version != version) {
            add_ons.push_back({id, version, romfs});
        }
    }
    return add_ons;
}

bool AppLoader_NUP::DlcEnabled() const {
    if (!selected) {
        return DlcEnabledFor(base_title_id);
    }
    const auto id = selected->program_id;
    return DlcEnabledFor(base_title_id) && DlcEnabledFor(id) &&
           DlcEnabledFor(FileSys::GetBaseTitleID(id)) &&
           DlcEnabledFor(FileSys::GetBaseTitleID(FileSys::GetSwitch1ApplicationID(id)));
}

void AppLoader_NUP::ReadAddOnContent(const FileSys::ContentProvider& installed,
                                     std::map<u64, FileSys::VirtualFile>& files) {
    if (!selected || !DlcEnabled()) {
        return;
    }
    const auto& packages = nup->GetPackages();
    const u64 own = FileSys::GetBaseTitleID(selected->program_id);
    const u64 original = FileSys::GetSwitch1ApplicationID(own);
    std::map<u64, std::size_t> newest;
    for (std::size_t i = 0; i < packages.size(); ++i) {
        const auto& package = packages[i];
        const u64 application = FileSys::GetBaseTitleID(package.title_id);
        if (package.kind != NupContainer::PackageKind::Addon ||
            (application != own && application != original)) {
            continue;
        }
        const auto [it, inserted] = newest.try_emplace(package.title_id, i);
        if (!inserted && package.version > packages[it->second].version) {
            it->second = i;
        }
    }
    for (const auto& [id, index] : newest) {
        // The newest version wins; on a tie, or when the installed version is unknown, the
        // packed copy does.
        const u32 version = packages[index].version;
        // Only an installed copy that opens defers the packed one.
        const auto nca = installed.GetEntry(id, FileSys::ContentRecordType::Data);
        if (nca != nullptr && nca->GetStatus() == ResultStatus::Success && nca->GetRomFS() != nullptr) {
            if (const auto other = InstalledVersion(installed, id); other && *other > version) {
                LOG_INFO(Loader, "NUP add-on {:016X} v{} is installed in v{}, using that", id,
                         version, *other);
                continue;
            }
        }
        const auto dir = nup->GetRomFSDir(index);
        auto romfs = dir != nullptr ? FileSys::CreateRomFS(dir) : nullptr;
        if (romfs == nullptr) {
            LOG_WARNING(Loader, "NUP add-on {:016X} has no usable RomFS", id);
            continue;
        }
        files.insert_or_assign(id, std::move(romfs));
    }
    if (!files.empty()) {
        std::string ids;
        for (const auto& [id, romfs] : files) {
            ids += fmt::format(" {:016X}", id);
        }
        LOG_INFO(Loader, "NUP add-on content for {:016X}:{}", selected->program_id, ids);
    }
}

bool AppLoader_NUP::IsRomFSUpdatable() const {
    // The update is already merged into the exposed RomFS.
    return false;
}

ResultStatus AppLoader_NUP::ReadProgramId(u64& out_program_id) {
    if (!selected) {
        return ResultStatus::ErrorNotInitialized;
    }
    out_program_id = base_title_id;
    return ResultStatus::Success;
}

ResultStatus AppLoader_NUP::ReadProgramIds(std::vector<u64>& out_program_ids) {
    if (!selected) {
        return ResultStatus::ErrorNotInitialized;
    }
    out_program_ids.push_back(base_title_id);
    return ResultStatus::Success;
}

ResultStatus AppLoader_NUP::ReadIcon(std::vector<u8>& buffer) {
    if (icon_file == nullptr) {
        return ResultStatus::ErrorNoIcon;
    }
    buffer = icon_file->ReadAllBytes();
    return ResultStatus::Success;
}

ResultStatus AppLoader_NUP::ReadTitle(std::string& title) {
    if (nacp_file == nullptr) {
        return ResultStatus::ErrorNoControl;
    }
    // The package's title first (as ReadDisplayVersion prefers its version); the control's name
    // only when the package has none. The caller's string may hold a placeholder: start empty.
    title.clear();
    if (title_nacp != nullptr) {
        title = title_nacp->GetApplicationName();
    }
    if (title.empty()) {
        title = nacp_file->GetApplicationName();
    }
    if (title.empty()) {
        return ResultStatus::ErrorNoControl;
    }
    return ResultStatus::Success;
}

ResultStatus AppLoader_NUP::ReadDisplayVersion(std::string& version) {
    // The package's version (its update's), also over an authored control's version string.
    if (!display_version.empty()) {
        version = display_version;
        return ResultStatus::Success;
    }
    return AppLoader::ReadDisplayVersion(version);
}

ResultStatus AppLoader_NUP::ReadControlData(FileSys::NACP& control) {
    if (nacp_file == nullptr) {
        return ResultStatus::ErrorNoControl;
    }
    control = *nacp_file;
    return ResultStatus::Success;
}

ResultStatus AppLoader_NUP::ReadNSOModules(Modules& modules) {
    if (secondary_loader == nullptr) {
        return ResultStatus::ErrorNotInitialized;
    }
    return secondary_loader->ReadNSOModules(modules);
}

bool AddOnContentEnabled(const AppLoader& loader, u64 program_id) {
    if (loader.GetFileType() == FileType::NUP &&
        !static_cast<const AppLoader_NUP&>(loader).DlcEnabled()) {
        return false;
    }
    return DlcEnabledFor(program_id) && DlcEnabledFor(FileSys::GetBaseTitleID(program_id)) &&
           DlcEnabledFor(FileSys::GetBaseTitleID(FileSys::GetSwitch1ApplicationID(program_id)));
}

} // namespace Loader
