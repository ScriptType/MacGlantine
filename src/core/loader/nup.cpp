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
#include "core/file_sys/nup_container.h"
#include "core/file_sys/control_metadata.h"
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
    nacp_file = BuildNacp(program, display_version);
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
    const auto enabled = [](u64 id) {
        const auto& disabled = Settings::values.disabled_addons;
        const auto it = disabled.find(id);
        return it == disabled.end() || std::ranges::find(it->second, "DLC") == it->second.end();
    };
    const auto id = selected->program_id;
    const bool allow_upgrade = enabled(base_title_id) && enabled(id) &&
                               enabled(FileSys::GetBaseTitleID(id)) &&
                               enabled(FileSys::GetBaseTitleID(FileSys::GetSwitch1ApplicationID(id)));
    const auto merged = nup->GetProgramRomFS(*selected, allow_upgrade);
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
    title = nacp_file->GetApplicationName();
    if (title.empty()) {
        return ResultStatus::ErrorNoControl;
    }
    return ResultStatus::Success;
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

} // namespace Loader
