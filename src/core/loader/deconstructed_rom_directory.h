// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include "common/common_types.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/program_metadata.h"
#include "core/loader/loader.h"

namespace Core {
class System;
}

namespace Loader {

/// Loose dumps: a folder between the game folder and the ExeFS (<game>/base/exefs,
/// <game>/updates/<title id>/exefs). `parent` is the name of the folder holding it: a title ID
/// folder counts only directly under update/updates. Shared with the game library.
bool IsLooseDumpStorageLevel(std::string_view name, std::string_view parent);

/// A control package file the loader reads beside a loose dump (*.nacp, icon_*.dat, icon.jpg,
/// icon.png); the game library's fingerprint covers these.
bool IsLooseDumpSidecarFile(std::string_view name);

/**
 * This class loads a "deconstructed ROM directory", which are the typical format we see for Switch
 * game dumps. The path should be a "main" NSO, which must be in a directory that contains the other
 * standard ExeFS NSOs (e.g. rtld, sdk, etc.). It will automatically find and load these.
 * Furthermore, it will look for the first .romfs file (optionally) and use this for the RomFS.
 */
class AppLoader_DeconstructedRomDirectory final : public AppLoader {
public:
    explicit AppLoader_DeconstructedRomDirectory(FileSys::VirtualFile main_file, bool override_update_ = false);
    // Overload to accept exefs directory. Must contain 'main' and 'main.npdm'
    // apply_installed_update_ = false: a container that carries its own program and RomFS (NUP)
    // does not take an installed update's ExeFS, which would run against another version's data.
    explicit AppLoader_DeconstructedRomDirectory(FileSys::VirtualDir directory,
                                                 bool override_update_ = false,
                                                 bool apply_installed_update_ = true,
                                                 u64 mod_program_id_ = 0);

    /**
     * Identifies whether or not the given file is a deconstructed ROM directory.
     *
     * @param dir_file The file to verify.
     *
     * @return FileType::DeconstructedRomDirectory, or FileType::Error
     *         if the file is not a deconstructed ROM directory.
     */
    static FileType IdentifyType(const FileSys::VirtualFile& dir_file);

    FileType GetFileType() const override {
        return IdentifyType(file);
    }

    LoadResult Load(Kernel::KProcess& process, Core::System& system) override;

    ResultStatus ReadRomFS(FileSys::VirtualFile& out_dir) override;
    ResultStatus ReadProgramId(u64& out_program_id) override;
    ResultStatus ReadTitle(std::string& title) override;
    ResultStatus ReadIcon(std::vector<u8>& buffer) override;
    ResultStatus ReadControlData(FileSys::NACP& control) override;
    ResultStatus ReadDisplayVersion(std::string& version) override;
    bool IsRomFSUpdatable() const override;

    ResultStatus ReadNSOModules(Modules& out_modules) override;

private:
    /// Finds the RomFS (FindLooseRomFS) on first use.
    void ResolveRomFS();

    FileSys::ProgramMetadata metadata;
    FileSys::VirtualFile romfs;
    FileSys::VirtualDir dir;
    FileSys::VirtualDir romfs_search_dir;  ///< ExeFS directory as constructed (before patching)
    FileSys::VirtualDir version_probe_dir; ///< Loose ExeFS whose game folder holds romfs/
    std::once_flag romfs_resolved;
    std::once_flag version_probed;

    std::string name;
    std::optional<FileSys::NACP> control; ///< control.nacp next to the dump, if it has one
    FileSys::VirtualFile icon_file;       ///< icon_<Language>.dat next to the dump, if it has one
    std::string romfs_version;            ///< "1.8.0" from the RomFS's Product.180 tables, if any
    u64 title_id{};
    bool override_update;
    bool apply_installed_update{true};
    u64 mod_program_id{};

    Modules modules;
};

} // namespace Loader
