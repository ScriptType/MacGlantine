// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/file_sys/nup_container.h"
#include "core/loader/loader.h"

namespace FileSys {
class ContentProvider;
class NACP;
class NupContainer;
} // namespace FileSys

namespace Loader {

/// Loads a NUP (NX Package) container: loose ExeFS/RomFS trees for a base
/// program plus its updates, sibling programs and Edition upgrade data.
class AppLoader_NUP final : public AppLoader {
public:
    explicit AppLoader_NUP(FileSys::VirtualFile file_);
    ~AppLoader_NUP() override;

    /**
     * Identifies whether or not the given file is a NUP container.
     *
     * @param nup_file The file to identify.
     *
     * @return FileType::NUP, or FileType::Error if the file is not a NUP.
     */
    static FileType IdentifyType(const FileSys::VirtualFile& nup_file);

    FileType GetFileType() const override {
        return FileType::NUP;
    }

    LoadResult Load(Kernel::KProcess& process, Core::System& system) override;

    ResultStatus VerifyIntegrity(std::function<bool(size_t, size_t)> progress_callback) override;

    ResultStatus ReadRomFS(FileSys::VirtualFile& out_file) override;
    bool IsRomFSUpdatable() const override;
    ResultStatus ReadProgramId(u64& out_program_id) override;
    ResultStatus ReadProgramIds(std::vector<u64>& out_program_ids) override;
    ResultStatus ReadIcon(std::vector<u8>& buffer) override;
    ResultStatus ReadTitle(std::string& title) override;
    ResultStatus ReadControlData(FileSys::NACP& control) override;
    ResultStatus ReadDisplayVersion(std::string& version) override;
    ResultStatus ReadNSOModules(Modules& modules) override;

    const std::optional<FileSys::NupContainer::ProgramSelection>& GetProgram() const {
        return selected;
    }
    bool HasEditionAlias() const;
    bool IsEditionProgram() const;
    void ReadSiblingRomFS(std::unordered_map<u64, FileSys::VirtualFile>& files);
    /// The packed add-on content of this application (or, for a Switch 2 Edition, of its
    /// original application): the newest package per add-on ID with a usable RomFS. An add-on
    /// installed in a newer version is left to the content provider; none when DLC is disabled.
    void ReadAddOnContent(const FileSys::ContentProvider& installed,
                          std::map<u64, FileSys::VirtualFile>& files);
    /// Whether "DLC" is enabled on every ID this program's add-ons are keyed by.
    bool DlcEnabled() const;
    /// The add-on content read when the program was loaded, by full add-on title ID.
    const std::map<u64, FileSys::VirtualFile>& GetAddOnContent() const {
        return add_on_content;
    }
    struct AddOnPackage {
        u64 id;
        u32 version;
        FileSys::VirtualFile romfs;
    };
    /// Of the add-on content, the packages ReadRomFS has not merged into the program's RomFS.
    std::vector<AddOnPackage> GetSeparateAddOns() const;

    /// The parsed container, for the game library (package names and versions as stored).
    const FileSys::NupContainer& GetContainer() const {
        return *nup;
    }

private:
    std::unique_ptr<FileSys::NupContainer> nup;
    std::unique_ptr<AppLoader> secondary_loader;

    std::unique_ptr<FileSys::NACP> nacp_file;
    FileSys::VirtualFile icon_file;
    u64 base_title_id{};
    std::string display_version;
    std::optional<FileSys::NupContainer::ProgramSelection> selected;
    std::map<u64, FileSys::VirtualFile> add_on_content;
    std::unique_ptr<FileSys::NACP> title_nacp; ///< The package's names, beside an authored control
};

/// Whether a program may use add-on content, installed or packed: "DLC" is not disabled on the
/// program, its application, its original (Switch 1) application or the NUP it was started from.
bool AddOnContentEnabled(const AppLoader& loader, u64 program_id);

} // namespace Loader
