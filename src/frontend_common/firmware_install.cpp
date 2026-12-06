// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cerrno>
#include <chrono>
#include <thread>

#include <spawn.h>
#include <sys/wait.h>

#include <fmt/format.h>

#include "common/fs/fs.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "frontend_common/content_manager.h"
#include "frontend_common/firmware_install.h"
#include "frontend_common/firmware_manager.h"

extern char** environ;

namespace FirmwareInstall {

namespace {

std::filesystem::path UnpackDir() {
    return std::filesystem::temp_directory_path() / "glantine" / "firmware";
}

} // namespace

Outcome Install(Core::System& system, const FileSys::VirtualFilesystem& vfs,
                FileSys::ManualContentProvider& provider, const std::filesystem::path& source,
                bool recursive, const Progress& progress) {
    // The steps and their shares of the bar are those of the earlier Qt installer: 10 % listing,
    // 10 % removing the old firmware, 70 % copying, 10 % verifying.
    LOG_INFO(Frontend, "Installing firmware from {}", source.string());
    std::vector<std::filesystem::path> files;
    const Common::FS::DirEntryCallable collect =
        [&files](const std::filesystem::directory_entry& entry) {
            if (entry.path().extension() == ".nca") {
                files.emplace_back(entry.path());
            }
            return true;
        };
    progress(0.1);
    if (recursive) {
        Common::FS::IterateDirEntriesRecursively(source, collect, Common::FS::DirEntryFilter::File);
    } else {
        Common::FS::IterateDirEntries(source, collect, Common::FS::DirEntryFilter::File);
    }
    if (files.empty()) {
        return {.result = Result::NoFiles};
    }

    auto content_dir = system.GetFileSystemController().GetSystemNANDContentDirectory();
    if (content_dir->IsWritable() && !content_dir->CleanSubdirectoryRecursive("registered")) {
        return {.result = Result::DeleteFailed};
    }
    LOG_INFO(Frontend, "Cleaned nand/system/Content/registered for the new firmware");
    progress(0.2);

    const auto registered = content_dir->GetDirectoryRelative("registered");
    bool copied = true;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto from = vfs->OpenFile(files[i].generic_string(), FileSys::OpenMode::Read);
        const auto to = registered->CreateFileRelative(files[i].filename().string());
        if (!FileSys::VfsRawCopy(from, to)) {
            LOG_ERROR(Frontend, "Failed to copy firmware file {}", files[i].generic_string());
            copied = false;
        }
        if (progress(0.2 + 0.7 * static_cast<double>(i + 1) / static_cast<double>(files.size()))) {
            return {.result = Result::Cancelled};
        }
    }
    if (!copied) {
        return {.result = Result::CopyFailed};
    }

    // The new files are read through fresh factories.
    system.GetFileSystemController().CreateFactories(*vfs);
    auto failed = ContentManager::VerifyInstalledContents(
        system, provider,
        [&progress](std::size_t total, std::size_t done) {
            return progress(0.9 + (total != 0 ? 0.1 * static_cast<double>(done) /
                                                    static_cast<double>(total)
                                              : 0.0));
        },
        true);
    if (!failed.empty()) {
        return {.result = Result::VerifyFailed, .failed_files = std::move(failed)};
    }
    const auto [data, result] = FirmwareManager::GetFirmwareVersion(system);
    return {.result = Result::Success,
            .version = result.IsSuccess() ? std::string{data.display_version.data()}
                                          : std::string{}};
}

std::filesystem::path Unpack(const std::filesystem::path& zip, const std::function<void()>& tick) {
    const auto dir = UnpackDir();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (!std::filesystem::create_directories(dir, ec)) {
        return {};
    }
    const std::string source = zip.string();
    const std::string target = dir.string();
    char tool[] = "/usr/bin/ditto";
    char extract[] = "-x";
    char archive[] = "-k";
    char* const argv[] = {tool,
                          extract,
                          archive,
                          const_cast<char*>(source.c_str()),
                          const_cast<char*>(target.c_str()),
                          nullptr};
    pid_t pid = 0;
    if (posix_spawn(&pid, tool, nullptr, nullptr, argv, environ) != 0) {
        LOG_ERROR(Frontend, "ditto could not be started for {}", source);
        return {};
    }
    int status = 0;
    for (;;) {
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid || (done < 0 && errno != EINTR)) {
            break;
        }
        tick();
        std::this_thread::sleep_for(std::chrono::milliseconds{15});
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        LOG_ERROR(Frontend, "ditto failed to unpack {} (status {})", source, status);
        std::filesystem::remove_all(dir, ec);
        return {};
    }
    return dir;
}

void RemoveUnpacked() {
    std::error_code ec;
    std::filesystem::remove_all(UnpackDir(), ec);
}

std::string Describe(const Outcome& outcome, std::string_view source_name) {
    switch (outcome.result) {
    case Result::Success:
        return outcome.version.empty() ? std::string{"It is ready to use."}
                                       : fmt::format("Version {}.", outcome.version);
    case Result::NoFiles:
        return fmt::format("No firmware files (.nca) were found in \u201c{}\u201d. Choose the "
                           "folder or .zip that holds the dumped firmware.",
                           source_name);
    case Result::DeleteFailed:
        return "The installed firmware could not be removed, so nothing was changed. Check that "
               "the data folder can be written.";
    case Result::CopyFailed:
        return "Some firmware files could not be copied. The firmware is incomplete: install it "
               "again.";
    case Result::Cancelled:
        return "The installation was cancelled. The firmware is incomplete: install it again "
               "before you start a game that needs it.";
    case Result::VerifyFailed:
        return fmt::format("{} firmware {} failed the integrity check. The dump may be damaged, "
                           "or the keys do not match it.",
                           outcome.failed_files.size(),
                           outcome.failed_files.size() == 1 ? "file" : "files");
    }
    return {};
}

} // namespace FirmwareInstall
