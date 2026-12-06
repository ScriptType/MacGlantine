// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Firmware installation without a UI toolkit: copies a dump's .nca files into the system NAND,
// recreates the file system factories and verifies the result. The caller shows progress and the
// outcome, and keeps library scans and boots away while it runs.

#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/file_sys/vfs/vfs_types.h"

namespace Core {
class System;
}
namespace FileSys {
class ManualContentProvider;
}

namespace FirmwareInstall {

enum class Result {
    Success,
    NoFiles,      ///< The source holds no .nca files
    DeleteFailed, ///< The installed firmware could not be removed
    CopyFailed,
    Cancelled,    ///< Stopped by the progress callback; the installed firmware is incomplete
    VerifyFailed, ///< Copied, but files failed their integrity check (`failed_files`)
};

struct Outcome {
    Result result{Result::Success};
    std::vector<std::string> failed_files;
    std::string version; ///< Display version of the installed firmware (Success)
};

/// `fraction` runs from 0 to 1 over the whole installation. Returning true cancels.
using Progress = std::function<bool(double fraction)>;

/// Installs the .nca files of `source` (a folder; with `recursive` its subfolders too) as the
/// system firmware, replacing what is installed.
Outcome Install(Core::System& system, const FileSys::VirtualFilesystem& vfs,
                FileSys::ManualContentProvider& provider, const std::filesystem::path& source,
                bool recursive, const Progress& progress);

/// Unpacks a .zip into a fresh temporary folder (/usr/bin/ditto). Empty path: it failed.
/// `tick` runs every few milliseconds while ditto works (the caller keeps its UI alive in it).
/// The caller removes the folder (RemoveUnpacked) when it is done with it.
std::filesystem::path Unpack(const std::filesystem::path& zip, const std::function<void()>& tick);
void RemoveUnpacked();

/// One sentence for the user (English). `source_name`: what was chosen, as the user knows it.
std::string Describe(const Outcome& outcome, std::string_view source_name);

} // namespace FirmwareInstall
