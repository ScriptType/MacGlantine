// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <string_view>

namespace FrontendCommon {

enum class WriteResult {
    Failed,     ///< Nothing replaced: the old file is as it was.
    Written,    ///< Replaced (and, for a durable write, flushed to the disk with its folder).
    NotDurable, ///< Replaced, but the folder entry could not be flushed: may not survive a crash.
};

/// Replaces path with data in one step: a uniquely named temporary file next to it is written,
/// optionally flushed to the disk (durable: F_FULLFSYNC, fsync where unsupported), and renamed
/// over path; a durable write then flushes the folder too. A failed write leaves the old file as
/// it was. A symlinked path keeps its link (the target is replaced), an existing file keeps its
/// permission bits, and a target the user cannot write (read-only) is not replaced.
WriteResult WriteFileAtomically(const std::filesystem::path& path, std::string_view data,
                                bool durable);

/// Deletes WriteFileAtomically temporaries in dir whose writing process is gone (on systems
/// without process checks: older than a day). A temporary of a running process is never touched.
void RemoveStaleTempFiles(const std::filesystem::path& dir);

} // namespace FrontendCommon
