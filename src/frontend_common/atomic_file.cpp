// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "frontend_common/atomic_file.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cerrno>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include <fmt/format.h>

#ifdef _WIN32
#include <fstream>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace FrontendCommon {

namespace fs = std::filesystem;

namespace {

#ifndef _WIN32
/// Flushes fd to the disk itself (F_FULLFSYNC), or with fsync where that is not supported.
bool FlushToDisk(int fd) {
#ifdef F_FULLFSYNC
    while (true) {
        if (::fcntl(fd, F_FULLFSYNC) == 0) {
            return true;
        }
        if (errno != EINTR) {
            break; // Not supported by this file system: fsync below.
        }
    }
#endif
    while (::fsync(fd) != 0) {
        if (errno != EINTR) {
            return false;
        }
    }
    return true;
}
#endif

/// "<name>.tmp.<pid>.<n>" (Windows: "<name>.tmp.<n>"), as WriteFileAtomically names them.
/// Returns the pid part (0 on Windows), or nothing when name is not such a temporary.
std::optional<long long> TempFileOwner(const std::string& name) {
    const auto all_digits = [](std::string_view text) {
        return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
    };
    const auto marker = name.rfind(".tmp.");
    if (marker == std::string::npos || marker == 0) {
        return std::nullopt;
    }
    const std::string_view rest = std::string_view{name}.substr(marker + 5);
#ifdef _WIN32
    return all_digits(rest) ? std::optional<long long>{0} : std::nullopt;
#else
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos || !all_digits(rest.substr(0, dot)) ||
        !all_digits(rest.substr(dot + 1))) {
        return std::nullopt;
    }
    long long pid = 0;
    const auto pid_text = rest.substr(0, dot);
    if (const auto [end, error] =
            std::from_chars(pid_text.data(), pid_text.data() + pid_text.size(), pid);
        error != std::errc{} || end != pid_text.data() + pid_text.size() || pid <= 0 ||
        pid > static_cast<long long>(std::numeric_limits<pid_t>::max())) {
        return std::nullopt;
    }
    return pid;
#endif
}

} // namespace

WriteResult WriteFileAtomically(const fs::path& path, std::string_view data, bool durable) {
    std::error_code ec;
    fs::path target = path;
    if (fs::is_symlink(path, ec)) {
        target = fs::canonical(path, ec);
        if (ec) {
            return WriteResult::Failed;
        }
    }
    const fs::path parent = target.has_parent_path() ? target.parent_path() : fs::path{"."};
    fs::create_directories(parent, ec);

    static std::atomic<unsigned> counter{};
#ifdef _WIN32
    const fs::path temp = target.string() + fmt::format(".tmp.{}", counter++);
    {
        std::ofstream file{temp, std::ios::binary | std::ios::trunc};
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
        file.close();
        if (!file) {
            fs::remove(temp, ec);
            return WriteResult::Failed;
        }
    }
    (void)durable;
    fs::rename(temp, target, ec);
    if (ec) {
        fs::remove(temp, ec);
        return WriteResult::Failed;
    }
    return WriteResult::Written;
#else
    const fs::path temp =
        target.string() + fmt::format(".tmp.{}.{}", static_cast<long>(::getpid()), counter++);
    mode_t mode = 0644;
    if (struct stat st{}; ::stat(target.c_str(), &st) == 0) {
        mode = st.st_mode & 07777;
        // Like the fopen("wb") this replaces: a file the user made read-only stays as it is.
        if (::access(target.c_str(), W_OK) != 0) {
            return WriteResult::Failed;
        }
    }
    const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL, mode);
    if (fd < 0) {
        return WriteResult::Failed;
    }
    ::fchmod(fd, mode);
    bool ok = true;
    for (std::size_t written = 0; ok && written < data.size();) {
        const auto result = ::write(fd, data.data() + written, data.size() - written);
        if (result < 0 && errno == EINTR) {
            continue;
        }
        ok = result > 0;
        written += ok ? static_cast<std::size_t>(result) : 0;
    }
    if (ok && durable) {
        ok = FlushToDisk(fd);
    }
    ok = ::close(fd) == 0 && ok;
    if (!ok) {
        fs::remove(temp, ec);
        return WriteResult::Failed;
    }

    // The rename is only durable once the folder entry is on the disk. The folder is opened
    // before the rename, so the flush after it cannot fail for lack of a descriptor.
    const int dir_fd = durable ? ::open(parent.c_str(), O_RDONLY | O_DIRECTORY) : -1;
    fs::rename(temp, target, ec);
    if (ec) {
        if (dir_fd >= 0) {
            ::close(dir_fd);
        }
        fs::remove(temp, ec);
        return WriteResult::Failed;
    }
    if (!durable) {
        return WriteResult::Written;
    }
    const bool flushed = dir_fd >= 0 && FlushToDisk(dir_fd);
    if (dir_fd >= 0) {
        ::close(dir_fd);
    }
    return flushed ? WriteResult::Written : WriteResult::NotDurable;
#endif
}

void RemoveStaleTempFiles(const fs::path& dir) {
    // Left behind by a crash or a killed process.
    std::error_code ec;
    for (fs::directory_iterator it{dir, ec}; !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        const auto owner = TempFileOwner(it->path().filename().string());
        if (!owner) {
            continue;
        }
        bool stale = false;
#ifdef _WIN32
        std::error_code time_ec;
        const auto written = fs::last_write_time(it->path(), time_ec);
        stale = !time_ec && fs::file_time_type::clock::now() - written > std::chrono::hours{24};
#else
        // Only a process that no longer exists; a running one (also this one) may still be
        // writing it, however old the file is.
        const auto pid = static_cast<pid_t>(*owner);
        stale = pid != ::getpid() && ::kill(pid, 0) != 0 && errno == ESRCH;
#endif
        if (stale) {
            std::error_code remove_ec;
            fs::remove(it->path(), remove_ec);
        }
    }
}

} // namespace FrontendCommon
