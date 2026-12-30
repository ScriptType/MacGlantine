// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/data_lock.h"

#ifndef _WIN32
#include <cerrno>
#include <cstring>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/logging.h"
#endif

namespace Common {

#ifndef _WIN32
namespace {
std::mutex mutex;
int held_fd = -1; ///< Never closed: the lock goes with the process
} // namespace
#endif

DataLock TakeDataLock(const std::filesystem::path& folder, std::chrono::milliseconds wait) {
#ifdef _WIN32
    return DataLock::Ours;
#else
    std::scoped_lock lock{mutex};
    if (held_fd >= 0) {
        return DataLock::Ours;
    }
    // The file stays for good: who waits has this one open, and a new one beside it would be a
    // second lock.
    const std::filesystem::path path = folder / "in-use.lock";
    const auto until = std::chrono::steady_clock::now() + wait;
    while (true) {
        // Not inherited: a new instance that came with this descriptor would share the lock.
        const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0 && (errno == ENOSPC || errno == EDQUOT)) {
            LOG_WARNING(Common, "Data folder lock: no room to make the file, going on without");
            return DataLock::Unsupported;
        }
        if (fd < 0) {
            LOG_ERROR(Common, "Data folder lock: cannot open the file ({})",
                      std::strerror(errno));
            return DataLock::Failed;
        }
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
            struct stat held{};
            struct stat named{};
            if (fstat(fd, &held) == 0 && stat(path.c_str(), &named) == 0 &&
                held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
                held_fd = fd;
                (void)ftruncate(fd, 0); // The mark of the one before
                LOG_INFO(Common, "Data folder lock: taken, kept until this process has ended");
                return DataLock::Ours;
            }
            // Somebody deleted the file meanwhile: this lock holds nobody back.
        } else if (errno == ENOTSUP || errno == EOPNOTSUPP) {
            static std::once_flag once;
            std::call_once(once, [] {
                LOG_WARNING(Common, "Data folder lock: this volume has no file locks. Do not open "
                                    "MacGlantine twice, both would write the same saves");
            });
            close(fd);
            return DataLock::Unsupported;
        } else if (errno != EWOULDBLOCK && errno != EINTR) {
            LOG_ERROR(Common, "Data folder lock: cannot lock the file ({})",
                      std::strerror(errno));
            close(fd);
            return DataLock::Failed;
        }
        char mark{};
        const bool ending = pread(fd, &mark, 1, 0) == 1;
        close(fd);
        if (std::chrono::steady_clock::now() >= until) {
            return ending ? DataLock::Ending : DataLock::Open;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{50});
    }
#endif
}

void MarkDataLockEnding(bool ending) {
#ifndef _WIN32
    std::scoped_lock lock{mutex};
    if (held_fd >= 0) {
        (void)(ending ? pwrite(held_fd, "e", 1, 0) : ftruncate(held_fd, 0));
    }
#endif
}

} // namespace Common
