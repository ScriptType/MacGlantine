// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>

#include "common/logging.h"
#include "common/settings.h"
#include "core/file_sys/errors.h"
#include "core/hle/service/cmif_serialization.h"
#include "core/hle/service/filesystem/fsp/fs_i_storage.h"

namespace Service::FileSystem {

namespace {
// IStorage::Read totals since process start.
std::atomic<u64> g_reads{}, g_read_bytes{}, g_sleeps{}, g_slept_ns{};

s64 ThrottleBytesPerSecond() {
    switch (Settings::values.storage_read_throttle.GetValue()) {
    case Settings::StorageReadThrottle::Mbps100:
        return 100'000'000;
    case Settings::StorageReadThrottle::Mbps40:
        return 40'000'000;
    case Settings::StorageReadThrottle::Off:
        break;
    }
    return 0;
}
} // Anonymous namespace

void LogStorageReadStats(u32 presents) noexcept {
    static u64 last_reads{}, last_bytes{}, last_sleeps{}, last_slept_ns{};
    const u64 reads = g_reads.load(std::memory_order_relaxed);
    const u64 bytes = g_read_bytes.load(std::memory_order_relaxed);
    const u64 sleeps = g_sleeps.load(std::memory_order_relaxed);
    const u64 slept_ns = g_slept_ns.load(std::memory_order_relaxed);
    LOG_INFO(Service_FS,
             "nx2:vi2 last {} presents: storage reads {} ({} KiB), throttle {} MB/s slept {} ms "
             "in {} sleeps",
             presents, reads - last_reads, (bytes - last_bytes) / 1024,
             ThrottleBytesPerSecond() / 1'000'000, (slept_ns - last_slept_ns) / 1'000'000,
             sleeps - last_sleeps);
    last_reads = reads;
    last_bytes = bytes;
    last_sleeps = sleeps;
    last_slept_ns = slept_ns;
}

IStorage::IStorage(Core::System& system_, FileSys::VirtualFile backend_)
    : ServiceFramework{system_, "IStorage"}, backend(std::move(backend_)) {
    static const FunctionInfo functions[] = {
        {0, D<&IStorage::Read>, "Read"},
        {1, nullptr, "Write"},
        {2, nullptr, "Flush"},
        {3, nullptr, "SetSize"},
        {4, D<&IStorage::GetSize>, "GetSize"},
        {5, nullptr, "OperateRange"},
    };
    RegisterHandlers(functions);
}

Result IStorage::Read(
    OutBuffer<BufferAttr_HipcMapAlias | BufferAttr_HipcMapTransferAllowsNonSecure> out_bytes,
    s64 offset, s64 length) {
    LOG_DEBUG(Service_FS, "called, offset={:#x}, length={}", offset, length);

    R_UNLESS(length >= 0, FileSys::ResultInvalidSize);
    R_UNLESS(offset >= 0, FileSys::ResultInvalidOffset);
    R_UNLESS(static_cast<u64>(length) <= out_bytes.size(), FileSys::ResultInvalidSize);

    // The throttle emulates a Switch 1 card: 40 MB/s, up to 64 KiB charged per read (Eden
    // cbd4cf2d8c, Mario Strikers' intro). A Switch 2 title that streams with hundreds of reads a
    // second sleeps here for much of each second (upstream b1de94ee38: Ocarina of Time's title
    // movie, 300-460 reads/s), so storage_read_throttle picks the rate or turns it off.
    if (const s64 bytes_per_second = ThrottleBytesPerSecond(); bytes_per_second != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_read_tick) {
            std::this_thread::sleep_for(next_read_tick - now);
            g_sleeps.fetch_add(1, std::memory_order_relaxed);
            g_slept_ns.fetch_add(
                static_cast<u64>((std::chrono::steady_clock::now() - now).count()),
                std::memory_order_relaxed);
        }
        next_read_tick = std::chrono::steady_clock::now() +
                         std::chrono::nanoseconds{std::min(length, MaxChargedReadSize) *
                                                  1'000'000'000 / bytes_per_second};
    }
    g_reads.fetch_add(1, std::memory_order_relaxed);
    g_read_bytes.fetch_add(static_cast<u64>(length), std::memory_order_relaxed);

    // Read the data from the Storage backend
    backend->Read(out_bytes.data(), length, offset);

    R_SUCCEED();
}

Result IStorage::GetSize(Out<u64> out_size) {
    *out_size = backend->GetSize();

    LOG_DEBUG(Service_FS, "called, size={}", *out_size);

    R_SUCCEED();
}

} // namespace Service::FileSystem
