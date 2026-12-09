// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <condition_variable>
#include <cxxabi.h>
#include <deque>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif

#include "common/nx2_mem_census.h"

namespace Common::MemCensus {
namespace {
std::atomic<const void*> guest_base{};
std::atomic<size_t> guest_size{};
std::atomic<u64> event_bytes{};
std::atomic<bool> event_bind{};
} // namespace

void NoteEvent(u64 bytes, bool sparse_bind) noexcept {
    if (!sparse_bind && bytes < (u64{64} << 20)) {
        return;
    }
    if (sparse_bind) {
        event_bind.store(true, std::memory_order_relaxed);
    }
    u64 old = event_bytes.load(std::memory_order_relaxed);
    const u64 value = (std::max<u64>)(bytes, 1);
    while (old < value &&
           !event_bytes.compare_exchange_weak(old, value, std::memory_order_relaxed)) {
    }
}

u64 TakeEvent(bool& sparse_bind) noexcept {
    sparse_bind = event_bind.exchange(false, std::memory_order_relaxed);
    return event_bytes.exchange(0, std::memory_order_relaxed);
}

int Level() noexcept {
    static const int level = [] {
        const char* value = std::getenv("EDEN_NX2_MEMCENSUS");
        return value != nullptr ? std::atoi(value) : 1;
    }();
    return level;
}

u64 LogBytes() noexcept {
    static const u64 bytes = [] {
        const char* value = std::getenv("EDEN_NX2_MEMCENSUS_LOG_MIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : u64{64}) << 20;
    }();
    return bytes;
}

void SetGuestBacking(const void* base, size_t size) noexcept {
    guest_size.store(size, std::memory_order_relaxed);
    guest_base.store(base, std::memory_order_release);
}

u64 PhysFootprint() noexcept {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) ==
        KERN_SUCCESS) {
        return info.phys_footprint;
    }
#endif
    return 0;
}

namespace {
struct PoolRange {
    u32 pool;
    u64 offset;
    u64 size;
};
std::mutex walk_mutex;
std::vector<PoolRange> pools;
std::function<void(const BlockFn&)> free_walker;
const std::atomic<u8>* granule_states{};
size_t granule_count{};
u32 granule_shift{};
u8 granule_dirty{};
} // namespace

void ClearPools() noexcept {
    std::scoped_lock lock{walk_mutex};
    pools.clear();
}

void AddPoolRange(u32 pool, u64 offset, u64 size) noexcept {
    try {
        std::scoped_lock lock{walk_mutex};
        pools.push_back({pool, offset, size});
    } catch (...) {
    }
}

void SetFreeWalker(std::function<void(const BlockFn&)> walker) noexcept {
    std::scoped_lock lock{walk_mutex};
    free_walker = std::move(walker);
}

void SetGranules(const std::atomic<u8>* states, size_t count, u32 shift, u8 dirty_bit) noexcept {
    std::scoped_lock lock{walk_mutex};
    granule_states = states;
    granule_count = count;
    granule_shift = shift;
    granule_dirty = dirty_bit;
}

HostStats ReadHost(bool guest, GuestMap* map) noexcept {
    HostStats stats{};
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) ==
        KERN_SUCCESS) {
        stats.phys_footprint = info.phys_footprint;
        stats.phys_footprint_peak = info.ledger_phys_footprint_peak;
        stats.internal = info.internal;
        stats.compressed = info.compressed;
        stats.graphics_footprint = static_cast<u64>(info.ledger_tag_graphics_footprint);
        stats.graphics_footprint_compressed =
            static_cast<u64>(info.ledger_tag_graphics_footprint_compressed);
    }
    size_t size = sizeof(stats.host_ram);
    sysctlbyname("hw.memsize", &stats.host_ram, &size, nullptr, 0);
    malloc_statistics_t malloc_stats{};
    malloc_zone_statistics(nullptr, &malloc_stats);
    stats.malloc_in_use = malloc_stats.size_in_use;
    const auto* const base = static_cast<const u8*>(guest_base.load(std::memory_order_acquire));
    const size_t total = guest_size.load(std::memory_order_relaxed);
    if (!guest || base == nullptr || total == 0) {
        return stats;
    }
    try {
        GuestMap local;
        GuestMap& gm = map != nullptr ? *map : local;
        gm.base = base;
        gm.size = total;
        gm.page = static_cast<size_t>(getpagesize());
        gm.incore.assign((total + gm.page - 1) / gm.page, 0);
        constexpr size_t Step = size_t{1} << 30;
        for (size_t offset = 0; offset < total; offset += Step) {
            const size_t length = (std::min)(Step, total - offset);
            mincore(const_cast<u8*>(base + offset), length, gm.incore.data() + offset / gm.page);
        }
        std::scoped_lock lock{walk_mutex};
        gm.pools.clear();
        for (const PoolRange& range : pools) {
            gm.pools.push_back({range.pool, range.offset, range.size});
            if (range.pool < NumPools) {
                stats.pool_size[range.pool] += range.size;
            }
        }
        for (size_t i = 0; i < gm.incore.size(); ++i) {
            const char v = gm.incore[i];
            if ((v & MINCORE_INCORE) == 0) {
                continue;
            }
            const bool dirty = (v & (MINCORE_MODIFIED | MINCORE_MODIFIED_OTHER)) != 0;
            stats.guest_resident += gm.page;
            stats.guest_dirty += dirty ? gm.page : 0;
            const u64 offset = u64{i} * gm.page;
            for (const PoolRange& range : pools) {
                if (range.pool < NumPools && offset >= range.offset &&
                    offset - range.offset < range.size) {
                    stats.pool_resident[range.pool] += gm.page;
                    stats.pool_dirty[range.pool] += dirty ? gm.page : 0;
                    break;
                }
            }
        }
        if (free_walker) {
            free_walker([&](u64 offset, u64 length) {
                if (offset >= total) {
                    return;
                }
                length = (std::min<u64>)(length, total - offset);
                stats.free_bytes += length;
                for (u64 at = offset; at < offset + length;) {
                    const u64 next = (std::min<u64>)(
                        offset + length, ((at >> granule_shift) + 1) << granule_shift);
                    const size_t granule = static_cast<size_t>(at >> granule_shift);
                    if (granule_states != nullptr && granule < granule_count &&
                        (granule_states[granule].load(std::memory_order_relaxed) &
                         granule_dirty) != 0) {
                        stats.free_dirty_granules += next - at;
                    }
                    at = next;
                }
                for (u64 at = offset & ~u64{gm.page - 1}; at < offset + length; at += gm.page) {
                    stats.free_resident += gm.Resident(at) ? gm.page : 0;
                }
            });
        }
    } catch (...) {
    }
#else
    (void)guest;
    (void)map;
#endif
    return stats;
}

namespace {
std::mutex tile_mutex;
std::function<Tiles(u64, u64)> tile_query;

struct Worker {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool running = false;
    bool stop = false;
    std::thread thread;
    Worker() {
        thread = std::thread([this] {
            std::unique_lock lock{mutex};
            while (true) {
                cv.wait(lock, [this] { return stop || !jobs.empty(); });
                if (stop) {
                    return;
                }
                auto run = std::move(jobs.front());
                jobs.pop_front();
                running = true;
                lock.unlock();
                try {
                    run();
                } catch (...) {
                }
                lock.lock();
                running = false;
                cv.notify_all();
            }
        });
    }
    ~Worker() {
        {
            std::scoped_lock lock{mutex};
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }
};
Worker& GetWorker() {
    static Worker worker;
    return worker;
}
} // namespace

void SetTileQuery(std::function<Tiles(u64, u64)> query) noexcept {
    std::scoped_lock lock{tile_mutex};
    tile_query = std::move(query);
}

Tiles MappedTiles(u64 gpu_address, u64 size) noexcept {
    std::function<Tiles(u64, u64)> query;
    {
        std::scoped_lock lock{tile_mutex};
        query = tile_query;
    }
    try {
        return query ? query(gpu_address, size) : Tiles{};
    } catch (...) {
        return {};
    }
}

Ranges MappedTileRanges(u64 gpu_address, u64 size) noexcept {
    Ranges ranges;
    try {
        for (const auto& tile : MappedTiles(gpu_address, size)) {
            ranges.emplace_back(tile[0], tile[2]);
        }
    } catch (...) {
    }
    return ranges;
}

bool PostDetail(std::function<void()> job) noexcept {
    try {
        Worker& worker = GetWorker();
        std::scoped_lock lock{worker.mutex};
        if (worker.jobs.size() >= 8) {
            return false;
        }
        worker.jobs.push_back(std::move(job));
        worker.cv.notify_all();
        return true;
    } catch (...) {
        return false;
    }
}

void DrainDetail() noexcept {
    try {
        Worker& worker = GetWorker();
        std::unique_lock lock{worker.mutex};
        worker.cv.wait(lock, [&] { return !worker.running && worker.jobs.empty(); });
    } catch (...) {
    }
}

std::string Backtrace(int skip, int frames) noexcept {
    std::string out;
    try {
        std::array<void*, 32> stack{};
        const int n = backtrace(stack.data(), static_cast<int>(stack.size()));
        for (int i = skip + 1; i < n && i < skip + 1 + frames; ++i) {
            Dl_info info{};
            std::string name = "?";
            u64 offset = 0;
            if (dladdr(stack[i], &info) != 0 && info.dli_sname != nullptr) {
                int status = 0;
                char* demangled = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
                name = status == 0 && demangled != nullptr ? demangled : info.dli_sname;
                std::free(demangled);
                offset = reinterpret_cast<u64>(stack[i]) - reinterpret_cast<u64>(info.dli_saddr);
            }
            if (name.size() > 90) {
                name = name.substr(0, 90);
            }
            for (char& ch : name) {
                if (ch == '"' || ch == '\\') {
                    ch = '\'';
                }
            }
            out += (out.empty() ? "" : " <- ") + name + "+" + std::to_string(offset);
        }
    } catch (...) {
    }
    return out;
}

} // namespace Common::MemCensus
