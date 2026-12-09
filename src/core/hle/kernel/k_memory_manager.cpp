// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/initial_process.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_page_group.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc_results.h"
#include "video_core/nx2_perf_counters.h"

namespace Kernel {

namespace {

constexpr KMemoryManager::Pool GetPoolFromMemoryRegionType(u32 type) {
    if ((type | KMemoryRegionType_DramApplicationPool) == type) {
        return KMemoryManager::Pool::Application;
    } else if ((type | KMemoryRegionType_DramAppletPool) == type) {
        return KMemoryManager::Pool::Applet;
    } else if ((type | KMemoryRegionType_DramSystemPool) == type) {
        return KMemoryManager::Pool::System;
    } else if ((type | KMemoryRegionType_DramSystemNonSecurePool) == type) {
        return KMemoryManager::Pool::SystemNonSecure;
    } else {
        UNREACHABLE_MSG("InvalidMemoryRegionType for conversion to Pool");
    }
}

} // namespace

KMemoryManager::KMemoryManager(Core::System& system)
    : m_system{system}, m_memory_layout{system.Kernel().MemoryLayout()},
      m_pool_locks{
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
      } {}

void KMemoryManager::Initialize(KVirtualAddress management_region, size_t management_region_size) {
    // Memory a previous kernel handed out may still hold its data.
    m_system.DeviceMemory().buffer.ForgetContents();

    // Clear the management region to zero.
    const KVirtualAddress management_region_end = management_region + management_region_size;
    // std::memset(GetVoidPointer(management_region), 0, management_region_size);

    // Reset our manager count.
    m_num_managers = 0;

    // Traverse the virtual memory layout tree, initializing each manager as appropriate.
    while (m_num_managers != MaxManagerCount) {
        // Locate the region that should initialize the current manager.
        KPhysicalAddress region_address = 0;
        size_t region_size = 0;
        Pool region_pool = Pool::Count;
        for (const auto& it : m_system.Kernel().MemoryLayout().GetPhysicalMemoryRegionTree()) {
            // We only care about regions that we need to create managers for.
            if (!it.IsDerivedFrom(KMemoryRegionType_DramUserPool)) {
                continue;
            }

            // We want to initialize the managers in order.
            if (it.GetAttributes() != m_num_managers) {
                continue;
            }

            const KPhysicalAddress cur_start = it.GetAddress();
            const KPhysicalAddress cur_end = it.GetEndAddress();

            // Validate the region.
            ASSERT(cur_end != 0);
            ASSERT(cur_start != 0);
            ASSERT(it.GetSize() > 0);

            // Update the region's extents.
            if (region_address == 0) {
                region_address = cur_start;
                region_size = it.GetSize();
                region_pool = GetPoolFromMemoryRegionType(it.GetType());
            } else {
                ASSERT(cur_start == region_address + region_size);

                // Update the size.
                region_size = cur_end - region_address;
                ASSERT(GetPoolFromMemoryRegionType(it.GetType()) == region_pool);
            }
        }

        // If we didn't find a region, we're done.
        if (region_size == 0) {
            break;
        }

        // Initialize a new manager for the region.
        Impl* manager = std::addressof(m_managers[m_num_managers++]);
        ASSERT(m_num_managers <= m_managers.size());

        const size_t cur_size = manager->Initialize(region_address, region_size, management_region,
                                                    management_region_end, region_pool);
        management_region += cur_size;
        ASSERT(management_region <= management_region_end);

        // Insert the manager into the pool list.
        const auto region_pool_index = static_cast<u32>(region_pool);
        if (m_pool_managers_tail[region_pool_index] == nullptr) {
            m_pool_managers_head[region_pool_index] = manager;
        } else {
            m_pool_managers_tail[region_pool_index]->SetNext(manager);
            manager->SetPrev(m_pool_managers_tail[region_pool_index]);
        }
        m_pool_managers_tail[region_pool_index] = manager;
    }

    // Free each region to its corresponding heap.
    size_t reserved_sizes[MaxManagerCount] = {};
    const KPhysicalAddress ini_start = GetInitialProcessBinaryPhysicalAddress();
    const size_t ini_size = GetInitialProcessBinarySize();
    const KPhysicalAddress ini_end = ini_start + ini_size;
    const KPhysicalAddress ini_last = ini_end - 1;
    for (const auto& it : m_system.Kernel().MemoryLayout().GetPhysicalMemoryRegionTree()) {
        if (it.IsDerivedFrom(KMemoryRegionType_DramUserPool)) {
            // Get the manager for the region.
            auto& manager = m_managers[it.GetAttributes()];

            const KPhysicalAddress cur_start = it.GetAddress();
            const KPhysicalAddress cur_last = it.GetLastAddress();
            const KPhysicalAddress cur_end = it.GetEndAddress();

            if (cur_start <= ini_start && ini_last <= cur_last) {
                // Free memory before the ini to the heap.
                if (cur_start != ini_start) {
                    manager.Free(cur_start, (ini_start - cur_start) / PageSize);
                }

                // Open/reserve the ini memory.
                manager.OpenFirst(ini_start, ini_size / PageSize);
                reserved_sizes[it.GetAttributes()] += ini_size;

                // Free memory after the ini to the heap.
                if (ini_last != cur_last) {
                    ASSERT(cur_end != 0);
                    manager.Free(ini_end, (cur_end - ini_end) / PageSize);
                }
            } else {
                // Ensure there's no partial overlap with the ini image.
                if (cur_start <= ini_last) {
                    ASSERT(cur_last < ini_start);
                } else {
                    // Otherwise, check the region for general validity.
                    ASSERT(cur_end != 0);
                }

                // Free the memory to the heap.
                manager.Free(cur_start, it.GetSize() / PageSize);
            }
        }
    }

    // Update the used size for all managers.
    for (size_t i = 0; i < m_num_managers; ++i) {
        m_managers[i].SetInitialUsedHeapSize(reserved_sizes[i]);
    }

    // Memory census (level 2): each pool's range and a walk over the free blocks, as offsets
    // into the DRAM backing. The walk copies each manager's free blocks under its pool lock (the
    // census worker registers as a host thread for that; the bitmaps change under that lock),
    // then hands them on outside it.
    Common::MemCensus::ClearPools();
    for (size_t i = 0; i < m_num_managers; ++i) {
        const u64 end = GetInteger(m_managers[i].GetEndAddress()) - Core::DramMemoryMap::Base;
        Common::MemCensus::AddPoolRange(static_cast<u32>(m_managers[i].GetPool()),
                                        end - m_managers[i].GetSize(), m_managers[i].GetSize());
    }
    Common::MemCensus::SetFreeWalker([this](const Common::MemCensus::BlockFn& f) {
        thread_local bool registered = false;
        if (!registered) {
            m_system.Kernel().RegisterHostThread();
            registered = true;
        }
        std::vector<std::pair<u64, u64>> blocks;
        for (size_t i = 0; i < m_num_managers; ++i) {
            KScopedLightLock lk(m_pool_locks[static_cast<size_t>(m_managers[i].GetPool())]);
            m_managers[i].ForEachFreeBlock([&](KPhysicalAddress address, size_t size) {
                blocks.emplace_back(GetInteger(address) - Core::DramMemoryMap::Base, size);
            });
        }
        for (const auto& [offset, size] : blocks) {
            f(offset, size);
        }
    });
}

KMemoryManager::~KMemoryManager() {
    Common::MemCensus::SetFreeWalker(nullptr);
    Common::MemCensus::ClearPools();
}

Result KMemoryManager::InitializeOptimizedMemory(u64 process_id, Pool pool) {
    const u32 pool_index = static_cast<u32>(pool);

    // Lock the pool.
    KScopedLightLock lk(m_pool_locks[pool_index]);

    // Check that we don't already have an optimized process.
    R_UNLESS(!m_has_optimized_process[pool_index], ResultBusy);

    // Set the optimized process id.
    m_optimized_process_ids[pool_index] = process_id;
    m_has_optimized_process[pool_index] = true;

    // Clear the management area for the optimized process.
    for (auto* manager = this->GetFirstManager(pool, Direction::FromFront); manager != nullptr;
         manager = this->GetNextManager(manager, Direction::FromFront)) {
        manager->InitializeOptimizedMemory(m_system.Kernel());
    }

    R_SUCCEED();
}

void KMemoryManager::FinalizeOptimizedMemory(u64 process_id, Pool pool) {
    const u32 pool_index = static_cast<u32>(pool);

    // Lock the pool.
    KScopedLightLock lk(m_pool_locks[pool_index]);

    // If the process was optimized, clear it.
    if (m_has_optimized_process[pool_index] && m_optimized_process_ids[pool_index] == process_id) {
        m_has_optimized_process[pool_index] = false;
    }
}

void KMemoryManager::DeferClose(KPhysicalAddress address, size_t num_pages, u64 tick) {
    {
        // The count first: a drain that sees the entry sees it counted.
        std::scoped_lock lk{m_deferred_mutex};
        m_deferred_pages.fetch_add(num_pages, std::memory_order_release);
        if (m_deferred.empty() || tick < m_min_tick.load(std::memory_order_relaxed)) {
            m_min_tick.store(tick, std::memory_order_relaxed);
        }
        m_deferred.push_back({address, num_pages, tick});
    }
    m_held_total_pages.fetch_add(num_pages, std::memory_order_relaxed);
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RetireHeldKib,
                              num_pages * (PageSize >> 10));
}

bool KMemoryManager::TryClose(KPhysicalAddress address, size_t num_pages) {
    // Every pool the range reaches, try-locked in index order; none busy, or nothing is closed.
    PoolArray<bool> needed{};
    for (KPhysicalAddress at = address; at < address + num_pages * PageSize;) {
        auto& manager = this->GetManager(at);
        needed[static_cast<size_t>(manager.GetPool())] = true;
        at += manager.GetPageOffsetToEnd(at) * PageSize;
    }
    size_t locked = 0;
    for (; locked < needed.size(); ++locked) {
        if (needed[locked] && !m_pool_locks[locked].TryLock()) {
            break;
        }
    }
    const bool all = locked == needed.size();
    if (all) {
        this->MarkDirty(address, num_pages);
        while (num_pages) {
            auto& manager = this->GetManager(address);
            const size_t cur_pages = (std::min)(num_pages, manager.GetPageOffsetToEnd(address));
            manager.Close(address, cur_pages);
            num_pages -= cur_pages;
            address += cur_pages * PageSize;
        }
    }
    for (size_t i = 0; i < locked; ++i) {
        if (needed[i]) {
            m_pool_locks[i].Unlock();
        }
    }
    return all;
}

void KMemoryManager::DrainDeferred(bool try_locks) {
    if (m_deferred_pages.load(std::memory_order_acquire) == 0) [[likely]] {
        return;
    }
    // GPU ticks complete in order, so BackingTickDone is monotone in the tick (done(t) implies
    // done(u) for every u <= t): while the oldest held one is not done, none is.
    if (!Common::Nx2Direct::BackingTickDone(m_min_tick.load(std::memory_order_relaxed))) {
        return;
    }
    // From the swap to the last close (an allocation that failed waits for it to end).
    m_draining.fetch_add(1, std::memory_order_acq_rel);
    SCOPE_EXIT {
        m_draining.fetch_sub(1, std::memory_order_acq_rel);
    };
    // Taken out under the leaf mutex; the tick hook and Close run outside it, and the entries
    // still in flight (or, with `try_locks`, over a busy pool) go back.
    std::vector<DeferredClose> entries;
    {
        std::scoped_lock lk{m_deferred_mutex};
        entries.swap(m_deferred);
    }
    const auto done = std::partition(entries.begin(), entries.end(), [](const DeferredClose& e) {
        return !Common::Nx2Direct::BackingTickDone(e.tick);
    });
    // The done suffix in place: closed ones dropped, ones over a busy pool (`try_locks`) kept.
    auto kept = done;
    for (auto it = done; it != entries.end(); ++it) {
        if (try_locks && !this->TryClose(it->address, it->num_pages)) {
            *kept++ = *it; // the next drain
            continue;
        }
        if (!try_locks) {
            this->Close(it->address, it->num_pages);
        }
        m_deferred_pages.fetch_sub(it->num_pages, std::memory_order_release);
        m_released_total_pages.fetch_add(it->num_pages, std::memory_order_relaxed);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RetireReleasedKib,
                                  it->num_pages * (PageSize >> 10));
    }
    entries.erase(kept, entries.end());
    std::scoped_lock lk{m_deferred_mutex};
    if (m_deferred.empty()) {
        m_deferred.swap(entries); // the list gets its capacity back
    } else {
        m_deferred.insert(m_deferred.end(), entries.begin(), entries.end());
    }
    // An empty list leaves m_min_tick stale on purpose: the empty fast path comes first, and
    // the next DeferClose into the empty list sets it.
    if (!m_deferred.empty()) {
        u64 min_tick = ~u64{0};
        for (const DeferredClose& entry : m_deferred) {
            min_tick = (std::min)(min_tick, entry.tick);
        }
        m_min_tick.store(min_tick, std::memory_order_relaxed);
    }
}

bool KMemoryManager::WaitDraining(std::chrono::steady_clock::time_point deadline) {
    while (m_draining.load(std::memory_order_acquire) != 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

void KMemoryManager::ReclaimDeferred() {
    // Drain, wait out drains elsewhere (pages a drain took out are in neither the list nor the
    // free lists until it ends), then drain again: a try-lock drain may have put done entries
    // back over a pool that was busy.
    this->DrainDeferred();
    this->WaitDraining(std::chrono::steady_clock::now() + std::chrono::milliseconds{2});
    this->DrainDeferred();
}

void KMemoryManager::DrainDeferredAtShutdown() {
    // The renderer is gone (its tick hook null: every hold reads done), so all of them close.
    // Drain, wait out drains elsewhere (one shared 1 s deadline), drain what they put back.
    this->DrainDeferred();
    const bool waited =
        this->WaitDraining(std::chrono::steady_clock::now() + std::chrono::seconds{1});
    this->DrainDeferred();
    if (!waited) {
        LOG_CRITICAL(Kernel, "nx2direct: session end: a drain of held pages did not end in 1 s");
    }
    const u64 held = m_held_total_pages.load(std::memory_order_relaxed);
    const u64 released = m_released_total_pages.load(std::memory_order_relaxed);
    if (const u64 left = m_deferred_pages.load(std::memory_order_acquire); left != 0) {
        LOG_CRITICAL(Kernel, "nx2direct: session end: {} pages still held for GPU work ({} KiB "
                             "held, {} KiB released over the session)",
                     left, held * (PageSize >> 10), released * (PageSize >> 10));
    } else if (held != 0) {
        LOG_INFO(Kernel, "nx2direct: session end: {} KiB held for GPU work over the session, all "
                         "released",
                 held * (PageSize >> 10));
    }
}

void KMemoryManager::NoteAllocationFailure() {
    if (const u64 held = m_deferred_pages.load(std::memory_order_acquire); held != 0) {
        static std::atomic<bool> logged{};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            LOG_CRITICAL(Kernel, "nx2direct: an allocation failed while {} pages are held for GPU "
                                 "work in flight",
                         held);
        }
    }
}

KPhysicalAddress KMemoryManager::AllocateAndOpenContinuous(size_t num_pages, size_t align_pages,
                                                           u32 option) {
    this->DrainDeferred(); // pages held for GPU work that completed return first
    KPhysicalAddress result = this->AllocateAndOpenContinuousOnce(num_pages, align_pages, option);
    if (result == 0 && num_pages != 0) {
        // Always once more: a drain elsewhere may just have freed what this needs.
        this->ReclaimDeferred();
        result = this->AllocateAndOpenContinuousOnce(num_pages, align_pages, option);
    }
    if (result == 0 && num_pages != 0) {
        this->NoteAllocationFailure();
    }
    return result;
}

KPhysicalAddress KMemoryManager::AllocateAndOpenContinuousOnce(size_t num_pages,
                                                               size_t align_pages, u32 option) {
    // Early return if we're allocating no pages.
    if (num_pages == 0) {
        return 0;
    }

    // Lock the pool that we're allocating from.
    const auto [pool, dir] = DecodeOption(option);
    KScopedLightLock lk(m_pool_locks[static_cast<std::size_t>(pool)]);

    // Choose a heap based on our page size request.
    const s32 heap_index = KPageHeap::GetAlignedBlockIndex(num_pages, align_pages);

    // Loop, trying to iterate from each block.
    Impl* chosen_manager = nullptr;
    KPhysicalAddress allocated_block = 0;
    for (chosen_manager = this->GetFirstManager(pool, dir); chosen_manager != nullptr;
         chosen_manager = this->GetNextManager(chosen_manager, dir)) {
        allocated_block = chosen_manager->AllocateAligned(heap_index, num_pages, align_pages);
        if (allocated_block != 0) {
            break;
        }
    }

    // If we failed to allocate, quit now.
    if (allocated_block == 0) {
        return 0;
    }

    // Maintain the optimized memory bitmap, if we should.
    if (m_has_optimized_process[static_cast<size_t>(pool)]) {
        chosen_manager->TrackUnoptimizedAllocation(m_system.Kernel(), allocated_block, num_pages);
    }

    // Open the first reference to the pages.
    chosen_manager->OpenFirst(allocated_block, num_pages);
    this->MarkUsed(allocated_block, num_pages);

    return allocated_block;
}

void KMemoryManager::MarkUsed(KPhysicalAddress address, size_t num_pages) {
    m_system.DeviceMemory().buffer.MarkUsed(GetInteger(address) - Core::DramMemoryMap::Base,
                                            num_pages * PageSize);
}

void KMemoryManager::MarkDirty(KPhysicalAddress address, size_t num_pages) {
    m_system.DeviceMemory().buffer.MarkDirty(GetInteger(address) - Core::DramMemoryMap::Base,
                                             num_pages * PageSize);
}

Result KMemoryManager::AllocatePageGroupImpl(KPageGroup* out, size_t num_pages, Pool pool,
                                             Direction dir, bool unoptimized, bool random) {
    // Choose a heap based on our page size request.
    const s32 heap_index = KPageHeap::GetBlockIndex(num_pages);
    R_UNLESS(0 <= heap_index, ResultOutOfMemory);

    // Ensure that we don't leave anything un-freed.
    ON_RESULT_FAILURE {
        for (const auto& it : *out) {
            auto& manager = this->GetManager(it.GetAddress());
            const size_t node_num_pages = std::min<u64>(
                it.GetNumPages(), (manager.GetEndAddress() - it.GetAddress()) / PageSize);
            manager.Free(it.GetAddress(), node_num_pages);
        }
        out->Finalize();
    };

    // Keep allocating until we've allocated all our pages.
    for (s32 index = heap_index; index >= 0 && num_pages > 0; index--) {
        const size_t pages_per_alloc = KPageHeap::GetBlockNumPages(index);
        for (Impl* cur_manager = this->GetFirstManager(pool, dir); cur_manager != nullptr;
             cur_manager = this->GetNextManager(cur_manager, dir)) {
            while (num_pages >= pages_per_alloc) {
                // Allocate a block.
                KPhysicalAddress allocated_block = cur_manager->AllocateBlock(index, random);
                if (allocated_block == 0) {
                    break;
                }

                // Ensure we don't leak the block if we fail.
                ON_RESULT_FAILURE_2 {
                    cur_manager->Free(allocated_block, pages_per_alloc);
                };

                // Add the block to our group.
                R_TRY(out->AddBlock(allocated_block, pages_per_alloc));

                // Maintain the optimized memory bitmap, if we should.
                if (unoptimized) {
                    cur_manager->TrackUnoptimizedAllocation(m_system.Kernel(), allocated_block,
                                                            pages_per_alloc);
                }

                num_pages -= pages_per_alloc;
            }
        }
    }

    // Only succeed if we allocated as many pages as we wanted.
    R_UNLESS(num_pages == 0, ResultOutOfMemory);

    for (const auto& block : *out) {
        this->MarkUsed(block.GetAddress(), block.GetNumPages());
    }

    // We succeeded!
    R_SUCCEED();
}

Result KMemoryManager::AllocateAndOpen(KPageGroup* out, size_t num_pages, u32 option, bool random) {
    this->DrainDeferred(); // pages held for GPU work that completed return first
    Result result = this->AllocateAndOpenOnce(out, num_pages, option, random);
    if (result.IsError()) {
        this->ReclaimDeferred(); // always once more, as AllocateAndOpenContinuous
        result = this->AllocateAndOpenOnce(out, num_pages, option, random);
    }
    if (result.IsError()) {
        this->NoteAllocationFailure();
    }
    R_RETURN(result);
}

Result KMemoryManager::AllocateAndOpenOnce(KPageGroup* out, size_t num_pages, u32 option,
                                           bool random) {
    ASSERT(out != nullptr);
    ASSERT(out->GetNumPages() == 0);

    // Early return if we're allocating no pages.
    R_SUCCEED_IF(num_pages == 0);

    // Lock the pool that we're allocating from.
    const auto [pool, dir] = DecodeOption(option);
    KScopedLightLock lk(m_pool_locks[static_cast<size_t>(pool)]);

    // Allocate the page group.
    R_TRY(this->AllocatePageGroupImpl(out, num_pages, pool, dir,
                                      m_has_optimized_process[static_cast<size_t>(pool)], random));

    // Open the first reference to the pages.
    for (const auto& block : *out) {
        KPhysicalAddress cur_address = block.GetAddress();
        size_t remaining_pages = block.GetNumPages();
        while (remaining_pages > 0) {
            // Get the manager for the current address.
            auto& manager = this->GetManager(cur_address);

            // Process part or all of the block.
            const size_t cur_pages =
                (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
            manager.OpenFirst(cur_address, cur_pages);

            // Advance.
            cur_address += cur_pages * PageSize;
            remaining_pages -= cur_pages;
        }
    }

    R_SUCCEED();
}

Result KMemoryManager::AllocateForProcess(KPageGroup* out, size_t num_pages, u32 option,
                                          u64 process_id, u8 fill_pattern) {
    this->DrainDeferred(); // pages held for GPU work that completed return first
    Result result = this->AllocateForProcessOnce(out, num_pages, option, process_id, fill_pattern);
    if (result.IsError()) {
        this->ReclaimDeferred(); // always once more, as AllocateAndOpenContinuous
        result = this->AllocateForProcessOnce(out, num_pages, option, process_id, fill_pattern);
    }
    if (result.IsError()) {
        this->NoteAllocationFailure();
    }
    R_RETURN(result);
}

Result KMemoryManager::AllocateForProcessOnce(KPageGroup* out, size_t num_pages, u32 option,
                                              u64 process_id, u8 fill_pattern) {
    ASSERT(out != nullptr);
    ASSERT(out->GetNumPages() == 0);

    // Decode the option.
    const auto [pool, dir] = DecodeOption(option);

    // Allocate the memory.
    bool optimized;
    {
        // Lock the pool that we're allocating from.
        KScopedLightLock lk(m_pool_locks[static_cast<size_t>(pool)]);

        // Check if we have an optimized process.
        const bool has_optimized = m_has_optimized_process[static_cast<size_t>(pool)];
        const bool is_optimized = m_optimized_process_ids[static_cast<size_t>(pool)] == process_id;

        // Allocate the page group.
        R_TRY(this->AllocatePageGroupImpl(out, num_pages, pool, dir, has_optimized && !is_optimized,
                                          false));

        // Set whether we should optimize.
        optimized = has_optimized && is_optimized;
    }

    // Perform optimized memory tracking, if we should.
    if (optimized) {
        // Iterate over the allocated blocks.
        for (const auto& block : *out) {
            // Get the block extents.
            const KPhysicalAddress block_address = block.GetAddress();
            const size_t block_pages = block.GetNumPages();

            // If it has no pages, we don't need to do anything.
            if (block_pages == 0) {
                continue;
            }

            // Fill all the pages that we need to fill.
            bool any_new = false;
            {
                KPhysicalAddress cur_address = block_address;
                size_t remaining_pages = block_pages;
                while (remaining_pages > 0) {
                    // Get the manager for the current address.
                    auto& manager = this->GetManager(cur_address);

                    // Process part or all of the block.
                    const size_t cur_pages =
                        (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
                    any_new = manager.ProcessOptimizedAllocation(m_system.Kernel(), cur_address,
                                                                 cur_pages, fill_pattern);

                    // Advance.
                    cur_address += cur_pages * PageSize;
                    remaining_pages -= cur_pages;
                }
            }

            // If there are new pages, update tracking for the allocation.
            if (any_new) {
                // Update tracking for the allocation.
                KPhysicalAddress cur_address = block_address;
                size_t remaining_pages = block_pages;
                while (remaining_pages > 0) {
                    // Get the manager for the current address.
                    auto& manager = this->GetManager(cur_address);

                    // Lock the pool for the manager.
                    KScopedLightLock lk(m_pool_locks[static_cast<size_t>(manager.GetPool())]);

                    // Track some or all of the current pages.
                    const size_t cur_pages =
                        (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
                    manager.TrackOptimizedAllocation(m_system.Kernel(), cur_address, cur_pages);

                    // Advance.
                    cur_address += cur_pages * PageSize;
                    remaining_pages -= cur_pages;
                }
            }
        }
    } else {
        // Set all the allocated memory.
        for (const auto& block : *out) {
            m_system.DeviceMemory().buffer.ClearBackingRegion(GetInteger(block.GetAddress()) -
                                                                  Core::DramMemoryMap::Base,
                                                              block.GetSize(), fill_pattern);
        }
    }

    R_SUCCEED();
}

size_t KMemoryManager::Impl::Initialize(KPhysicalAddress address, size_t size,
                                        KVirtualAddress management, KVirtualAddress management_end,
                                        Pool p) {
    // Calculate management sizes.
    const size_t ref_count_size = (size / PageSize) * sizeof(u16);
    const size_t optimize_map_size = CalculateOptimizedProcessOverheadSize(size);
    const size_t manager_size = Common::AlignUp(optimize_map_size + ref_count_size, PageSize);
    const size_t page_heap_size = KPageHeap::CalculateManagementOverheadSize(size);
    const size_t total_management_size = manager_size + page_heap_size;
    ASSERT(manager_size <= total_management_size);
    ASSERT(management + total_management_size <= management_end);
    ASSERT(Common::IsAligned(total_management_size, PageSize));

    // Setup region.
    m_pool = p;
    m_management_region = management;
    m_page_reference_counts.resize(
        Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize() / PageSize);
    ASSERT(Common::IsAligned(GetInteger(m_management_region), PageSize));

    // Initialize the manager's KPageHeap.
    m_heap.Initialize(address, size, management + manager_size, page_heap_size);

    return total_management_size;
}

void KMemoryManager::Impl::InitializeOptimizedMemory(KernelCore& kernel) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    kernel.System().DeviceMemory().buffer.MarkUsed(
        GetInteger(optimize_pa) - Core::DramMemoryMap::Base,
        CalculateOptimizedProcessOverheadSize(m_heap.GetSize()));
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    std::memset(optimize_map, 0, CalculateOptimizedProcessOverheadSize(m_heap.GetSize()));
}

void KMemoryManager::Impl::TrackUnoptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                      size_t num_pages) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    // Get the range we're tracking.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Track.
    while (offset <= last) {
        // Mark the page as not being optimized-allocated.
        optimize_map[offset / Common::BitSize<u64>()] &=
            ~(u64(1) << (offset % Common::BitSize<u64>()));

        offset++;
    }
}

void KMemoryManager::Impl::TrackOptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                    size_t num_pages) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    // Get the range we're tracking.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Track.
    while (offset <= last) {
        // Mark the page as being optimized-allocated.
        optimize_map[offset / Common::BitSize<u64>()] |=
            (u64(1) << (offset % Common::BitSize<u64>()));

        offset++;
    }
}

bool KMemoryManager::Impl::ProcessOptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                      size_t num_pages, u8 fill_pattern) {
    auto& device_memory = kernel.System().DeviceMemory();
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = device_memory.GetPointer<u64>(optimize_pa);

    // We want to return whether any pages were newly allocated.
    bool any_new = false;

    // Get the range we're processing.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Process.
    while (offset <= last) {
        // Check if the page has been optimized-allocated before.
        if ((optimize_map[offset / Common::BitSize<u64>()] &
             (u64(1) << (offset % Common::BitSize<u64>()))) == 0) {
            // If not, it's new.
            any_new = true;

            // Fill the page (a zero fill skips pages that are still zero).
            device_memory.buffer.ClearBackingRegion(
                GetInteger(m_heap.GetAddress()) + offset * PageSize - Core::DramMemoryMap::Base,
                PageSize, fill_pattern);
        }

        offset++;
    }

    // Return the number of pages we processed.
    return any_new;
}

size_t KMemoryManager::Impl::CalculateManagementOverheadSize(size_t region_size) {
    const size_t ref_count_size = (region_size / PageSize) * sizeof(u16);
    const size_t optimize_map_size =
        (Common::AlignUp((region_size / PageSize), Common::BitSize<u64>()) /
         Common::BitSize<u64>()) *
        sizeof(u64);
    const size_t manager_meta_size = Common::AlignUp(optimize_map_size + ref_count_size, PageSize);
    const size_t page_heap_size = KPageHeap::CalculateManagementOverheadSize(region_size);
    return manager_meta_size + page_heap_size;
}

} // namespace Kernel
