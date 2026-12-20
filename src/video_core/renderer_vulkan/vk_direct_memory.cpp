// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <string_view>
#include <thread>

#include <sys/mman.h>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging.h"
#include "common/nx2_mem_census.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_direct_memory.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

namespace Perf = VideoCommon::Nx2Perf;
namespace Direct = VideoCommon::Nx2Direct;

constexpr u64 KEY_UNIT_BITS = 14; ///< Window keys count 16 KiB
constexpr u64 PAGE_BITS = 12;
constexpr u64 PAGE_SIZE = u64{1} << PAGE_BITS;
constexpr u64 BLOCK_PAGES = 16;    ///< 64 KiB
constexpr u64 GRANULE_PAGES = 512; ///< 2 MiB
static_assert(PAGE_SIZE == Direct::Pages::PAGE_SIZE);

/// Zeroed anonymous memory, committed where touched.
void* MapZeroed(u64 bytes) {
    void* const memory =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return memory == MAP_FAILED ? nullptr : memory;
}

} // Anonymous namespace

DirectMemory::TickTree::~TickTree() {
    if (memory != nullptr) {
        munmap(memory, memory_bytes);
    }
}

bool DirectMemory::TickTree::Init(u64 pages_, bool exact_spans) {
    pages = pages_;
    exact = exact_spans;
    const u64 blocks = (pages + BLOCK_PAGES - 1) / BLOCK_PAGES;
    const u64 granules = (pages + GRANULE_PAGES - 1) / GRANULE_PAGES;
    memory_bytes = (pages + 2 * blocks + 2 * granules) * sizeof(u64);
    memory = MapZeroed(memory_bytes);
    if (memory == nullptr) {
        return false;
    }
    page = static_cast<u64*>(memory);
    block = page + pages;
    block_max = block + blocks;
    granule = block_max + blocks;
    granule_max = granule + granules;
    return true;
}

u64 DirectMemory::TickTree::Point(u64 p) const noexcept {
    if (p >= pages) {
        return 0;
    }
    return (std::max)({Load(page, p) >> TICK_SHIFT, Load(block, p / BLOCK_PAGES),
                       Load(granule, p / GRANULE_PAGES)});
}

template <class Done>
void DirectMemory::TickTree::StampPage(u64 p, u64 lo, u64 hi, u64 tick, const Done& done) {
    std::atomic_ref<u64> entry(page[p]);
    const u64 old = entry.load(std::memory_order_relaxed);
    const u64 old_tick = old >> TICK_SHIFT;
    const u64 old_lo = (old >> 12) & 0xfff;
    const u64 old_hi = (old & 0xfff) + 1;
    u64 value = tick << TICK_SHIFT | lo << 12 | (hi - 1);
    const bool old_pending = old_tick != 0 && !done(old_tick);
    if (!old_pending || (lo <= old_lo && old_hi <= hi)) {
        // Nothing older pending, or the new span covers it (a later write overrides).
        if ((old & SPAN_LIST) != 0) {
            std::scoped_lock lock{overflow_mutex};
            overflow.erase(p);
        }
    } else if (!exact) {
        value = tick << TICK_SHIFT | (std::min)(lo, old_lo) << 12 | ((std::max)(hi, old_hi) - 1);
    } else {
        // Both stay exact: the older span keeps its own tick.
        std::scoped_lock lock{overflow_mutex};
        auto& spans = overflow[p];
        if ((old & SPAN_LIST) == 0 || spans.empty()) {
            spans.assign(1, Span{static_cast<u16>(old_lo), static_cast<u16>(old_hi), old_tick});
        }
        std::erase_if(spans, [&](const Span& span) {
            return done(span.tick) || (lo <= span.lo && span.hi <= hi);
        });
        // Spans of this tick that overlap or touch the new one join it (exact: one tick).
        for (auto it = spans.begin(); it != spans.end();) {
            if (it->tick == tick && it->lo <= hi && lo <= it->hi) {
                lo = (std::min<u64>)(lo, it->lo);
                hi = (std::max<u64>)(hi, it->hi);
                it = spans.erase(it);
            } else {
                ++it;
            }
        }
        spans.push_back(Span{static_cast<u16>(lo), static_cast<u16>(hi), tick});
        if (spans.size() == 1) {
            overflow.erase(p);
            value = tick << TICK_SHIFT | lo << 12 | (hi - 1); // the merged span
        } else {
            u64 hull_lo = lo;
            u64 hull_hi = hi;
            for (const Span& span : spans) {
                hull_lo = (std::min<u64>)(hull_lo, span.lo);
                hull_hi = (std::max<u64>)(hull_hi, span.hi);
            }
            value = tick << TICK_SHIFT | SPAN_LIST | hull_lo << 12 | (hull_hi - 1);
        }
    }
    entry.store(value, std::memory_order_release);
    Raise(block_max, p / BLOCK_PAGES, tick);
    Raise(granule_max, p / GRANULE_PAGES, tick);
}

template <class Done>
void DirectMemory::TickTree::PruneSpans(const Done& done) {
    std::scoped_lock lock{overflow_mutex};
    std::erase_if(overflow, [&](const auto& entry) {
        return std::ranges::all_of(entry.second, [&](const Span& span) { return done(span.tick); });
    });
}

template <class Done, class Fn>
void DirectMemory::TickTree::PageSpans(u64 p, u64 entry, const Done& done, const Fn& fn) const {
    const u64 tick = entry >> TICK_SHIFT;
    if (tick == 0 || done(tick)) {
        return;
    }
    if ((entry & SPAN_LIST) != 0) {
        std::scoped_lock lock{overflow_mutex};
        if (const auto it = overflow.find(p); it != overflow.end()) {
            for (const Span& span : it->second) {
                if (!done(span.tick)) {
                    fn(u64{span.lo}, u64{span.hi}, span.tick);
                }
            }
            return;
        }
    }
    // One span, or the hull (conservative) when the exact ones are not there (a race).
    fn((entry >> 12) & 0xfff, (entry & 0xfff) + 1, tick);
}

template <class Done>
void DirectMemory::TickTree::Stamp(u64 begin, u64 end, u64 tick, const Done& done) {
    end = (std::min)(end, pages << PAGE_BITS);
    if (begin >= end) {
        return;
    }
    const u64 first_full = (begin + PAGE_SIZE - 1) >> PAGE_BITS;
    const u64 end_full = end >> PAGE_BITS;
    if (first_full > end_full) {
        // Inside one page.
        StampPage(begin >> PAGE_BITS, begin & (PAGE_SIZE - 1), ((end - 1) & (PAGE_SIZE - 1)) + 1,
                  tick, done);
        return;
    }
    if ((begin & (PAGE_SIZE - 1)) != 0) {
        StampPage(begin >> PAGE_BITS, begin & (PAGE_SIZE - 1), PAGE_SIZE, tick, done);
    }
    for (u64 p = first_full; p < end_full;) {
        if (p % GRANULE_PAGES == 0 && p + GRANULE_PAGES <= end_full) {
            Raise(granule, p / GRANULE_PAGES, tick);
            Raise(granule_max, p / GRANULE_PAGES, tick);
            p += GRANULE_PAGES;
        } else if (p % BLOCK_PAGES == 0 && p + BLOCK_PAGES <= end_full) {
            Raise(block, p / BLOCK_PAGES, tick);
            Raise(block_max, p / BLOCK_PAGES, tick);
            Raise(granule_max, p / GRANULE_PAGES, tick);
            p += BLOCK_PAGES;
        } else {
            StampPage(p, 0, PAGE_SIZE, tick, done);
            ++p;
        }
    }
    if ((end & (PAGE_SIZE - 1)) != 0) {
        StampPage(end >> PAGE_BITS, 0, end & (PAGE_SIZE - 1), tick, done);
    }
}

template <class Done, class Fn>
void DirectMemory::TickTree::ForEachPending(u64 begin, u64 end, const Done& done,
                                            const Fn& fn) const {
    end = (std::min)(end, pages << PAGE_BITS);
    if (begin >= end) {
        return;
    }
    const auto clip = [&](u64 from, u64 to) {
        from = (std::max)(from, begin);
        to = (std::min)(to, end);
        if (from < to) {
            fn(from, to);
        }
    };
    const u64 first = begin >> PAGE_BITS;
    const u64 last = (end - 1) >> PAGE_BITS;
    std::vector<std::pair<u64, u64>> spans;
    for (u64 g = first / GRANULE_PAGES; g <= last / GRANULE_PAGES; ++g) {
        const u64 g_max = Load(granule_max, g);
        if (g_max == 0 || done(g_max)) {
            continue;
        }
        const u64 g_first = g * GRANULE_PAGES;
        if (const u64 cover = Load(granule, g); cover != 0 && !done(cover)) {
            clip(g_first << PAGE_BITS, (g_first + GRANULE_PAGES) << PAGE_BITS);
            continue;
        }
        const u64 b_end = (std::min)(last, g_first + GRANULE_PAGES - 1) / BLOCK_PAGES;
        for (u64 b = (std::max)(first, g_first) / BLOCK_PAGES; b <= b_end; ++b) {
            const u64 b_max = Load(block_max, b);
            if (b_max == 0 || done(b_max)) {
                continue;
            }
            const u64 b_first = b * BLOCK_PAGES;
            if (const u64 cover = Load(block, b); cover != 0 && !done(cover)) {
                clip(b_first << PAGE_BITS, (b_first + BLOCK_PAGES) << PAGE_BITS);
                continue;
            }
            const u64 p_end = (std::min)(last, b_first + BLOCK_PAGES - 1);
            for (u64 p = (std::max)(first, b_first); p <= p_end; ++p) {
                spans.clear();
                PageSpans(p, Load(page, p), done,
                          [&](u64 lo, u64 hi, u64) { spans.emplace_back(lo, hi); });
                std::ranges::sort(spans);
                for (const auto& [lo, hi] : spans) {
                    clip((p << PAGE_BITS) + lo, (p << PAGE_BITS) + hi);
                }
            }
        }
    }
}

bool DirectMemory::TickTree::Covers(u64 begin, u64 end, u64 tick) const {
    if (begin >= end || end > (pages << PAGE_BITS) || tick == 0) {
        return false;
    }
    const auto older = [tick](u64 t) { return t < tick; };
    const u64 first = begin >> PAGE_BITS;
    const u64 last = (end - 1) >> PAGE_BITS;
    for (u64 p = first; p <= last;) {
        const u64 g = p / GRANULE_PAGES;
        if (Load(granule_max, g) < tick) {
            return false;
        }
        if (Load(granule, g) >= tick) {
            p = (g + 1) * GRANULE_PAGES;
            continue;
        }
        // Not under a granule cover: a block cover or page stamps of the tick raise block_max.
        const u64 b = p / BLOCK_PAGES;
        if (Load(block_max, b) < tick) {
            return false;
        }
        if (Load(block, b) >= tick) {
            p = (b + 1) * BLOCK_PAGES;
            continue;
        }
        const u64 entry = Load(page, p);
        if ((entry >> TICK_SHIFT) < tick) {
            return false;
        }
        // Spans of one tick that overlap or touch are joined (exact spans): one must hold it.
        const u64 lo = p == first ? (begin & (PAGE_SIZE - 1)) : 0;
        const u64 hi = p == last ? ((end - 1) & (PAGE_SIZE - 1)) + 1 : PAGE_SIZE;
        bool covered = false;
        PageSpans(p, entry, older, [&](u64 span_lo, u64 span_hi, u64) {
            covered = covered || (span_lo <= lo && hi <= span_hi);
        });
        if (!covered) {
            return false;
        }
        ++p;
    }
    return true;
}

template <class Done>
u64 DirectMemory::TickTree::Pending(u64 begin, u64 end, const Done& done) const {
    end = (std::min)(end, pages << PAGE_BITS);
    if (begin >= end) {
        return 0;
    }
    u64 result = 0;
    const auto take = [&](u64 tick) {
        if (tick > result && !done(tick)) {
            result = tick;
        }
    };
    const u64 first = begin >> PAGE_BITS;
    const u64 last = (end - 1) >> PAGE_BITS;
    for (u64 g = first / GRANULE_PAGES; g <= last / GRANULE_PAGES; ++g) {
        // Ticks complete in order: a done max means every stamp below it is done.
        const u64 g_max = Load(granule_max, g);
        if (g_max <= result || done(g_max)) {
            continue;
        }
        const u64 g_first = g * GRANULE_PAGES;
        if (begin <= (g_first << PAGE_BITS) &&
            ((g_first + GRANULE_PAGES) << PAGE_BITS) <= end) {
            result = g_max; // every stamp in it overlaps
            continue;
        }
        take(Load(granule, g));
        const u64 b_end = (std::min)(last, g_first + GRANULE_PAGES - 1) / BLOCK_PAGES;
        for (u64 b = (std::max)(first, g_first) / BLOCK_PAGES; b <= b_end; ++b) {
            const u64 b_max = Load(block_max, b);
            if (b_max <= result || done(b_max)) {
                continue;
            }
            const u64 b_first = b * BLOCK_PAGES;
            if (begin <= (b_first << PAGE_BITS) &&
                ((b_first + BLOCK_PAGES) << PAGE_BITS) <= end) {
                result = b_max;
                continue;
            }
            take(Load(block, b));
            const u64 p_end = (std::min)(last, b_first + BLOCK_PAGES - 1);
            for (u64 p = (std::max)(first, b_first); p <= p_end; ++p) {
                const u64 entry = Load(page, p);
                if ((entry >> TICK_SHIFT) <= result) {
                    continue;
                }
                const u64 read_lo = p == first ? (begin & (PAGE_SIZE - 1)) : 0;
                const u64 read_hi = p == last ? ((end - 1) & (PAGE_SIZE - 1)) + 1 : PAGE_SIZE;
                PageSpans(p, entry, done, [&](u64 lo, u64 hi, u64 tick) {
                    if (lo < read_hi && read_lo < hi && tick > result) {
                        result = tick;
                    }
                });
            }
        }
    }
    return result;
}


DirectMemory::DirectMemory(const Device& device_, Scheduler& scheduler_)
    : device{device_}, scheduler{scheduler_} {}

DirectMemory::~DirectMemory() {
    if (instance == this) {
        // The backing hooks first, and no call into them still running (g_backing_users).
        Common::Nx2Direct::g_backing_changed.store(nullptr, std::memory_order_seq_cst);
        Common::Nx2Direct::g_backing_tick_done.store(nullptr, std::memory_order_seq_cst);
        while (Common::Nx2Direct::g_backing_users.load(std::memory_order_seq_cst) != 0) {
            std::this_thread::yield();
        }
    }
    if (releaser.joinable()) {
        releaser.request_stop();
        {
            std::scoped_lock lock{queue_mutex};
        }
        release_cv.notify_all();
        releaser.join();
    }
    if (instance == this) {
        Common::Nx2Direct::g_lease_wait = nullptr;
        Common::Nx2Direct::g_lease_lost = nullptr;
        Common::Nx2Direct::g_host_access_begin = nullptr;
        Common::Nx2Direct::g_host_access_end = nullptr;
        Common::Nx2Direct::g_device_write_begin = nullptr;
        Common::Nx2Direct::g_try_inline_write = nullptr;
        Common::Nx2Direct::g_owned_any.store(false, std::memory_order_relaxed);
        Common::Nx2Direct::g_pending_writes.store(false, std::memory_order_relaxed);
        Common::Nx2Direct::g_wait_gpu_writes = nullptr;
        Common::Nx2Direct::g_write_pending = nullptr;
        instance = nullptr;
        std::scoped_lock lock{owned_mutex};
        ProcessReleases(true);
    }
    if (page_memory != nullptr) {
        munmap(page_memory, page_memory_bytes);
    }
    if (disarm_memory != nullptr) {
        munmap(disarm_memory, disarm_memory_bytes);
    }
    for (auto& [key, window] : windows) {
        DestroyWindow(*window);
    }
    for (auto& window : retired) {
        DestroyWindow(*window);
    }
}

void DirectMemory::Init(Tegra::MaxwellDeviceMemoryManager& device_memory_) {
    device_memory = &device_memory_;
    if (!Direct::Enabled()) {
        return;
    }
    // A session starts with no direct or demoted page: the bits are process statics and the
    // last session's would carry over to this one's device addresses.
    Direct::Pages::Reset();
    if (!device.IsExtExternalMemoryHostSupported()) {
        LOG_CRITICAL(Render_Vulkan,
                     "nx2direct: VK_EXT_external_memory_host is missing: no direct bindings");
        return;
    }
    const auto& dld = device.GetDispatchLoader();
    get_host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        dld.vkGetDeviceProcAddr(*device.GetLogical(), "vkGetMemoryHostPointerPropertiesEXT"));
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
        .pNext = nullptr,
        .minImportedHostPointerAlignment = 0,
    };
    VkPhysicalDeviceMaintenance4Properties maintenance4{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
        .pNext = &host_properties,
        .maxBufferSize = 0,
    };
    VkPhysicalDeviceProperties2 properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &maintenance4,
        .properties = {},
    };
    device.GetPhysical().GetProperties2(properties);
    backing = device_memory->PhysicalBase();
    backing_size = device_memory->PhysicalSize();
    nolease_every = Common::Nx2Direct::Test().nolease_every;
    nolease_all_every = Common::Nx2Direct::Test().nolease_all_every;
    nolease_bind_every = Common::Nx2Direct::Test().nolease_bind_every;
    test_refusals = nolease_all_every != 0 || nolease_bind_every != 0;
    if (const char* audit = std::getenv("EDEN_NX2_DIRECT_AUDIT")) {
        audit_every = std::strtoull(audit, nullptr, 0);
        if (audit_every != 0) {
            LOG_INFO(Render_Vulkan, "nx2direct: owner audit every {} frames", audit_every);
        }
    }
    window_size = Direct::Get().window_size;
    max_live = Direct::Get().max_live_bytes;
    host_alignment = (std::max<u64>)(host_properties.minImportedHostPointerAlignment, 16384);
    max_buffer_size = maintenance4.maxBufferSize != 0 ? maintenance4.maxBufferSize : (u64{1} << 30);
    if (backing == nullptr || backing_size == 0 || get_host_pointer_properties == nullptr ||
        reinterpret_cast<uintptr_t>(backing) % host_alignment != 0 ||
        window_size % host_alignment != 0) {
        LOG_CRITICAL(Render_Vulkan,
                     "nx2direct: unusable backing {} size {:#x} alignment {:#x} window {:#x}: no "
                     "direct bindings",
                     fmt::ptr(backing), backing_size, host_alignment, window_size);
        return;
    }
    if (!pend.Init(u64{1} << (Direct::Pages::ADDRESS_BITS - PAGE_BITS), true)) {
        LOG_CRITICAL(Render_Vulkan, "nx2direct: no memory for the pending-write table: no direct "
                                    "bindings");
        return;
    }
    backing_pages = backing_size >> PAGE_BITS;
    const u64 granules = (backing_pages + GRANULE_PAGES - 1) / GRANULE_PAGES;
    const u64 blocks = (backing_pages + BLOCK_PAGES - 1) / BLOCK_PAGES;
    page_memory_bytes = backing_pages * (2 * sizeof(u64) + sizeof(u32) + sizeof(u8));
    page_memory = MapZeroed(page_memory_bytes);
    disarm_memory_bytes = 2 * (granules + blocks) * sizeof(std::atomic<u64>);
    disarm_memory = MapZeroed(disarm_memory_bytes);
    if (page_memory == nullptr || disarm_memory == nullptr || !wt.Init(backing_pages, false) ||
        !rt.Init(backing_pages, false) || !xt.Init(backing_pages, false)) {
        LOG_CRITICAL(Render_Vulkan, "nx2direct: no memory for the ownership tables: no direct "
                                    "bindings");
        return;
    }
    owned_since = static_cast<u64*>(page_memory);
    g_done = owned_since + backing_pages;
    page_da = reinterpret_cast<u32*>(g_done + backing_pages);
    page_flags = reinterpret_cast<u8*>(page_da + backing_pages);
    granule_owned = std::make_unique<std::atomic<u16>[]>(granules);
    granule_count = granules;
    disarm1_granule = static_cast<std::atomic<u64>*>(disarm_memory);
    disarm2_granule = disarm1_granule + granules;
    disarm1_block = disarm2_granule + granules;
    disarm2_block = disarm1_block + blocks;
    available = true;
    instance = this;
    Common::Nx2Direct::g_wait_gpu_writes = &DirectMemory::ReadHook;
    Common::Nx2Direct::g_write_pending = [](u64 addr, u64 size) {
        DirectMemory* const self = instance;
        return self != nullptr && self->WritePending(addr, size);
    };
    Common::Nx2Direct::g_try_inline_write = [](const u8* host, std::unique_lock<std::mutex>& owner) {
        DirectMemory* const self = instance;
        if (!self || host < self->backing || host >= self->backing + self->backing_size) return false;
        // The sole recorder cannot stamp during its own store. CheckStamper's
        // exceptional non-recorder path stamps under owned_mutex.
        owner = std::unique_lock{self->owned_mutex, std::try_to_lock};
        if (!owner) return false;
        const u64 granule = ((host - self->backing) >> PAGE_BITS) / GRANULE_PAGES;
        const u64 through = self->free_through.load(std::memory_order_acquire);
        return self->wt.GranuleMax(granule) <= through && self->rt.GranuleMax(granule) <= through;
    };
    Common::Nx2Direct::g_wait_owned_write = [](u64 addr, u64 size) {
        if (DirectMemory* const self = instance) {
            return self->WaitOwnedWrite(addr, size);
        }
        return true; // renderer already detached: no reservation is needed
    };
    Common::Nx2Direct::g_owned_any.store(true, std::memory_order_relaxed);
    Common::Nx2Direct::g_lease_wait = &DirectMemory::OwnershipHook;
    Common::Nx2Direct::g_lease_lost = &DirectMemory::LeaseLostHook;
    // Backing lifetime; callers count themselves in
    // g_backing_users, the destructor clears both and waits for them.
    Common::Nx2Direct::g_backing_tick_done.store(
        [](u64 tick) {
            DirectMemory* const self = instance;
            return self == nullptr || self->Done(tick);
        },
        std::memory_order_seq_cst);
    Common::Nx2Direct::g_backing_changed.store(
        [](u64 offset, u64 size, Common::Nx2Direct::BackingChange change,
           Common::Nx2Direct::BackingInFlightFn in_flight, void* ctx) {
            if (DirectMemory* const self = instance) {
                return self->BackingChanged(offset, size, change, in_flight, ctx);
            }
            return true;
        },
        std::memory_order_seq_cst);
    Common::Nx2Direct::g_host_access_begin = [](u64 begin, u64 size, bool is_write,
                                                 bool wait) {
        DirectMemory* const self = instance;
        return self != nullptr ? self->HostAccessBegin(begin, size, is_write, wait) : 0;
    };
    Common::Nx2Direct::g_host_access_end = [] {
        if (DirectMemory* const self = instance) {
            self->HostAccessEnd();
        }
    };
    Common::Nx2Direct::g_device_write_begin = [](u64 addr, u64 size) {
        DirectMemory* const self = instance;
        return self != nullptr && self->DeviceWriteBegin(addr, size);
    };
    sticky_cap = u64{1024} << 20;
    if (const char* cap = std::getenv("EDEN_NX2_DIRECT_STICKY_MB")) {
        sticky_cap = std::strtoull(cap, nullptr, 0) << 20; // 0: no sticky leases
    }
    if (const char* lazy = std::getenv("EDEN_NX2_DIRECT_LAZY_DONE")) {
        lazy_done = std::string_view{lazy} != "off" && std::string_view{lazy} != "0";
    }
    // (the STALE exclusion only where the skip itself is effective: QueueWriteRelease)
    const bool lazy_effective = lazy_done && sticky_cap != 0 && !guest_reads_wait;
    skip_read_only = (sticky_cap != 0 ? u64{1} : 0) |
                     (sticky_cap != 0 && !lazy_effective ? u64{1} << STALE : 0);
    if (lazy_done) {
        LOG_INFO(Render_Vulkan, "nx2direct: lazy write completion (EDEN_NX2_DIRECT_LAZY_DONE){}",
                 sticky_cap != 0 && !guest_reads_wait ? "" : ": inactive (no sticky leases, or "
                                                             "guest reads wait)");
    }
    releaser = std::jthread([this](std::stop_token token) { ReleaserLoop(token); });
    LOG_INFO(Render_Vulkan,
             "nx2direct: on, window {:#x}, live cap {} MiB, host alignment {:#x}, max buffer "
             "{:#x}, backing {:#x} bytes",
             window_size, max_live >> 20, host_alignment, max_buffer_size, backing_size);
}

u8* DirectMemory::HostRange(DAddr addr, u64 size, Fallback& why, bool heal) const {
    if (!available) {
        why = Fallback::Unavailable;
        return nullptr;
    }
    if (size > max_buffer_size) {
        why = Fallback::TooLarge;
        return nullptr;
    }
    // HostSpan walks the pages: remember its answers until the device mappings or the lease
    // domain (its owner check) change.
    const u64 generation = device_memory->MappingGeneration();
    const u64 domain = Common::Nx2Direct::g_lease_domain.load(std::memory_order_acquire);
    if (generation != span_generation || domain != span_domain || span_cache.size() > 16384) {
        span_cache.clear();
        span_generation = generation;
        span_domain = domain;
    }
    const u64 key = addr ^ (size << 36) ^ (size >> 28);
    u8* host;
    bool unleasable;
    if (const auto it = span_cache.find(key); it != span_cache.end() && it->second.addr == addr &&
                                              it->second.size == size) {
        host = it->second.host;
        unleasable = it->second.unleasable;
    } else {
        host = device_memory->HostSpan(addr, size, unleasable);
        // Remembered only from one stable (even) generation: see MappingGeneration. A seqlock
        // read: the walk's loads are ordered before the confirming one.
        std::atomic_thread_fence(std::memory_order_acquire);
        if ((generation & 1) == 0 && device_memory->MappingGeneration() == generation) {
            span_cache[key] =
                SpanEntry{.addr = addr, .size = size, .host = host, .unleasable = unleasable};
        }
    }
    if (unleasable) {
        if (heal && Direct::Pages::AnyIn(addr, size)) [[unlikely]] {
            // Direct bits over a page no lease protects: the device Map that gave it this owner
            // should have retired them (DeviceMemoryManager::Map). Heal, loudly: only those pages
            // (a leasable page keeps its bit and with it the guards of its pending GPU writes).
            u64 pages = 0;
            device_memory->ForEachUnleasable(addr, size, [&](DAddr begin, u64 bytes) {
                pages += Direct::Pages::Retire(begin, bytes);
            });
            if (pages != 0) {
                Perf::Add(Perf::Counter::DirectStaleUnleasable);
            }
            static std::atomic<u32> logged{};
            if (pages != 0 && logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_CRITICAL(Render_Vulkan,
                             "nx2direct: stale direct bits over unleasable device {:#x}+{:#x} "
                             "({} pages, lease domain {}): retired",
                             addr, size, pages,
                             Common::Nx2Direct::g_lease_domain.load(std::memory_order_relaxed));
            }
        }
        why = Fallback::Unleasable;
        return nullptr;
    }
    if (host == nullptr) {
        why = device_memory->GetPointer<u8>(addr) == nullptr ? Fallback::Unmapped
                                                             : Fallback::NonContiguous;
        return nullptr;
    }
    // The last byte must be where a linear range puts it (the continuity runs count pages).
    if (device_memory->GetPointer<u8>(addr + size - 1) != host + size - 1) {
        why = Fallback::NonContiguous;
        return nullptr;
    }
    if (host < backing || host + size > backing + backing_size) {
        why = Fallback::OutsideBacking;
        return nullptr;
    }
    return host;
}

std::optional<DirectMemory::Slice> DirectMemory::Acquire(u8* host, u64 size, bool required,
                                                         Fallback& why) {
    const u64 offset = static_cast<u64>(host - backing);
    Window* const window = AcquireWindow(offset, size, required, why);
    if (window == nullptr) {
        return std::nullopt;
    }
    return Slice{
        .buffer = window->buffer,
        .address = window->address,
        .offset = offset - window->begin,
        .host = reinterpret_cast<u64>(host),
    };
}

std::optional<DirectMemory::Slice> DirectMemory::Resolve(DAddr addr, u64 size, bool required,
                                                         Fallback& why) {
    // A seqlock: an odd generation is a Map/Unmap rewriting the entries (guest service
    // threads), and only a lookup that saw one even generation throughout is remembered.
    const u64 generation = device_memory->MappingGeneration();
    ResolveMemo& memo = resolve_memo[((addr >> 4) ^ (size * 0x9E3779B1ULL)) % resolve_memo.size()];
    if ((generation & 1) == 0 && memo.window != nullptr && memo.addr == addr &&
        memo.size == size &&
        memo.generation == generation && memo.epoch == window_epoch) [[likely]] {
        Window* const window = memo.window;
        if (window->lru != lru.begin()) {
            lru.splice(lru.begin(), lru, window->lru);
        }
        window->last_tick = scheduler.CurrentTick();
        if (Perf::D3Stats()) [[unlikely]] {
            const u64 offset = memo.host - reinterpret_cast<u64>(backing);
            D3Mark(d3_frame, offset, size);
            D3Mark(d3_direct, offset, size);
        }
        return Slice{
            .buffer = window->buffer,
            .address = window->address,
            .offset = memo.offset,
            .host = memo.host,
        };
    }
    u8* const host = HostRange(addr, size, why);
    if (host == nullptr) {
        return std::nullopt;
    }
    const u64 offset = static_cast<u64>(host - backing);
    Window* const window = AcquireWindow(offset, size, required, why);
    if (window == nullptr) {
        return std::nullopt;
    }
    std::atomic_thread_fence(std::memory_order_acquire); // the walk before the confirming read
    if ((generation & 1) != 0 || device_memory->MappingGeneration() != generation) {
        return Slice{
            .buffer = window->buffer,
            .address = window->address,
            .offset = offset - window->begin,
            .host = reinterpret_cast<u64>(host),
        };
    }
    memo = ResolveMemo{
        .addr = addr,
        .size = size,
        .generation = generation,
        .epoch = window_epoch,
        .window = window,
        .offset = offset - window->begin,
        .host = reinterpret_cast<u64>(host),
    };
    return Slice{
        .buffer = window->buffer,
        .address = window->address,
        .offset = memo.offset,
        .host = memo.host,
    };
}

DirectMemory::Window* DirectMemory::AcquireWindow(u64 offset, u64 size, bool required,
                                                  Fallback& why) {
    const u64 begin = Common::AlignDown(offset, window_size);
    u64 end = Common::AlignUp(offset + size, window_size);
    if (end > backing_size) {
        end = (std::min)(Common::AlignUp(offset + size, host_alignment), backing_size);
    }
    const u64 length = end - begin;
    if (length > max_buffer_size) {
        why = Fallback::TooLarge;
        return nullptr;
    }
    const u64 key = (begin >> KEY_UNIT_BITS) | ((length >> KEY_UNIT_BITS) << 32);
    Window* window = nullptr;
    if (const auto it = windows.find(key); it != windows.end()) {
        window = it->second.get();
        if (window->lru != lru.begin()) {
            lru.splice(lru.begin(), lru, window->lru);
        }
    } else {
        if (live_bytes + length > max_live) {
            RetireLeastRecent(length);
            if (live_bytes + length > max_live && !required) {
                why = Fallback::Cap;
                return nullptr;
            }
        }
        window = CreateWindow(begin, length, why);
        if (window == nullptr) {
            return nullptr;
        }
        windows.emplace(key, std::unique_ptr<Window>(window));
        lru.push_front(window);
        window->lru = lru.begin();
    }
    window->last_tick = scheduler.CurrentTick();
    if (Perf::D3Stats()) [[unlikely]] {
        D3Mark(d3_frame, offset, size);
        D3Mark(d3_direct, offset, size);
    }
    return window;
}

DirectMemory::Window* DirectMemory::CreateWindow(u64 begin, u64 size, Fallback& why) {
    Window* const window = ImportHost(backing + begin, begin, size, why);
    if (window == nullptr) {
        return nullptr;
    }
    // Shaders may write these DRAM pages raw: order evidence, once per window (Coh::Ingress).
    if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
        VideoCommon::Coh::Ingress::MarkHost(backing + begin, size, true);
        VideoCommon::Coh::Ingress::Fence();
    }
    window->begin = begin;
    live_bytes += size;
    Perf::BumpDirectStateGen();
    Perf::Add(Perf::Counter::DirectWindowCreate);
    Perf::Add(Perf::Counter::DirectWindowCreateKib, size >> 10);
    return window;
}

DirectMemory::Window* DirectMemory::ImportHost(u8* host, u64 begin, u64 size, Fallback& why) {
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    const auto fail = [&](const char* what, VkResult result) -> Window* {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_CRITICAL(Render_Vulkan,
                         "nx2direct: window import failed ({}: {}) at backing {:#x} size {:#x}: "
                         "legacy binding",
                         what, static_cast<int>(result), begin, size);
        }
        why = Fallback::Import;
        return nullptr;
    };
    const VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_info,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer buffer{};
    if (const VkResult result = dld.vkCreateBuffer(logical, &buffer_ci, nullptr, &buffer);
        result != VK_SUCCESS) {
        return fail("vkCreateBuffer", result);
    }
    VkMemoryHostPointerPropertiesEXT pointer_properties{
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
        .pNext = nullptr,
        .memoryTypeBits = 0,
    };
    get_host_pointer_properties(logical, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                host, &pointer_properties);
    const VkMemoryRequirements requirements = device.GetLogical().GetBufferMemoryRequirements(buffer);
    const u32 type_bits = pointer_properties.memoryTypeBits & requirements.memoryTypeBits;
    const auto memory_properties = device.GetPhysical().GetMemoryProperties().memoryProperties;
    u32 type_index = ~0U;
    constexpr VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
        if (((type_bits >> i) & 1) == 0) {
            continue;
        }
        if ((memory_properties.memoryTypes[i].propertyFlags & wanted) == wanted) {
            type_index = i;
            break;
        }
        if (type_index == ~0U) {
            type_index = i;
        }
    }
    if (type_index == ~0U) {
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        return fail("no memory type", VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    const VkImportMemoryHostPointerInfoEXT import_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .pNext = nullptr,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = host,
    };
    const VkMemoryAllocateFlagsInfo flags_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .pNext = &import_info,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        .deviceMask = 0,
    };
    const VkMemoryAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &flags_info,
        .allocationSize = size,
        .memoryTypeIndex = type_index,
    };
    VkDeviceMemory memory{};
    if (const VkResult result = dld.vkAllocateMemory(logical, &allocate_info, nullptr, &memory);
        result != VK_SUCCESS) {
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        return fail("vkAllocateMemory", result);
    }
    if (const VkResult result = dld.vkBindBufferMemory(logical, buffer, memory, 0);
        result != VK_SUCCESS) {
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        dld.vkFreeMemory(logical, memory, nullptr);
        return fail("vkBindBufferMemory", result);
    }
    const VkDeviceAddress address = device.GetLogical().GetBufferDeviceAddress(buffer);
    if (address == 0) {
        // KosmicKrisp's import had no nil check before patch 0159: a failed NoCopy buffer.
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        dld.vkFreeMemory(logical, memory, nullptr);
        return fail("no device address", VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    auto* const window = new Window{
        .begin = begin,
        .size = size,
        .buffer = buffer,
        .memory = memory,
        .address = address,
        .last_tick = 0,
        .lru = {},
    };
    if (VideoCommon::DepCensus::Enabled()) [[unlikely]] {
        VideoCommon::DepCensus::RegisterWindow(buffer, reinterpret_cast<u64>(backing) + begin,
                                               size);
    }
    return window;
}

void DirectMemory::DestroyWindow(Window& window) {
    if (VideoCommon::DepCensus::Enabled()) [[unlikely]] {
        VideoCommon::DepCensus::UnregisterWindow(window.buffer);
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    dld.vkDestroyBuffer(logical, window.buffer, nullptr);
    dld.vkFreeMemory(logical, window.memory, nullptr);
    window.buffer = VK_NULL_HANDLE;
    window.memory = VK_NULL_HANDLE;
}

void DirectMemory::RetireLeastRecent(u64 wanted) {
    DestroyRetired(false);
    auto it = lru.end();
    while (it != lru.begin() && live_bytes + wanted > max_live) {
        --it;
        Window* const window = *it;
        if (!scheduler.IsFreeRecorded(window->last_tick)) {
            continue;
        }
        const u64 key =
            (window->begin >> KEY_UNIT_BITS) | ((window->size >> KEY_UNIT_BITS) << 32);
        const auto found = windows.find(key);
        ASSERT(found != windows.end() && found->second.get() == window);
        it = lru.erase(it);
        live_bytes -= window->size;
        ++window_epoch;
        Perf::BumpDirectStateGen();
        retired.push_back(std::move(found->second));
        windows.erase(found);
    }
}

void DirectMemory::DestroyRetired(bool all) {
    while (!retired.empty() && (all || scheduler.IsFreeRecorded(retired.front()->last_tick))) {
        Perf::Add(Perf::Counter::DirectWindowDestroy);
        DestroyWindow(*retired.front());
        retired.pop_front();
    }
}

namespace {
bool PointerTrace() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_POINTER_TRACE");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
} // namespace

bool DirectMemory::CheckStamper() {
    const auto id = std::this_thread::get_id();
    if (stamper == std::thread::id{}) [[unlikely]] {
        stamper = id;
    } else if (stamper != id) [[unlikely]] {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
            LOG_CRITICAL(Render_Vulkan, "nx2direct: GPU access noted from a second thread (the "
                                        "tick tables have one writer)");
        }
        return false;
    }
    return true;
}

void DirectMemory::NoteGpuWrite(DAddr addr, u64 size) {
    if (size == 0 || !available) {
        return;
    }
    const DAddr end = addr + size;
    const u64 tick = scheduler.CurrentTick();
    if (PointerTrace()) [[unlikely]] {
        producers[producer_next++ % producers.size()] = {
            .begin = addr,
            .end = end,
            .tick = tick,
            .hash = Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed)};
    }
    for (size_t i = 0; i < hot_count; ++i) {
        if (hot_ranges[i].begin < end && addr < hot_ranges[i].end) {
            Perf::Add(Perf::Counter::EarlySubmitHits);
            scheduler.RequestEarlySubmit();
            break;
        }
    }
    LastAdd& last = last_adds[(addr >> 8) % last_adds.size()];
    if (last.begin == addr && last.end == end && last.tick == tick) {
        return;
    }
    last = {.begin = addr, .end = end, .tick = tick};
    CheckStamper();
    pend.Stamp(addr, end, tick, [this](u64 t) { return scheduler.IsFreeRecorded(t); });
    last_write_tick.store(tick, std::memory_order_release);
    pend_stamps.push_back(tick);
    Common::Nx2Direct::g_pending_writes.store(true, std::memory_order_relaxed);
}

bool DirectMemory::WrittenThisTick(DAddr addr, u64 size) const {
    if (size == 0 || !available) {
        return false;
    }
    return pend.Covers(addr, addr + size, scheduler.CurrentTick());
}

u64 DirectMemory::PendingWriteTick(DAddr addr, u64 size) {
    if (size == 0) {
        return 0;
    }
    // The range's granule (or block) holds only stamps known done: two loads.
    if (pend.QuietThrough(addr, addr + size, free_through.load(std::memory_order_acquire)))
        [[likely]] {
        return 0;
    }
    // Ticks complete in order: the latest write done, nothing is pending anywhere.
    const u64 last = last_write_tick.load(std::memory_order_acquire);
    if (last == 0) [[unlikely]] {
        return 0;
    }
    // The completion state read once: every tick below compares plain integers with it.
    const Scheduler::FreeRecordedState state = scheduler.LoadFreeRecorded();
    RaiseFreeThrough(state.through);
    if (scheduler.IsFreeRecorded(state, last)) [[likely]] {
        return 0;
    }
    return pend.Pending(addr, addr + size,
                        [&](u64 t) { return scheduler.IsFreeRecorded(state, t); });
}

bool DirectMemory::WritesQuiet(DAddr addr, u64 size) const {
    if (size == 0 ||
        pend.QuietThrough(addr, addr + size, free_through.load(std::memory_order_acquire))) {
        return true;
    }
    const u64 last = last_write_tick.load(std::memory_order_acquire);
    if (last == 0) {
        return true;
    }
    // Scheduler::IsFreeRecorded(state, last) without its slow path (a late span: unsure).
    const Scheduler::FreeRecordedState state = scheduler.LoadFreeRecorded();
    if (last > state.gpu ||
        (state.window_begin != 0 && last >= state.window_begin && state.current > state.gpu)) {
        return false;
    }
    return last >= state.late_max;
}

std::optional<bool> DirectMemory::FrontWritePending(DAddr addr, u64 size, u32& why) const {
    const u64 through = free_through.load(std::memory_order_acquire);
    if (size == 0 || pend.QuietThrough(addr, addr + size, through)) {
        return false;
    }
    why |= pend.QuietReason(addr, addr + size) == 1 ? VideoCore::RasterizerInterface::DirectQuietSpan
                                                     : VideoCore::RasterizerInterface::DirectQuietStamp;
    const u64 last = last_write_tick.load(std::memory_order_acquire);
    if (last == 0) {
        return false;
    }
    // As WritesQuiet, then PendingWriteTick with Scheduler::IsFreeRecorded(state, tick) whose
    // slow path (a late span) leaves the answer to the recording thread.
    const Scheduler::FreeRecordedState state = scheduler.LoadFreeRecorded();
    const auto open_window = [&](u64 tick) {
        return state.window_begin != 0 && tick >= state.window_begin && state.current > state.gpu;
    };
    if (last > state.gpu) {
        why |= VideoCore::RasterizerInterface::DirectQuietGpu;
    } else if (open_window(last)) {
        why |= VideoCore::RasterizerInterface::DirectQuietWindow;
    } else if (last < state.late_max) {
        why |= VideoCore::RasterizerInterface::DirectQuietLate;
    } else {
        return false;
    }
    bool unsure = false;
    const u64 tick = pend.Pending(addr, addr + size, [&](u64 t) {
        if (t > state.gpu || open_window(t)) {
            return false;
        }
        if (t >= state.late_max) {
            return true;
        }
        unsure = true;
        return true;
    });
    if (tick != 0) {
        return true;
    }
    if (unsure) {
        return std::nullopt;
    }
    return false;
}

bool DirectMemory::WritePending(DAddr addr, u64 size) {
    return PendingWriteTick(addr, size) != 0;
}

bool DirectMemory::WaitWrites(DAddr addr, u64 size) {
    if (in_wait) {
        return false;
    }
    if (const u64 tick = PendingWriteTick(addr, size); tick != 0) {
        return WaitWriteTick(addr, size, tick);
    }
    return true;
}

bool DirectMemory::WaitWriteTick(DAddr addr, u64 size, u64 tick) {
    // The draw-prep front waits through WaitTickFromFront, never here.
    DEBUG_ASSERT(Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::Front);
    if (in_wait) {
        return false;
    }
    const DAddr end = addr + size;
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        LOG_INFO(Render_Vulkan,
                 "nx2direct: GPU-thread read {:#x}+{:#x} waits for tick {} (current {}), upload "
                 "site {}",
                 addr, size, tick, scheduler.CurrentTick(),
                 static_cast<u32>(VideoCommon::Nx2Perf::upload_site));
    }
    // Remember the range: its next writes are submitted early (NoteGpuWrite).
    {
        size_t slot = hot_count;
        for (size_t i = 0; i < hot_count; ++i) {
            if (hot_ranges[i].begin == addr) {
                slot = i;
                break;
            }
        }
        if (slot == hot_count) {
            slot = hot_count < hot_ranges.size() ? hot_count++ : (frame_number % hot_ranges.size());
        }
        hot_ranges[slot] = {.begin = addr, .end = end, .frame = frame_number};
    }
    bool reached;
    in_wait = true;
    const auto mode = Common::Nx2Direct::t_reader_mode;
    Common::Nx2Direct::t_reader_mode = Common::Nx2Direct::ReaderMode::None;
    {
        Perf::Add(Perf::Counter::DirectPendingWaits);
        if (tick >= scheduler.CurrentTick()) {
            Perf::Add(Perf::Counter::DirectPendingFlushes);
        }
        const bool pusher = Common::Nx2Direct::t_reader_site == 1;
        if (pusher) {
            Perf::Add(Perf::Counter::DirectPendingWaitsPusher);
        }
        VideoCommon::Nx2Diag::Note(pusher ? VideoCommon::Nx2Diag::Counter::DirectWaitPusher
                                          : VideoCommon::Nx2Diag::Counter::DirectWaitOther,
                                   [&] {
                                       return fmt::format("{:#x}+{:#x} tick {}", addr, size, tick);
                                   });
        // pending_wait_us: the other readers; pending_wait_us_pusher: the DMA pusher's.
        Perf::ScopedUs wait_us{pusher ? Perf::Counter::DirectPendingWaitUsPusher
                                      : Perf::Counter::DirectPendingWaitUs};
        // The recording thread: Wait submits the tick if it is still being recorded, then waits
        // for the GPU (never a submission timeout). Leases of the work it submits are
        // acknowledged first.
        AcknowledgeProtection();
        reached = scheduler.Wait(scheduler.RecordedTick(tick));
    }
    Common::Nx2Direct::t_reader_mode = mode;
    in_wait = false;
    return reached;
}

void DirectMemory::ReadHook(u64 addr, u64 size) {
    DirectMemory* const self = instance;
    if (self == nullptr) {
        return;
    }
    // PendingWriteTick's lock-free early-outs, before any thread-local state: most reads (the
    // texture and sampler descriptors) find their granule quiet, two loads.
    if (size == 0 || self->pend.QuietThrough(addr, addr + size,
                                             self->free_through.load(std::memory_order_acquire)))
        [[likely]] {
        return;
    }
    self->ReadPending(addr, size);
}

void DirectMemory::ReadPending(u64 addr, u64 size) {
    const u64 last = last_write_tick.load(std::memory_order_acquire);
    if (last == 0) {
        return;
    }
    const Scheduler::FreeRecordedState state = scheduler.LoadFreeRecorded();
    RaiseFreeThrough(state.through);
    if (scheduler.IsFreeRecorded(state, last)) [[likely]] {
        return;
    }
    // Then the mode, before the tree query: the guest CPU, HLE, nvdrv and shader threads skip it.
    const Common::Nx2Direct::ReaderMode mode = Common::Nx2Direct::t_reader_mode;
    if (mode == Common::Nx2Direct::ReaderMode::None) {
        return; // not checked (guest CPU, HLE services: the guest's own fences order them)
    }
    const u64 tick = pend.Pending(
        addr, addr + size, [&](u64 t) { return scheduler.IsFreeRecorded(state, t); });
    if (tick == 0) {
        return;
    }
    if (mode == Common::Nx2Direct::ReaderMode::Front) {
        WaitTickFromFront(tick);
        return;
    }
    if (!VideoCommon::GpuSplit::IsBackThread() && VideoCommon::GpuSplit::Get().Active()) {
        // The split front thread can't submit what the back thread records (and the back may be
        // waiting for it): such a read of pending writes is counted, not waited for.
        Perf::Add(Perf::Counter::DirectFrontReads);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
            LOG_ERROR(Render_Vulkan,
                      "nx2direct: GPU front thread read {:#x}+{:#x} of pending GPU writes, not "
                      "waited for",
                      addr, size);
        }
        return;
    }
    if (Common::Nx2Direct::t_reader_site == 3) {
        // A deferred pointer or a uniform buffer snapshot: its caller copes with stale bytes.
        Common::Nx2Direct::t_read_deferred = true;
        return;
    }
    if (Common::Nx2Direct::t_reader_site == 2) {
        // Storage buffer pointer words a direct GPU write may still change: the binding must
        // cover where the shader's (GPU-current) pointer points, so wait as any read does.
        Perf::Add(Perf::Counter::DirectPointerWaits);
        Common::Nx2Direct::t_pointer_waited = true;
        if (PointerTrace()) [[unlikely]] {
            TracePointerRead(addr, size);
            return;
        }
    }
    // The advisory read hook carries no write authority. DMA callers separately
    // require a successful WaitWrites before copying any source bytes.
    (void)WaitWriteTick(addr, size, tick);
}

void DirectMemory::TracePointerRead(u64 addr, u64 size) {
    // One line per pointer-word wait (first 600): producer (program, tick), slot, consumer, the
    // words before and after (version), GPU backlog and the wait.
    const u64 end = addr + size;
    const Producer* producer = nullptr;
    for (const Producer& p : producers) {
        if (p.begin < end && addr < p.end && (producer == nullptr || p.tick > producer->tick)) {
            producer = &p;
        }
    }
    const auto words = [&] {
        std::array<u64, 2> value{};
        if (const u8* const host = device_memory->GetPointer<u8>(addr)) {
            std::memcpy(value.data(), host, (std::min<u64>)(size, sizeof(value)));
        }
        return value;
    };
    auto& master = scheduler.GetMasterSemaphore();
    const auto before = words();
    const u64 current = scheduler.CurrentTick();
    const u64 known = master.KnownGpuTick();
    const auto start = std::chrono::steady_clock::now();
    if (!WaitWrites(addr, size)) [[unlikely]] {
        return;
    }
    const auto wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    const auto after = words();
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 600) {
        LOG_INFO(Render_Vulkan,
                 "nx2ptr frame {} slot {:#x}+{:#x} producer {:016x} tick {} consumer {:016x} "
                 "current {} known {} backlog {} wait_us {} before {:#x} after {:#x} changed {}",
                 frame_number, addr, size, producer ? producer->hash : 0,
                 producer ? producer->tick : 0,
                 Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed), current, known,
                 current - known, wait_us, before[0], after[0], before != after);
    }
}

void DirectMemory::D3Mark(std::vector<u64>& bits, u64 offset, u64 size) {
    constexpr u64 CHUNK_BITS = 21;
    if (bits.empty()) {
        bits.resize(((backing_size >> CHUNK_BITS) + 64) / 64);
    }
    if (size == 0) {
        return;
    }
    for (u64 chunk = offset >> CHUNK_BITS; chunk <= (offset + size - 1) >> CHUNK_BITS &&
                                           (chunk >> 6) < bits.size();
         ++chunk) {
        bits[chunk >> 6] |= u64{1} << (chunk & 63);
    }
}

void DirectMemory::NoteD3Reach(DAddr addr, u64 size, u64 gpu_channel, u64 gpu_generation) {
    if (!available || size == 0) {
        return;
    }
    // Generations of one channel's address space only grow; each channel counts its own.
    u64& seen = d3_gpu_seen[gpu_channel];
    if (gpu_generation > seen && seen != 0) {
        d3_gpu_generation += gpu_generation - seen;
    }
    seen = (std::max)(seen, gpu_generation);
    // Every 4 KiB device page: a range need not be linear in the backing.
    constexpr u64 STEP = u64{1} << 12;
    for (DAddr at = Common::AlignDown(addr, STEP); at < addr + size; at += STEP) {
        const u8* const host = device_memory->GetPointer<u8>(at);
        if (host != nullptr && host >= backing && host < backing + backing_size) {
            D3Mark(d3_reach, static_cast<u64>(host - backing), 1);
        }
    }
}

void DirectMemory::TickFrame() {
    if (!available) {
        return;
    }
    if (Perf::D3Stats()) [[unlikely]] {
        const auto count = [](const std::vector<u64>& bits) {
            u64 n = 0;
            for (const u64 word : bits) {
                n += static_cast<u64>(std::popcount(word));
            }
            return n;
        };
        std::vector<u64> live;
        for (const auto& [key, window] : windows) {
            D3Mark(live, window->begin, window->size);
        }
        Perf::Add(Perf::Counter::D3ChunksFrame, count(d3_frame));
        Perf::Add(Perf::Counter::D3DirectUnionMib, count(d3_direct) * 2);
        Perf::Add(Perf::Counter::D3ReachUnionMib, count(d3_reach) * 2);
        Perf::Add(Perf::Counter::D3LiveUnionMib, count(live) * 2);
        std::fill(d3_frame.begin(), d3_frame.end(), u64{0});
        const u64 device_generation = device_memory->MappingGeneration();
        if (d3_device_generation != 0) {
            // Two generations per Map/Unmap (the seqlock's odd and even steps).
            Perf::Add(Perf::Counter::D3DeviceRemaps,
                      (device_generation - d3_device_generation) / 2);
        }
        d3_device_generation = device_generation;
        Perf::Add(Perf::Counter::D3GpuRemaps, std::exchange(d3_gpu_generation, u64{0}));
    }
    scheduler.GetMasterSemaphore().Refresh();
    DestroyRetired(false);
    while (!pend_stamps.empty() && scheduler.IsFreeRecorded(pend_stamps.front())) {
        pend_stamps.pop_front();
    }
    if (pend_stamps.empty()) {
        Common::Nx2Direct::g_pending_writes.store(false, std::memory_order_relaxed);
    }
    pend.PruneSpans([this](u64 t) { return scheduler.IsFreeRecorded(t); });
    ++frame_number;
    if (audit_every != 0 && frame_number % audit_every == 0) [[unlikely]] {
        AuditDirectOwners();
    }
    if (frame_number == 600 && Common::Nx2Direct::Test().stale) [[unlikely]] {
        device_memory->ActivateTestForeign(); // EDEN_NX2_DIRECT_TEST=foreign:...,stale
    }
    for (size_t i = 0; i < hot_count;) {
        if (frame_number - hot_ranges[i].frame > 120) {
            hot_ranges[i] = hot_ranges[--hot_count];
        } else {
            ++i;
        }
    }
    Direct::Pages::frame.fetch_add(1, std::memory_order_relaxed);
    ExpireCpuHot();
    // Gauges: each frame line shows the current value (one TickFrame per frame).
    Perf::Add(Perf::Counter::DirectWindowsLive, windows.size());
    Perf::Add(Perf::Counter::DirectWiredMib, live_bytes >> 20);
    Perf::Add(Perf::Counter::DirectPendingRanges, pend_stamps.size());
    Perf::Add(Perf::Counter::LeasedUnionKib, armed_bytes.load(std::memory_order_relaxed) >> 10);
    Common::MemCensus::Set(Common::MemCensus::Gauge::DirectLiveBytes, live_bytes);
    Common::MemCensus::Set(Common::MemCensus::Gauge::DirectStickyBytes, StickyBytes());
    {
        std::scoped_lock lock{queue_mutex};
        Perf::Add(Perf::Counter::ReleaseQueue, release_queue.size());
    }
    evict_tried.store(false, std::memory_order_relaxed); // one more try per frame
    if (EvictDue()) {
        {
            std::scoped_lock lock{queue_mutex};
        }
        release_cv.notify_one();
    }
    static u64 frames = 0;
    if (++frames % 3600 == 0) {
        LOG_INFO(Render_Vulkan, "nx2direct: {} windows live ({} MiB), {} retired, {} pending writes",
                 windows.size(), live_bytes >> 20, retired.size(), pend_stamps.size());
    }
}

void DirectMemory::AuditDirectOwners() {
    // Every direct bit over a mapped device page must be over a page some lease can protect:
    // the hypervisor-run application's.
    DAddr first_bad = 0;
    const u64 bad = device_memory->AuditDirectOwners(&Direct::Pages::Word,
                                                     Direct::Pages::NUM_WORDS, first_bad);
    Perf::Add(Perf::Counter::AuditViolations, bad);
    if (bad != 0) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_CRITICAL(Render_Vulkan,
                         "nx2direct: audit at frame {}: {} direct pages no lease protects, the "
                         "first at device {:#x}",
                         frame_number, bad, first_bad);
        }
    }
}

void DirectMemory::RecordCopyToSlice(VkBuffer src, u64 src_offset, const Slice& dst, u64 size) {
    scheduler.RequestOutsideRenderPassOperationContext(Perf::BreakReason::Upload);
    const VkBuffer dst_buffer = dst.buffer;
    const VkBufferCopy copy{.srcOffset = src_offset, .dstOffset = dst.offset, .size = size};
    scheduler.Record([src, dst_buffer, copy](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier BEFORE{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier AFTER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, BEFORE);
        cmdbuf.CopyBuffer(src, dst_buffer, copy);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, AFTER);
    });
}

void DirectMemory::RecordCopyFromSlice(const Slice& src, u64 size, VkBuffer dst, u64 dst_offset) {
    scheduler.RequestOutsideRenderPassOperationContext(Perf::BreakReason::Upload);
    const VkBuffer src_buffer = src.buffer;
    const VkBufferCopy copy{.srcOffset = src.offset, .dstOffset = dst_offset, .size = size};
    scheduler.Record([src_buffer, dst, copy](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier BEFORE{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier AFTER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, BEFORE);
        cmdbuf.CopyBuffer(src_buffer, dst, copy);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, AFTER);
    });
}

std::vector<std::pair<DAddr, DAddr>> DirectMemory::PendingWritesIn(DAddr addr, u64 size) {
    std::vector<std::pair<DAddr, DAddr>> ranges;
    if (PendingWriteTick(addr, size) == 0) {
        return ranges;
    }
    // Pieces in address order (spans of one page may overlap): merged where they touch.
    pend.ForEachPending(addr, addr + size, [this](u64 t) { return scheduler.IsFreeRecorded(t); },
                        [&](u64 begin, u64 end) {
                            if (!ranges.empty() && begin <= ranges.back().second) {
                                ranges.back().second = (std::max)(ranges.back().second, end);
                            } else {
                                ranges.emplace_back(begin, end);
                            }
                        });
    return ranges;
}

void DirectMemory::NotePointerCheck(PointerCheck check) {
    check.tick = scheduler.CurrentTick();
    check.alignment = static_cast<u32>(device.GetStorageBufferAlignment());
    {
        std::scoped_lock lock{pointer_mutex};
        if (pointer_checks.size() >= 4096) {
            // The releaser is behind (or off): the oldest unchecked one is dropped, counted.
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_ERROR(Render_Vulkan, "nx2ptr: deferred pointer check queue full, dropping");
            }
            pointer_checks.erase(pointer_checks.begin());
        }
        pointer_checks.push_back(check);
        pointers_live.store(true, std::memory_order_relaxed);
    }
    {
        // The releaser decides to sleep under queue_mutex: no lost wakeup.
        std::scoped_lock lock{queue_mutex};
    }
    release_cv.notify_one();
}

void DirectMemory::CheckPointers() {
    // Under pointer_mutex. Guest memory is the one copy of direct bytes: the words as the GPU and
    // the guest left them once the work recorded with the binding has run. Known gap: a word
    // changed and changed back within that work is not seen.
    std::erase_if(pointer_checks, [this](const PointerCheck& check) {
        if (!TickDone(check.tick)) {
            return false;
        }
        const auto word = [this](DAddr addr) {
            u64 value = 0;
            if (const u8* const host = device_memory->GetPointer<u8>(addr)) {
                std::memcpy(&value, host, sizeof(value));
            }
            return value;
        };
        const u64 pointer = word(check.slot);
        const u64 next_word = word(check.slot + 8);
        // A native pointer's next word is another parameter: only the pointer counts.
        if (pointer == check.pointer && (check.native || next_word == check.next_word))
            [[likely]] {
            return true;
        }
        Perf::Add(Perf::Counter::PointerChanges);
        const u64 aligned = pointer & ~u64{check.alignment - 1};
        bool miss = aligned < check.bound_begin || aligned + check.reach > check.bound_end;
        const u32 size_word = static_cast<u32>(next_word);
        if (!check.native && (next_word >> 32) == 0 && size_word != 0) {
            miss |= pointer + size_word > check.bound_end;
        }
        // The binding's ownership, page demotion and hazards are for the old range: any move
        // reads or writes bytes nothing synchronized, and a written binding's marks are for its
        // old size.
        miss |= pointer != check.pointer;
        miss |= check.written && !check.native && next_word != check.next_word;
        static std::atomic<u32> changes_logged{};
        if (miss) {
            Perf::Add(Perf::Counter::PointerMisses);
            if (moving_slots.insert(check.slot).second) {
                any_moving.store(true, std::memory_order_release);
            }
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_CRITICAL(Render_Vulkan,
                             "nx2ptr: MISS deferred storage pointer at {:#x} (present {}): bound "
                             "[{:#x}, {:#x}) reach {:#x}{} from pointer {:#x} word {:#x}, now "
                             "pointer {:#x} word {:#x}",
                             check.slot, check.present, check.bound_begin, check.bound_end,
                             check.reach, check.written ? " written" : "", check.pointer,
                             check.next_word, pointer, next_word);
            }
        } else if (changes_logged.fetch_add(1, std::memory_order_relaxed) < 32) {
            LOG_WARNING(Render_Vulkan,
                        "nx2ptr: deferred storage pointer's next word at {:#x} changed "
                        "(present {}), still inside the binding [{:#x}, {:#x}): pointer {:#x} -> "
                        "{:#x}, word {:#x} -> {:#x}",
                        check.slot, check.present, check.bound_begin, check.bound_end,
                        check.pointer, pointer, check.next_word, next_word);
        }
        return true;
    });
}

void DirectMemory::RecordTransferBarrier() {
    scheduler.RequestOutsideRenderPassOperationContext(Perf::BreakReason::Texture);
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier BEFORE{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, BEFORE);
    });
}

void DirectMemory::RecordFillSlice(const Slice& dst, u64 size, u32 value) {
    scheduler.RequestOutsideRenderPassOperationContext(Perf::BreakReason::Clear);
    const VkBuffer dst_buffer = dst.buffer;
    const u64 offset = dst.offset;
    scheduler.Record([dst_buffer, offset, size, value](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier BEFORE{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier AFTER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, BEFORE);
        cmdbuf.FillBuffer(dst_buffer, offset, size, value);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, AFTER);
    });
}

bool DirectMemory::RefusalRaced(u64 resolved_generation, bool* raced) {
    const u64 now = device_memory->MappingGeneration();
    const bool result =
        resolved_generation != 0 && ((resolved_generation & 1) != 0 || now != resolved_generation);
    if (result) {
        Perf::Add(Perf::Counter::DirectLeaseRaced);
    }
    if (raced != nullptr) {
        *raced = result;
    }
    return result;
}

bool DirectMemory::NoteGpuAccess(DAddr addr, u64 size, u64 host_addr, bool write, bool exact,
                                 LeaseOrigin origin, u8 flags, u64 resolved_generation,
                                 bool* raced) {
    if (raced != nullptr) {
        *raced = false;
    }
    if (!available || size == 0) {
        return true;
    }
    const bool bind = (flags & AccessBind) != 0;
    const bool refusable = (flags & AccessRefusable) != 0;
    static_assert(static_cast<u32>(LeaseOrigin::Count) == 10 &&
                  static_cast<u32>(Perf::Counter::LeaseGKibSnapshot) -
                          static_cast<u32>(Perf::Counter::LeaseRKibStorage) == 19);
    Perf::Add(static_cast<Perf::Counter>(static_cast<u32>(Perf::Counter::LeaseRKibStorage) +
                                         (write ? 10U : 0U) + static_cast<u32>(origin)),
              (size + 1023) >> 10);
    const DAddr daddr = Common::AlignDown(addr, PAGE_SIZE);
    const u64 length = Common::AlignUp(addr + size, PAGE_SIZE) - daddr;
    // The caller's resolved backing, not a fresh translation of `addr`: the lease must be on the
    // page its window reaches (a device remap since would arm another one). In integers: the
    // host address is checked before any offset is taken from it.
    const u64 backing_base = reinterpret_cast<u64>(backing);
    const u64 page_offset = addr - daddr;
    if (host_addr < backing_base + page_offset ||
        host_addr - page_offset - backing_base + length > backing_size) [[unlikely]] {
        // No window slice in the backing (host 0 included): never admitted, and demoted so the
        // next use routes legacy instead of asking again (unless a remap raced the resolve).
        if (!RefusalRaced(resolved_generation, raced)) {
            RefuseLease(daddr >> PAGE_BITS, (daddr + length) >> PAGE_BITS, ~u64{0}, write);
        }
        return false;
    }
    const u64 begin = host_addr - page_offset - backing_base;
    const u64 end = begin + length;
    if (test_refusals) [[unlikely]] {
        // EDEN_NX2_DIRECT_TEST=noleaseall: refused whatever the memos say (the already-armed
        // and commit-time paths' refusals); noleasebind: a compute storage admission refused.
        const bool all = refusable && nolease_all_every != 0 &&
                         (nolease_all_count.fetch_add(1, std::memory_order_relaxed) + 1) %
                                 nolease_all_every ==
                             0;
        const bool at_bind = bind && nolease_bind_every != 0 &&
                             (nolease_bind_count.fetch_add(1, std::memory_order_relaxed) + 1) %
                                     nolease_bind_every ==
                                 0;
        if (all || at_bind) {
            RefuseLease(daddr >> PAGE_BITS, (daddr + length) >> PAGE_BITS, begin, write, bind);
            return false;
        }
    }
    const u64 tick = scheduler.CurrentTick();
    // GPU-written pages keep guest reads out only with reactive flushing: without it the guest
    // reads GPU-written memory unsynchronized anyway (legacy reads see it whenever it was
    // downloaded), so only its writes (a second writer) wait.
    const u8 wanted = write && guest_reads_wait ? 2 : 1;
    AccessMemo& memo =
        access_memo[((begin >> 12) ^ (end >> 9) ^ (write ? 0x55 : 0)) % access_memo.size()];
    if (memo.tick.load(std::memory_order_relaxed) == tick && memo.begin == begin &&
        memo.end == end && memo.write == write && memo.wanted >= wanted &&
        (memo.exact || !exact)) [[likely]] {
        return true;
    }
    // Read before anything this admission relies on: an invalidation after it voids the memo
    // written below (InvalidateAccessMemo).
    const u64 memo_voids = access_memo_voids.load(std::memory_order_acquire);
    // Another thread than the recording one never enters the admission gate (one writer of
    // admit_seq, which a host reservation waits on): it takes the lock.
    const bool recorder = CheckStamper();
    const u64 first = begin >> PAGE_BITS;
    const u64 last = (end >> PAGE_BITS) - 1;
    const auto stamp = [&] {
        const auto done = [this](u64 t) { return Done(t); };
        if (write) {
            wt.Stamp(begin, end, tick, done);
        } else {
            rt.Stamp(begin, end, tick, done);
            if (exact) {
                xt.Stamp(begin, end, tick, done);
            }
        }
    };
    // Admission: a host reservation over the pages is waited for before any
    // stamp; otherwise the stamp, then whether the pages are known armed (paired with
    // BeginLowering by the fence).
    bool stamped = false;
    bool known = false;
    Perf::Counter slow = Perf::Counter::OwnSlowHost;
    if (recorder) [[likely]] {
        const u64 admission = admit_seq.load(std::memory_order_relaxed);
        admit_seq.store(admission + 1);
        if (!HostReservedLockFree(first, last, write)) {
            stamp();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            stamped = true;
            known = LeaseKnown(first, last, wanted);
            slow = Perf::Counter::OwnSlowDisarm; // refined by LeaseKnown's miss
        }
        admit_seq.store(admission + 2, std::memory_order_release);
    }
    bool armed = true;
    std::pair<u64, u64> missed{};
    const auto admit_locked = [&] {
        std::unique_lock lock{owned_mutex};
        // A kernel/HLE copy into or out of these bytes finishes first (it doesn't fault).
        host_cv.wait(lock, [&] { return !HostAccessConflict(begin, end, write); });
        if (!stamped) {
            stamp();
            stamped = true;
        }
        RevalidateLeases();
        if (const LeaseMemo& lease = lease_memo[(first * 0x9E3779B1ULL ^ last) % lease_memo.size()];
            stamped && (lease.first != first || lease.last != last || lease.wanted < wanted)) {
            slow = Perf::Counter::OwnSlowNew;
        }
        Perf::Add(slow);
        Perf::Add(Perf::Counter::OwnSlowPages, last - first + 1);
        armed = ArmLocked(first, last, daddr >> PAGE_BITS, wanted, tick, refusable, missed);
    };
    if (known) [[likely]] {
        if (access_memo_voids.load(std::memory_order_acquire) != memo_voids) [[unlikely]] {
            // A re-install missed (OrphanRun) while LeaseKnown decided: its pages may be among
            // these. Not admitted on that answer: the locked path sees the orphans and installs
            // them again, verified, or refuses.
            Perf::Add(Perf::Counter::OwnFastVoided);
            admit_locked();
        } else {
            Perf::Add(Perf::Counter::OwnFast);
        }
    } else {
        admit_locked();
    }
    if (!armed) [[unlikely]] {
        // Not installed on the backing the caller's window reaches: no GPU work over it. The
        // pages of the runs that missed go legacy for good (class S), so the next use does not
        // ask again; the rest stays direct. A remap since the caller's resolve (a pa miss from
        // the old mapping) demotes nothing: the caller resolves again.
        if (!RefusalRaced(resolved_generation, raced)) {
            RefuseLease(missed.first, missed.second, begin, write, bind);
        }
        return false;
    }
    if (write || sticky_cap == 0) {
        QueueWriteRelease(first, last - first + 1, tick);
    }
    Perf::Add(write ? Perf::Counter::DirectClassGKib : Perf::Counter::DirectClassRKib,
              length >> 10);
    if (!write && !exact) {
        Perf::Add(Perf::Counter::ClassRGuessKib, length >> 10);
    }
    if (access_memo_voids.load(std::memory_order_acquire) == memo_voids) [[likely]] {
        memo.begin = begin;
        memo.end = end;
        memo.wanted = wanted;
        memo.write = write;
        memo.exact = exact;
        // seq_cst with InvalidateAccessMemo's: an invalidation whose clear of this entry came
        // before this store is seen by the load after it, and the entry is voided again.
        memo.tick.store(tick, std::memory_order_seq_cst);
        if (access_memo_voids.load(std::memory_order_seq_cst) != memo_voids) [[unlikely]] {
            memo.tick.store(0, std::memory_order_relaxed);
        }
    }
    return true;
}

void DirectMemory::RefuseLease(u64 first_dpage, u64 end_dpage, u64 backing_offset, bool write,
                               bool bind) {
    Perf::Add(Perf::Counter::DirectRefusedLease);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_CRITICAL(Render_Vulkan,
                     "nx2direct: lease on device {:#x}..{:#x} (backing {:#x}, {}) refused{}: "
                     "demoted",
                     first_dpage << PAGE_BITS, end_dpage << PAGE_BITS, backing_offset,
                     write ? "write" : "read",
                     bind ? " at the compute admission, re-routed" : ", legacy");
    }
    if (end_dpage > first_dpage) {
        Direct::Pages::Demote(first_dpage << PAGE_BITS, (end_dpage - first_dpage) << PAGE_BITS,
                              Direct::Pages::Source::Lease);
    }
}

void DirectMemory::InvalidateAccessMemo() {
    // Any thread: every entry's tick, no other field (the recording thread may be writing one).
    access_memo_voids.fetch_add(1, std::memory_order_seq_cst);
    for (AccessMemo& entry : access_memo) {
        entry.tick.store(0, std::memory_order_seq_cst);
    }
}

void DirectMemory::OrphanRun(u64 first, u64 count) {
    // Under owned_mutex. The lease memos over them go (LeaseKnown sees the bump).
    BeginLowering(first, first + count - 1, true);
    u64 tick = 0;
    for (u64 p = first; p < first + count && p < backing_pages; ++p) {
        if ((page_flags[p] & MODE_MASK) == 0) {
            continue;
        }
        page_flags[p] |= ORPHAN | STALE;
        tick = (std::max)(tick, (std::max)(wt.Point(p), rt.Point(p)));
    }
    QueueRelease(first, count, tick);
    if (!orphan_memo_voided) {
        orphan_memo_voided = true;
        InvalidateAccessMemo();
    }
}

void DirectMemory::AcknowledgeProtection() {
    // Whole acknowledgements in turn: a caller that finds the flag taken by one still running
    // (the submitting worker vs the recording thread) must not submit before it completed.
    std::scoped_lock ack_lock{ack_mutex};
    // A revalidation outstanding on any thread (lease reports taken, protections not yet
    // installed again) is waited for; else the ownership lock is not needed here.
    if (lost_revalidated.load() != lost_reported.load()) [[unlikely]] {
        std::scoped_lock lock{owned_mutex};
        RevalidateLeases();
    }
    const bool ack = needs_ack.exchange(false);
    if (!ack) {
        return;
    }
    Perf::Add(Perf::Counter::DirectLeaseRevokes);
    Perf::ScopedUs revoke_us{Perf::Counter::DirectLeaseRevokeUs};
    device_memory->AcknowledgeLeases();
}

bool DirectMemory::TickDone(u64 tick) {
    return Done(tick);
}

bool DirectMemory::Done(u64 tick) {
    return tick == 0 || scheduler.IsFreeRecorded(tick);
}

namespace {
size_t MemoIndex(u64 first, u64 last, size_t entries) {
    return static_cast<size_t>((first * 0x9E3779B1ULL) ^ last) % entries;
}

/// A host reservation's lock-free view: valid | write | last page | first page.
constexpr u64 HOST_VALID = u64{1} << 63;
constexpr u64 HOST_WRITE = u64{1} << 62;
constexpr u64 HOST_PAGE_MASK = (u64{1} << 31) - 1;
} // namespace

void DirectMemory::LeaseRuns::Add(u64 page, u64 page_da, u8 page_mode, u8 old_mode,
                                   bool was_kept) {
    if (count == 0 || page_mode != mode || page_da != da + count || page != backing + count) {
        Flush();
        da = page_da;
        backing = page;
        mode = page_mode;
        reports = self.lost_reported.load();
    }
    ++count;
    if (Perf::enabled && old_mode != page_mode && old_mode <= 2 && page_mode <= 2) {
        static constexpr std::array<std::array<u8, 3>, 3> move_index{{
            {0, 0, 1}, // from 0: to 1, to 2
            {4, 0, 2}, // from 1: to 0, to 2
            {5, 3, 0}, // from 2: to 0, to 1
        }};
        ++moves[move_index[old_mode][page_mode]];
    }
    if (lowering) {
        pages.push_back({page, self.g_done[page], old_mode, was_kept});
    }
}

void DirectMemory::LeaseRuns::Flush() {
    if (count == 0) {
        return;
    }
    const u64 run_count = std::exchange(count, u64{0});
    const std::array<u32, 6> run_moves = std::exchange(moves, {});
    if (lowering && (self.lost_reported.load() != reports ||
                     self.lost_any.load(std::memory_order_acquire))) {
        // A lease report since the run began, or one not revalidated yet: `da` may be stale. Nothing goes through it;
        // a downgrade is undone (the page keeps its installed mode and is looked at again after
        // the revalidation), a release stays forgotten (a lease bit left over faults once and is
        // cleared).
        for (const LoweredPage& lowered : pages) {
            if ((self.page_flags[lowered.page] & MODE_MASK) != 0) {
                self.ChangeMode(lowered.page, lowered.old_mode, nullptr);
                self.g_done[lowered.page] = lowered.old_g_done;
                if (lowered.kept) {
                    self.SetKept(lowered.page); // a lazy keep undone stays one
                }
            }
        }
        pages.clear();
        discarded = true;
        return;
    }
    for (const LoweredPage& lowered : pages) {
        if (mode == 1 && self.g_done[lowered.page] != lowered.old_g_done) {
            Perf::Add(Perf::Counter::StickyGKib, PAGE_SIZE >> 10); // G -> R applied
        }
    }
    pages.clear();
    constexpr u64 KIB = PAGE_SIZE >> 10;
    if (inject && !lowering && !rearm && mode != 0 &&
        ++self.nolease_count % self.nolease_every == 0) [[unlikely]] {
        // EDEN_NX2_DIRECT_TEST=nolease: every n-th arming run, as one that missed every page:
        // nothing installed, the caller refuses.
        missed.unattached += run_count;
        missed_lo = (std::min)(missed_lo, da);
        missed_hi = (std::max)(missed_hi, da + run_count);
        return;
    }
    // On the backing pages ArmLocked recorded: a device page mapping another one now (a remap
    // since the caller resolved it) is a miss, not a lease on the wrong page.
    // An admitting run (admit) checks every page for aliases, also one whose entry has the bits
    // already (Hv::Vm::MarkLeased).
    const u8 mode_flags =
        static_cast<u8>(mode | (admit && mode != 0 ? Common::Nx2Direct::LEASE_ADMIT : 0));
    const Common::Nx2Direct::LeaseMiss miss = self.device_memory->MarkLeased(
        da << PAGE_BITS, run_count << PAGE_BITS, mode_flags, backing << PAGE_BITS);
    Perf::Add(static_cast<Perf::Counter>(counter));
    if (Perf::enabled) {
        for (u32 i = 0; i < run_moves.size(); ++i) {
            if (run_moves[i] != 0) {
                Perf::Add(static_cast<Perf::Counter>(static_cast<u32>(Perf::Counter::LcLease01) + i),
                          run_moves[i]);
            }
        }
    }
    if (lowering || !miss.Any()) [[likely]] {
        return;
    }
    if (rearm) {
        // Revalidation's re-install of in-flight leases (or ArmLocked's restore): the guest
        // remapped or unmapped what the GPU still uses. Counted, and the run's pages become
        // orphans: their protection is not what the bookkeeping says, so the next admission
        // over them installs and verifies again instead of taking them as armed.
        Perf::Add(Perf::Counter::LeaseRearmMissedKib, miss.Pages() * KIB);
        self.OrphanRun(backing, run_count);
        return;
    }
    // An arming run: the caller refuses its direct use (ArmLocked fails).
    missed += miss;
    missed_lo = (std::min)(missed_lo, da);
    missed_hi = (std::max)(missed_hi, da + run_count);
    Perf::Add(Perf::Counter::LeaseMissUnattachedKib, miss.unattached * KIB);
    Perf::Add(Perf::Counter::LeaseMissUnmappedKib, miss.unmapped * KIB);
    Perf::Add(Perf::Counter::LeaseMissPaKib, miss.pa * KIB);
    Perf::Add(Perf::Counter::LeaseMissAliasedKib, miss.aliased * KIB);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_CRITICAL(Render_Vulkan,
                     "nx2direct: lease on device {:#x}+{:#x} (mode {}) not installed on {} "
                     "unattached, {} unmapped, {} remapped, {} aliased pages",
                     da << PAGE_BITS, run_count << PAGE_BITS, mode, miss.unattached,
                     miss.unmapped, miss.pa, miss.aliased);
    }
}

void DirectMemory::ChangeMode(u64 page, u8 mode, LeaseRuns* runs) {
    u8& flags = page_flags[page];
    const u8 from = flags & MODE_MASK;
    if (from == mode) {
        return;
    }
    const bool orphan = (flags & ORPHAN) != 0;
    const u64 granule = page / GRANULE_PAGES;
    const bool was_kept = (flags & KEPT) != 0;
    if (was_kept) {
        // Any mode change ends a lazy keep.
        flags &= static_cast<u8>(~KEPT);
        kept_pages.fetch_sub(1, std::memory_order_relaxed);
        if (from == 2) {
            kept2_bytes.fetch_sub(PAGE_SIZE, std::memory_order_relaxed);
        }
    }
    if (from == 0) {
        // seq_cst: a backing change's lock-free gate (BackingChanged) that misses this page
        // owned is ordered before the admission's stamp and lease (it then sees the void).
        granule_owned[granule].fetch_add(1, std::memory_order_seq_cst);
        armed_bytes.fetch_add(PAGE_SIZE, std::memory_order_relaxed);
    }
    if (from == 1) {
        r_armed_bytes.fetch_sub(PAGE_SIZE, std::memory_order_relaxed);
    }
    if (mode == 1) {
        r_armed_bytes.fetch_add(PAGE_SIZE, std::memory_order_relaxed);
    }
    if (mode == 0) {
        granule_owned[granule].fetch_sub(1, std::memory_order_relaxed);
        armed_bytes.fetch_sub(PAGE_SIZE, std::memory_order_relaxed);
        flags = 0; // forgotten: ORPHAN and STALE go with the owner
    } else {
        flags = static_cast<u8>((flags & ~MODE_MASK) | mode);
    }
    if (runs != nullptr && !orphan) {
        runs->Add(page, page_da[page], mode, from, was_kept);
    }
}

void DirectMemory::BeginLowering(u64 first, u64 last, bool below_one) {
    DisarmBump(first, last, below_one);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void DirectMemory::DisarmBump(u64 first, u64 last, bool below_one) {
    const u64 seq = ++disarm_seq;
    for (u64 g = first / GRANULE_PAGES; g <= last / GRANULE_PAGES; ++g) {
        disarm2_granule[g].store(seq, std::memory_order_relaxed);
        if (below_one) {
            disarm1_granule[g].store(seq, std::memory_order_relaxed);
        }
    }
    for (u64 b = first / BLOCK_PAGES; b <= last / BLOCK_PAGES; ++b) {
        disarm2_block[b].store(seq, std::memory_order_relaxed);
        if (below_one) {
            disarm1_block[b].store(seq, std::memory_order_relaxed);
        }
    }
}

bool DirectMemory::HostReservedLockFree(u64 first, u64 last, bool write) const {
    if (host_active.load() == 0) [[likely]] {
        return false;
    }
    for (const std::atomic<u64>& slot : host_ranges) {
        const u64 range = slot.load(std::memory_order_relaxed);
        if ((range & HOST_VALID) == 0) {
            continue;
        }
        const u64 slot_first = range & HOST_PAGE_MASK;
        const u64 slot_last = (range >> 31) & HOST_PAGE_MASK;
        if (slot_first <= last && first <= slot_last && (write || (range & HOST_WRITE) != 0)) {
            return true;
        }
    }
    return false;
}

bool DirectMemory::LeaseKnown(u64 first, u64 last, u8 wanted) {
    const LeaseMemo& memo = lease_memo[MemoIndex(first, last, lease_memo.size())];
    if (memo.first != first || memo.last != last || memo.wanted < wanted) {
        return false;
    }
    // After the caller's fence: a lowering since the memo bumped its granule and block.
    const auto moved = [&](const std::atomic<u64>* below_one, const std::atomic<u64>* below_two,
                           u64 index) {
        return below_one[index].load(std::memory_order_relaxed) > memo.seq ||
               (wanted == 2 && below_two[index].load(std::memory_order_relaxed) > memo.seq);
    };
    for (u64 g = first / GRANULE_PAGES; g <= last / GRANULE_PAGES; ++g) {
        if (!moved(disarm1_granule, disarm2_granule, g)) [[likely]] {
            continue;
        }
        const u64 b_first = (std::max)(first, g * GRANULE_PAGES) / BLOCK_PAGES;
        const u64 b_last = (std::min)(last, g * GRANULE_PAGES + GRANULE_PAGES - 1) / BLOCK_PAGES;
        for (u64 b = b_first; b <= b_last; ++b) {
            if (moved(disarm1_block, disarm2_block, b)) {
                return false;
            }
        }
    }
    return true;
}

bool DirectMemory::ArmLocked(u64 first, u64 last, u64 dpage, u8 wanted, u64 tick,
                             bool refusable, std::pair<u64, u64>& missed) {
    LeaseRuns runs{.self = *this,
                   .counter = static_cast<u32>(Perf::Counter::DirectProtects),
                   .admit = true};
    runs.inject = refusable && nolease_every != 0;
    arm_undo.clear();
    arm_undo.reserve((std::min<u64>)(last - first + 1, ARM_UNDO_KEEP));
    const auto remember = [&](u64 p) {
        arm_undo.push_back({.page = p,
                            .owned_since = owned_since[p],
                            .g_done = g_done[p],
                            .da = page_da[p],
                            .flags = page_flags[p]});
    };
    bool installed = false;
    // Pages already armed enough, 8 at a time (MODE_MASK | ORPHAN of each byte).
    constexpr u64 LOW = 0x0101010101010101ULL;
    const auto all_armed = [wanted](u64 word) {
        if (wanted == 2) {
            return (word & (LOW * 7)) == LOW * 2;
        }
        return (word & (LOW * ORPHAN)) == 0 && ((word | (word >> 1)) & LOW) == LOW;
    };
    for (u64 p = first; p <= last;) {
        if ((p & 7) == 0 && p + 8 <= last + 1) {
            u64 word;
            std::memcpy(&word, page_flags + p, sizeof(word));
            if (all_armed(word)) {
                runs.Flush();
                if (runs.missed.Any()) [[unlikely]] {
                    break; // refused: nothing more installed
                }
                p += 8;
                continue;
            }
        }
        u8& flags = page_flags[p];
        const u8 mode = flags & MODE_MASK;
        const u64 da = dpage + (p - first);
        if (mode == 0) {
            remember(p);
            owned_since[p] = tick;
            g_done[p] = 0;
            page_da[p] = static_cast<u32>(da);
            ChangeMode(p, wanted, &runs);
            installed = true;
        } else if ((flags & ORPHAN) != 0) {
            // A current device address again: the mode left unknown as installed goes in again.
            remember(p);
            page_da[p] = static_cast<u32>(da);
            flags &= static_cast<u8>(~ORPHAN);
            const u8 target = (std::max)(mode, wanted);
            ChangeMode(p, target, nullptr);
            runs.Add(p, da, target, mode);
            installed = true;
        } else if (mode < wanted) {
            remember(p);
            ChangeMode(p, wanted, &runs);
            installed = true;
        } else {
            runs.Flush();
        }
        ++p;
        if (runs.missed.Any()) [[unlikely]] {
            // Refused: the run being built is not installed (its pages are undone below).
            runs.count = 0;
            runs.pages.clear();
            runs.moves = {};
            break;
        }
    }
    runs.Flush();
    if (installed) {
        needs_ack.store(true);
    }
    // An undo list over 64K pages (256 MiB) is not kept; up to it, G re-arms of large bindings
    // every tick reuse it.
    SCOPE_EXIT {
        if (arm_undo.capacity() > ARM_UNDO_KEEP) {
            std::vector<ArmUndo>{}.swap(arm_undo);
        }
    };
    if (runs.missed.Any()) [[unlikely]] {
        missed = {runs.missed_lo, runs.missed_hi};
        // Every page as before this call, and its guest entry put back to the mode it had (the
        // runs that did install went through the device address armed with now): an entry
        // stricter than its page's bookkeeping would fault without end.
        orphan_memo_voided = false;
        LeaseRuns restore{.self = *this,
                          .counter = static_cast<u32>(Perf::Counter::DirectUnprotects),
                          .rearm = true};
        for (const ArmUndo& undo : arm_undo) { // ascending pages
            const u64 p = undo.page;
            const u32 used_da = page_da[p];
            const u8 armed_mode = page_flags[p] & MODE_MASK;
            const u8 old_mode = undo.flags & MODE_MASK;
            ChangeMode(p, old_mode, nullptr);
            page_flags[p] = static_cast<u8>(undo.flags & ~KEPT);
            if ((undo.flags & KEPT) != 0) {
                SetKept(p); // its counts as before
            }
            page_da[p] = undo.da;
            owned_since[p] = undo.owned_since;
            g_done[p] = undo.g_done;
            restore.Add(p, used_da, old_mode, armed_mode);
        }
        restore.Flush();
        return false;
    }
    lease_memo[MemoIndex(first, last, lease_memo.size())] =
        LeaseMemo{.first = first, .last = last, .seq = disarm_seq, .wanted = wanted};
    return true;
}

bool DirectMemory::BackingChanged(u64 offset, u64 size, Common::Nx2Direct::BackingChange change,
                                  Common::Nx2Direct::BackingInFlightFn in_flight, void* ctx) {
    using Common::Nx2Direct::BackingChange;
    if (!available || size == 0 || offset >= backing_size) {
        return true;
    }
    const u64 end = (std::min)(offset + size, backing_size);
    const u64 first = offset >> PAGE_BITS;
    const u64 last = (end - 1) >> PAGE_BITS;
    const bool mapping = change != BackingChange::Unmapped;
    if (!mapping) {
        // The caller dropped the counts: ordered before the gate below, as a mapping's fence
        // after it raised them.
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const auto& test = Common::Nx2Direct::Test();
    static std::atomic<u64> unmapped_calls{};
    static std::atomic<u64> mapping_calls{};
    // The mapping wait tokens skip the recording thread's mappings (nx2:gpu's fresh GPU-only
    // backing): a wait there is the real lifetime fault, never injected.
    const bool recorder =
        Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder;
    const u64 call =
        mapping && recorder ? 0 : (mapping ? mapping_calls : unmapped_calls).fetch_add(1) + 1;
    if (mapping && test.retirestuck_every != 0 && call == test.retirestuck_every) [[unlikely]] {
        // EDEN_NX2_DIRECT_TEST=retirestuck: a tick that never completes (the lifetime fault).
        return WaitBacking(offset, end - offset, ~u64{0} >> 1);
    }
    if (mapping && test.aliaswait_every != 0 && call != 0 && call % test.aliaswait_every == 0)
        [[unlikely]] {
        // EDEN_NX2_DIRECT_TEST=aliaswait: the oldest incomplete tick, when it is submitted
        // already (the recording thread is not needed for it).
        auto& master = scheduler.GetMasterSemaphore();
        master.Refresh();
        const u64 tick = master.KnownGpuTick() + 1;
        if (scheduler.RecordedTick(tick) < master.CurrentTick() &&
            !WaitBacking(offset, end - offset, tick)) {
            return false;
        }
    }
    if (!mapping && test.retirehold_every != 0 && call % test.retirehold_every == 0 &&
        in_flight != nullptr) [[unlikely]] {
        // EDEN_NX2_DIRECT_TEST=retirehold: the first 64 pages reported in flight at the current
        // tick (the kernel holds them until it is done).
        in_flight(ctx, offset, (std::min<u64>)(end - offset, 64 * PAGE_SIZE),
                  scheduler.CurrentTick());
    }
    // Lock-free gate: nothing owned in the range's granules (most mapping changes). The owning
    // ChangeMode's seq_cst increment and the caller's fence after its count change order an
    // admission against this read: either it is seen here, or the admission sees the counts.
    bool owned = false;
    for (u64 g = first / GRANULE_PAGES; g <= last / GRANULE_PAGES && !owned; ++g) {
        owned = granule_owned[g].load(std::memory_order_relaxed) != 0;
    }
    if (change == BackingChange::MappingAlias) {
        // Every device page mapping the backing pages (the physical-to-device reverse map): not
        // direct any more (class S for good: the new guest VA could not be leased).
        Common::ScratchBuffer<u32> scratch;
        u64 demoted = 0;
        for (u64 page = offset; page < end; page += PAGE_SIZE) {
            device_memory->ApplyOpOnPAddr(page, scratch, [&](DAddr daddr) {
                if (daddr == 0) {
                    return;
                }
                const DAddr dpage = Common::AlignDown(daddr, PAGE_SIZE);
                if (Direct::Pages::AnyIn(dpage, PAGE_SIZE)) {
                    Direct::Pages::Demote(dpage, PAGE_SIZE, Direct::Pages::Source::Lease);
                    demoted += PAGE_SIZE;
                }
            });
        }
        if (demoted != 0) {
            Perf::Add(Perf::Counter::AliasDemotedKib, demoted >> 10);
        }
    }
    if (!owned) [[likely]] {
        return true;
    }
    u64 newest = 0;
    {
        std::scoped_lock lock{owned_mutex};
        RevalidateLeases();
        Perf::Add(Perf::Counter::RetireVoidCalls);
        // Only owned pages of the range need the void: an admission of a page not owned yet
        // takes this lock (ArmLocked) and verifies its lease against the counts the caller
        // changed. None (other pages of the granules are owned): no bump, no memo void.
        bool any_owned = false;
        for (u64 p = first; p <= last && !any_owned; ++p) {
            if (granule_owned[p / GRANULE_PAGES].load(std::memory_order_relaxed) == 0) {
                p = (p / GRANULE_PAGES + 1) * GRANULE_PAGES - 1; // the rest of the granule
                continue;
            }
            any_owned = (page_flags[p] & MODE_MASK) != 0;
        }
        if (!any_owned) {
            Perf::Add(Perf::Counter::RetireVoidSkips);
            return true;
        }
        // The void: no admission takes the pages as armed from now on (LeaseKnown sees the bump,
        // the access memo is void); the next one installs and verifies (MarkLeased with
        // LEASE_ADMIT), and is refused over a mapping that is gone or aliased.
        DisarmBump(first, last, true);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        InvalidateAccessMemo();
        u64 run_first = 0;
        u64 run_count = 0;
        u64 run_tick = 0;
        const auto report = [&] {
            if (run_count != 0) {
                QueueRelease(run_first, run_count, run_tick);
                if (change == BackingChange::Unmapped && in_flight != nullptr) {
                    in_flight(ctx, run_first << PAGE_BITS, run_count << PAGE_BITS, run_tick);
                }
                run_count = 0;
            }
        };
        u64 forgot = 0;
        u64 orphaned = 0;
        for (u64 p = first; p <= last; ++p) {
            if (granule_owned[p / GRANULE_PAGES].load(std::memory_order_relaxed) == 0) {
                report();
                p = (p / GRANULE_PAGES + 1) * GRANULE_PAGES - 1; // the rest of the granule
                continue;
            }
            u8& flags = page_flags[p];
            if ((flags & MODE_MASK) == 0) {
                report();
                continue;
            }
            const u64 tick = (std::max)(wt.Point(p), rt.Point(p));
            if (Done(tick)) {
                // Settled: forgotten (a lease bit left behind faults once and is cleared).
                ChangeMode(p, 0, nullptr);
                ++forgot;
                report();
                continue;
            }
            // In flight: its GPU work keeps the protection that is installed, but nothing goes
            // through `da` any more; forgotten once the work completed.
            flags |= ORPHAN | STALE;
            ++orphaned;
            newest = (std::max)(newest, tick);
            if (run_count != 0 && p == run_first + run_count) {
                ++run_count;
                run_tick = (std::max)(run_tick, tick);
            } else {
                report();
                run_first = p;
                run_count = 1;
                run_tick = tick;
            }
        }
        report();
        Perf::Add(Perf::Counter::RetireForgotKib, forgot * (PAGE_SIZE >> 10));
        Perf::Add(Perf::Counter::RetireOrphanedKib, orphaned * (PAGE_SIZE >> 10));
    }
    if (change == BackingChange::Unmapped || newest == 0) {
        return true; // an unmap never waits: the kernel holds the reported runs
    }
    // A new mapping onto in-flight backing waits for that work before it is published.
    return WaitBacking(offset, end - offset, newest);
}

bool DirectMemory::WaitBacking(u64 offset, u64 size, u64 tick) {
    auto& master = scheduler.GetMasterSemaphore();
    const auto fault = [&](const char* why) {
        master.Refresh();
        LOG_CRITICAL(Render_Vulkan,
                     "nx2direct: lifetime fault ({}): guest backing {:#x}+{:#x} mapped while GPU "
                     "work over it is in flight: tick {}, recorded {}, current {}, GPU {}, "
                     "recorder in kernel {}",
                     why, offset, size, tick, scheduler.RecordedTick(tick), master.CurrentTick(),
                     master.KnownGpuTick(),
                     Common::Nx2Direct::g_recorder_in_kernel.load(std::memory_order_relaxed));
        AssertFatalImpl();
    };
    if (master.Cancelled()) [[unlikely]] {
        return false;
    }
    if (Common::Nx2Direct::g_gpu_stopping.load(std::memory_order_acquire)) {
        return !master.Cancelled();
    }
    if (Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder) {
        fault("on the recording thread"); // it would wait for itself
    }
    Perf::Add(Perf::Counter::RetireWaits);
    const auto start = std::chrono::steady_clock::now();
    auto next_error = std::chrono::milliseconds{100};
    u64 slept_unsubmitted = 0; // the tick last slept on unsubmitted (its submission's lag)
    for (u32 rounds = 0;; ++rounds) {
        if (master.Cancelled()) [[unlikely]] {
            return false; // no new alias may escape the existing holds
        }
        master.Refresh();
        const u32 gpu_seen = master.GpuGeneration(); // before Done's look (WaitGpu)
        if (slept_unsubmitted != 0 && slept_unsubmitted < master.CurrentTick()) {
            if (Perf::enabled) {
                Perf::WakeLagSince(Perf::WakeSite::Retire, Perf::submit_stamps,
                                   slept_unsubmitted);
            }
            slept_unsubmitted = 0;
        }
        if (Done(tick)) {
            break;
        }
        if (Common::Nx2Direct::g_gpu_stopping.load(std::memory_order_acquire)) {
            static std::atomic<bool> logged{};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_WARNING(Render_Vulkan, "nx2direct: guest backing {:#x}+{:#x} mapped during "
                                           "shutdown with GPU work in flight (not waited)",
                            offset, size);
            }
            break;
        }
        const auto waited = std::chrono::steady_clock::now() - start;
        if (waited > std::chrono::seconds{10}) {
            fault("10 s");
        }
        if (waited > next_error) {
            next_error += std::chrono::seconds{1};
            LOG_ERROR(Render_Vulkan,
                      "nx2direct: guest backing {:#x}+{:#x} mapping waits for tick {} for {} ms",
                      offset, size, tick,
                      std::chrono::duration_cast<std::chrono::milliseconds>(waited).count());
        }
        // As WaitTickFromGuest, polled: an unsubmitted tick is submitted by the GPU thread. The
        // request never blocks (the recorder may wait for this thread's page-table lock), so the
        // deadline and the shutdown check above always run again.
        const u64 recorded = scheduler.RecordedTick(tick);
        const u64 current = master.CurrentTick();
        Perf::WakeRound(Perf::WakeSite::Retire, rounds);
        if (recorded >= current) {
            RequestSubmit(recorded);
            slept_unsubmitted = recorded;
            master.WaitSubmit(current, std::chrono::microseconds{50});
        } else {
            master.WaitGpu(gpu_seen, std::chrono::microseconds{50});
        }
    }
    Perf::Add(Perf::Counter::RetireWaitUs,
              static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count()));
    return !master.Cancelled();
}

namespace {
/// The releaser thread (ReleaserLoop): its own Enqueue does not wake it.
thread_local bool t_releaser = false;
} // namespace

void DirectMemory::QueueWriteRelease(u64 first, u64 count, u64 tick) {
    // (NoteGpuAccess queues reads only without sticky leases: the skip takes writes only)
    if (lazy_done && sticky_cap != 0 && !guest_reads_wait) {
        Perf::Add(Perf::Counter::DirectLazyDoneSkips);
        return;
    }
    QueueRelease(first, count, tick);
}

void DirectMemory::QueueRelease(u64 first, u64 count, u64 tick) {
    const std::pair<u64, u64> entry{first << 32 | count, tick};
    Enqueue(std::span{&entry, 1});
}

void DirectMemory::Enqueue(std::span<const std::pair<u64, u64>> entries) {
    if (entries.empty()) {
        return;
    }
    bool wake;
    {
        std::scoped_lock lock{queue_mutex};
        // Empty to non-empty: the releaser may have gone to sleep on the empty queue.
        wake = release_queue.empty();
        for (const auto& [key, tick] : entries) {
            const auto [it, inserted] = release_queue.try_emplace(key, tick);
            if (!inserted) {
                it->second = (std::min)(it->second, tick);
            }
        }
    }
    if (wake) {
        release_cv.notify_one();
    }
    if (!t_releaser) {
        // P1 wake: the releaser may sleep on the GPU progress generation; work
        // already done would wait for the next completion or its 1 ms bound. Not for the
        // releaser's own requeue (ProcessReleases), which would keep it from sleeping.
        for (const auto& [key, tick] : entries) {
            if (Done(tick)) {
                scheduler.GetMasterSemaphore().WakeGpuWaiters();
                break;
            }
        }
    }
}

void DirectMemory::ProcessReleases(bool all) {
    // Under owned_mutex.
    if (all) {
        LeaseRuns runs{.self = *this, .counter = static_cast<u32>(Perf::Counter::DirectUnprotects)};
        for (u64 g = 0; g < granule_count; ++g) {
            if (granule_owned[g].load(std::memory_order_relaxed) == 0) {
                continue;
            }
            const u64 end = (std::min)(backing_pages, (g + 1) * GRANULE_PAGES);
            for (u64 p = g * GRANULE_PAGES; p < end; ++p) {
                ChangeMode(p, 0, &runs);
            }
        }
        return;
    }
    // Device reports queued so far make their owners orphans before any completes.
    RevalidateLeases();
    std::vector<std::pair<u64, u64>> due; // (key, tick)
    {
        std::scoped_lock lock{queue_mutex};
        for (auto it = release_queue.begin(); it != release_queue.end();) {
            if (Done(it->second)) {
                due.emplace_back(it->first, it->second);
                it = release_queue.erase(it);
            } else {
                ++it;
            }
        }
    }
    std::vector<std::pair<u64, u64>> again;
    for (const auto& [key, tick] : due) {
        if (const u64 next = ReleaseRange(key >> 32, key & 0xffffffffULL); next != 0) {
            again.emplace_back(key, next);
        }
    }
    Enqueue(again);
    if (EvictDue()) {
        EvictSticky();
    }
}

u64 DirectMemory::ReleaseRange(u64 first, u64 count) {
    // Under owned_mutex. Completion rules per page:
    // - orphan: forgotten once its work is done;
    // - with sticky leases, written, not stale, no lease report pending: left as it is at write
    //   completion, once per write (KEPT; a guest fault lowers it, WaitOwnership);
    // - else written: 2 -> 1 at write completion while reads run, released at full completion;
    // - without sticky leases (cap 0): every queued page released at full completion.
    const u64 end = (std::min)(first + count, backing_pages);
    const bool reports = lost_any.load(std::memory_order_acquire);
    const bool lazy = sticky_cap != 0;
    u64 lazy_keeps = 0; // lc_lazy_keep, added once
    u64 next = 0;
    const auto later = [&next](u64 tick) {
        next = next == 0 ? tick : (std::min)(next, tick);
    };
    enum class Action : u8 { Forget, Release, Downgrade, Keep, LazyKeep };
    struct Change {
        u64 page;
        u64 write_tick;
        Action action;
    };
    std::vector<Change> changes;
    // Pages of a range mostly share their ticks: the last answers are kept.
    u64 memo_tick[2] = {~u64{0}, ~u64{0}};
    bool memo_done[2] = {};
    const auto done = [&](u64 tick, int slot) {
        if (tick != memo_tick[slot]) {
            memo_tick[slot] = tick;
            memo_done[slot] = Done(tick);
        }
        return memo_done[slot];
    };
    for (u64 p = first; p < end; ++p) {
        if ((p & 7) == 0 && p + 8 <= end) {
            u64 word;
            std::memcpy(&word, page_flags + p, sizeof(word));
            if (word == 0) {
                p += 7; // eight pages not owned
                continue;
            }
        }
        const u8 flags = page_flags[p];
        const u8 mode = flags & MODE_MASK;
        if (mode == 0) {
            continue;
        }
        const u64 w = wt.Point(p);
        const u64 r = rt.Point(p);
        const bool w_done = done(w, 0);
        const bool r_done = done(r, 1);
        if ((flags & ORPHAN) != 0) {
            if (w_done && r_done) {
                changes.push_back({p, w, Action::Forget});
            } else {
                later(w_done ? r : w);
            }
            continue;
        }
        const bool written = w >= owned_since[p] && w > g_done[p];
        if (!written && ((skip_read_only >> (flags & STALE)) & 1) != 0) {
            continue; // read-only: sticky (with lazy_done, not a STALE page)
        }
        if (!w_done) {
            later(w);
            continue;
        }
        const bool read = r >= owned_since[p];
        if (lazy && written && (flags & STALE) == 0 && !reports) {
            // Kept armed: the next write over it needs no new protection; a guest access faults
            // once and lowers it. As Keep where that changes nothing (read, mode 1).
            changes.push_back({p, w, read && mode == 1 ? Action::Keep : Action::LazyKeep});
            continue;
        }
        if (!r_done) {
            if (mode == 2) {
                changes.push_back({p, 0, Action::Downgrade}); // guest reads may go ahead
            }
            later(r);
            continue;
        }
        // Written only, stale, no sticky leases, or a report pending (its `da` may be stale:
        // forgotten without touching the protection, as an orphan is).
        changes.push_back({p, w, reports ? Action::Forget : Action::Release});
    }
    if (changes.empty()) {
        return next;
    }
    const bool below_one = std::ranges::any_of(changes, [](const Change& change) {
        return change.action == Action::Forget || change.action == Action::Release;
    });
    if (below_one || std::ranges::any_of(changes, [](const Change& change) {
            return change.action == Action::Downgrade;
        })) {
        BeginLowering(changes.front().page, changes.back().page, below_one);
    }
    LeaseRuns unprotect{.self = *this,
                        .counter = static_cast<u32>(Perf::Counter::DirectUnprotects),
                        .lowering = true};
    for (const Change& change : changes) {
        const u64 p = change.page;
        // Re-read after the fence: a tick stamped meanwhile keeps the page as it is.
        const u64 w = wt.Point(p);
        const u64 r = rt.Point(p);
        switch (change.action) {
        case Action::Forget:
        case Action::Release:
            if (!Done(w) || !Done(r)) {
                later((std::max)(w, r));
                continue;
            }
            // A lease report since the decision: `da` may be stale, never through it.
            if (change.action == Action::Forget || lost_any.load(std::memory_order_acquire)) {
                ChangeMode(p, 0, nullptr);
            } else {
                ChangeMode(p, 0, &unprotect);
            }
            break;
        case Action::Downgrade:
            if (!Done(w) || lost_any.load(std::memory_order_acquire)) {
                later(w); // after the revalidation (a report since the decision)
                continue;
            }
            ChangeMode(p, 1, &unprotect);
            if (change.write_tick != 0) {
                g_done[p] = change.write_tick; // StickyGKib once the run is emitted
            }
            break;
        case Action::Keep:
            g_done[p] = change.write_tick;
            Perf::Add(Perf::Counter::StickyGKib, PAGE_SIZE >> 10);
            break;
        case Action::LazyKeep:
            g_done[p] = change.write_tick;
            SetKept(p);
            ++lazy_keeps;
            break;
        }
    }
    unprotect.Flush();
    if (unprotect.discarded) {
        later(1); // again after the revalidation (done at once)
    }
    if (lazy_keeps != 0) {
        Perf::Add(Perf::Counter::LcLazyKeep, lazy_keeps);
    }
    return next;
}

void DirectMemory::SetKept(u64 p) {
    u8& flags = page_flags[p];
    if ((flags & KEPT) != 0) {
        return;
    }
    flags |= KEPT;
    kept_pages.fetch_add(1, std::memory_order_relaxed);
    if ((flags & MODE_MASK) == 2) {
        kept2_bytes.fetch_add(PAGE_SIZE, std::memory_order_relaxed);
    }
}

void DirectMemory::NoteCpuHot(DAddr addr, u64 size, bool host) {
    if (size == 0) {
        return;
    }
    if (Perf::DrawPrepStats()) [[unlikely]] {
        Direct::Pages::StampConflict(addr, size); // ssbo_demoted_age_* (measurement only)
    }
    Perf::Add(host ? Perf::Counter::HotEventsHost : Perf::Counter::HotEventsRFault);
    if (size > (u64{16} << 16)) {
        // A bulk write (a file load over a guessed lease) is no streamed ring: not hot.
        Perf::Add(Perf::Counter::HotBulkSkipped);
        return;
    }
    constexpr u64 GRANULES = u64{1} << 20;
    std::scoped_lock lock{cpu_hot_mutex};
    // Under the lock: an event that waited for it never moves a newer stamp back.
    const u64 frame = Direct::Pages::frame.load(std::memory_order_relaxed);
    for (u64 page = addr >> 12; page < (addr + size + 0xfff) >> 12; ++page) {
        const u64 granule = page >> 4;
        if (granule >= GRANULES) {
            break;
        }
        auto it = cpu_hot.find(granule);
        if (it == cpu_hot.end()) {
            if (cpu_hot.size() >= 256) {
                // The least recently hot one goes (its level kept as it is, flagged evicted: a
                // return after eviction is no return from cold). Not one hot this frame.
                auto oldest = cpu_hot.begin();
                for (auto at = cpu_hot.begin(); at != cpu_hot.end(); ++at) {
                    if (at->second.last_frame < oldest->second.last_frame) {
                        oldest = at;
                    }
                }
                if (oldest->second.last_frame >= frame) {
                    Perf::Add(Perf::Counter::HotTableFull);
                    return; // all of this frame's: the rest of the event stays untracked
                }
                cpu_hot_levels[oldest->first] = static_cast<u8>(oldest->second.level | 0x80);
                cpu_hot_bits[oldest->first >> 6].fetch_and(~(u64{1} << (oldest->first & 63)),
                                                           std::memory_order_relaxed);
                cpu_hot.erase(oldest);
                Perf::BumpDirectStateGen();
                Perf::Add(Perf::Counter::HotEvicted);
            }
            u8 level = 0;
            if (const auto known = cpu_hot_levels.find(granule); known != cpu_hot_levels.end()) {
                // Back after going cold: a longer expiry; back after eviction: the same.
                const bool evicted = (known->second & 0x80) != 0;
                const u8 old = static_cast<u8>(known->second & 0x7f);
                level = evicted ? old : static_cast<u8>((std::min)(old + 1, 4));
                cpu_hot_levels.erase(known);
            }
            it = cpu_hot.emplace(granule, HotGranule{.level = level}).first;
            cpu_hot_bits[granule >> 6].fetch_or(u64{1} << (granule & 63),
                                                std::memory_order_relaxed);
            cpu_hot_live.store(cpu_hot.size(), std::memory_order_relaxed);
            Perf::Add(Perf::Counter::HotNew);
        }
        it->second.last_frame = (std::max)(it->second.last_frame, frame);
        const u16 page_bit = static_cast<u16>(1U << (page & 15));
        if ((it->second.pages & page_bit) == 0) {
            it->second.pages |= page_bit;
            Perf::BumpDirectStateGen(); // a new hot page (CpuHotIn), also a new granule's first
        }
    }
}

bool DirectMemory::CpuHotIn(DAddr addr, u64 size) {
    if (cpu_hot_live.load(std::memory_order_relaxed) == 0 || size == 0) [[likely]] {
        return false;
    }
    constexpr u64 GRANULES = u64{1} << 20;
    const u64 first = addr >> 16;
    const u64 last = (std::min)((addr + size - 1) >> 16, GRANULES - 1);
    if (first > last) {
        return false;
    }
    // The gate: any hot granule in the range at all, a word (64 granules, 4 MiB) at a time.
    bool any = false;
    for (u64 word = first >> 6; word <= last >> 6 && !any; ++word) {
        const u64 lo = word == (first >> 6) ? (first & 63) : 0;
        const u64 hi = word == (last >> 6) ? (last & 63) : 63;
        const u64 mask = (hi == 63 ? ~u64{0} : ((u64{1} << (hi + 1)) - 1)) & (~u64{0} << lo);
        any = (cpu_hot_bits[word].load(std::memory_order_relaxed) & mask) != 0;
    }
    if (!any) {
        return false;
    }
    std::scoped_lock lock{cpu_hot_mutex};
    const u64 first_page = addr >> 12;
    const u64 last_page = (addr + size - 1) >> 12;
    for (u64 granule = first; granule <= last; ++granule) {
        if (((cpu_hot_bits[granule >> 6].load(std::memory_order_relaxed) >> (granule & 63)) &
             1) == 0) {
            continue;
        }
        const auto it = cpu_hot.find(granule);
        if (it == cpu_hot.end()) {
            continue;
        }
        const u64 lo = granule == (first_page >> 4) ? (first_page & 15) : 0;
        const u64 hi = granule == (last_page >> 4) ? (last_page & 15) : 15;
        const u32 mask = ((2U << hi) - 1) & ~((1U << lo) - 1);
        if ((it->second.pages & mask) != 0) {
            return true;
        }
    }
    return false;
}

void DirectMemory::ExpireCpuHot() {
    std::scoped_lock lock{cpu_hot_mutex};
    const u64 frame = Direct::Pages::frame.load(std::memory_order_relaxed);
    u64 pages = 0;
    for (auto it = cpu_hot.begin(); it != cpu_hot.end();) {
        if (frame - it->second.last_frame > (u64{8} << it->second.level)) {
            cpu_hot_levels[it->first] = it->second.level;
            cpu_hot_bits[it->first >> 6].fetch_and(~(u64{1} << (it->first & 63)),
                                                   std::memory_order_relaxed);
            it = cpu_hot.erase(it);
            Perf::BumpDirectStateGen();
            Perf::Add(Perf::Counter::HotExpired);
            continue;
        }
        pages += static_cast<u64>(std::popcount(it->second.pages));
        ++it;
    }
    if (cpu_hot_levels.size() > 4096) {
        cpu_hot_levels.clear();
    }
    cpu_hot_live.store(cpu_hot.size(), std::memory_order_relaxed);
    // Gauges (one TickFrame per frame).
    Perf::Add(Perf::Counter::HotGranules, cpu_hot.size());
    Perf::Add(Perf::Counter::HotPages, pages);
}

void DirectMemory::LeaseLostHook(u64 begin, u64 size, Common::Nx2Direct::LeaseLoss source) {
    DirectMemory* const self = instance;
    if (self == nullptr || size == 0) {
        return;
    }
    using Common::Nx2Direct::LeaseLoss;
    Perf::Add(source == LeaseLoss::GuestMap     ? Perf::Counter::LeaseLostGuestMap
              : source == LeaseLoss::GuestUnmap ? Perf::Counter::LeaseLostGuestUnmap
                                                : Perf::Counter::LeaseLostDevice);
    std::scoped_lock lock{self->lost_mutex};
    auto& lost = self->lost_leases;
    lost.push_back({.begin = begin, .size = size, .source = source});
    if (lost.size() > 4096) {
        // Full: one covering range per kind (device addresses, backing offsets), so no report's
        // kind is lost (a device report taken as a guest one would re-arm through stale `addr`).
        u64 bounds[2][2] = {{~u64{0}, 0}, {~u64{0}, 0}};
        for (const LostLease& entry : lost) {
            u64* const b = bounds[entry.source == LeaseLoss::Device ? 0 : 1];
            b[0] = (std::min)(b[0], entry.begin);
            b[1] = (std::max)(b[1], entry.begin + entry.size);
        }
        lost.clear();
        for (int kind = 0; kind < 2; ++kind) {
            if (bounds[kind][0] < bounds[kind][1]) {
                lost.push_back({.begin = bounds[kind][0],
                                .size = bounds[kind][1] - bounds[kind][0],
                                .source = kind == 0 ? LeaseLoss::Device : LeaseLoss::GuestMap});
            }
        }
        self->lost_overflow = true;
    }
    self->lost_reported.fetch_add(1);
    self->lost_any.store(true, std::memory_order_release);
    // In-flight leases (read-only ones are not queued) are installed again soon, not only at
    // the next acknowledgement. The releaser decides to sleep under queue_mutex.
    {
        std::scoped_lock queue_lock{self->queue_mutex};
    }
    self->release_cv.notify_one();
    self->scheduler.GetMasterSemaphore().WakeGpuWaiters(); // the releaser's sleep
}

void DirectMemory::Revalidate(std::span<const u64> pages, bool device) {
    // Under owned_mutex. Every outcome makes a memo over these pages false (forgotten, orphaned)
    // or re-installs protection that is already counted as armed.
    if (pages.empty()) {
        return;
    }
    for (size_t i = 0; i < pages.size();) {
        size_t j = i + 1;
        while (j < pages.size() && pages[j] == pages[j - 1] + 1) {
            ++j;
        }
        DisarmBump(pages[i], pages[j - 1], true);
        i = j;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    LeaseRuns rearm{.self = *this,
                    .counter = static_cast<u32>(Perf::Counter::DirectProtects),
                    .rearm = true,
                    .admit = true};
    u64 orphan_first = 0;
    u64 orphan_count = 0;
    u64 orphan_tick = 0;
    const auto queue_orphans = [&] {
        if (orphan_count != 0) {
            QueueRelease(orphan_first, orphan_count, orphan_tick);
            orphan_count = 0;
        }
    };
    for (const u64 p : pages) {
        u8& flags = page_flags[p];
        const u8 mode = flags & MODE_MASK;
        if (mode == 0) {
            continue;
        }
        const u64 w = wt.Point(p);
        const u64 r = rt.Point(p);
        if (!Done(w) || !Done(r)) {
            if (device) {
                // The guest still maps the backing page as before (its lease holds), but `da`
                // may reach another page now: never through it again. The access memo stays:
                // its entries are keyed by backing offset, and this backing keeps its protection
                // (a same-tick repeat over it is as protected as the use that made the entry);
                // the device-side change is the resolve's (a new slice for the new mapping).
                flags |= ORPHAN | STALE;
                Perf::Add(Perf::Counter::LeaseOrphanedKib, PAGE_SIZE >> 10);
                if (orphan_count != 0 && p == orphan_first + orphan_count) {
                    ++orphan_count;
                    orphan_tick = (std::min)(orphan_tick, (std::max)(w, r));
                } else {
                    queue_orphans();
                    orphan_first = p;
                    orphan_count = 1;
                    orphan_tick = (std::max)(w, r);
                }
            } else if ((flags & ORPHAN) != 0) {
                Perf::Add(Perf::Counter::LeaseOrphanLostKib, PAGE_SIZE >> 10);
            } else {
                rearm.Add(p, page_da[p], mode, mode);
                needs_ack.store(true);
                Perf::Add(Perf::Counter::LeaseRearmedKib, PAGE_SIZE >> 10);
            }
            continue;
        }
        // Settled: forgotten (a lease bit left behind faults once and is cleared).
        ChangeMode(p, 0, nullptr);
        Perf::Add(Perf::Counter::LeaseForgotKib, PAGE_SIZE >> 10);
    }
    queue_orphans();
}

void DirectMemory::RevalidateLeases() {
    if (!lost_any.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    std::vector<LostLease> drained;
    bool overflow;
    u64 reported;
    {
        std::scoped_lock lock{lost_mutex};
        drained.swap(lost_leases);
        overflow = std::exchange(lost_overflow, false);
        lost_any.store(false, std::memory_order_relaxed);
        reported = lost_reported.load();
    }
    // Revalidated (for AcknowledgeProtection) only once its re-installs and needs_ack are done.
    SCOPE_EXIT {
        lost_revalidated.store(reported);
    };
    orphan_memo_voided = false; // one access memo void for this revalidation's orphans
    Perf::Add(Perf::Counter::LeaseRevalidations);
    if (overflow) {
        Perf::Add(Perf::Counter::LeaseRevalidationOverflows);
    }
    using Common::Nx2Direct::LeaseLoss;
    // Device reports first (an owner they make an orphan is never re-armed through its `da`):
    // the device pages merged, then one scan of the owned pages' `da`.
    std::vector<std::pair<u64, u64>> device; // [first, last] device pages
    std::vector<u64> pages;
    for (const LostLease& lost : drained) {
        if (lost.source == LeaseLoss::Device && lost.size != 0) {
            device.emplace_back(lost.begin >> PAGE_BITS, (lost.begin + lost.size - 1) >> PAGE_BITS);
        }
    }
    if (!device.empty()) {
        std::ranges::sort(device);
        std::vector<std::pair<u64, u64>> merged;
        for (const auto& range : device) {
            if (!merged.empty() && range.first <= merged.back().second + 1) {
                merged.back().second = (std::max)(merged.back().second, range.second);
            } else {
                merged.push_back(range);
            }
        }
        for (u64 g = 0; g < granule_count; ++g) {
            if (granule_owned[g].load(std::memory_order_relaxed) == 0) {
                continue;
            }
            const u64 end = (std::min)(backing_pages, (g + 1) * GRANULE_PAGES);
            for (u64 p = g * GRANULE_PAGES; p < end; ++p) {
                if ((page_flags[p] & MODE_MASK) == 0 || (page_flags[p] & ORPHAN) != 0) {
                    continue;
                }
                const u64 da = page_da[p];
                const auto it = std::ranges::upper_bound(
                    merged, da, {}, [](const std::pair<u64, u64>& range) { return range.first; });
                if (it != merged.begin() && da <= std::prev(it)->second) {
                    pages.push_back(p);
                }
            }
        }
        Revalidate(pages, true);
    }
    // Backing offsets: the owned pages in the reported ranges.
    pages.clear();
    for (const LostLease& lost : drained) {
        if (lost.source == LeaseLoss::Device || lost.size == 0 || lost.begin >= backing_size) {
            continue;
        }
        const u64 last = (std::min)((lost.begin + lost.size - 1) >> PAGE_BITS, backing_pages - 1);
        for (u64 p = lost.begin >> PAGE_BITS; p <= last; ++p) {
            if (granule_owned[p / GRANULE_PAGES].load(std::memory_order_relaxed) == 0) {
                p = (p / GRANULE_PAGES + 1) * GRANULE_PAGES - 1; // the rest of the granule
                continue;
            }
            if ((page_flags[p] & MODE_MASK) != 0) {
                pages.push_back(p);
            }
        }
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    Revalidate(pages, false);
}

void DirectMemory::EvictSticky() {
    // Under owned_mutex. Settled mode-1 pages (and KEPT mode-2 ones) by
    // 64 KiB block, least recently read first.
    const auto evictable = [](u8 flags) {
        const u8 mode = flags & (MODE_MASK | ORPHAN);
        return mode == 1 || (mode == 2 && (flags & KEPT) != 0);
    };
    struct Candidate {
        u64 read_tick;
        u64 block;
    };
    std::vector<Candidate> blocks;
    for (u64 g = 0; g < granule_count; ++g) {
        if (granule_owned[g].load(std::memory_order_relaxed) == 0) {
            continue;
        }
        const u64 g_end = (std::min)(backing_pages, (g + 1) * GRANULE_PAGES);
        for (u64 b_first = g * GRANULE_PAGES; b_first < g_end; b_first += BLOCK_PAGES) {
            u64 newest = 0;
            bool any = false;
            for (u64 p = b_first; p < (std::min)(b_first + BLOCK_PAGES, g_end); ++p) {
                if (!evictable(page_flags[p])) {
                    continue;
                }
                const u64 r = rt.Point(p);
                if (!Done(r) || !Done(wt.Point(p))) {
                    continue;
                }
                any = true;
                newest = (std::max)(newest, r);
            }
            if (any) {
                blocks.push_back({newest, b_first / BLOCK_PAGES});
            }
        }
    }
    std::ranges::sort(blocks, {}, &Candidate::read_tick);
    const u64 target = sticky_cap / 4 * 3;
    bool evicted = false;
    LeaseRuns unprotect{.self = *this,
                        .counter = static_cast<u32>(Perf::Counter::DirectUnprotects),
                        .lowering = true};
    for (const Candidate& candidate : blocks) {
        if (StickyBytes() <= target) {
            break;
        }
        const u64 b_first = candidate.block * BLOCK_PAGES;
        const u64 b_last = (std::min)(backing_pages, b_first + BLOCK_PAGES) - 1;
        BeginLowering(b_first, b_last, true);
        for (u64 p = b_first; p <= b_last; ++p) {
            if (!evictable(page_flags[p]) || !Done(rt.Point(p)) || !Done(wt.Point(p))) {
                continue;
            }
            ChangeMode(p, 0, &unprotect);
            Perf::Add(Perf::Counter::StickyEvictKib, PAGE_SIZE >> 10);
            evicted = true;
        }
        unprotect.Flush();
    }
    evict_tried = !evicted;
}

void DirectMemory::ReleaserLoop(std::stop_token token) {
    Common::SetCurrentThreadName("DirectRelease");
    t_releaser = true;
    while (!token.stop_requested()) {
        {
            std::unique_lock lock{queue_mutex};
            // Settled sticky pages need no polling.
            release_cv.wait(lock, token, [this] {
                return !release_queue.empty() || pointers_live.load(std::memory_order_relaxed) ||
                       lost_any.load(std::memory_order_acquire) || EvictDue();
            });
        }
        if (token.stop_requested()) {
            break;
        }
        // Completion is a signaled value (KnownGpuTick after a refresh), never a timeout.
        auto& master = scheduler.GetMasterSemaphore();
        if (master.Cancelled()) [[unlikely]] {
            return; // retain the pending releases; a permanently cancelled wait must not spin
        }
        try {
            master.Refresh();
        } catch (const vk::Exception& exception) {
            if (exception.GetResult() != VK_ERROR_DEVICE_LOST) {
                // Out of memory for the query: try again after the wait's bound.
                static u32 logged{};
                if (logged++ < 8) {
                    LOG_WARNING(Render_Vulkan, "nx2direct: releaser GPU tick query failed: {}",
                                exception.what());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds{1});
                continue;
            }
            // No completion comes any more, so nothing queued here can be released: stop, as
            // the completion pump does; the GPU thread reports the loss at its next submit
            // (Device::ReportLoss). 2026-12-03: a Metal command buffer was refused GPU memory
            // past the Mac's limit (EDEN_NX2_VRAM_LIMIT_MIB) and the uncaught throw aborted.
            size_t queued;
            {
                std::scoped_lock lock{queue_mutex};
                queued = release_queue.size();
            }
            LOG_CRITICAL(Render_Vulkan,
                         "nx2direct: GPU device lost ({}): releaser stopped, {} releases left "
                         "queued; on macOS usually the GPU memory limit was hit",
                         exception.what(), queued);
            return;
        }
        // Before the looks below (WaitGpu): a completion, done work queued (Enqueue) or a lease
        // loss after it raises it, and the wait returns at once.
        const u32 gpu_seen = master.GpuGeneration();
        bool due = false;
        u64 due_recorded = 0; // EDEN_NX2_WAKE_STAMPS: the newest due work's tick (release lag)
        {
            std::scoped_lock lock{queue_mutex};
            for (const auto& [key, tick] : release_queue) {
                if (Done(tick)) {
                    due = true;
                    if (!Perf::wake_stamps) {
                        break;
                    }
                    due_recorded = (std::max)(due_recorded, scheduler.RecordedTick(tick));
                }
            }
        }
        if (due) {
            Perf::Add(Perf::WakeCounter(Perf::WakeSite::Release, 0));
            if (due_recorded != 0) {
                Perf::WakeLagSince(Perf::WakeSite::Release, Perf::complete_stamps, due_recorded);
            }
        }
        if (due || lost_any.load(std::memory_order_acquire) || EvictDue()) {
            std::scoped_lock lock{owned_mutex};
            ProcessReleases(false);
        }
        if (pointers_live.load(std::memory_order_relaxed)) {
            std::scoped_lock pointer_lock{pointer_mutex};
            CheckPointers();
            pointers_live.store(!pointer_checks.empty(), std::memory_order_relaxed);
        }
        Perf::Add(Perf::WakeCounter(Perf::WakeSite::Release, 1));
        // Woken by the next completion (the pump), done work queued (Enqueue) or a lease loss;
        // the bound is for pointer checks and eviction.
        master.WaitGpu(gpu_seen, std::chrono::milliseconds{1});
    }
}

void DirectMemory::ServiceSubmitRequest() {
    if (!available || Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::Recorder) {
        return;
    }
    if (submit_requested_tick.load(std::memory_order_relaxed) >= scheduler.CurrentTick()) {
        AcknowledgeProtection();
        scheduler.Flush();
    }
}

bool DirectMemory::WaitTickFromGuest(u64 tick) {
    // A guest CPU thread can't submit: an unsubmitted tick is submitted in order on the GPU
    // thread, then waited for on the GPU (a real completion, no timeout counts).
    auto& master = scheduler.GetMasterSemaphore();
    const auto read_check = [&] {
        if (Perf::enabled) {
            const u64 gpu = master.KnownGpuTick();
            Perf::WakeReadCheck(scheduler.RecordedTick(tick), gpu, tick, "guest");
        }
    };
    for (u32 rounds = 0;; ++rounds) {
        // GPU tick, then current tick, then RecordedTick (the invariant: GPU tick before current
        // tick): a submit between the reads lifts `recorded` past both, so a stale value falls to
        // the request-a-submit path instead of passing as done or submitted.
        const u64 gpu = master.KnownGpuTick();
        const u64 current = master.CurrentTick();
        const u64 recorded = scheduler.RecordedTick(tick);
        if (rounds != 0 && recorded < current && Perf::enabled) {
            Perf::WakeLagSince(Perf::WakeSite::Guest, Perf::submit_stamps, recorded);
        }
        if (recorded <= gpu) {
            read_check();
            return true;
        }
        if (recorded < current) {
            if (!master.Wait(recorded)) [[unlikely]] {
                return false;
            }
            read_check();
            return true;
        }
        // Emulation ends: the GPU thread submits nothing more (a service handler waiting here
        // kept its server, and the shutdown that stops it, waiting for good).
        if (master.Cancelled() || Common::Nx2Direct::g_gpu_stopping.load(std::memory_order_acquire)) {
            return false;
        }
        RequestSubmit(recorded);
        Perf::WakeRound(Perf::WakeSite::Guest, rounds);
        master.WaitSubmit(current, std::chrono::microseconds{50});
    }
}

void DirectMemory::RequestSubmit(u64 recorded) {
    // The requester never waits for the GPU thread's lock, queue space or the command
    // (GPU::TryRunInOrder); only the short leaf mutexes it notifies under remain, accepted.
    u64 requested = submit_requested_tick.load(std::memory_order_relaxed);
    if (requested < recorded &&
        submit_requested_tick.compare_exchange_strong(requested, recorded) && submit_requester &&
        !submit_requester()) {
        // Not queued now (the GPU thread's queue locked or full): taken back unless raised since,
        // so the next poll asks again. The recorder's own service (ServiceSubmitRequest) may
        // still have seen it; a spare flush then is harmless.
        u64 expected = recorded;
        submit_requested_tick.compare_exchange_strong(expected, requested);
    }
}

void DirectMemory::WaitTickFromFront(u64 tick) {
    Perf::Add(Perf::Counter::PrepFrontGpuWaits);
    const auto start = std::chrono::steady_clock::now();
    auto& split = VideoCommon::GpuSplit::Get();
    auto& master = scheduler.GetMasterSemaphore();
    for (u32 round = 0;; ++round) {
        // In WaitTickFromGuest's order: GPU tick, current tick, then RecordedTick.
        const u64 gpu = master.KnownGpuTick();
        const u64 current = master.CurrentTick();
        const u64 recorded = scheduler.RecordedTick(tick);
        if (round > 64 && recorded < current && Perf::enabled) { // slept (below) first
            Perf::WakeLagSince(Perf::WakeSite::Front, Perf::submit_stamps, recorded);
        }
        if (recorded <= gpu) {
            break;
        }
        if (recorded < current) {
            if (!master.Wait(recorded)) [[unlikely]] {
                return;
            }
            break;
        }
        if (master.Cancelled()) [[unlikely]] {
            return;
        }
        // Still recorded by the back: it submits it at its next service (after each packet,
        // or now when woken), the queued packets made visible first.
        u64 requested = submit_requested_tick.load(std::memory_order_relaxed);
        while (requested < recorded &&
               !submit_requested_tick.compare_exchange_weak(requested, recorded)) {
        }
        split.Publish();
        split.Kick();
        if (round < 64) {
            std::this_thread::yield();
        } else {
            Perf::WakeRound(Perf::WakeSite::Front, round - 64);
            master.WaitSubmit(current, std::chrono::microseconds{20});
        }
    }
    if (Perf::enabled) {
        const u64 gpu = master.KnownGpuTick();
        Perf::WakeReadCheck(scheduler.RecordedTick(tick), gpu, tick, "front");
        const auto elapsed = std::chrono::steady_clock::now() - start;
        Perf::Add(Perf::Counter::PrepFrontGpuWaitUs,
                  static_cast<u64>(
                      std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()));
        split.AddFrontWait(static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()));
    }
}

bool DirectMemory::WaitOwnership(u64 paddr, bool is_write, void (*clear)(u64), u64 clear_arg) {
    const u64 page = paddr >> PAGE_BITS;
    u64 tick = 0;
    bool class_r_write = false;
    bool read_pending = false;
    bool in_reach = false;
    DAddr demote_addr = 0;
    u64 demote_size = 0;
    DAddr fault_addr = 0; // device address of the page (stats)
    {
        std::scoped_lock lock{owned_mutex};
        if (page >= backing_pages || (page_flags[page] & MODE_MASK) == 0) {
            if (clear != nullptr) {
                clear(clear_arg);
            }
            return false;
        }
        fault_addr = u64{page_da[page]} << PAGE_BITS;
        Perf::Add(is_write ? Perf::Counter::LcFaultWrite : Perf::Counter::LcFaultRead);
        const u64 w = wt.Point(page);
        const u64 r = rt.Point(page);
        tick = is_write ? (std::max)(w, r) : w;
        if (is_write && Done(w) && ReadOwned(page)) {
            // Only the page written: the rest of the range may never see a guest store, and
            // class S pages at the start of a native binding send all of it to the legacy copy.
            class_r_write = true;
            read_pending = !Done(r);
            in_reach = read_pending && !Done(xt.Point(page));
            demote_addr = u64{page_da[page]} << PAGE_BITS;
            demote_size = PAGE_SIZE;
        }
    }
    {
        const bool pending = !Done(tick);
        if (!pending) {
            Perf::Add(Perf::Counter::WkFaultDone);
        }
        if (class_r_write && read_pending) {
            // Before the wait: routers see the page hot while this fault stalls.
            NoteCpuHot(demote_addr, demote_size, false);
        }
        if (class_r_write) {
            Perf::Add(Perf::Counter::DirectRWriteFaults);
            Perf::Add(read_pending ? Perf::Counter::RFaultReadPending
                                   : Perf::Counter::RFaultReadDone);
            if (read_pending) {
                Perf::Add(in_reach ? Perf::Counter::RFaultInReach
                                   : Perf::Counter::RFaultGuessOnly);
            }
        } else {
            Perf::Add(Perf::Counter::DirectGFaults);
        }
        // EDEN_NX2_DRAWPREP_STATS: class G read faults by the source of the newest compute direct
        // write mark over the granule (g_read_fault_mark_*).
        std::optional<Perf::ScopedUs> mark_us;
        if (Perf::DrawPrepStats()) [[unlikely]] {
            if (!is_write) {
                const u8 source = Direct::Pages::MarkSourceAt(fault_addr);
                const u32 offset = source == 0 ? 4U : static_cast<u32>(source - 1);
                Perf::Add(static_cast<Perf::Counter>(
                    static_cast<u32>(Perf::Counter::GReadFaultMarkExact) + offset));
                if (pending) {
                    mark_us.emplace(static_cast<Perf::Counter>(
                        static_cast<u32>(Perf::Counter::GReadFaultMarkExactUs) + offset));
                }
            }
        }
        if (pending) {
            Perf::ScopedUs wait_us{class_r_write ? Perf::Counter::DirectRWriteWaitUs
                                                 : Perf::Counter::DirectGWaitUs};
            std::optional<Perf::ScopedUs> guess_us;
            if (class_r_write && read_pending && !in_reach) {
                guess_us.emplace(Perf::Counter::RFaultGuessWaitUs);
            }
            if (!WaitTickFromGuest(tick)) [[unlikely]] {
                // Only an ordinary stop abandons an unsubmitted tick. The hypervisor
                // retries the instruction regardless of our return, so clear its lease.
                if (Common::Nx2Direct::g_gpu_stopping.load(std::memory_order_acquire) &&
                    !scheduler.GetMasterSemaphore().Cancelled()) {
                    std::scoped_lock lock{owned_mutex};
                    if (clear) clear(clear_arg);
                    return false;
                }
                // A cancelled queue may still own the page. Return to the vCPU stop
                // check without granting access or spinning on repeated faults.
                std::this_thread::sleep_for(std::chrono::milliseconds{1});
                return true;
            }
        }
    }
    // Demotes after the wait (the streamed rings' cheaper protection until D3.3's read-only
    // shadow; never demoting cost OoT +2.4 ms, MKW +2.85 ms).
    if (class_r_write && read_pending) {
        // The guest streams into it while the GPU reads it: from now on a copy before encoding
        // (class S). With every read done (the releaser had not lifted the lease yet) nothing
        // waited, and the page stays direct (SDR S1). Guessed-only reads (a native binding's
        // guessed size) still demote in S1, counted (r_fault_guess_demotes).
        Direct::Pages::DemoteFor(demote_addr, demote_size, "guest write into class R, backing",
                                 paddr, Direct::Pages::Source::RFault);
        Perf::Add(Perf::Counter::DirectDemotes);
        Perf::Add(Perf::Counter::DemoteRFault);
        if (read_pending && !in_reach) {
            Perf::Add(Perf::Counter::RFaultGuessDemotes);
        }
    }
    std::scoped_lock lock{owned_mutex};
    ProcessReleases(false);
    if (page >= backing_pages || (page_flags[page] & MODE_MASK) == 0) {
        return true;
    }
    // The faulting page's own completion rules (an entry gated on other pages must not keep it
    // faulting).
    ReleaseRange(page, 1);
    if (class_r_write && (page_flags[page] & MODE_MASK) != 0) {
        // A sticky lease (or one the releaser has not lifted yet): lift only the faulting page,
        // unless a read of it was noted again meanwhile (the retry faults and waits for that).
        BeginLowering(page, page, true);
        if (Done(wt.Point(page)) && Done(rt.Point(page))) {
            LeaseRuns unprotect{.self = *this,
                                .counter = static_cast<u32>(Perf::Counter::DirectUnprotects),
                                .lowering = true};
            ChangeMode(page, 0, &unprotect);
        }
    }
    // A page left armed at its write's completion (KEPT) that still keeps
    // this access out goes down only as far as the access needs (a read to 1, a write to 0), once
    // the GPU work it needs done is done (else the retry faults and waits for that).
    const u8 mode = page_flags[page] & MODE_MASK;
    if ((page_flags[page] & (KEPT | ORPHAN)) == KEPT && (is_write ? mode != 0 : mode == 2)) {
        // A read: as far as completion would have taken it (read since owned and not stale: a
        // sticky class R page, whose writes fault into the class R path; else none), and to 1
        // while a GPU read still runs.
        const bool read_done = Done(rt.Point(page));
        const u8 target = !is_write && ((ReadOwned(page) && (page_flags[page] & STALE) == 0) ||
                                        !read_done)
                              ? 1
                              : 0;
        BeginLowering(page, page, target == 0);
        if (Done(wt.Point(page)) && (target != 0 || Done(rt.Point(page)))) {
            LeaseRuns unprotect{.self = *this,
                                .counter = static_cast<u32>(Perf::Counter::DirectUnprotects),
                                .lowering = true};
            ChangeMode(page, target, &unprotect);
            if (target != 0 && !ReadOwned(page)) {
                SetKept(page); // no class R path takes its writes: the rule still does
            }
            Perf::Add(is_write ? Perf::Counter::LcLazyLiftWrite : Perf::Counter::LcLazyLiftRead);
        }
    }
    return true;
}

bool DirectMemory::WaitOwnedWrite(DAddr addr, u64 size) {
    if (size == 0) {
        return true;
    }
    // Lock-free: the GPU work reading or writing the pages, by their ticks (a pending tick is
    // always an owned page's: ownership goes only once its ticks are done).
    u64 tick = 0;
    // A granule whose stamps are all known done (free_through) is skipped without a completion
    // state; the state is read once, at the first other granule, which it still sees pending
    // only to send its page to the point lookup, whose tick is checked afresh below.
    const u64 through = free_through.load(std::memory_order_acquire);
    std::optional<Scheduler::FreeRecordedState> state;
    const auto done = [&](u64 t) { return t == 0 || scheduler.IsFreeRecorded(*state, t); };
    for (DAddr at = Common::AlignDown(addr, PAGE_SIZE); at < addr + size; at += PAGE_SIZE) {
        const u8* const host = device_memory->GetPointer<u8>(at);
        if (host == nullptr || host < backing || host >= backing + backing_size) {
            continue;
        }
        const u64 page = static_cast<u64>(host - backing) >> PAGE_BITS;
        const u64 granule = page / GRANULE_PAGES;
        const u64 w_max = wt.GranuleMax(granule);
        const u64 r_max = rt.GranuleMax(granule);
        if (w_max <= through && r_max <= through) [[likely]] {
            continue; // nothing pending in its 2 MiB
        }
        if (!state) {
            state = scheduler.LoadFreeRecorded();
            RaiseFreeThrough(state->through);
        }
        if (done(w_max) && done(r_max)) {
            continue;
        }
        tick = (std::max)({tick, wt.Point(page), rt.Point(page)});
    }
    if (Done(tick)) {
        return true;
    }
    Perf::Add(Perf::Counter::DirectOwnedWriteWaits);
    AcknowledgeProtection(); // before the wait submits the work they protect
    return scheduler.Wait(scheduler.RecordedTick(tick));
}

bool DirectMemory::HostAccessConflict(u64 begin, u64 end, bool write) const {
    for (const HostAccess& access : host_accesses) {
        if (access.thread != std::thread::id{} && access.begin < end && begin < access.end &&
            (write || access.write)) {
            return true;
        }
    }
    return false;
}

int DirectMemory::HostAccessBegin(u64 begin, u64 size, bool is_write, bool wait) {
    if (size == 0 || (!is_write && !guest_reads_wait)) {
        // Without reactive flushing, reads of GPU-written memory are unsynchronized (NoteGpuAccess).
        return 0;
    }
    const u64 end = begin + size;
    const u64 first = begin >> PAGE_BITS;
    const u64 last = (std::min)((end - 1) >> PAGE_BITS, backing_pages - 1);
    // Class R pages a write lands in (device ranges): demoted after waiting for reads that were
    // in flight, as a guest fault's (WaitOwnership). Each counted once.
    struct Demote {
        DAddr addr{};
        u64 size{};
        bool pending{};    ///< A read was in flight: only then is it demoted (SDR S1)
        bool guess_only{}; ///< ... under guessed-size leases only
    };
    std::vector<Demote> demotes;
    bool guess_wait = false;
    std::unique_lock lock{owned_mutex};
    while (true) {
        // The reservation first (then the recording thread's admission in progress ends, and
        // the ticks are read): released again, not waited with, when GPU work owns the bytes.
        size_t slot = HOST_SLOTS;
        host_cv.wait(lock, [&] {
            for (size_t i = 0; i < HOST_SLOTS; ++i) {
                if (host_accesses[i].thread == std::thread::id{}) {
                    slot = i;
                    return true;
                }
            }
            return false;
        });
        host_accesses[slot] = {.begin = begin,
                               .end = end,
                               .write = is_write,
                               .thread = std::this_thread::get_id()};
        host_ranges[slot].store(HOST_VALID | (is_write ? HOST_WRITE : 0) |
                                (last & HOST_PAGE_MASK) << 31 | (first & HOST_PAGE_MASK));
        host_active.fetch_add(1);
        if (const u64 admission = admit_seq.load(); (admission & 1) != 0) {
            while (admit_seq.load(std::memory_order_acquire) == admission) {
                std::this_thread::yield();
            }
        }
        u64 tick = 0;
        // Owned pages only (a stamp not yet armed is an admission that saw no reservation and
        // waits for this one): runs of contiguous `da` with one demote state.
        Demote run{};
        u64 run_next_da = ~u64{0};
        const auto close_run = [&] {
            if (run.size == 0) {
                return;
            }
            const auto known = std::ranges::find_if(demotes, [&](const Demote& entry) {
                return entry.addr == run.addr && entry.size == run.size;
            });
            const bool is_new = known == demotes.end();
            if (run.pending && (is_new || !known->pending)) {
                NoteCpuHot(run.addr, run.size, true); // once per pending read seen
            }
            if (!is_new) {
                if (!known->pending && run.pending) {
                    // Read again since it was first seen (a new read noted meanwhile).
                    known->pending = true;
                    known->guess_only = run.guess_only;
                    guess_wait |= run.guess_only;
                    if (wait) {
                        Perf::Add(run.guess_only ? Perf::Counter::RFaultGuessOnly
                                                 : Perf::Counter::RFaultInReach);
                    }
                }
            } else {
                demotes.push_back(run);
                guess_wait |= run.guess_only;
                if (wait) {
                    Perf::Add(run.pending ? Perf::Counter::RFaultReadPending
                                          : Perf::Counter::RFaultReadDone);
                    if (run.pending) {
                        Perf::Add(run.guess_only ? Perf::Counter::RFaultGuessOnly
                                                 : Perf::Counter::RFaultInReach);
                    }
                }
            }
            run = {};
        };
        for (u64 p = first; p <= last && first < backing_pages; ++p) {
            if (granule_owned[p / GRANULE_PAGES].load(std::memory_order_relaxed) == 0) {
                close_run();
                p = (p / GRANULE_PAGES + 1) * GRANULE_PAGES - 1; // the rest of the granule
                continue;
            }
            if ((page_flags[p] & MODE_MASK) == 0) {
                close_run();
                continue;
            }
            const u64 w = wt.Point(p);
            const u64 r = rt.Point(p);
            const u64 needed = is_write ? (std::max)(w, r) : w;
            if (!Done(needed)) {
                tick = (std::max)(tick, needed);
            }
            if (!is_write || !Done(w) || !ReadOwned(p)) {
                close_run();
                continue;
            }
            const bool read_pending = !Done(r);
            const bool guess_only = read_pending && Done(xt.Point(p));
            const u64 da = page_da[p];
            if (run.size != 0 &&
                (da != run_next_da || read_pending != run.pending || guess_only != run.guess_only)) {
                close_run();
            }
            if (run.size == 0) {
                run = {.addr = da << PAGE_BITS,
                       .size = 0,
                       .pending = read_pending,
                       .guess_only = guess_only};
            }
            run.size += PAGE_SIZE;
            run_next_da = da + 1;
        }
        close_run();
        if (tick == 0) {
            break; // reserved
        }
        host_ranges[slot].store(0);
        host_accesses[slot] = {};
        host_active.fetch_sub(1);
        host_cv.notify_all();
        if (!wait) {
            return 2;
        }
        lock.unlock();
        Perf::Add(is_write ? Perf::Counter::DirectRWriteFaults : Perf::Counter::DirectGFaults);
        {
            Perf::ScopedUs wait_us{is_write ? Perf::Counter::DirectRWriteWaitUs
                                            : Perf::Counter::DirectGWaitUs};
            std::optional<Perf::ScopedUs> guess_us;
            if (std::exchange(guess_wait, false)) {
                guess_us.emplace(Perf::Counter::RFaultGuessWaitUs);
            }
            if (!WaitTickFromGuest(tick)) {
                if (scheduler.GetMasterSemaphore().Cancelled()) {
                    return Common::Nx2Direct::HostCancelled;
                }
                return Common::Nx2Direct::HostStopped;
            }
        }
        lock.lock();
        ProcessReleases(false);
    }
    lock.unlock();
    // Demotes after the wait (the streamed rings' cheaper protection until D3.3's read-only
    // shadow; never demoting cost OoT +2.4 ms, MKW +2.85 ms).
    for (const Demote& demote : demotes) {
        if (!demote.pending) {
            continue; // its reads had run: no wait, stays direct (SDR S1)
        }
        Direct::Pages::DemoteFor(demote.addr, demote.size, "kernel/HLE write into class R, size",
                                 demote.size, Direct::Pages::Source::HostR);
        Perf::Add(Perf::Counter::DirectDemotes);
        Perf::Add(Perf::Counter::DemoteRHost);
        if (demote.guess_only) {
            Perf::Add(Perf::Counter::RFaultGuessDemotes);
        }
    }
    return 1;
}

bool DirectMemory::DeviceWriteBegin(DAddr addr, u64 size) {
    if (!Direct::Pages::AnyIn(addr, size)) [[likely]] {
        return false;
    }
    // Not HostRange: its cache is the recorder's. A report or semaphore value is a few bytes.
    u8* const host = device_memory->GetPointer<u8>(addr);
    const auto offset = BackingOffset(host);
    if (!offset) {
        return false;
    }
    const bool contiguous = device_memory->GetPointer<u8>(addr + size - 1) == host + size - 1;
    const int state = contiguous ? HostAccessBegin(*offset, size, true, false) : 2;
    if (state == 2) {
        // Waiting here could deadlock: the recorder may wait for this thread (fences).
        Perf::Add(Perf::Counter::DirectHostWritesUnguarded);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_CRITICAL(Render_Vulkan,
                         "nx2direct: report/semaphore write {:#x}+{:#x} into direct memory GPU "
                         "work owns: written unreserved",
                         addr, size);
        }
        return false;
    }
    if (state == 1) {
        Perf::Add(Perf::Counter::DirectHostWrites);
    }
    return state == 1;
}

void DirectMemory::HostAccessEnd() {
    {
        std::scoped_lock lock{owned_mutex};
        const auto id = std::this_thread::get_id();
        for (size_t i = 0; i < HOST_SLOTS; ++i) {
            if (host_accesses[i].thread == id) {
                host_ranges[i].store(0);
                host_accesses[i] = {};
                host_active.fetch_sub(1);
                break;
            }
        }
    }
    host_cv.notify_all();
}

bool DirectMemory::OwnershipHook(u64 backing_offset, bool is_write, void (*clear)(u64),
                                 u64 clear_arg) {
    DirectMemory* const self = instance;
    if (self == nullptr) {
        clear(clear_arg);
        return false;
    }
    return self->WaitOwnership(backing_offset, is_write, clear, clear_arg);
}

} // namespace Vulkan
