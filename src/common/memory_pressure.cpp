// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#endif

#include "common/logging.h"
#include "common/memory_pressure.h"

namespace Common::MemoryPressure {

namespace {
std::atomic<Level> level{Level::Normal};
std::atomic<u64> events{};

#ifdef __APPLE__
dispatch_source_t source{};

void OnPressure(void*) {
    const unsigned long data = dispatch_source_get_data(source);
    const Level now = (data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0  ? Level::Critical
                      : (data & DISPATCH_MEMORYPRESSURE_WARN) != 0 ? Level::Warning
                                                                   : Level::Normal;
    level.store(now, std::memory_order_release);
    if (now == Level::Normal) {
        LOG_INFO(Common, "Memory pressure: back to normal");
        return;
    }
    events.fetch_add(1, std::memory_order_release);
    // The allocator's free pages go back to the system (all zones, as much as there is).
    const size_t relieved = malloc_zone_pressure_relief(nullptr, 0);
    LOG_WARNING(Common, "Memory pressure: {}; the allocator gave back {} MiB",
                now == Level::Critical ? "critical" : "warning", relieved >> 20);
}
#endif
} // namespace

void Start() {
#ifdef __APPLE__
    static std::atomic<bool> started{};
    if (started.exchange(true)) {
        return;
    }
    source = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL,
        dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    if (source == nullptr) {
        LOG_WARNING(Common, "Memory pressure: no dispatch source");
        return;
    }
    dispatch_source_set_event_handler_f(source, &OnPressure);
    dispatch_resume(source);
#endif
}

Level Current() noexcept {
    return level.load(std::memory_order_acquire);
}

u64 Events() noexcept {
    return events.load(std::memory_order_acquire);
}

} // namespace Common::MemoryPressure
