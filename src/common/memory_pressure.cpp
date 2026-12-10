// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdlib>
#include <string>
#include <string_view>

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

// A change of level, from the system or from the test switch.
void Apply(Level now, const char* origin) {
    level.store(now, std::memory_order_release);
    if (now == Level::Normal) {
        LOG_INFO(Common, "Memory pressure{}: back to normal", origin);
        return;
    }
    events.fetch_add(1, std::memory_order_release);
    // The allocator's free pages go back to the system (all zones, as much as there is).
    const size_t relieved = malloc_zone_pressure_relief(nullptr, 0);
    LOG_WARNING(Common, "Memory pressure{}: {}; the allocator gave back {} MiB", origin,
                now == Level::Critical ? "critical" : "warning", relieved >> 20);
}

void OnPressure(void*) {
    const unsigned long data = dispatch_source_get_data(source);
    Apply((data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0  ? Level::Critical
          : (data & DISPATCH_MEMORYPRESSURE_WARN) != 0 ? Level::Warning
                                                       : Level::Normal,
          "");
}

// EDEN_NX2_TEST_PRESSURE=<level>@<seconds>[,<level>@<seconds>...] (levels normal, warning,
// critical; seconds after the first game start of the process): the level is set as if the
// system had reported it, for tests of what reacts to memory pressure on a Mac that has none.
// Each step is logged when it is scheduled and when it takes effect.
void ScheduleTestLevels() {
    const char* const text = std::getenv("EDEN_NX2_TEST_PRESSURE");
    if (text == nullptr) {
        return;
    }
    std::string_view rest{text};
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string_view step = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        const size_t at = step.find('@');
        const std::string_view name = step.substr(0, at);
        const u64 seconds = at == std::string_view::npos
                                ? 0
                                : std::strtoull(std::string{step.substr(at + 1)}.c_str(), nullptr, 10);
        const bool known = name == "normal" || name == "warning" || name == "critical";
        if (!known || seconds > 86400) {
            LOG_WARNING(Common, "Memory pressure (test): step '{}' not understood, ignored", step);
            continue;
        }
        const Level forced = name == "critical"  ? Level::Critical
                             : name == "warning" ? Level::Warning
                                                 : Level::Normal;
        LOG_INFO(Common, "Memory pressure (test): {} from {} s (EDEN_NX2_TEST_PRESSURE)", name,
                 seconds);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(seconds) * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                         Apply(forced, " (test)");
                       });
    }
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
    ScheduleTestLevels();
#endif
}

Level Current() noexcept {
    return level.load(std::memory_order_acquire);
}

u64 Events() noexcept {
    return events.load(std::memory_order_acquire);
}

} // namespace Common::MemoryPressure
