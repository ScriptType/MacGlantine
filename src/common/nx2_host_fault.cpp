// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <mutex>
#include <string>

#include "common/logging.h"
#include "common/nx2_host_fault.h"

namespace Common::HostFault {

std::atomic<bool> gpu_unfinished{};
std::atomic<const std::atomic<u32>*> standstill{};

namespace {
std::atomic<Kind> latched{Kind::None};
std::atomic<u32> later_reports{};
std::mutex handler_mutex;
Handler handler;
std::function<bool()> release;
/// Held while the release hook runs and while it is set: the renderer clears the hook before
/// it goes, and must not go while the hook still runs. (Taken before handler_mutex.)
std::mutex release_mutex;
bool handled{};            ///< The latched fault was given to a handler (handler_mutex)
std::string latched_detail; ///< (handler_mutex)
} // namespace

void SetHandler(Handler handler_) {
    Handler replay;
    std::string detail;
    {
        std::scoped_lock lock{handler_mutex};
        handler = std::move(handler_);
        if (handler && !handled && latched.load(std::memory_order_acquire) != Kind::None) {
            handled = true;
            replay = handler;
            detail = latched_detail;
        }
    }
    if (replay) {
        replay(latched.load(std::memory_order_acquire), detail);
    }
}

void SetRelease(std::function<bool()> release_) {
    std::scoped_lock lock{release_mutex, handler_mutex};
    release = std::move(release_);
}

void Reset() noexcept {
    std::scoped_lock lock{handler_mutex};
    later_reports.store(0, std::memory_order_relaxed);
    latched.store(Kind::None, std::memory_order_release);
    gpu_unfinished.store(false, std::memory_order_relaxed);
    handled = false;
    latched_detail.clear();
}

const char* Name(Kind kind) noexcept {
    switch (kind) {
    case Kind::DeviceLost:
        return "device lost";
    case Kind::OutOfMemory:
        return "out of graphics memory";
    case Kind::DriverError:
        return "driver error";
    case Kind::Standstill:
        return "the graphics chip stands still";
    case Kind::None:
        break;
    }
    return "none";
}

void Report(Kind kind, std::string_view detail) noexcept {
    if (kind == Kind::None) {
        return;
    }
    if (Standstill()) {
        kind = Kind::Standstill; // what a call failed with now follows from it
    }
    Kind expected = Kind::None;
    if (!latched.compare_exchange_strong(expected, kind, std::memory_order_acq_rel)) {
        if (later_reports.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_ERROR(Render, "Host graphics fault again ({}): {}", Name(kind), detail);
        }
        return;
    }
    try {
        // With a chip that stands still the waits and the game come first: a log may block.
        const auto say = [&] {
            LOG_CRITICAL(Render, "Host graphics fault: {}; the session is stopped. {}", Name(kind),
                         detail);
        };
        if (kind != Kind::Standstill) {
            say();
        }
        Handler call;
        {
            std::scoped_lock release_lock{release_mutex};
            std::function<bool()> free_waits;
            {
                std::scoped_lock lock{handler_mutex};
                call = handler;
                free_waits = release;
                handled = static_cast<bool>(call);
                latched_detail = detail;
            }
            if (free_waits && !free_waits()) {
                gpu_unfinished.store(true, std::memory_order_relaxed);
                if (kind != Kind::Standstill) {
                    LOG_ERROR(Render, "The GPU did not finish its submitted work after the fault: "
                                      "the memory it may still use is kept until the device is "
                                      "torn down");
                }
            }
        }
        if (call) {
            call(kind, std::string{detail});
        } else {
            LOG_ERROR(Render, "No frontend handler yet for the host graphics fault");
        }
        if (kind == Kind::Standstill) {
            say();
        }
    } catch (...) {
    }
}

Kind Classify(std::string_view what) noexcept {
    if (what.find("VK_ERROR_DEVICE_LOST") != std::string_view::npos) {
        return Kind::DeviceLost;
    }
    if (what.find("VK_ERROR_OUT_OF_DEVICE_MEMORY") != std::string_view::npos ||
        what.find("VK_ERROR_OUT_OF_HOST_MEMORY") != std::string_view::npos ||
        what.find("VK_ERROR_OUT_OF_POOL_MEMORY") != std::string_view::npos) {
        return Kind::OutOfMemory;
    }
    return Kind::None;
}

bool ReportText(std::string_view text) noexcept {
    const Kind kind = Classify(text);
    Report(kind, text);
    return kind != Kind::None;
}

bool Latched() noexcept {
    return latched.load(std::memory_order_relaxed) != Kind::None;
}

} // namespace Common::HostFault
