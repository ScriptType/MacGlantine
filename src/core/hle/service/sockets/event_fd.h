// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <utility>

#include "common/common_types.h"
#include "core/hle/service/sockets/sockets.h"

namespace Service::Sockets {

/// The counter behind an eventfd descriptor: writes add to it, reads take from it. Neither waits: a
/// read at zero and a write past the maximum fail with AGAIN.
class EventFd {
public:
    static constexpr u32 FlagSemaphore = 1;
    static constexpr u32 FlagNonBlock = 4;
    static constexpr u64 MaxCount = (std::numeric_limits<u64>::max)() - 1;

    explicit EventFd(u64 initval, bool is_semaphore) : count{initval}, semaphore{is_semaphore} {}

    std::pair<s32, Errno> Read(std::span<u8> message) {
        if (message.size() < sizeof(u64)) {
            return {-1, Errno::INVAL};
        }
        std::scoped_lock lock{mutex};
        if (count == 0) {
            return {-1, Errno::AGAIN};
        }
        const u64 value = semaphore ? 1 : count;
        count -= value;
        std::memcpy(message.data(), &value, sizeof(value));
        return {static_cast<s32>(sizeof(value)), Errno::SUCCESS};
    }

    std::pair<s32, Errno> Write(std::span<const u8> message) {
        u64 value{};
        if (message.size() < sizeof(value)) {
            return {-1, Errno::INVAL};
        }
        std::memcpy(&value, message.data(), sizeof(value));
        if (value > MaxCount) {
            return {-1, Errno::INVAL};
        }
        std::scoped_lock lock{mutex};
        if (value > MaxCount - count) {
            return {-1, Errno::AGAIN};
        }
        count += value;
        return {static_cast<s32>(sizeof(value)), Errno::SUCCESS};
    }

    /// Which of the asked events hold.
    PollEvents Poll(PollEvents asked) {
        std::scoped_lock lock{mutex};
        PollEvents ready{};
        if (count != 0) {
            ready |= asked & (PollEvents::In | PollEvents::RdNorm);
        }
        if (count < MaxCount) {
            ready |= asked & PollEvents::Out;
        }
        return ready;
    }

private:
    std::mutex mutex;
    u64 count;
    const bool semaphore;
};

} // namespace Service::Sockets
