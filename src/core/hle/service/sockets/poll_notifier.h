// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "core/internal_network/sockets.h"

namespace Service::Sockets {

/// Has the bsd calls that wait (Select, Poll, receives, eventfd reads and writes) tried again once
/// they may be done. A call that waits is deferred, so it holds none of the few server threads: the
/// call that ends the wait may need one.
///
/// No wake-up is lost as long as both sides keep to this order. A call loads a descriptor's change
/// count, then looks at the descriptor, then waits with the count it loaded. Whoever changes a
/// descriptor changes it, then raises the count, then calls NotifyChange.
class PollNotifier {
public:
    using Clock = std::chrono::steady_clock;

    /// A descriptor a call waits on.
    struct Watch {
        /// The descriptor's change count, and its value before the call looked at the descriptor.
        std::shared_ptr<const std::atomic<u64>> changes;
        u64 seen{};
        /// Its host socket and the events waited for; null for an eventfd.
        std::shared_ptr<Network::SocketBase> socket;
        Network::PollEvents events{};
    };

    /// One wait of a call. The call owns it: a wait whose call is gone is dropped.
    struct Wait {
        std::vector<Watch> watches;
        Clock::time_point deadline = Clock::time_point::max();
    };

    /// retry has every deferred call tried again. It runs on the notifier's thread, unlocked.
    explicit PollNotifier(std::function<void()> retry);
    ~PollNotifier();

    /// Hands over the thread, which has to call Run.
    void SetThread(std::jthread&& thread_) {
        thread = std::move(thread_);
    }
    void Run();

    /// Calls retry once, when one of the descriptors changed or its socket has an event, at the
    /// deadline, or when emulation stops. False if calls can no longer wait, as emulation stops.
    bool Defer(const std::shared_ptr<Wait>& wait);

    /// To be called after a descriptor's change count was raised. Given a socket about to be
    /// closed, returns only once the host poll has let go of it.
    void NotifyChange(const Network::SocketBase* closing = nullptr);

private:
    PollNotifier(std::function<void()> retry_, std::array<int, 2> pipe_fds);
    void Wake();

    const std::function<void()> retry;
    /// A pipe that ends the host poll.
    Network::Socket wake_reader;
    int wake_writer = -1;

    std::mutex mutex;
    std::condition_variable poll_ended;
    std::vector<std::weak_ptr<Wait>> waits;
    /// The sockets of the host poll in progress.
    std::vector<std::shared_ptr<Network::SocketBase>> polled_sockets;
    u64 polls_ended = 0;
    bool polling = false;
    bool wake_pending = false;
    bool stopped = false;

    std::jthread thread;
};

} // namespace Service::Sockets
