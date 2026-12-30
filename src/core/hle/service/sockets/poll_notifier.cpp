// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include "common/logging.h"
#include "core/hle/service/sockets/poll_notifier.h"

namespace Service::Sockets {

namespace {

std::array<int, 2> OpenPipe() {
    std::array<int, 2> fds{-1, -1};
    if (pipe(fds.data()) != 0) {
        return {-1, -1};
    }
    for (const int fd : fds) {
        fcntl(fd, F_SETFL, O_NONBLOCK);
        fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    return fds;
}

bool HasChanged(const PollNotifier::Wait& wait) {
    return std::any_of(wait.watches.begin(), wait.watches.end(), [](const auto& watch) {
        return watch.changes->load(std::memory_order_acquire) != watch.seen;
    });
}

} // Anonymous namespace

PollNotifier::PollNotifier(std::function<void()> retry_)
    : PollNotifier{std::move(retry_), OpenPipe()} {}

PollNotifier::PollNotifier(std::function<void()> retry_, std::array<int, 2> pipe_fds)
    : retry{std::move(retry_)}, wake_reader{pipe_fds[0]}, wake_writer{pipe_fds[1]} {
    if (wake_writer < 0) {
        LOG_ERROR(Service, "Failed to open the wake pipe: Select and Poll cannot wait");
        stopped = true;
    }
}

PollNotifier::~PollNotifier() {
    {
        std::scoped_lock lock{mutex};
        stopped = true;
        Wake();
    }
    if (thread.joinable()) {
        thread.join();
    }
    if (wake_writer >= 0) {
        close(wake_writer);
    }
}

bool PollNotifier::Defer(const std::shared_ptr<Wait>& wait) {
    std::scoped_lock lock{mutex};
    if (stopped) {
        return false;
    }
    waits.push_back(wait);
    Wake();
    return true;
}

void PollNotifier::NotifyChange(const Network::SocketBase* closing) {
    std::unique_lock lock{mutex};
    // Outside of a host poll there is nothing to do: the thread looks at every change count before
    // the next one.
    if (!polling) {
        return;
    }
    const bool polls_closing =
        closing != nullptr && std::any_of(polled_sockets.begin(), polled_sockets.end(),
                                          [&](const auto& socket) { return socket.get() == closing; });
    if (polls_closing || std::any_of(waits.begin(), waits.end(), [](const auto& weak) {
            const auto wait = weak.lock();
            return wait && HasChanged(*wait);
        })) {
        Wake();
    }
    if (polls_closing) {
        poll_ended.wait(lock, [this, poll = polls_ended] { return polls_ended != poll; });
    }
}

/// Ends the host poll in progress, if any. The caller holds the mutex.
void PollNotifier::Wake() {
    if (!polling || wake_pending) {
        return;
    }
    // This can only fail with the pipe full, which ends the poll as well.
    const u8 token = 0;
    [[maybe_unused]] const auto written = write(wake_writer, &token, sizeof(token));
    wake_pending = true;
}

void PollNotifier::Run() {
    std::vector<Network::PollFD> pollfds;
    // The wait of each polled socket.
    std::vector<std::weak_ptr<Wait>> polled;

    std::unique_lock lock{mutex};
    while (true) {
        const auto now = Clock::now();
        auto wake_at = Clock::time_point::max();
        bool done = false;
        pollfds.clear();
        polled.clear();
        std::erase_if(waits, [&](const std::weak_ptr<Wait>& weak) {
            const auto wait = weak.lock();
            if (!wait) {
                return true;
            }
            if (stopped || now >= wait->deadline || HasChanged(*wait)) {
                done = true;
                return true;
            }
            wake_at = (std::min)(wake_at, wait->deadline);
            for (const Watch& watch : wait->watches) {
                if (!watch.socket) {
                    continue;
                }
                polled.push_back(weak);
                pollfds.push_back({
                    .socket = watch.socket.get(),
                    .events = watch.events,
                    .revents = Network::PollEvents{},
                });
                polled_sockets.push_back(watch.socket);
            }
            return false;
        });
        if (done) {
            polled_sockets.clear();
            lock.unlock();
            retry();
            lock.lock();
            continue;
        }
        if (stopped) {
            return;
        }

        pollfds.push_back({
            .socket = &wake_reader,
            .events = Network::PollEvents::In,
            .revents = Network::PollEvents{},
        });
        s32 timeout = -1;
        if (wake_at != Clock::time_point::max()) {
            const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(wake_at - now);
            timeout = static_cast<s32>((std::min)(
                remaining.count(),
                static_cast<decltype(remaining.count())>((std::numeric_limits<s32>::max)())));
        }
        polling = true;
        lock.unlock();
        const s32 result = Network::Poll(pollfds, timeout).first;
        lock.lock();
        polling = false;
        polled_sockets.clear();
        ++polls_ended;
        poll_ended.notify_all();
        if (std::exchange(wake_pending, false)) {
            std::array<u8, 16> sink;
            while (read(wake_reader.GetFD(), sink.data(), sink.size()) > 0) {
            }
        }

        // The host poll ends with the cancellation of all socket operations too.
        if (Network::SocketOperationsCancelled()) {
            stopped = true;
            continue;
        }
        // After a failed poll every call looks for itself, which reports the error.
        const bool failed = result < 0;
        for (size_t i = 0; i < polled.size(); ++i) {
            if (failed || True(pollfds[i].revents)) {
                std::erase_if(waits, [&](const std::weak_ptr<Wait>& other) {
                    return !other.owner_before(polled[i]) && !polled[i].owner_before(other);
                });
                done = true;
            }
        }
        if (done || failed) {
            lock.unlock();
            if (done) {
                retry();
            }
            if (failed) {
                std::this_thread::sleep_for(std::chrono::milliseconds{10});
            }
            lock.lock();
        }
    }
}

} // namespace Service::Sockets
