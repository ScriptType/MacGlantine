// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#include <queue>

#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif

#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "common/unique_function.h"

namespace Common {

/// Queued work runs Demand first (a thread waits for it), then Background; FIFO within each.
/// Urgent is Demand work that goes ahead of the queued Demand work (FIFO among Urgent work).
/// SetBackgroundLimit caps the Background work running at once, so the other threads stay free
/// for Demand work.
enum class QueuePriority { Urgent, Demand, Background };

/// Raises the thread running a task that another thread came to need while it runs (Apple, else
/// nothing): the running thread brackets the task with Begin() and End(), and Raise() from any
/// thread overrides it to user-initiated QoS until End(); a Raise() before Begin() (the task
/// claimed, not started yet) takes effect at Begin(). Raise(true) overrides to user-interactive
/// instead, also over an earlier user-initiated override. The override is invisible to
/// qos_class_self(), but the scheduler and XPC see it.
class TaskBoost {
public:
    void Begin() {
#ifdef __APPLE__
        std::scoped_lock lock{mutex};
        runner = pthread_self();
        running = true;
        Apply();
#endif
    }

    void Raise([[maybe_unused]] bool interactive = false) {
#ifdef __APPLE__
        std::scoped_lock lock{mutex};
        wanted = true;
        wanted_interactive = wanted_interactive || interactive;
        Apply();
#endif
    }

    void End() {
#ifdef __APPLE__
        std::scoped_lock lock{mutex};
        running = false;
        if (boost) {
            pthread_override_qos_class_end_np(boost);
            boost = nullptr;
        }
#endif
    }

private:
#ifdef __APPLE__
    /// With mutex held
    void Apply() {
        if (!running || !wanted || (boost && boost_interactive == wanted_interactive)) {
            return;
        }
        if (boost) {
            pthread_override_qos_class_end_np(boost);
        }
        boost_interactive = wanted_interactive;
        boost = pthread_override_qos_class_start_np(
            runner, boost_interactive ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED, 0);
    }

    std::mutex mutex;
    pthread_t runner{};
    pthread_override_t boost{};
    bool running{};
    bool wanted{};
    bool wanted_interactive{};
    bool boost_interactive{};
#endif
};

/// Whether a wait for a worker pool raises its placed threads (a diagnosis switch clears it).
inline std::atomic<bool> raise_waited_workers{true};

template <class StateType = void>
class StatefulThreadWorker {
    static constexpr bool with_state = !std::is_same_v<StateType, void>;

    struct DummyCallable {
        int operator()() const noexcept {
            return 0;
        }
    };

    using Task =
        std::conditional_t<with_state, UniqueFunction<void, StateType*>, UniqueFunction<void>>;
    using StateMaker = std::conditional_t<with_state, std::function<StateType()>, DummyCallable>;

public:
    /// `demand_reserve` (with 2 workers or more): while it returns true, the first worker takes
    /// only Demand work and waits for it at user-initiated QoS (Apple, placed workers), so a
    /// thread is free and awake for it whatever Background work runs. Read before each wait.
    explicit StatefulThreadWorker(size_t num_workers, std::string name, StateMaker func = {},
                                  ThreadPlacement placement = ThreadPlacement::Default,
                                  bool (*demand_reserve)() = nullptr)
        : placed{placement != ThreadPlacement::Default},
          reserve_on{num_workers > 1 ? demand_reserve : nullptr}, workers_queued{num_workers},
          thread_name{std::move(name)} {
        const auto lambda = [this, func, placement](std::stop_token stop_token, size_t index) {
            Common::SetCurrentThreadName(thread_name.c_str());
            if (placement != ThreadPlacement::Default) {
                Common::SetCurrentThreadPriority(ThreadPriority::Low);
            }
            switch (placement) {
            case ThreadPlacement::Efficiency:
                Common::SetCurrentThreadToEfficiencyCores();
                break;
            case ThreadPlacement::Background:
                Common::SetCurrentThreadToBackgroundWork();
                break;
            default:
                Common::SetCurrentThreadToAllCores();
                break;
            }
            {
                [[maybe_unused]] std::conditional_t<with_state, StateType, int> state{func()};
                [[maybe_unused]] bool reserve_raised{};
                while (!stop_token.stop_requested()) {
                    Task task;
                    bool background{};
                    bool demand{};
                    const bool reserve = index == 0 && reserve_on != nullptr && reserve_on();
#ifdef __APPLE__
                    if (placement != ThreadPlacement::Default && reserve != reserve_raised) {
                        Common::SetCurrentThreadPriority(reserve ? ThreadPriority::High
                                                                 : ThreadPriority::Low);
                        reserve_raised = reserve;
                    }
#endif
                    {
                        std::unique_lock lock{queue_mutex};
                        if (Empty()) {
                            wait_condition.notify_all();
                        }
                        ++idle;
                        if (reserve) {
                            demand_condition.wait(lock, stop_token,
                                                  [this] { return !demand_requests.empty(); });
                        } else {
                            condition.wait(lock, stop_token, [this] { return CanTakeWork(); });
                        }
                        --idle;
                        if (stop_token.stop_requested()) {
                            break;
                        }
                        background = demand_requests.empty();
                        demand = !background;
                        if (background) {
                            task = std::move(requests.front());
                            requests.pop();
                        } else {
                            task = std::move(demand_requests.front());
                            demand_requests.pop_front();
                            urgent_queued -= urgent_queued != 0 ? 1 : 0;
                        }
                        // Counted only under a limit (SetBackgroundLimit comes before any work).
                        background = background && limited;
                        background_running += background ? 1 : 0;
                    }
#ifdef __APPLE__
                    // A thread waits for Demand work: it runs above the Low (utility) QoS of
                    // the placed workers, which the compiler service and KK see.
                    const bool raise =
                        demand && placement != ThreadPlacement::Default && !reserve_raised;
                    if (raise) {
                        Common::SetCurrentThreadPriority(ThreadPriority::High);
                    }
#endif
                    if constexpr (with_state) {
                        task(&state);
                    } else {
                        task();
                    }
#ifdef __APPLE__
                    if (raise) {
                        Common::SetCurrentThreadPriority(ThreadPriority::Low);
                    }
#endif
                    if (background) {
                        bool waiting;
                        {
                            std::scoped_lock lock{queue_mutex};
                            --background_running;
                            waiting = !requests.empty();
                        }
                        // A thread may wait for the limit with Background work queued.
                        if (waiting) {
                            condition.notify_one();
                        }
                    }
                    // Draining an executed task includes releasing its captured resources.
                    task = {};
                    ++work_done;
                }
            }
            {
                // Under the mutex: WaitForRequests may be between its predicate and its wait.
                std::scoped_lock lock{queue_mutex};
                ++workers_stopped;
            }
            wait_condition.notify_all();
        };
        threads.reserve(num_workers);
        for (size_t i = 0; i < num_workers; ++i) {
            threads.emplace_back(lambda, i);
        }
    }

    ~StatefulThreadWorker() {
        std::scoped_lock lock{raise_mutex};
        EndRaise();
    }

    StatefulThreadWorker& operator=(const StatefulThreadWorker&) = delete;
    StatefulThreadWorker(const StatefulThreadWorker&) = delete;

    StatefulThreadWorker& operator=(StatefulThreadWorker&&) = delete;
    StatefulThreadWorker(StatefulThreadWorker&&) = delete;

    /// True when a worker was waiting for work as it was queued (Demand work: one for each queued
    /// Demand task, this one included), else they were busy.
    bool QueueWork(Task work, QueuePriority priority = QueuePriority::Background) {
        bool waiting;
        {
            std::unique_lock lock{queue_mutex};
            const bool is_demand = priority != QueuePriority::Background;
            if (priority == QueuePriority::Urgent) {
                // After the Urgent work already queued: it keeps its order.
                demand_requests.insert(
                    demand_requests.begin() + static_cast<std::ptrdiff_t>(urgent_queued),
                    std::move(work));
                ++urgent_queued;
            } else if (is_demand) {
                demand_requests.emplace_back(std::move(work));
            } else {
                requests.emplace(std::move(work));
            }
            ++work_scheduled;
            waiting = idle != 0 && (!is_demand || idle >= demand_requests.size());
        }
        condition.notify_one();
        if (reserve_on && priority != QueuePriority::Background) {
            // Also when the reserve is off now: the first worker may still wait for Demand work.
            demand_condition.notify_one();
        }
        return waiting;
    }

    /// At most `limit` Background tasks run at once (at least 1). Before any work is queued.
    void SetBackgroundLimit(size_t limit) {
        {
            std::scoped_lock lock{queue_mutex};
            background_limit = limit < 1 ? 1 : limit;
            limited = true;
        }
        condition.notify_all();
    }

    /// WaitForRequests, at most `timeout`: false when work was still queued or running then.
    template <typename Rep, typename Period>
    bool WaitForRequestsFor(std::chrono::duration<Rep, Period> timeout) {
        std::unique_lock lock{queue_mutex};
        return wait_condition.wait_for(lock, timeout, [this] { return Idle(); });
    }

    /// Tasks finished so far (progress of a wait).
    size_t WorkDone() const {
        return work_done.load(std::memory_order_acquire);
    }

    /// From now on the placed (low priority) workers run at user-initiated QoS, also with what
    /// they have begun: a thread is about to wait for them. On a full machine work at utility QoS
    /// takes 10 to 20 times as long. Any thread.
    void RaiseWorkers() {
#ifdef __APPLE__
        std::scoped_lock lock{raise_mutex};
        if (!placed || !overrides.empty()) {
            return;
        }
        overrides.reserve(threads.size());
        for (auto& thread : threads) {
            overrides.push_back(pthread_override_qos_class_start_np(thread.native_handle(),
                                                                    QOS_CLASS_USER_INITIATED, 0));
        }
#endif
    }

    void WaitForRequests(std::stop_token stop_token = {}) {
        // A condition variable passes on no priority.
        bool raised_here{};
        if (placed && raise_waited_workers.load(std::memory_order_relaxed)) {
            {
                std::scoped_lock raise_lock{raise_mutex};
                raised_here = overrides.empty();
            }
            RaiseWorkers();
        }
        std::stop_callback callback(stop_token, [this] {
            for (auto& thread : threads) {
                thread.request_stop();
            }
        });
        {
            std::unique_lock lock{queue_mutex};
            wait_condition.wait(lock, [this] { return Idle(); });
        }
        if (raised_here) {
            std::scoped_lock raise_lock{raise_mutex};
            EndRaise();
        }
    }

private:
    /// raise_mutex held, before the threads are joined
    void EndRaise() {
#ifdef __APPLE__
        for (const pthread_override_t raise : overrides) {
            if (raise) {
                pthread_override_qos_class_end_np(raise);
            }
        }
        overrides.clear();
#endif
    }

    /// Every queued task ran, or every worker stopped (under queue_mutex for the waits).
    bool Idle() const {
        return workers_stopped >= workers_queued || work_done >= work_scheduled;
    }

    bool Empty() const {
        return requests.empty() && demand_requests.empty();
    }

    bool CanTakeWork() const {
        return !demand_requests.empty() ||
               (!requests.empty() && background_running < background_limit);
    }

    std::queue<Task> requests;
    std::deque<Task> demand_requests;
    size_t urgent_queued{}; ///< queue_mutex: the Urgent tasks at the front of demand_requests.
    size_t background_running{};
    size_t background_limit{std::numeric_limits<size_t>::max()};
    bool limited{}; ///< queue_mutex; set once, before any work.
    size_t idle{}; ///< queue_mutex: workers waiting for work.
    const bool placed; ///< Not ThreadPlacement::Default
    std::mutex raise_mutex;
#ifdef __APPLE__
    std::vector<pthread_override_t> overrides; ///< raise_mutex: RaiseWorkers, one per thread
#endif
    bool (*const reserve_on)();
    std::mutex queue_mutex;
    std::condition_variable_any condition;
    /// The first worker's wait while it takes only Demand work (reserve_on).
    std::condition_variable_any demand_condition;
    std::condition_variable wait_condition;
    std::atomic<size_t> work_scheduled{};
    std::atomic<size_t> work_done{};
    std::atomic<size_t> workers_stopped{};
    std::atomic<size_t> workers_queued{};
    std::string thread_name;
    std::vector<std::jthread> threads;
};

using ThreadWorker = StatefulThreadWorker<>;

} // namespace Common
