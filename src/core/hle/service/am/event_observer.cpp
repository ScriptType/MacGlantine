// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "common/logging.h"
#include "core/core.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/am/applet.h"
#include "core/hle/service/am/event_observer.h"
#include "core/hle/service/am/window_system.h"

namespace Service::AM {

enum class UserDataTag : u32 {
    WakeupEvent,
    AppletProcess,
};

#ifdef NX2_COH_DIAG
namespace {
// EDEN_NX2_TEST_AM_DELAY_MS=N[,late] (test): widens the window in which a stop frees an applet that
// the observer still watches. An ending process is followed to its end, so that Update drops its
// applet, and the wake after that is handled N ms late. A stop finds the observer at work,
// N ms long; with ",late" it is not stopped before the cores, only at the session's end.
const char* TestValue() {
    static const char* const value = std::getenv("EDEN_NX2_TEST_AM_DELAY_MS");
    return value;
}

std::chrono::milliseconds TestDelay() {
    static const std::chrono::milliseconds delay{
        TestValue() != nullptr ? std::strtoul(TestValue(), nullptr, 10) : 0};
    return delay;
}

void TestDelayWake(const MultiWaitHolder& holder) {
    const auto* const process = static_cast<const Kernel::KProcess*>(holder.GetNativeHandle());
    if (TestDelay().count() != 0 && process->IsTerminated()) {
        LOG_WARNING(Service_AM, "Test: an ended process is handled {} ms late", TestDelay().count());
        std::this_thread::sleep_for(TestDelay());
        LOG_WARNING(Service_AM, "Test: the ended process is handled now");
    }
}

void TestFollowToEnd(const Kernel::KProcess& process) {
    const auto end = std::chrono::steady_clock::now() + TestDelay();
    while (!process.IsTerminated() && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::microseconds{100});
    }
}
} // namespace
#endif

EventObserver::EventObserver(Core::System& system, WindowSystem& window_system)
    : m_system(system), m_context(system, "am:EventObserver")
    , m_window_system(window_system)
    , m_wakeup_event(m_context)
    , m_wakeup_holder(m_wakeup_event.GetHandle())
{
    m_window_system.SetEventObserver(this);
    m_wakeup_holder.SetUserData(static_cast<uintptr_t>(UserDataTag::WakeupEvent));
    m_wakeup_holder.LinkToMultiWait(std::addressof(m_multi_wait));
    m_thread = std::jthread([this](std::stop_token stop_token) {
        Common::SetCurrentThreadName("am:EventObserver");
        while (!stop_token.stop_requested()) {
            auto* signaled_holder = this->WaitSignaled(stop_token);
            // The stop's own wake (the session's end, cores gone): nothing more is processed.
            if (!signaled_holder || stop_token.stop_requested())
                break;
            this->Process(signaled_holder);
        }
    });
}

void EventObserver::Stop() {
    if (!m_thread.joinable()) {
        return;
    }
#ifdef NX2_COH_DIAG
    const auto begin = std::chrono::steady_clock::now();
    if (TestDelay().count() != 0) {
        m_test_busy = true;
        m_wakeup_event.Signal(m_system.Kernel());
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    }
#endif
    // Signal thread and wait for processing to finish.
    m_thread.request_stop();
    m_wakeup_event.Signal(m_system.Kernel());
    m_thread.join();
#ifdef NX2_COH_DIAG
    if (TestDelay().count() != 0) {
        LOG_WARNING(Service_AM, "Test: the observer ended after {} ms, {}",
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - begin).count(),
                    m_test_busy ? "idle" : "found at work");
    }
#endif
}

#ifdef NX2_COH_DIAG
bool EventObserver::TestLateStop() {
    return TestValue() != nullptr && std::strstr(TestValue(), ",late") != nullptr;
}
#endif

EventObserver::~EventObserver() {
    this->Stop();

    // Free remaining owned sessions.
    auto it = m_process_holder_list.begin();
    while (it != m_process_holder_list.end()) {
        // Get the holder.
        auto* const holder = std::addressof(*it);

        // Remove from the list.
        it = m_process_holder_list.erase(it);

        // Free the holder.
        delete holder;
    }
}

void EventObserver::TrackAppletProcess(std::shared_ptr<Applet> applet) {
    // Don't observe dummy processes.
    if (!applet->process->IsInitialized()) {
        return;
    }

    // Allocate new holder.
    auto* holder = new ProcessHolder(m_system.Kernel(), std::move(applet));
    holder->SetUserData(static_cast<uintptr_t>(UserDataTag::AppletProcess));

    // Insert into list.
    {
        std::scoped_lock lk{m_lock};
        m_process_holder_list.push_back(*holder);
        holder->LinkToMultiWait(std::addressof(m_deferred_wait_list));
    }

    // Signal wakeup.
    m_wakeup_event.Signal(m_system.Kernel());
}

void EventObserver::RequestUpdate() {
    m_wakeup_event.Signal(m_system.Kernel());
}

void EventObserver::LinkDeferred() {
    std::scoped_lock lk{m_lock};
    m_multi_wait.MoveAll(std::addressof(m_deferred_wait_list));
}

MultiWaitHolder* EventObserver::WaitSignaled(std::stop_token stop_token) {
    while (true) {
        this->LinkDeferred();

        // If we're done, return before we start waiting.
        if (stop_token.stop_requested()) {
            return nullptr;
        }

        auto* selected = m_multi_wait.WaitAny(m_system.Kernel());
        if (selected != std::addressof(m_wakeup_holder)) {
            // Unlink the process.
            selected->UnlinkFromMultiWait();
        }

        return selected;
    }
}

void EventObserver::Process(MultiWaitHolder* holder) {
    switch (static_cast<UserDataTag>(holder->GetUserData())) {
    case UserDataTag::WakeupEvent:
        this->OnWakeupEvent(holder);
        break;
    case UserDataTag::AppletProcess:
#ifdef NX2_COH_DIAG
        TestDelayWake(*holder);
#endif
        this->OnProcessEvent(static_cast<ProcessHolder*>(holder));
        break;
    default:
        UNREACHABLE();
    }
}

void EventObserver::OnWakeupEvent(MultiWaitHolder* holder) {
    m_wakeup_event.Clear(m_system.Kernel());
#ifdef NX2_COH_DIAG
    if (m_test_busy.exchange(false)) {
        std::this_thread::sleep_for(TestDelay());
    }
#endif

    // Perform recalculation.
    m_window_system.Update();
}

void EventObserver::OnProcessEvent(ProcessHolder* holder) {
    // The holder may own the last reference and is freed below: the applet stays until its lock is
    // released.
    const std::shared_ptr<Applet> applet = holder->GetApplet();
#ifdef NX2_COH_DIAG
    bool ending = false;
#endif

    // Check process state.
    auto& process = holder->GetProcess();
    {
        std::scoped_lock lk{m_lock, applet->lock};
        if (process.IsTerminated()) {
            // Destroy the holder.
            this->DestroyAppletProcessHolderLocked(holder);
        } else {
            // Reset signaled state.
            process.Reset(m_system.Kernel());
#ifdef NX2_COH_DIAG
            ending = !applet->process->IsRunning();
#endif

            // Relink wakeup event.
            holder->LinkToMultiWait(std::addressof(m_deferred_wait_list));
        }

        // Set running.
        applet->is_process_running = applet->process->IsRunning();
    }
#ifdef NX2_COH_DIAG
    if (ending) {
        TestFollowToEnd(process); // Its holder is still in the list
    }
#endif

    // Perform recalculation.
    m_window_system.Update();
}

void EventObserver::DestroyAppletProcessHolderLocked(ProcessHolder* holder) {
    // Remove from owned list.
    m_process_holder_list.erase(m_process_holder_list.iterator_to(*holder));
    // Destroy and free.
    delete holder;
}

} // namespace Service::AM
