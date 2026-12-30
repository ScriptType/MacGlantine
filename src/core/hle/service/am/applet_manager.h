// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>

#include "core/hle/service/am/am_types.h"

namespace Core {
class System;
}

namespace Service {
class Process;
}

namespace Service::AM {

class ButtonPoller;
class EventObserver;
class WindowSystem;

enum class LaunchType {
    FrontendInitiated,
    ApplicationInitiated,
};

struct FrontendAppletParameters {
    ProgramId program_id{};
    AppletId applet_id{};
    AppletType applet_type{};
    LaunchType launch_type{};
    s32 program_index{};
    s32 previous_program_index{-1};
};

class AppletManager {
public:
    explicit AppletManager(Core::System& system);
    ~AppletManager();

    void CreateAndInsertByFrontendAppletParameters(std::unique_ptr<Process> process,
                                                   const FrontendAppletParameters& params);
    void RequestExit();
    void OperationModeChanged();
    /// AM's start is done: its window system is set up and has taken the pending application.
    [[nodiscard]] bool Started();
    /// AM's loop objects (am.cpp LoopProcess), owned here rather than by the stack of AM's
    /// guest thread: a shutdown may end that thread anywhere once its server has stopped, before
    /// it unwound them. Created on AM's thread; blocks until AM's start took the application.
    WindowSystem& CreateLoop();
    /// At a session's end, with AM's server stopped and the guest cores still running: ends the
    /// observer thread and the button callbacks. Ending the cores ends the processes, which wakes
    /// the observer while the sessions and applets it uses are being freed. A process the observer
    /// is ending at that moment needs the cores to finish. EndSession frees the objects.
    void StopLoop();
    /// At a session's end, with the guest cores joined and the services destroyed: tears down
    /// AM's loop objects (which clears the window system), then drops an application AM never
    /// took (while its kernel still exists). False: a guest thread was ended inside AM's start
    /// (SetWindowSystem: the lock is held, or its window system is still set); the system must
    /// not be used again.
    [[nodiscard]] bool EndSession();

public:
    void SetWindowSystem(WindowSystem* window_system);
    [[nodiscard]] WindowSystem* GetWindowSystem() const { return m_window_system; }

private:
    Core::System& m_system;

    std::mutex m_lock;
    std::condition_variable m_cv;

    WindowSystem* m_window_system{};
    bool m_docked{}; // console mode the applets were last told about

    FrontendAppletParameters m_pending_parameters{};
    std::unique_ptr<Process> m_pending_process{};

    // AM's loop objects. Destroyed in reverse order (the observer thread and the button
    // callbacks use the window system). m_loop_started: CreateLoop returned (AM's start is done).
    std::unique_ptr<WindowSystem> m_loop_window_system;
    std::unique_ptr<ButtonPoller> m_loop_button_poller;
    std::unique_ptr<EventObserver> m_loop_event_observer;
    std::atomic_bool m_loop_started{};
};

} // namespace Service::AM
