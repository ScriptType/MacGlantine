// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Session: the running game (eg_bridge.h, "Session").

#include <algorithm>


#include "common/logging.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "video_core/shader_precache/shader_precache.h"
#include "yuzu/native_shell/native_shell.h"

using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::Queue;
using NativeShell::Bridge::Str;

extern "C" {

EgSessionState eg_session_state(void) {
    const NativeShell::SessionInfo info = GetHost().Session();
    EgSessionState state{};
    switch (info.phase) {
    case NativeShell::SessionInfo::Phase::Idle:
        state.phase = EG_SESSION_IDLE;
        break;
    case NativeShell::SessionInfo::Phase::Running:
        state.phase = EG_SESSION_RUNNING;
        break;
    case NativeShell::SessionInfo::Phase::Paused:
        state.phase = EG_SESSION_PAUSED;
        break;
    case NativeShell::SessionInfo::Phase::Stopping:
        state.phase = EG_SESSION_STOPPING;
        break;
    }
    state.program_id = info.program_id;
    state.docked = info.docked;
    state.uncapped = info.uncapped;
    state.muted = info.muted;
    state.volume = info.volume;
    state.perf_overlay = info.perf_overlay;
    state.game_window = GetHost().game_window_shown;
    state.first_boot = info.phase != NativeShell::SessionInfo::Phase::Idle && GetHost().first_boot;
    state.orphaned = info.orphaned;
    switch (info.pause_reason) {
    case NativeShell::PauseReason::User:
        state.pause_reason = EG_PAUSE_USER;
        break;
    case NativeShell::PauseReason::Background:
        state.pause_reason = EG_PAUSE_BACKGROUND;
        break;
    case NativeShell::PauseReason::Sleep:
        state.pause_reason = EG_PAUSE_SLEEP;
        break;
    case NativeShell::PauseReason::Controller:
        state.pause_reason = EG_PAUSE_CONTROLLER;
        break;
    case NativeShell::PauseReason::Away:
        state.pause_reason = EG_PAUSE_AWAY;
        break;
    }
    return state;
}

char* eg_session_title(void) {
    return Dup(GetHost().Session().title);
}

char* eg_session_path(void) {
    return Dup(GetHost().Session().path);
}

void eg_session_boot(const char* path, bool global_config) {
    Queue([file = Str(path), global_config] {
        if (GetHost().GameRunning()) {
            return;
        }
        // A failure is reported by the boot itself (eg_shell_load_failed or
        // eg_shell_relaunch_needed); a cancelled user or firmware question says nothing.
        (void)GetHost().Boot(file, global_config);
    });
}

void eg_session_set_paused(bool paused) {
    Queue([paused] { GetHost().SetPaused(paused); });
}

void eg_session_stop(void) {
    Queue([] { GetHost().Stop(); });
}

void eg_session_restart(void) {
    Queue([] {
        // Not inside another modal dialog's loop (the Settings pending bar can be clicked
        // while one runs only if the shell missed it; the bridge enforces it anyway).
        if (NativeShell::Bridge::ModalActive()) {
            LOG_WARNING(Frontend, "native shell: Restart refused while a dialog is open");
            return;
        }
        GetHost().Restart();
    });
}

void eg_session_screenshot(void) {
    Queue([] { GetHost().Screenshot(); });
}

void eg_session_capture_cover(void) {
    Queue([] { GetHost().CaptureCover(); });
}

void eg_session_skip_precache(void) {
    if (GetHost().GameRunning()) {
        LOG_INFO(Frontend, "native shell: the first-start shader step is skipped");
        VideoCommon::ShaderPrecache::RequestSkip();
    }
}

int32_t eg_session_take_launch_full_screen(void) {
    return GetHost().TakeLaunchFullScreen();
}

void eg_session_confirmed(int32_t action) {
    Queue([action] { GetHost().Confirmed(action); });
}

void eg_session_force_stop(void) {
    Queue([] { GetHost().ForceStop(); });
}

bool eg_session_auto_pause(int32_t reason) {
    NativeShell::PauseReason why;
    switch (reason) {
    case EG_PAUSE_SLEEP:
        why = NativeShell::PauseReason::Sleep;
        break;
    case EG_PAUSE_AWAY:
        why = NativeShell::PauseReason::Away;
        break;
    case EG_PAUSE_CONTROLLER:
        why = NativeShell::PauseReason::Controller;
        break;
    default:
        return false;
    }
    return GetHost().AutoPause(why);
}

bool eg_session_take_pads(bool taken) {
    return GetHost().TakePads(taken);
}

void eg_session_rearm_pads(void) {
    GetHost().RearmPads();
}

void eg_session_set_docked(bool docked) {
    Queue([docked] { GetHost().SetDocked(docked); });
}

void eg_session_set_uncapped(bool uncapped) {
    Queue([uncapped] { GetHost().SetUncapped(uncapped); });
}

void eg_session_set_muted(bool muted) {
    Queue([muted] { GetHost().SetMuted(muted); });
}

void eg_session_set_volume(int32_t volume) {
    Queue([value = std::clamp(volume, 0, 200)] { GetHost().SetVolume(value); });
}

void eg_session_try_volume(int32_t volume) {
    GetHost().SetVolume(std::clamp(volume, 0, 200), false);
}

void eg_session_set_perf_overlay(bool shown) {
    Queue([shown] { GetHost().SetPerfOverlay(shown); });
}

} // extern "C"
