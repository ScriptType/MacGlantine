// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The native host app: the emulator, its config, the library and the game sessions behind the
// SwiftUI/AppKit shell, without Qt. What the Qt main window did for the shell (main_window.cpp,
// main_window_native_shell.cpp) is here, step for step where the order matters: the boot fence
// around a boot, the stop of a session and what happens when its thread does not stop.
//
// Main thread only. NativeShell::Host (host.mm) is the shell's way in.

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "core/hle/service/am/am_types.h"
#include "core/hle/service/am/applet_manager.h"
#include "yuzu/native_shell/native_shell.h"

class ShellConfig;

namespace Core {
class System;
}
namespace FileSys {
class ManualContentProvider;
class RealVfsFilesystem;
} // namespace FileSys
namespace FrontendCommon {
class ControllerHotkeys;
class EmuThread;
class LibraryService;
} // namespace FrontendCommon
namespace InputCommon {
class InputSubsystem;
}
namespace PlayTime {
class PlayTimeManager;
}
namespace Service::NFP {
enum class CabinetMode : u8;
}

namespace NativeHost {

class GameWindow;

/// Runs work on the main thread in a later pass of the run loop.
void OnMain(std::function<void()> work);

class App {
public:
    enum class StartGameType { Normal, Global };

    App(bool has_broken_vulkan, const std::string& vulkan_report);
    ~App();

    /// Starts the shell, then boots what the command line asks for.
    void Start(int argc, char** argv);

    // ---- Sessions ----
    void BootGame(const std::string& filename, Service::AM::FrontendAppletParameters params,
                  StartGameType type = StartGameType::Normal);
    void OnStartGame();
    void OnPauseGame();
    void OnPauseContinueGame();
    void OnStopGame();
    void OnRestartGame();
    void ShutdownGame();
    void OnEmulationStopTimeExpired();
    void OnEmulationStopped();
    /// After a Force Stop during loading: the bounded Force Stop once the loading step has ended.
    void ResumeForceStop(u64 of_session);
    void OnCaptureScreenshot();
    void LaunchFirmwareApplet(u64 program_id, std::optional<Service::NFP::CabinetMode> mode);
    bool FirmwareAppletsAvailable() const;
    void HideGameWindow();
    void ShowGameWindow();
    /// The title of the game window ("" = the app's name) with the stats of the last tick.
    void UpdateWindowTitle(const std::string& title);
    void SessionSettingsChanged();

    // ---- App ----
    /// False when the user has to confirm first (the shell asks and calls again), or a boot
    /// attempt is under way.
    bool Quit(bool relaunch);
    /// After Quit, when a session's thread was abandoned: the process ends here, with nothing
    /// of the session torn down under it.
    [[noreturn]] void ExitAbandoned();
    /// A stop has begun for the session (or none runs): nothing pauses it any more.
    bool StopBegun() const {
        return stop_begun;
    }
    void AddGames(const std::vector<std::string>& paths);
    void ActiveChanged(bool active);
    void SaveConfig();
    void ApplyControllerHotkeys();
    void OnToggleDockedMode();
    void OpenFolder(u64 program_id, bool mods, const std::string& game_path);
    std::string InstallKeys(const std::string& path);
    void InstallFirmware(const std::string& path);

    static Service::AM::FrontendAppletParameters ApplicationAppletParameters();
    static Service::AM::FrontendAppletParameters LibraryAppletParameters(
        u64 program_id, Service::AM::AppletId applet_id);

    // ---- State the Host reads ----
    // (The system is destroyed before what it was given pointers to.)
    std::shared_ptr<FileSys::RealVfsFilesystem> vfs;
    std::unique_ptr<FileSys::ManualContentProvider> provider;
    std::unique_ptr<Core::System> system;
    std::shared_ptr<InputCommon::InputSubsystem> input_subsystem;
    std::unique_ptr<ShellConfig> config;
    std::unique_ptr<PlayTime::PlayTimeManager> play_time_manager;
    std::unique_ptr<FrontendCommon::LibraryService> library;
    std::unique_ptr<GameWindow> game_window;
    std::unique_ptr<FrontendCommon::EmuThread> emu_thread;
    std::unique_ptr<FrontendCommon::ControllerHotkeys> hotkeys;

    bool emulation_running = false;
    bool booting = false;          ///< A boot attempt is under way
    bool closing = false;          ///< The app quits: nothing starts a library scan
    bool session_orphaned = false; ///< A session's thread was abandoned: no further game
    bool quitting = false;
    bool restarting = false;
    bool confirmed = false; ///< The user agreed in the shell's sheet
    bool force_stop = false;
    bool perf_overlay = false;
    int launch_full_screen = -1; ///< Command-line boot: 1 full screen, 0 window, -1 the setting
    u64 program_id = 0;
    std::string game_title;
    std::string current_game_path;
    std::string renderer;
    std::optional<NativeShell::LoadFailure> load_failure;
    int shaders = 0;

private:
    struct Timers;

    bool LoadROM(const std::string& filename, Service::AM::FrontendAppletParameters params);
    bool CanBootGame(const std::string& filename);
    void BootKeptSession(const std::string& filename,
                         Service::AM::FrontendAppletParameters params);
    void BootEnded(const std::string& filename, bool started);
    bool OnShutdownBegin();
    void OnExecuteProgram(std::size_t program_index);
    void OnApplicationChanged(u64 changed_program_id);
    void OnLoadComplete();
    void RequestGameExit();
    void OfferRelaunch();
    bool Confirm(NativeShell::ConfirmAction action);
    void StoreRecentFile(const std::string& filename);
    void StatsTick();
    void OnHotkey(const std::string& name, bool pads_taken);
    void PreventSleep();
    void AllowSleep();
    void CheckProfiles();
    bool CheckGameFirmware(u64 program_id);

    std::unique_ptr<Timers> timers;
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);

    bool has_broken_vulkan = false;
    bool keep_session_content = false; ///< A restart keeps the session's provider and fence
    bool stop_pending = false;         ///< The session has not been cleaned up yet
    bool stop_begun = false;           ///< OnShutdownBegin ran for the session
    /// A game is paused (read on the input thread: the pause chord resumes it from the pause
    /// card, which has the pads).
    std::atomic_bool paused{false};
    bool auto_paused = false;
    bool auto_muted = false;
    u64 boot_attempts = 0;
    u64 session = 0; ///< Counts sessions: calls of an earlier one are dropped
    /// Counts starts and stops: a guest error of a stopped or replaced session is dropped.
    std::atomic<u64> generation{0};
    /// The session's calls from its threads are still wanted (cleared when its stop begins).
    std::shared_ptr<std::atomic_bool> session_live;
    std::string last_filename_booted;
    u32 sleep_assertion_id = 0;
};

} // namespace NativeHost
