// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"

// The app behind the Host: the native host's app object (src/native_host).
namespace NativeHost {
class App;
}
using HostApp = NativeHost::App;

namespace GameLibrary {
class Store;
}

namespace Common {
class ParamPackage;
}
namespace Core {
class System;
}
namespace FileSys {
class ManualContentProvider;
}
namespace Core::Frontend {
class ErrorApplet;
class SoftwareKeyboardApplet;
} // namespace Core::Frontend
namespace InputCommon {
class InputSubsystem;
}

/// Native SwiftUI/AppKit shell (macOS). The Swift code (native_shell/Sources) owns the menu bar,
/// the Library window and the native windows; the host app behind it keeps the emulation thread,
/// the game window and the library.
///
/// Layers: Swift <-> C API (bridge/eg_bridge.h, bridge/eg_shell.h) <-> bridge_*.{cpp,mm} <->
/// NativeShell::Host (this header) <-> the host app. Only the bridge files call Host. The bridge
/// names no UI toolkit: the Host's methods and the few functions of Bridge (bridge_internal.h)
/// that touch the event loop are defined by the host app (src/native_host/host.mm).
namespace NativeShell {

/// Why a game is paused (eg_bridge.h EG_PAUSE_*). Only the player resumes a game held for
/// Sleep, Away or Controller; Background resumes when the app comes forward again.
enum class PauseReason : u8 {
    User = 0,       ///< The player (menu, hotkey, game bar)
    Background = 1, ///< ui.pause_when_in_background
    Sleep = 2,      ///< ui.pause_on_sleep: the Mac or its displays went to sleep
    Controller = 3, ///< ui.pause_on_controller_loss: a pad holding a seat went away
    Away = 4,       ///< ui.pause_on_sleep: screen lock, screen saver or another user's session
};

struct SessionInfo {
    enum class Phase : u8 { Idle, Running, Paused, Stopping };
    Phase phase{Phase::Idle};
    PauseReason pause_reason{PauseReason::User}; ///< While Paused
    u64 program_id{};
    std::string title; ///< Without the "(64-bit)" suffix
    std::string path;
    bool docked{};
    bool uncapped{};
    bool muted{};
    int volume{};
    bool perf_overlay{};
    bool orphaned{}; ///< A stop terminated emulation: no further game until a relaunch
};

/// One game of the library (GameLibrary, through the library service the scans fill).
struct LibraryGame {
    std::string entry_json; ///< GameLibrary::ToJson of the entry, user title applied
    std::string group;      ///< Game folder it was found in; "" for individually added games
    bool favorite{};
    bool removable{}; ///< Added individually: "Remove from Library" applies
};

struct CommandInfo {
    std::string_view id;
    std::string_view title; ///< English, for diagnostics; the menu has its own titles
};

struct CommandState {
    bool enabled{};
    bool checked{};
};

/// A game folder the library scans (the installed-content pseudo folders "SDMC", "UserNAND"
/// and "SysNAND" included).
struct GameFolder {
    std::string path;
    bool deep_scan{};
};

/// A hotkey as the settings store it.
struct Hotkey {
    std::string group;
    std::string name;
    std::string controller; ///< Controller chord ("Home+Plus", "" = none)
};

/// A game's own config, loaded into the live settings while the object lives.
class GameConfig {
public:
    virtual ~GameConfig() = default;
    /// Writes the live values into the game's config file; false when that failed.
    virtual bool Save() = 0;
};

/// The host app as the bridge sees it. Not virtual: declared here, defined once per host app.
/// All members run on the main thread; the mutating ones are called by the bridge from a queued
/// invocation (never inside an AppKit action).
class Host {
public:
    explicit Host(HostApp& window_) : window{window_} {}

    // The emulator the shell runs on (never null while the Host lives).
    Core::System& System() const;
    InputCommon::InputSubsystem& Input() const;
    /// The provider the library's scans register game folder content in.
    FileSys::ManualContentProvider& Provider() const;

    // App
    void Quit();
    void Relaunch();
    void SaveConfig();
    /// SaveConfig, false when the file could not be written.
    bool SaveConfigChecked();
    bool GameRunning() const;
    /// No boot attempt, no game, no stop under way, no orphaned session and the core is off:
    /// the only state in which native actions change things at once (everything else queues
    /// or refuses). All native mutations and core-derived queries go by this.
    bool Idle() const;
    /// This process may write saves (App::OwnSaves).
    bool OwnSaves();
    /// Why not, for the player (after OwnSaves said no).
    const char* SavesInUse() const;
    /// A stop had to terminate emulation: nothing may touch the core until a relaunch.
    bool Orphaned() const;
    /// Another instance goes on in a moment; this one ends then.
    bool Opening() const;
    void AnswerNext(bool stop);
    /// A boot attempt or a stop is under way.
    bool Busy() const;
    /// Live session changes (docked, frame rate, volume, settings that apply at once) are
    /// allowed: false while busy or orphaned (logged with `what`).
    bool MayChangeLive(std::string_view what) const;
    /// Command-line boot: its full-screen launch parameter for the hand-off (-1 = the setting),
    /// once.
    int TakeLaunchFullScreen();
    /// EDEN_NX2_UI_SCRIPT runs: the app never takes the focus or raises its windows.
    static bool TestMode();
    /// A test run that nobody watches (its script does not start with "foreground"): windows are
    /// parked below the desktop (QuietWindows), also those the host shows itself.
    static bool Quiet();
    /// Where the game window will appear at the next start (eg_session_game_window_frame):
    /// x, y, width, height in Cocoa screen coordinates and the height of its title bar. The
    /// hidden window is given the size the next boot gives it for that. False: not known.
    bool GameWindowFrame(double* frame);
    /// System::ApplySettings while a game runs (settings that System pushes to the guest).
    void ApplySystemSettings();
    /// GPU/driver of the running game ("" when idle).
    std::string RendererName() const;

    // Session
    SessionInfo Session() const;
    /// Boots; returns false when the game did not start (the reason is shown by the caller).
    bool Boot(const std::string& path, bool global_config);
    void SetPaused(bool paused);
    void Stop();
    void Restart();
    void Screenshot();
    /// A picture of the running game for its cover; arrives as NativeShell::CoverCaptured.
    void CaptureCover();
    /// The game bar takes the controllers: the game reads neutral pads, and the direction pad,
    /// the left stick and the two face buttons arrive as PadStep. Giving them back waits until
    /// every button is up, so the press that closed the bar never reaches the game. GUI thread,
    /// not queued. False: a controller dialog or the controller applet has the pads already.
    bool TakePads(bool taken);
    /// The shell has the pads (TakePads; also while a turn waits for its buttons to come up).
    bool PadsTaken() const;
    /// Gives the pads back at once (a restart, the app quitting).
    void DropPads();
    /// The bar asked a question: accept and back count again after both were up once.
    void RearmPads();
    /// `save` false: the caller saves (batch reset).
    void SetDocked(bool docked, bool save = true);
    void SetUncapped(bool uncapped);
    /// One controller hotkey's chord ("Home+Plus", "" = none), applied at once and saved.
    void SetControllerHotkey(const std::string& name, const std::string& buttons);
    /// While Settings records a chord no controller hotkey fires.
    void SuspendControllerHotkeys(bool suspended);
    void SetMuted(bool muted);
    /// `save` false: heard at once, neither saved nor announced to the shell (a value on its
    /// way; the one it ends on is set with `save`).
    void SetVolume(int volume, bool save = true);
    void SetPerfOverlay(bool shown);
    /// After ui.hide_mouse changed: the pointer hiding follows at once.
    void ApplyHideMouse();
    /// Runs a stop, restart or quit (Confirm*) the user confirmed in the shell, without asking.
    void Confirmed(int action);
    /// Closing sheet "Force Stop": stops the emulation thread now. If it does not stop at once it
    /// is terminated, which leaves the session orphaned (no further boot until a relaunch).
    void ForceStop();
    /// App::AutoPause: the Mac's sleep and away notifications (UI scripts), a lost controller
    /// seat (the Swift shell's pauseForLostSeat).
    bool AutoPause(PauseReason reason);

    // Commands (menu items without their own function)
    std::span<const CommandInfo> Commands() const;
    std::optional<CommandState> State(std::string_view id) const;
    /// False for an unknown or disabled id.
    bool Perform(std::string_view id, const std::string& argument);

    // Library (GameLibrary records held by the library service). Mutating calls save the
    // config where needed and rescan; while a game runs the rescan waits (boot fence).
    std::vector<LibraryGame> LibraryGames() const;
    /// Program id of the library game booted from `path` (0 when not in the library).
    u64 LibraryProgramId(const std::string& path) const;
    /// Title the library shows for the game booted from `path` ("" when not in the library).
    std::string LibraryTitle(const std::string& path) const;
    bool LibraryScanning() const;
    void LibraryRefresh();
    std::vector<std::string> LibraryRecent() const;
    /// Game files, loose dumps (any of their folders) and folders of games.
    void LibraryAdd(const std::vector<std::string>& paths);
    void LibraryRemove(const std::string& path);
    void LibrarySetFavorite(u64 program_id, bool favorite);
    /// Empty `title` clears the name; saved off the UI thread (failure: Message).
    void LibrarySetUserTitle(const std::string& path, u64 program_id, const std::string& title);
    /// Add-on on/off (Settings::values.disabled_addons); false when the add-on is unknown.
    bool LibrarySetAddOnEnabled(u64 program_id, const std::string& name,
                                const std::string& version, bool enabled);
    void LibraryOpenSaveData(u64 program_id, const std::string& path);
    void LibraryOpenModFolder(u64 program_id, const std::string& path);
    /// The store of the library's records (icons, user titles).
    std::shared_ptr<GameLibrary::Store> LibraryStore() const;

    // Save history (frontend_common/save_history.h; eg_bridge.h "Save history"). Not queued.
    std::string HistoryJson(u64 program_id);
    /// Idle only. "" on success, else the reason (English).
    std::string HistoryRestore(u64 program_id, const std::string& id);
    std::string HistoryUndo(u64 program_id);
    std::string HistoryClear(u64 program_id);
    std::string HistoryKeepAsIs();
    /// The game's newest session copy (unix end, play time; 0 = none) and newest picture path
    /// ("" = none), for its Library row.
    struct HistoryRow {
        s64 last_session{};
        u64 last_session_played{};
        std::string last_picture;
    };
    HistoryRow LibraryHistory(u64 program_id) const;

    // Settings the bridge reads and writes as lists
    std::vector<GameFolder> GameFolders() const;
    /// Replaces the list (the caller saves the config and rescans).
    void SetGameFolders(const std::vector<GameFolder>& folders);
    std::vector<Hotkey> Hotkeys() const;
    /// Loads the per-game config `name` (custom/<name>.ini) into the live settings.
    std::unique_ptr<GameConfig> OpenGameConfig(const std::string& name);

    // Setup.
    /// "" on success, else the reason (English).
    std::string InstallKeys(const std::string& path);
    /// A firmware folder or a .zip of one. Progress and the outcome are sent as TaskEvent.
    void InstallFirmware(const std::string& path);
    /// Move-in: installs the .nca files of `folder` as the firmware inside a task the caller runs
    /// (no task events of its own). `progress` returns true to cancel. "" on success, else the
    /// reason (English).
    std::string InstallFirmwareFolder(const std::string& folder,
                                      const std::function<bool(double fraction)>& progress);
    /// Key or firmware files changed outside the installers (a Move-in undo): the keys are read
    /// again, the file system factories recreated and the library reread.
    void ContentChanged();
    /// Move-in: the save it replaces goes into the save history first ("" ok, else the reason).
    std::string HistoryBeforeMoveIn(u64 program_id, const std::string& title);
    u64 PlayTime(u64 program_id) const;
    void SetPlayTime(u64 program_id, u64 seconds);

    /// Shell state the Host keeps (set by the host app).
    bool stopping{};
    bool game_window_shown{};
    /// The game being started has no shader cache yet (checked before the boot).
    bool first_boot{};
    /// Before a boot of `path`: what the loading view shows starts over.
    void BeforeBoot(const std::string& path);
    /// After a boot of `path`: a game without a name of its own takes the library's title.
    void UseLibraryTitle(const std::string& path);

private:
    struct Command;
    static std::span<const Command> Table();

    HostApp& window;
};

/// Valid after Start until Shutdown.
Host& GetHost();
/// Start has run (and Shutdown has not).
bool Started();

// ---- Host app -> shell (main thread) --------------------------------------------------------

/// Creates the Host and starts the Swift shell (menu bar, Library window). With `own_saves` a
/// move-in a crash interrupted is rolled back first (App::OwnSaves does it later otherwise).
void Start(HostApp& app, bool own_saves);
/// The host app is being destroyed: the Host goes (nothing reaches the app afterwards).
void Shutdown();
/// The app's event loop is about to end normally (the run is recorded as cleanly ended).
void AppQuitting();
/// The game is shown: `ns_view` is an NSView in the game's top-level window; nullptr: the game
/// window is hidden.
void GameWindow(void* ns_view);
/// Session state changed (phase, docked, frame rate, volume, ...). Coalesced: one event per
/// event-loop pass, so calling it from every UI update is fine.
void SessionChanged();
void LibraryChanged();
void SettingsChanged();
/// Queued work that may ask a modal question started (true) or ended (false).
void ModalChanged(bool active);
/// The Dock icon was clicked (or the app activated): show a window if none is visible.
void Reopen();
/// The Dock icon's menu (an NSMenu*, owned by the shell; nullptr: none).
void* DockMenu();
/// A Spotlight result of the app was chosen: `id` is its unique identifier (program ID).
void ContinueActivity(const std::string& id);
/// A game file was opened in Finder: plays it unless a game is active.
void OpenGame(const std::string& path);
/// 0 info, 1 warning, 2 error (shown by the shell as an alert).
void Message(int level, const std::string& text);

/// What the shell asks before (eg_bridge.h EG_CONFIRM_*), and why.
enum ConfirmAction : int {
    ConfirmStop = 0,
    ConfirmRestart = 1,
    ConfirmQuit = 2,
    ConfirmRelaunch = 3,
};
enum ConfirmReason : int { ConfirmAsk = 1, ConfirmExitLocked = 2 };
/// Or'ed into the reason: a controller hotkey asked, so the controller answers.
constexpr int ConfirmByPad = 4;
/// The host app wants to stop, restart or quit and the settings say to ask: the shell shows its
/// sheet and calls Host::Confirmed when the user agrees.
void Confirm(ConfirmAction action, int reason);

/// Loading progress of the starting game (VideoCore::LoadCallbackStage as 0/1/2); stage -1: the
/// first frame is shown.
void Loading(int stage, u64 value, u64 total);
/// Shaders being built right now (changes only).
void ShadersBuilding(int count);
/// Values of the last stats interval for the performance HUD (only sent while it is on).
void Stats(double fps, double frame_ms, double speed);
/// The file of a screenshot ("" = it could not be saved).
void ScreenshotSaved(const std::string& path);
/// Host::CaptureCover: the picture, a temporary JPEG ("" = not taken).
void CoverCaptured(const std::string& path);

/// A game did not start. `reason` is plain English, `code` the error code, `detail` the
/// loader's own text (both may be ""). `kind` tells the shell which help to offer: "keys",
/// "file" (unreadable or damaged), "addon" (an update or DLC by itself), "format", "driver",
/// "relaunch", "busy" (an installation), "later" (`reason` says what to do) or "" (none).
struct LoadFailure {
    std::string reason;
    std::string code;
    std::string detail;
    std::string kind;
};
void LoadFailed(const std::string& title, const std::string& path, const LoadFailure& failure);
/// The guest hit a fatal error while running (core notification); the game may keep running.
void GuestError(const std::string& text);
/// The host stops the game after a host graphics fault (device lost, out of graphics memory).
void GraphicsFault(int kind);
/// Emulation had to be terminated: no game starts until MacGlantine is relaunched.
void RelaunchNeeded(const std::string& text);
/// The next game's instance takes long: asks whether to go on waiting (Host::AnswerNext), or
/// (NextNone) takes the question away. NextLibrary: a relaunch, no game follows.
enum NextWait { NextNone, NextGame, NextLibrary };
void NextQuestion(NextWait what);
/// EDEN_NX2_UI_SCRIPT: the step to go on with (the next game's image does not start it over).
u64 UiScriptNext();
void SetUiScriptNext(u64 step);
/// A controller hotkey toggled full screen.
void ToggleFullScreen();
/// The "Game Bar" controller hotkey fired while a game runs.
void GameBarPad();
/// The amiibo hotkey fired with no amiibo loaded: the shell shows its chooser.
void ChooseAmiibo();
/// One step from the controller while the game bar has it. PadRest: the direction was let go.
/// PadLost: something else ended configuration mode, the game reads the pads again.
enum PadStepKind : int {
    PadUp = 0,
    PadDown = 1,
    PadLeft = 2,
    PadRight = 3,
    PadAccept = 4,
    PadBack = 5,
    PadRest = 6,
    PadLost = 7,
};
void PadStep(PadStepKind step);
/// Leave full screen (no-op when the game window is not in it or already leaving).
void LeaveFullScreen();
/// An SDL controller was connected or removed (InputSubsystem::SetDeviceChangedCallback, on the
/// main thread). A removed pad that held a seat of the running game: eg_shell_seat_lost.
void DeviceChanged(const Common::ParamPackage& device, bool connected);
/// At start: every connected controller no player uses gets a seat (ui.auto_seat).
void SeatControllers();
/// The game bar gave the pads back: seats catch up with controllers that came or went.
void SeatsReleased();

/// A long task (eg_shell.h eg_shell_task). `state`: "running", "done" or "failed".
void TaskEvent(std::string_view kind, std::string_view state, double fraction,
               std::string_view title, std::string_view detail);
/// The user asked the running task to stop (eg_task_cancel); cleared by TaskBegin.
bool TaskCancelled();
void TaskCancel();
/// A task starts: cancellation is cleared, and Quit and Relaunch wait until TaskEnd.
void TaskBegin();
void TaskEnd();
bool TaskRunning();

/// The game's applets the shell shows itself (bridge_applets.mm). Their requests reach the
/// shell as eg_shell_applet events on the main thread.
std::unique_ptr<Core::Frontend::SoftwareKeyboardApplet> MakeSoftwareKeyboard();
std::unique_ptr<Core::Frontend::ErrorApplet> MakeErrorDisplay();

} // namespace NativeShell
