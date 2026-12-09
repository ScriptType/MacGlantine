// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The native host's side of the shell's seam: NativeShell::Host as the bridge calls it
// (yuzu/native_shell/native_shell.h) and the event loop functions of the bridge
// (bridge_internal.h), on AppKit's run loop.

#import <AppKit/AppKit.h>

#include <algorithm>
#include <cctype>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nx2_switches.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/crypto/key_manager.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/nfp/nfp_types.h"
#include "frontend_common/emu_thread.h"
#include "frontend_common/game_library.h"
#include "frontend_common/library_service.h"
#include "frontend_common/play_time_manager.h"
#include "frontend_common/shell_config.h"
#include "frontend_common/shell_settings.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "input_common/main.h"
#include "native_host/app.h"
#include "native_host/game_window.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/native_shell.h"

namespace NativeShell {

namespace Sw = Common::Nx2Switches;

// ---- The event loop ------------------------------------------------------------------------------

namespace Bridge {

void Invoke(std::function<void()> work) {
    NativeHost::OnMain(std::move(work));
}

void Soon(std::function<void()> work) {
    // Behind what is queued now and what that queues in turn.
    NativeHost::OnMain([work = std::move(work)]() mutable { NativeHost::OnMain(std::move(work)); });
}

void After(int milliseconds, std::function<void()> work) {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, milliseconds * NSEC_PER_MSEC),
                   dispatch_get_main_queue(), ^{
                     work();
                   });
}

bool ModalActive() {
    return NSApp.modalWindow != nil;
}

void RaiseDialogOpenedByWork(bool) {
    // The app's own alerts come forward by themselves.
}

} // namespace Bridge

// ---- App -----------------------------------------------------------------------------------------

Core::System& Host::System() const {
    return *window.system;
}

InputCommon::InputSubsystem& Host::Input() const {
    return *window.input_subsystem;
}

FileSys::ManualContentProvider& Host::Provider() const {
    return *window.provider;
}

std::shared_ptr<GameLibrary::Store> Host::LibraryStore() const {
    return window.library->Store();
}

std::vector<GameFolder> Host::GameFolders() const {
    std::vector<GameFolder> folders;
    for (const auto& dir : ShellSettings::values.game_dirs) {
        folders.push_back({dir.path, dir.deep_scan});
    }
    return folders;
}

void Host::SetGameFolders(const std::vector<GameFolder>& folders) {
    // A folder that stays keeps what the file holds about it beyond these two values.
    std::vector<ShellSettings::GameDir> dirs;
    for (const auto& folder : folders) {
        ShellSettings::GameDir dir{folder.path, folder.deep_scan, true};
        for (const auto& known : ShellSettings::values.game_dirs) {
            if (known.path == folder.path) {
                dir.expanded = known.expanded;
            }
        }
        dirs.push_back(dir);
    }
    ShellSettings::values.game_dirs = dirs;
}

std::vector<Hotkey> Host::Hotkeys() const {
    std::vector<Hotkey> hotkeys;
    for (const auto& hotkey : ShellSettings::values.hotkeys) {
        hotkeys.push_back({hotkey.group, hotkey.name, hotkey.controller_keyseq});
    }
    return hotkeys;
}

namespace {

class ShellGameConfig final : public GameConfig {
public:
    explicit ShellGameConfig(const std::string& name)
        : config{name, Config::ConfigType::PerGameConfig} {}

    bool Save() override {
        config.SaveAllValues();
        return config.LastWriteSucceeded();
    }

private:
    ShellConfig config;
};

/// Ends the app's run loop: main() goes on behind [NSApp run].
void StopRunLoop() {
    [NSApp stop:nil];
    // stop: takes effect after the next event.
    NSEvent* wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                       location:NSZeroPoint
                                  modifierFlags:0
                                      timestamp:0
                                   windowNumber:0
                                        context:nil
                                        subtype:0
                                          data1:0
                                          data2:0];
    [NSApp postEvent:wake atStart:NO];
}

} // namespace

std::unique_ptr<GameConfig> Host::OpenGameConfig(const std::string& name) {
    return std::make_unique<ShellGameConfig>(name);
}

void Host::Quit() {
    window.quitting = true;
    if (window.Quit(false)) {
        if (window.session_orphaned) {
            window.ExitAbandoned();
        }
        StopRunLoop();
    } else {
        window.quitting = false;
    }
}

void Host::Relaunch() {
    window.quitting = true;
    Sw::RequestRelaunch();
    if (window.Quit(true)) {
        if (window.session_orphaned) {
            window.ExitAbandoned();
        }
        StopRunLoop();
    } else {
        // The user is asked first (or declined).
        Sw::RequestRelaunch(false);
        window.quitting = false;
    }
}

void Host::SaveConfig() {
    window.SaveConfig();
}

bool Host::SaveConfigChecked() {
    window.config->ResetWriteStatus();
    window.config->SaveAllValues();
    return window.config->LastWriteSucceeded();
}

bool Host::GameRunning() const {
    return window.emulation_running;
}

bool Host::Idle() const {
    return !window.booting && !window.emulation_running && !window.session_orphaned &&
           !stopping && !window.system->IsPoweredOn();
}

bool Host::Orphaned() const {
    return window.session_orphaned;
}

bool Host::Busy() const {
    return window.booting || stopping;
}

int Host::TakeLaunchFullScreen() {
    const int value = window.launch_full_screen;
    window.launch_full_screen = -1;
    return value;
}

bool Host::TestMode() {
    const char* script = std::getenv("EDEN_NX2_UI_SCRIPT");
    return script != nullptr && *script != '\0';
}

bool Host::Quiet() {
    // As AppBridge.quiet: the first step that is not empty or a comment.
    static const bool quiet = [] {
        if (!TestMode()) {
            return false;
        }
        // Whitespace as Swift's trim sees it in practice (ASCII, and U+00A0 in UTF-8).
        constexpr const char* blank = " \t\r\xC2\xA0";
        std::ifstream file{std::getenv("EDEN_NX2_UI_SCRIPT")};
        std::string line;
        while (std::getline(file, line)) {
            const auto start = line.find_first_not_of(blank);
            if (start == std::string::npos || line[start] == '#') {
                continue;
            }
            const auto end = line.find_first_of(blank, start);
            return line.substr(start, end == std::string::npos ? end : end - start) !=
                   "foreground";
        }
        return true;
    }();
    return quiet;
}

bool Host::GameWindowFrame(double* frame) {
    if (window.emulation_running) {
        return false;
    }
    // What a boot does before it shows the window (the top left corner stays). A game with its
    // own docked setting may still get the other size; the shell copes with that.
    return window.game_window->ExpectedFrame(Settings::IsDockedMode(), frame);
}

void Host::ApplySystemSettings() {
    if (window.system->IsPoweredOn()) {
        window.system->ApplySettings();
    }
}

std::string Host::RendererName() const {
    // Taken at boot: the GPU is never asked while a stop runs.
    return window.emulation_running ? window.renderer : std::string{};
}

// ---- Session -------------------------------------------------------------------------------------

SessionInfo Host::Session() const {
    SessionInfo info;
    if (window.emulation_running) {
        const bool running = window.emu_thread != nullptr && window.emu_thread->IsRunning();
        info.phase = stopping ? SessionInfo::Phase::Stopping
                              : (running ? SessionInfo::Phase::Running : SessionInfo::Phase::Paused);
        info.program_id = window.program_id; // Cached at boot / program change
        info.title = window.game_title;
        info.path = window.current_game_path;
        if (info.phase == SessionInfo::Phase::Paused) {
            info.pause_reason = window.pause_reason;
        }
    }
    info.docked = Settings::IsDockedMode();
    info.uncapped = !Settings::values.use_speed_limit.GetValue();
    info.muted = Settings::values.audio_muted.GetValue();
    info.volume = static_cast<int>(Settings::values.volume.GetValue());
    info.perf_overlay = window.perf_overlay;
    info.orphaned = window.session_orphaned;
    return info;
}

bool Host::Boot(const std::string& path, bool global_config) {
    // eg_session_boot: ignored while a game runs or another boot attempt is under way.
    if (window.emulation_running || window.booting) {
        return false;
    }
    // First boot of a title: its shader cache folder does not exist yet (the loading view says
    // the cache is being built). Unknown program ids count as not first.
    first_boot = false;
    if (const u64 program_id = LibraryProgramId(path); program_id != 0) {
        std::error_code ec;
        const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir) /
                         fmt::format("{:016x}", program_id);
        first_boot = !std::filesystem::is_directory(dir, ec) || std::filesystem::is_empty(dir, ec);
    }
    window.load_failure.reset();
    window.shaders = 0;
    // A failure shows the shell's sheet (App::BootEnded, also for restarts).
    window.BootGame(path, NativeHost::App::ApplicationAppletParameters(),
                    global_config ? NativeHost::App::StartGameType::Global
                                  : NativeHost::App::StartGameType::Normal);
    UseLibraryTitle(path);
    return window.emulation_running;
}

void Host::UseLibraryTitle(const std::string& path) {
    // A game without a name in its files (loose dumps: "main") is called what the library
    // calls it.
    if (window.emulation_running &&
        window.game_title == Common::FS::PathToUTF8String(
                                 std::filesystem::path{Common::FS::ToU8String(path)}.filename())) {
        if (std::string title = LibraryTitle(path); !title.empty()) {
            // Named only by its title ID: what the shell shows (LibraryModel.swift displayTitle).
            if (title.size() == 16 && std::all_of(title.begin(), title.end(), [](char c) {
                    return std::isxdigit(static_cast<unsigned char>(c)) != 0;
                })) {
                title = "Untitled Game";
            }
            window.game_title = title;
            window.UpdateWindowTitle(title);
            SessionChanged();
        }
    }
}

void Host::SetPaused(bool paused) {
    if (!window.emulation_running || window.emu_thread == nullptr || stopping ||
        window.StopBegun()) {
        return;
    }
    if (paused && window.emu_thread->IsRunning()) {
        window.OnPauseGame();
    } else if (!paused && !window.emu_thread->IsRunning()) {
        window.OnStartGame();
    }
}

bool Host::AutoPause(PauseReason reason) {
    return window.AutoPause(reason);
}

void Host::Stop() {
    // A stop under way shows the closing sheet; asking again would only stack sheets.
    if (window.emulation_running && !stopping) {
        window.OnStopGame();
    }
}

void Host::Confirmed(int action) {
    window.confirmed = true;
    switch (action) {
    case ConfirmStop:
        Stop();
        break;
    case ConfirmRestart:
        Restart();
        break;
    case ConfirmQuit:
        Quit();
        break;
    case ConfirmRelaunch:
        Relaunch();
        break;
    default:
        break;
    }
    window.confirmed = false;
}

void Host::ForceStop() {
    if (!window.emulation_running || !stopping) {
        return;
    }
    LOG_WARNING(Frontend, "native shell: Force Stop");
    // Same steps as ShutdownGame, with a short wait before the thread is abandoned (which
    // orphans the session: OnEmulationStopped offers the relaunch).
    window.force_stop = true;
    window.OnEmulationStopTimeExpired();
    window.OnEmulationStopped();
    window.force_stop = false;
}

void Host::Restart() {
    if (!window.emulation_running || Busy()) {
        return;
    }
    // OnRestartGame shuts down and boots again: keep the game window.
    const std::string path = window.current_game_path;
    // The bar does not keep the pads across the restart (the input devices reload).
    DropPads();
    window.restarting = true;
    window.OnRestartGame();
    window.restarting = false;
    if (!window.emulation_running) {
        window.HideGameWindow();
    }
    UseLibraryTitle(path);
}

void Host::Screenshot() {
    window.OnCaptureScreenshot();
}

void Host::CaptureCover() {
    window.OnCaptureCover();
}

bool Host::MayChangeLive(std::string_view what) const {
    // While a boot or a stop is under way the core and the controllers are being set up or torn
    // down; an orphaned session still has the old core powered on. Live changes wait for a
    // running game or idle.
    if (window.session_orphaned || Busy()) {
        LOG_INFO(Frontend, "native shell: {} refused (starting, stopping or orphaned)", what);
        return false;
    }
    return true;
}

void Host::SetDocked(bool docked, bool save) {
    if (!MayChangeLive("docked mode")) {
        return;
    }
    const bool was_docked = Settings::IsDockedMode();
    (void)Sw::ChangeSetting("use_docked_mode", docked ? "1" : "0", !Idle());
    const bool now_docked = Settings::IsDockedMode();
    if (now_docked != was_docked) {
        // Docked mode cannot use the handheld controller.
        auto& hid = window.system->HIDCore();
        auto* handheld = hid.GetEmulatedController(Core::HID::NpadIdType::Handheld);
        if (now_docked && handheld->IsConnected()) {
            auto* player_1 = hid.GetEmulatedController(Core::HID::NpadIdType::Player1);
            handheld->Disconnect();
            player_1->SetNpadStyleIndex(Core::HID::NpadStyleIndex::Fullkey);
            player_1->Connect();
        }
        if (window.system->IsPoweredOn()) {
            window.system->GetAppletManager().OperationModeChanged();
        }
    }
    if (save) {
        SaveConfig();
    }
    SettingsChanged();
}

void Host::SetControllerHotkey(const std::string& name, const std::string& buttons) {
    for (auto& hotkey : ShellSettings::values.hotkeys) {
        if (hotkey.group == "Main Window" && hotkey.name == name) {
            hotkey.controller_keyseq = buttons;
        }
    }
    window.ApplyControllerHotkeys();
    SaveConfig();
    SettingsChanged();
}

void Host::SuspendControllerHotkeys(bool suspended) {
    window.hotkeys_suspended = suspended;
}

void Host::SetUncapped(bool uncapped) {
    if (!MayChangeLive("frame rate")) {
        return;
    }
    // Session-only: the current value (the game's own when it has one), not saved; the stop
    // restores it (OnShutdownBegin, RestoreGlobalState, OnEmulationStopped).
    Settings::values.use_speed_limit.SetValue(!uncapped);
    Settings::SetSpeedMode(Settings::SpeedMode::Standard);
    SessionChanged();
    SettingsChanged();
}

void Host::SetMuted(bool muted) {
    if (!MayChangeLive("mute")) {
        return;
    }
    (void)Sw::ChangeSetting("audio_muted", muted ? "true" : "false", !Idle());
    SessionChanged();
    SaveConfig();
    SettingsChanged();
}

void Host::SetVolume(int volume, bool save) {
    if (!MayChangeLive("volume")) {
        return;
    }
    (void)Sw::ChangeSetting("volume", std::to_string(volume), !Idle());
    SessionChanged();
    if (save) {
        SaveConfig();
        SettingsChanged();
    }
}

void Host::SetPerfOverlay(bool shown) {
    // The performance HUD is the shell's (ui.hud_performance); this is only remembered.
    window.perf_overlay = shown;
}

void Host::ApplyHideMouse() {
    // ui.hide_mouse and the mouse-as-stick setting apply at once.
    window.game_window->UpdatePointer();
}

// ---- Commands ------------------------------------------------------------------------------------

struct Host::Command {
    CommandInfo info;
    u64 applet;
    std::optional<Service::NFP::CabinetMode> cabinet;
};

std::span<const Host::Command> Host::Table() {
    using Service::AM::AppletProgramId;
    using Service::NFP::CabinetMode;
    // Develop (hidden menu; only with "Show features for developers"): firmware applets, with
    // firmware installed and no game running.
    static const std::array table{
        Command{{"develop.applet.album", "Album"}, u64(AppletProgramId::PhotoViewer), std::nullopt},
        Command{{"develop.applet.mii_edit", "Mii Editor"}, u64(AppletProgramId::MiiEdit),
                std::nullopt},
        Command{{"develop.applet.controller", "Controller Applet"},
                u64(AppletProgramId::Controller), std::nullopt},
        Command{{"develop.applet.home_menu", "Home Menu"}, u64(AppletProgramId::QLaunch),
                std::nullopt},
        Command{{"develop.applet.cabinet_nickname", "amiibo Nickname and Owner"},
                u64(AppletProgramId::Cabinet), CabinetMode::StartNicknameAndOwnerSettings},
        Command{{"develop.applet.cabinet_eraser", "amiibo Game Data Eraser"},
                u64(AppletProgramId::Cabinet), CabinetMode::StartGameDataEraser},
        Command{{"develop.applet.cabinet_restorer", "amiibo Restorer"},
                u64(AppletProgramId::Cabinet), CabinetMode::StartRestorer},
        Command{{"develop.applet.cabinet_formatter", "amiibo Formatter"},
                u64(AppletProgramId::Cabinet), CabinetMode::StartFormatter},
    };
    return table;
}

std::span<const CommandInfo> Host::Commands() const {
    static const auto infos = [] {
        std::vector<CommandInfo> list;
        for (const auto& command : Table()) {
            list.push_back(command.info);
        }
        return list;
    }();
    return infos;
}

std::optional<CommandState> Host::State(std::string_view id) const {
    for (const auto& command : Table()) {
        if (command.info.id == id) {
            return CommandState{window.FirmwareAppletsAvailable(), false};
        }
    }
    return std::nullopt;
}

bool Host::Perform(std::string_view id, const std::string&) {
    for (const auto& command : Table()) {
        if (command.info.id == id) {
            if (!window.FirmwareAppletsAvailable()) {
                return false;
            }
            window.LaunchFirmwareApplet(command.applet, command.cabinet);
            return true;
        }
    }
    return false;
}

// ---- Library -------------------------------------------------------------------------------------

std::vector<LibraryGame> Host::LibraryGames() const {
    std::vector<LibraryGame> games;
    const auto& favorites = ShellSettings::values.favorited_ids;
    for (const auto& game : window.library->Games()) {
        auto entry = nlohmann::json::parse(GameLibrary::ToJson(game.entry), nullptr, false);
        if (!entry.is_object()) {
            continue;
        }
        // The name shown now (a rename is shown at once); "" when it is the files' own title.
        const std::string shown = game.entry.DisplayTitle();
        entry["user_title"] = shown != game.entry.title ? shown : std::string{};
        const u64 program_id = game.entry.program_id;
        games.push_back({
            .entry_json = entry.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
            .group = game.folder,
            .favorite = program_id != 0 && std::find(favorites.begin(), favorites.end(),
                                                     program_id) != favorites.end(),
            .removable = window.library->IsAddedGame(game.entry.path),
        });
    }
    return games;
}

u64 Host::LibraryProgramId(const std::string& path) const {
    return window.library->ProgramId(path);
}

std::string Host::LibraryTitle(const std::string& path) const {
    return window.library->Title(path);
}

bool Host::LibraryScanning() const {
    return window.library->IsScanning();
}

void Host::LibraryRefresh() {
    window.library->Populate();
    LibraryChanged();
}

std::vector<std::string> Host::LibraryRecent() const {
    return ShellSettings::values.recent_files;
}

void Host::LibraryAdd(const std::vector<std::string>& paths) {
    window.AddGames(paths);
}

void Host::LibraryRemove(const std::string& path) {
    if (!window.library->RemoveAddedGame(path)) {
        Message(1, "The configuration could not be saved, so the game stays in the library.");
    }
    LibraryChanged();
}

void Host::LibrarySetFavorite(u64 program_id, bool favorite) {
    const auto& favorites = ShellSettings::values.favorited_ids;
    const bool is_favorite =
        std::find(favorites.begin(), favorites.end(), program_id) != favorites.end();
    if (program_id == 0 || is_favorite == favorite) {
        return;
    }
    window.library->ToggleFavorite(program_id); // Saves the config.
    LibraryChanged();
}

void Host::LibrarySetUserTitle(const std::string& path, u64 program_id, const std::string& title) {
    window.library->SetUserTitle(path, program_id, title);
    LibraryChanged();
}

bool Host::LibrarySetAddOnEnabled(u64 program_id, const std::string& name,
                                  const std::string& version, bool enabled) {
    if (program_id == 0 || !Idle()) {
        return false;
    }
    // The key the add-on lists use: "Update@<numeric version>" for external updates, else the
    // patch name.
    const FileSys::PatchManager pm{program_id, window.system->GetFileSystemController(),
                                   window.system->GetContentProvider()};
    std::optional<std::string> key;
    for (const auto& patch : pm.GetPatches()) {
        if (patch.name != name || (!version.empty() && patch.version != version)) {
            continue;
        }
        const bool external_update = patch.type == FileSys::PatchType::Update &&
                                     patch.source == FileSys::PatchSource::External &&
                                     patch.numeric_version != 0;
        key = external_update ? fmt::format("Update@{}", patch.numeric_version) : patch.name;
        break;
    }
    if (!key) {
        return false;
    }
    auto& disabled = Settings::values.disabled_addons[program_id];
    const bool listed = std::find(disabled.begin(), disabled.end(), *key) != disabled.end();
    if (enabled && listed) {
        std::erase(disabled, *key);
    } else if (!enabled && !listed) {
        disabled.push_back(*key);
    } else {
        return true;
    }
    SaveConfig();
    // The add-on lists of the library come from the scan.
    LibraryRefresh();
    return true;
}

void Host::LibraryOpenSaveData(u64 program_id, const std::string& path) {
    if (program_id != 0) {
        window.OpenFolder(program_id, false, path);
    }
}

void Host::LibraryOpenModFolder(u64 program_id, const std::string& path) {
    if (program_id != 0) {
        window.OpenFolder(program_id, true, path);
    }
}

// ---- Save history ---------------------------------------------------------------------------------

std::string Host::HistoryJson(u64 program_id) {
    return window.HistoryJson(program_id);
}

std::string Host::HistoryRestore(u64 program_id, const std::string& id) {
    return window.HistoryRestore(program_id, id);
}

std::string Host::HistoryUndo(u64 program_id) {
    return window.HistoryUndo(program_id);
}

std::string Host::HistoryClear(u64 program_id) {
    return window.HistoryClear(program_id);
}

std::string Host::HistoryKeepAsIs() {
    return window.HistoryKeepAsIs();
}

Host::HistoryRow Host::LibraryHistory(u64 program_id) const {
    const auto latest = window.HistoryLatestOf(program_id);
    return {latest.ended, latest.played_seconds, Common::FS::PathToUTF8String(latest.picture)};
}

// ---- Setup ---------------------------------------------------------------------------------------

std::string Host::InstallKeys(const std::string& path) {
    if (window.session_orphaned) {
        return "Relaunch MacGlantine first: the last game had to be terminated.";
    }
    if (!Idle()) {
        return "Keys cannot be installed while a game is starting, running or stopping.";
    }
    return window.InstallKeys(path);
}

void Host::InstallFirmware(const std::string& path) {
    const auto refuse = [](std::string_view reason) {
        TaskEvent("firmware", "failed", -1.0, "Firmware was not installed", reason);
    };
    if (window.session_orphaned) {
        return refuse("Relaunch MacGlantine first: the last game had to be terminated.");
    }
    if (!Idle()) {
        return refuse("Firmware cannot be installed while a game is starting, running or "
                      "stopping.");
    }
    window.InstallFirmware(path);
}

std::string Host::InstallFirmwareFolder(const std::string& folder,
                                        const std::function<bool(double fraction)>& progress) {
    if (window.session_orphaned) {
        return "Relaunch MacGlantine first: the last game had to be terminated.";
    }
    if (!Idle()) {
        return "Firmware cannot be installed while a game is starting, running or stopping.";
    }
    return window.InstallFirmwareFolder(folder, progress);
}

void Host::ContentChanged() {
    const FrontendCommon::LibraryService::Suspension suspension{*window.library};
    Core::Crypto::KeyManager::Instance().ResetKeys();
    window.system->GetFileSystemController().CreateFactories(*window.vfs);
    window.library->Store()->Invalidate();
    window.library->Populate();
    SettingsChanged();
}

std::string Host::HistoryBeforeMoveIn(u64 program_id, const std::string& title) {
    return window.HistoryBeforeMoveIn(program_id, title);
}

u64 Host::PlayTime(u64 program_id) const {
    return window.play_time_manager->GetPlayTime(program_id);
}

void Host::SetPlayTime(u64 program_id, u64 seconds) {
    if (seconds == 0) {
        window.play_time_manager->ResetProgramPlayTime(program_id);
    } else {
        window.play_time_manager->SetPlayTime(program_id, seconds);
    }
}

} // namespace NativeShell
