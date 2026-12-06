// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#import <AppKit/AppKit.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <sstream>
#include <thread>

#include <fmt/format.h>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/nx2_switches.h"
#include "common/scm_rev.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/crypto/key_manager.h"
#include "core/file_sys/card_image.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/savedata_factory.h"
#include "core/file_sys/submission_package.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/frontend/applets/cabinet.h"
#include "core/frontend/applets/controller.h"
#include "core/frontend/applets/error.h"
#include "core/frontend/applets/general.h"
#include "core/frontend/applets/mii_edit.h"
#include "core/frontend/applets/net_connect.h"
#include "core/frontend/applets/profile_select.h"
#include "core/frontend/applets/software_keyboard.h"
#include "core/frontend/applets/web_browser.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/am/frontend/applets.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/nfp/nfp_types.h"
#include "core/launch_params.h"
#include "core/loader/loader.h"
#include "core/perf_stats.h"
#include "frontend_common/content_manager.h"
#include "frontend_common/controller_hotkeys.h"
#include "frontend_common/emu_thread.h"
#include "frontend_common/firmware_install.h"
#include "frontend_common/firmware_manager.h"
#include "frontend_common/game_library.h"
#include "frontend_common/harness_hooks.h"
#include "frontend_common/library_service.h"
#include "frontend_common/play_time_manager.h"
#include "frontend_common/settings_generator.h"
#include "frontend_common/shell_config.h"
#include "frontend_common/shell_settings.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "input_common/drivers/mouse.h"
#include "input_common/drivers/virtual_amiibo.h"
#include "input_common/main.h"
#include "native_host/app.h"
#include "native_host/game_window.h"
#include "native_host/path_watcher.h"
#include "network/network.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_notify.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/util/macos_sleep.h"

namespace NativeHost {

namespace {

namespace Sw = Common::Nx2Switches;
using namespace Common::Literals;

// KosmicKrisp is the only graphics driver; there is nothing to fall back to without it.
constexpr const char* graphics_driver_broken =
    "Graphics driver missing or broken — reinstall MacGlantine.";

constexpr std::size_t max_recent_files = 10;

dispatch_source_t MakeTimer(int milliseconds, std::function<void()> tick) {
    dispatch_source_t timer =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
    const uint64_t interval = static_cast<uint64_t>(milliseconds) * NSEC_PER_MSEC;
    dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(interval)),
                              interval, interval / 10);
    dispatch_source_set_event_handler(timer, ^{
      tick();
    });
    return timer;
}

void RemoveCachedContents() {
    const auto cache_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    for (const char* name : {"fonts", "offline_web_applet_manual",
                             "offline_web_applet_legal_information",
                             "offline_web_applet_system_data"}) {
        Common::FS::RemoveDirRecursively(cache_dir / name);
    }
}

std::shared_ptr<GameLibrary::Store> MakeLibraryStore() {
    // The title-ID keyed metadata cache it replaces.
    void(Common::FS::RemoveDirRecursively(Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) /
                                          "game_list"));
    auto library = std::make_shared<GameLibrary::Store>();
    library->Load();
    return library;
}

/// The game window's title after the game's name.
std::string StatsText(double fps, double frame_ms) {
    std::string stats =
        fmt::format("{:.0f} fps · {:.1f} ms", std::round(fps), frame_ms);
    switch (Settings::values.current_speed_mode.GetValue()) {
    case Settings::SpeedMode::Slow:
        stats = "Slow · " + stats;
        break;
    case Settings::SpeedMode::Turbo:
        stats = "Turbo · " + stats;
        break;
    case Settings::SpeedMode::Standard:
        if (!Settings::values.use_speed_limit.GetValue()) {
            stats = "Uncapped · " + stats;
        }
        break;
    }
    return stats;
}

} // namespace

void OnMain(std::function<void()> work) {
    dispatch_async(dispatch_get_main_queue(), ^{
      work();
    });
}

struct App::Timers {
    dispatch_source_t input = nil;
    dispatch_source_t mouse = nil;
    dispatch_source_t stats = nil;
    dispatch_source_t hooks = nil;
    u64 shutdown = 0; ///< Number of the stop timer that counts; an older one does nothing
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

App::App(bool has_broken_vulkan_, const std::string& vulkan_report)
    : input_subsystem{std::make_shared<InputCommon::InputSubsystem>()},
      timers{std::make_unique<Timers>()}, has_broken_vulkan{has_broken_vulkan_} {
    system = std::make_unique<Core::System>();
    vfs = std::make_shared<FileSys::RealVfsFilesystem>();
    provider = std::make_unique<FileSys::ManualContentProvider>();

    Common::FS::CreateEdenPaths();
    system->Initialize();
    Common::Log::Initialize();
    Common::Log::Start();
    Network::Init();

    const auto build = fmt::format("MacGlantine Development Build | {}-{}",
                                   std::string{Common::g_scm_branch},
                                   std::string{Common::g_scm_desc});
    const auto override_build = fmt::format(
        fmt::runtime(std::string(Common::g_title_bar_format_idle)), std::string{Common::g_build_id});
    LOG_INFO(Frontend, "MacGlantine Version: {}", override_build.empty() ? build : override_build);
    LOG_INFO(Frontend, "Host app: native (AppKit), no Qt");
    LOG_INFO(Frontend, "Host CPU Threads: {}", std::thread::hardware_concurrency());
    LOG_INFO(Frontend, "Host OS: {}",
             NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    LOG_INFO(Frontend, "Host RAM: {:.2f} GiB",
             Common::GetMemInfo().TotalPhysicalMemory / f64{1_GiB});
    LOG_INFO(Frontend, "Host Swap: {:.2f} GiB", Common::GetMemInfo().TotalSwapMemory / f64{1_GiB});

    // Remove cached contents generated during the previous session
    RemoveCachedContents();

    config = std::make_unique<ShellConfig>();

    Common::Log::Filter filter;
    filter.ParseFilterString(Settings::values.log_filter.GetValue());
    Common::Log::SetGlobalFilter(filter);

    FrontendCommon::GenerateSettings();

    play_time_manager = std::make_unique<PlayTime::PlayTimeManager>();

    input_subsystem->Initialize();
    game_window = std::make_unique<GameWindow>(
        *system, input_subsystem,
        GameWindow::Events{
            .first_frame = [this] { OnLoadComplete(); },
            .close_requested =
                [] {
                    NativeShell::Bridge::Queue([] {
                        if (NativeShell::Started()) {
                            NativeShell::GetHost().Stop();
                        }
                    });
                },
            .screenshot_saved =
                [](const std::string& path) { NativeShell::ScreenshotSaved(path); },
            .game_running =
                [this] {
                    return emulation_running && emu_thread != nullptr && emu_thread->IsRunning() &&
                           !(NativeShell::Started() && NativeShell::GetHost().stopping);
                },
        });

    // Registered while no emulation thread runs and cleared in the destructor; called on an
    // emulation thread. The generation it saw drops errors of a stopped or replaced session.
    system->RegisterGuestErrorCallback([this](std::string message) {
        const u64 seen = generation.load();
        OnMain([this, token = std::weak_ptr<bool>{alive}, seen, text = std::move(message)] {
            const auto here = token.lock();
            if (!here || !*here) {
                return;
            }
            const bool stopping = NativeShell::Started() && NativeShell::GetHost().stopping;
            if (seen != generation.load() || !emulation_running || stopping) {
                LOG_INFO(Frontend, "native host: guest error of an ended session dropped");
                return;
            }
            NativeShell::GuestError(text);
        });
    });

    hotkeys = std::make_unique<FrontendCommon::ControllerHotkeys>(
        system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1),
        [this](const std::string& name, bool pads_taken) {
            // On the input thread.
            OnMain([this, token = std::weak_ptr<bool>{alive}, name, pads_taken] {
                if (const auto here = token.lock(); here && *here) {
                    OnHotkey(name, pads_taken);
                }
            });
        });
    hotkeys->SetWhileTaken("Continue/Pause Emulation", [this] { return paused.load(); });
    ApplyControllerHotkeys();

    system->HIDCore().ReloadInputDevices();

    // Setup content providers.
    system->SetContentProvider(std::make_unique<FileSys::ContentProviderUnion>());
    system->RegisterContentProvider(FileSys::ContentProviderUnionSlot::FrontendManual,
                                    provider.get());
    system->GetFileSystemController().CreateFactories(*vfs);

    if (!ContentManager::AreKeysPresent()) {
        LOG_WARNING(Frontend, "Decryption keys are missing: NCA, NSP and XCI games need them");
    }

    CheckProfiles();

    if (Settings::values.use_dev_keys.GetValue()) {
        Core::Crypto::KeyManager::Instance().ReloadKeys();
    }

    library = std::make_unique<FrontendCommon::LibraryService>(
        vfs, provider.get(), *play_time_manager, *system, MakeLibraryStore(),
        FrontendCommon::MainLoop{
            .post = [](std::function<void()> work) { OnMain(std::move(work)); },
            .post_after =
                [](int milliseconds, std::function<void()> work) {
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, milliseconds * NSEC_PER_MSEC),
                                   dispatch_get_main_queue(), ^{
                                     work();
                                   });
                },
        },
        [](std::function<void(const std::string&)> changed) {
            return MakePathWatcher(std::move(changed));
        },
        FrontendCommon::LibraryService::Events{
            .changed = [] { NativeShell::LibraryChanged(); },
            .title_not_saved =
                [](const std::string& title, const std::string& reason) {
                    NativeShell::Message(
                        1, fmt::format("The name “{}” could not be saved. {}", title,
                                       reason));
                },
            .save_config =
                [this] {
                    config->ResetWriteStatus();
                    SaveConfig();
                    return config->LastWriteSucceeded();
                },
        });
    FrontendCommon::LibraryService::SeedAddedGames();
    library->Populate();

    // Controllers and the mouse-as-stick decay are polled from here, as the Qt app's timers did.
    timers->input = MakeTimer(1, [this] { input_subsystem->PumpEvents(); });
    dispatch_resume(timers->input);
    timers->mouse = MakeTimer(5, [this] { input_subsystem->GetMouse()->NotifyChanged(); });
    dispatch_resume(timers->mouse);
    // Test runs drive a game through the hooks the command-line frontend has (key script, live
    // keys, quit trigger); nothing is polled unless one of them is set.
    if (std::getenv("EDEN_NX2_KEY_SCRIPT") != nullptr || std::getenv("EDEN_NX2_KEY_LIVE") != nullptr ||
        std::getenv("EDEN_NX2_QUIT_TRIGGER") != nullptr) {
        // The log on stdout too, where the harness reads it (as from the command-line frontend).
        Common::Log::SetColorConsoleBackendEnabled(true);
        timers->hooks = MakeTimer(8, [this] {
            HarnessHooks::RunKeyScript(
                *input_subsystem,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - timers->start)
                    .count());
            if (HarnessHooks::QuitTriggerFound() && !quitting) {
                NativeShell::Bridge::Queue([] {
                    if (NativeShell::Started()) {
                        NativeShell::GetHost().Quit();
                    }
                });
            }
        });
        dispatch_resume(timers->hooks);
    }

    if (has_broken_vulkan) {
        // No game starts (LoadROM): there is no other renderer to fall back to.
        ShellSettings::values.has_broken_vulkan = true;
        LOG_CRITICAL(Frontend, "The graphics driver failed the startup check:");
        // The check ran in a child process without a log; these are its lines.
        std::istringstream report{vulkan_report};
        for (std::string line; std::getline(report, line);) {
            LOG_CRITICAL(Frontend, "  {}", line);
        }
    } else {
        std::istringstream report{vulkan_report};
        for (std::string line; std::getline(report, line);) {
            LOG_INFO(Frontend, "Startup driver check: {}", line);
        }
    }
}

App::~App() {
    *alive = false;
    // The scan reads play_time_manager and the system.
    library->StopScan(true);

    // Nothing may reach this object afterwards: the core's guest-error callback and the shell's
    // Host both point at it.
    system->RegisterGuestErrorCallback({});
    if (NativeShell::Started()) {
        NativeShell::GetHost().DropPads();
    }
    NativeShell::Shutdown();
    AllowSleep();

    for (dispatch_source_t timer : {timers->input, timers->mouse, timers->stats, timers->hooks}) {
        if (timer != nil) {
            dispatch_source_cancel(timer);
        }
    }
    hotkeys.reset();
    library.reset();
    game_window.reset();
    // Written with what the session left (as the config object's owner did on its way out).
    config.reset();
    input_subsystem->Shutdown();
}

void App::Start(int argc, char** argv) {
    NativeShell::Start(*this);
    if (has_broken_vulkan) {
        NativeShell::Message(2, graphics_driver_broken);
    }
    if (argc < 2) {
        return;
    }
    const auto lp = Core::ParseLaunchParams(*system, argc, argv, nullptr);
    // Override fullscreen setting if gamepath or argument is provided
    if (!lp.filepath.empty() || lp.fullscreen) {
        launch_full_screen = lp.fullscreen ? 1 : 0;
    }
    if (!lp.filepath.empty()) {
        BootGame(lp.filepath, ApplicationAppletParameters());
    } else if (lp.launch_setup) {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Starter), std::nullopt);
    } else if (lp.launch_qlaunch) {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::QLaunch), std::nullopt);
    } else if (lp.launch_hlaunch) {
        const std::filesystem::path sd_dir =
            Common::FS::GetEdenPathString(Common::FS::EdenPath::SDMCDir);
        BootGame((sd_dir / "atmosphere" / "hbl.nsp").string(),
                 LibraryAppletParameters(0x010000000000100Dull, Service::AM::AppletId::QLaunch));
    }
    if (!emulation_running) {
        launch_full_screen = -1; // No command-line game runs to hand over
    }
}

void App::CheckProfiles() {
    // Reset user save files after config is initialized: doing it at init time makes profiles
    // read from the wrong place if the NAND folder is not the default one.
    auto& profiles = system->GetProfileManager();
    profiles.ResetUserSaveFile();
    const std::vector<std::string> orphaned = profiles.FindOrphanedProfiles();
    if (orphaned.empty()) {
        return;
    }
    // Save folders no user owns: named in the log; nothing is moved or deleted here.
    for (const std::string& name : orphaned) {
        LOG_WARNING(Frontend, "Save folder without a user: {}", name);
    }
    for (const std::string& name : profiles.FindGoodProfiles()) {
        LOG_INFO(Frontend, "Save folder of a user: {}", name);
    }
}

Service::AM::FrontendAppletParameters App::ApplicationAppletParameters() {
    return Service::AM::FrontendAppletParameters{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
}

Service::AM::FrontendAppletParameters App::LibraryAppletParameters(
    u64 program_id, Service::AM::AppletId applet_id) {
    return Service::AM::FrontendAppletParameters{
        .program_id = program_id,
        .applet_id = applet_id,
        .applet_type = Service::AM::AppletType::LibraryApplet,
    };
}

void App::SaveConfig() {
    config->SaveAllValues();
}

void App::PreventSleep() {
    if (sleep_assertion_id == 0) {
        sleep_assertion_id = MacOS::PreventSleep();
    }
}

void App::AllowSleep() {
    if (sleep_assertion_id != 0) {
        MacOS::AllowSleep(sleep_assertion_id);
        sleep_assertion_id = 0;
    }
}

// ---- Boot ----------------------------------------------------------------------------------------

bool App::CheckGameFirmware(u64 for_program_id) {
    if (!FirmwareManager::GameRequiresFirmware(for_program_id) ||
        FirmwareManager::CheckFirmwarePresence(*system)) {
        return true;
    }
    if (NativeShell::Host::TestMode()) {
        LOG_WARNING(Frontend, "The game may need firmware and none is installed; starting anyway");
        return true;
    }
    NSAlert* alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = @"This game may need firmware";
    alert.informativeText = @"No firmware is installed. Install it first (File > Install "
                            @"Firmware), or start the game anyway.";
    [alert addButtonWithTitle:@"Cancel"];
    [alert addButtonWithTitle:@"Start Anyway"];
    return [alert runModal] == NSAlertSecondButtonReturn;
}

bool App::LoadROM(const std::string& filename, Service::AM::FrontendAppletParameters params) {
    // Shutdown previous session if the emu thread is still active...
    if (emu_thread != nullptr) {
        ShutdownGame();
    }

    if (ShellSettings::values.has_broken_vulkan) {
        LOG_CRITICAL(Frontend, "Not starting {}: the graphics driver failed the startup check",
                     filename);
        load_failure = {graphics_driver_broken, "ErrorVideoCore", "", "driver"};
        return false;
    }

    if (!game_window->InitRenderTarget()) {
        return false;
    }

    system->SetFilesystem(vfs);

    if (params.launch_type == Service::AM::LaunchType::FrontendInitiated) {
        system->GetUserChannel().clear();
    }

    // The shell draws the software keyboard and the error display; the other applets use the
    // core's own frontends (controller: connects what the game asks for; profile selector: the
    // user who plays; amiibo settings and web browser: closed at once).
    system->SetFrontendAppletSet({
        nullptr,                             // Amiibo Settings
        nullptr,                             // Controller Selector
        NativeShell::MakeErrorDisplay(),     // Error Display
        nullptr,                             // Mii Editor
        nullptr,                             // Parental Controls
        nullptr,                             // Photo Viewer
        nullptr,                             // Profile Selector
        NativeShell::MakeSoftwareKeyboard(), // Software Keyboard
        nullptr,                             // Web Browser
        nullptr,                             // Net Connect
    });

    if (!CheckGameFirmware(params.program_id)) {
        return false;
    }

    const Core::SystemResultStatus result{system->Load(*game_window, filename, params)};

    if (result != Core::SystemResultStatus::Success) {
        switch (result) {
        case Core::SystemResultStatus::ErrorGetLoader:
            LOG_CRITICAL(Frontend, "Failed to obtain loader for {}!", filename);
            load_failure = {"MacGlantine cannot read this file: it is not a game format it knows.",
                            "ErrorGetLoader", "", "format"};
            break;
        case Core::SystemResultStatus::ErrorVideoCore:
            load_failure = {graphics_driver_broken, "ErrorVideoCore", "", "driver"};
            break;
        default:
            if (result > Core::SystemResultStatus::ErrorLoader) {
                const u16 loader_id = static_cast<u16>(Core::SystemResultStatus::ErrorLoader);
                const u16 error_id = static_cast<u16>(result) - loader_id;
                LOG_CRITICAL(Frontend, "Failed to load ROM! ({:04X}-{:04X})", loader_id, error_id);

                const auto status = static_cast<Loader::ResultStatus>(error_id);
                std::string reason;
                std::string kind = "file";
                switch (status) {
                // Not a bad dump: the emulator process needs a restart (direct storage buffers
                // were latched on by an earlier session).
                case Loader::ResultStatus::ErrorDirectMemoryNeedsRestart:
                    reason = "Relaunch MacGlantine to start this game: the previous game still "
                             "holds memory this one needs.";
                    kind = "relaunch";
                    break;
                case Loader::ResultStatus::ErrorMissingProductionKeyFile:
                case Loader::ResultStatus::ErrorMissingHeaderKey:
                case Loader::ResultStatus::ErrorIncorrectHeaderKey:
                case Loader::ResultStatus::ErrorMissingTitlekey:
                case Loader::ResultStatus::ErrorMissingTitlekek:
                case Loader::ResultStatus::ErrorMissingKeyAreaKey:
                case Loader::ResultStatus::ErrorIncorrectKeyAreaKey:
                case Loader::ResultStatus::ErrorIncorrectTitlekeyOrTitlekek:
                    reason = "The keys needed to read this game are missing or too old. Install "
                             "current keys (File > Install Keys).";
                    kind = "keys";
                    break;
                // A package without a program of its own (often an update or DLC opened by
                // itself; .nup updates that carry their program do start).
                case Loader::ResultStatus::ErrorNSPMissingProgramNCA:
                case Loader::ResultStatus::ErrorXCIMissingProgramNCA:
                case Loader::ResultStatus::ErrorNCANotProgram:
                    reason = "This file holds no program to start. It may be an update or add-on "
                             "content for a game.";
                    kind = "addon";
                    break;
                default:
                    reason = "The game files could not be loaded. They may be incomplete or "
                             "damaged.";
                    break;
                }
                load_failure = {reason, fmt::format("{:04X}-{:04X}", loader_id, error_id),
                                Loader::GetResultStatusString(status), kind};
            } else {
                load_failure = {"An unknown error occurred. The log has the details.",
                                fmt::format("SystemResultStatus {}", static_cast<u32>(result)), "",
                                ""};
            }
            break;
        }
        return false;
    }
    current_game_path = filename;
    return true;
}

void App::OfferRelaunch() {
    LOG_WARNING(Frontend, "The emulation thread was abandoned earlier; no game is started");
    NativeShell::RelaunchNeeded("Emulation had to be stopped forcibly, so no other game can "
                                "start safely until MacGlantine is relaunched.");
}

bool App::CanBootGame(const std::string& filename) {
    // Nothing starts once the app is on its way out.
    if (closing) {
        LOG_WARNING(Frontend, "The app is quitting; not starting {}", filename);
        return false;
    }
    // One boot at a time.
    if (booting) {
        LOG_WARNING(Frontend, "A game is already being started; not starting {}", filename);
        return false;
    }
    // Installing keys or firmware recreates the file system factories a game would read.
    if (library->ScansSuspended()) {
        LOG_WARNING(Frontend, "Keys or firmware are being installed; not starting {}", filename);
        load_failure = NativeShell::LoadFailure{
            "Keys or firmware are being installed. Start the game again once the "
            "installation has finished.",
            "", "", "busy"};
        return false;
    }
    // An abandoned emulation thread leaves the core powered on with the old session's content.
    if (session_orphaned) {
        OfferRelaunch();
        return false;
    }
    return true;
}

void App::BootKeptSession(const std::string& filename,
                          Service::AM::FrontendAppletParameters params) {
    // The stopped session's fence is this caller's until a BootGame attempt takes it over.
    const u64 attempts_before = boot_attempts;
    BootGame(filename, params);
    if (boot_attempts == attempts_before && emu_thread == nullptr && !booting &&
        !session_orphaned && !closing) {
        library->OnBootEnded(); // Refused before it raised its own fence.
    }
}

void App::BootEnded(const std::string& filename, bool started) {
    if (!started) {
        // A failed or cancelled command-line boot: its --fullscreen must not reach a later one.
        launch_full_screen = -1;
    }
    if (started || !load_failure || !NativeShell::Started()) {
        return;
    }
    std::string title = library->Title(filename);
    if (title.empty()) {
        const std::filesystem::path file{Common::FS::ToU8String(filename)};
        // Loose dumps boot from <game>/exefs/main.
        title = file.filename() == "main" && file.parent_path().filename() == "exefs"
                    ? Common::FS::PathToUTF8String(file.parent_path().parent_path().filename())
                    : Common::FS::PathToUTF8String(file.filename());
    }
    NativeShell::LoadFailed(title, filename, *load_failure);
    load_failure.reset();
}

namespace {

void ConfigureFilesystemProvider(Core::System& system, FileSys::RealVfsFilesystem& vfs,
                                 FileSys::ManualContentProvider& provider,
                                 const std::string& filepath) {
    // Ensure all NCAs are registered before launching the game
    const auto file = vfs.OpenFile(filepath, FileSys::OpenMode::Read);
    if (!file) {
        return;
    }

    auto loader = Loader::GetLoader(system, file);
    if (!loader) {
        return;
    }

    const auto file_type = loader->GetFileType();
    if (file_type == Loader::FileType::Unknown || file_type == Loader::FileType::Error) {
        return;
    }

    u64 program_id = 0;
    const auto res2 = loader->ReadProgramId(program_id);
    if (res2 == Loader::ResultStatus::Success && file_type == Loader::FileType::NCA) {
        provider.AddEntry(FileSys::TitleType::Application,
                          FileSys::GetCRTypeFromNCAType(FileSys::NCA{file}.GetType()), program_id,
                          file);
    } else if (res2 == Loader::ResultStatus::Success &&
               (file_type == Loader::FileType::XCI || file_type == Loader::FileType::NSP)) {
        const auto nsp = file_type == Loader::FileType::NSP
                             ? std::make_shared<FileSys::NSP>(file)
                             : FileSys::XCI{file}.GetSecurePartitionNSP();
        for (const auto& title : nsp->GetNCAs()) {
            for (const auto& entry : title.second) {
                provider.AddEntry(entry.first.first, entry.first.second, title.first,
                                  entry.second->GetBaseFile());
            }
        }
    }
}

} // namespace

void App::BootGame(const std::string& filename, Service::AM::FrontendAppletParameters params,
                   StartGameType type) {
    // A refused attempt never touches the fence: it belongs to the attempt or session that
    // raised it (a restart that stopped its session releases it itself, see OnRestartGame).
    if (!CanBootGame(filename)) {
        BootEnded(filename, false); // Keys or firmware being installed
        return;
    }
    LOG_INFO(Frontend, "MacGlantine starting...");

    booting = true;
    ++boot_attempts;
    bool session_started = false;
    // Declared before the fence goes up, so any way out of an attempt that started no session
    // lowers it (the attempt is the only one: no other session can have started meanwhile),
    // unless an abandoned emulation thread left the core on.
    SCOPE_EXIT {
        booting = false;
        if (!session_started && !closing && !session_orphaned) {
            library->OnBootEnded();
        }
        BootEnded(filename, session_started);
        NativeShell::SessionChanged();
    };

    // Shut a running session down before the per-game config below is applied: its shutdown
    // restores the global settings, which would otherwise undo the new game's overrides when a
    // game is started while another one runs. Its fence stays up across it (OnEmulationStopped
    // sees booting).
    if (emu_thread != nullptr) {
        ShutdownGame();
        if (session_orphaned) {
            OfferRelaunch(); // Its thread had to be abandoned.
            return;
        }
    }

    // Boot fence: until emulation has stopped, the content provider and the file system
    // factories stay as the game boots with them and no library scan runs. A restart or
    // ExecuteProgram keeps the session's provider; any other boot registers the game folder
    // content first when it may have changed since a scan last did (synchronously).
    library->OnBootStarted(!keep_session_content);

    if (params.program_id == 0 ||
        params.program_id > static_cast<u64>(Service::AM::AppletProgramId::MaxProgramId)) {
        StoreRecentFile(filename); // Put the filename on top of the list
    }

    // Save configurations
    config->SaveAllValues();

    u64 title_id{0};

    last_filename_booted = filename;

    ConfigureFilesystemProvider(*system, *vfs, *provider, filename);
    const auto v_file = Core::GetGameFileFromPath(vfs, filename);
    const auto loader =
        Loader::GetLoader(*system, v_file, params.program_id, params.program_index);

    if (loader != nullptr && loader->ReadProgramId(title_id) == Loader::ResultStatus::Success &&
        type == StartGameType::Normal) {
        // Load per game settings
        const std::filesystem::path file_path{Common::FS::ToU8String(filename)};
        const auto config_file_name = title_id == 0
                                          ? Common::FS::PathToUTF8String(file_path.filename())
                                          : fmt::format("{:016X}", title_id);
        ShellConfig per_game_config(config_file_name, Config::ConfigType::PerGameConfig);
        system->HIDCore().ReloadInputDevices();
        system->ApplySettings();
    }

    Settings::LogSettings();
    Settings::LogNx2Config();

    if (!LoadROM(filename, params)) {
        return;
    }

    system->SetShuttingDown(false);

    // Create and start the emulation thread
    ++generation;
    ++session;
    stop_pending = true;
    stop_begun = false;
    session_live = std::make_shared<std::atomic_bool>(true);
    const std::weak_ptr<bool> token{alive};
    const auto live = session_live;
    emu_thread = std::make_unique<FrontendCommon::EmuThread>(
        *system,
        FrontendCommon::EmuThread::Callbacks{
            .load_progress =
                [live](VideoCore::LoadCallbackStage stage, std::size_t value, std::size_t total) {
                    OnMain([live, stage, value, total] {
                        if (*live) {
                            NativeShell::Loading(static_cast<int>(stage), value, total);
                        }
                    });
                },
            .shader_reload_started =
                [live] {
                    OnMain([live] {
                        if (*live) {
                            NativeShell::Loading(0, 0, 0);
                        }
                    });
                },
            .shader_reload_finished =
                [this, token, live] {
                    OnMain([this, token, live] {
                        const auto here = token.lock();
                        if (here && *here && *live && emulation_running) {
                            NativeShell::Loading(-1, 0, 0);
                        }
                    });
                },
            .finished =
                [this, token, of_session = session] {
                    OnMain([this, token, of_session] {
                        const auto here = token.lock();
                        if (!here || !*here) {
                            return;
                        }
                        if (of_session != session) {
                            LOG_INFO(Frontend, "Thread-finished of an earlier session dropped");
                            return;
                        }
                        // Only a stop that has begun waits for this; a thread that ended by
                        // itself is cleaned up by the exit callback's shutdown.
                        if (stop_begun) {
                            OnEmulationStopped();
                        }
                    });
                },
        });
    session_started = true; // OnEmulationStopped lowers the fence.

    // The session's calls from guest threads. Each carries the session's number: one that
    // arrives after a restart or a program change belongs to a session that is gone. The
    // thread object outlives every guest thread (it is leaked when a stop was not clean).
    FrontendCommon::EmuThread* const thread = emu_thread.get();
    const u64 of_session = session;

    // Register an ExecuteProgram callback such that Core can execute a sub-program
    system->RegisterExecuteProgramCallback([this, token, of_session](std::size_t program_index) {
        OnMain([this, token, of_session, program_index] {
            const auto here = token.lock();
            if (!here || !*here) {
                return;
            }
            if (of_session != session || !emulation_running || stop_begun || closing) {
                LOG_INFO(Frontend, "ExecuteProgram of an ended session dropped");
                return;
            }
            OnExecuteProgram(program_index);
        });
    });

    system->RegisterExitCallback([this, token, of_session, thread] {
        thread->ForceStop();
        OnMain([this, token, of_session] {
            const auto here = token.lock();
            if (here && *here && of_session == session) {
                ShutdownGame();
            }
        });
    });

    system->RegisterApplicationChangedCallback(
        [this, token, of_session, thread](u64 changed_program_id) {
            thread->RequestDiskShaderCacheReload(changed_program_id);
            OnMain([this, token, of_session, changed_program_id] {
                const auto here = token.lock();
                if (here && *here && of_session == session) {
                    OnApplicationChanged(changed_program_id);
                }
            });
        });

    emu_thread->Start();

    // The stats of the game window's title and the HUD
    if (timers->stats == nil) {
        timers->stats = MakeTimer(500, [this] { StatsTick(); });
        dispatch_resume(timers->stats);
    }

    std::string title_name;
    std::string title_version;
    const auto res = system->GetGameName(title_name);

    const auto metadata = [this, title_id] {
        const FileSys::PatchManager pm(title_id, system->GetFileSystemController(),
                                       system->GetContentProvider());
        return pm.GetControlMetadata();
    }();
    if (metadata.first != nullptr) {
        title_version = metadata.first->GetVersionString();
        title_name = metadata.first->GetApplicationName();
    }
    if (res != Loader::ResultStatus::Success || title_name.empty()) {
        title_name = Common::FS::PathToUTF8String(
            std::filesystem::path{Common::FS::ToU8String(filename)}.filename());
    }
    // The game window shows the plain title.
    game_title = title_name;
    LOG_INFO(Frontend, "Booting game: {:016X} | {} | {}", title_id, title_name, title_version);
    UpdateWindowTitle(title_name);
    program_id = title_id;
    renderer = system->GPU().Renderer().GetDeviceVendor();

    emulation_running = true;
    game_window->ResetSize(Settings::IsDockedMode());
    OnStartGame();
    // A command-line boot before the shell runs is handed over when the shell starts.
    if (NativeShell::Started()) {
        ShowGameWindow();
    }
}

void App::StoreRecentFile(const std::string& filename) {
    auto& recent = ShellSettings::values.recent_files;
    std::erase(recent, filename);
    recent.insert(recent.begin(), filename);
    if (recent.size() > max_recent_files) {
        recent.resize(max_recent_files);
    }
}

void App::OnLoadComplete() {
    if (emulation_running) {
        NativeShell::Loading(-1, 0, 0);
    }
}

// ---- Run, pause, stop -----------------------------------------------------------------------------

void App::OnStartGame() {
    PreventSleep();

    emu_thread->SetRunning(true);
    paused = false;

    play_time_manager->SetProgramId(system->GetApplicationProcessProgramID());
    play_time_manager->Start();

    game_window->UpdatePointer();
    NativeShell::SessionChanged();
}

void App::OnPauseGame() {
    if (stop_begun) {
        return; // The session is on its way out.
    }
    emu_thread->SetRunning(false);
    paused = true;
    play_time_manager->Stop();
    AllowSleep();
    game_window->UpdatePointer();
    NativeShell::SessionChanged();
}

void App::OnPauseContinueGame() {
    if (emulation_running) {
        if (emu_thread->IsRunning()) {
            OnPauseGame();
        } else {
            OnStartGame();
        }
    }
}

bool App::Confirm(NativeShell::ConfirmAction action) {
    if (confirmed || emu_thread == nullptr) {
        return true;
    }
    const auto mode = ShellSettings::values.confirm_before_stopping.GetValue();
    const bool locked = system->GetExitLocked();
    if (mode == Settings::ConfirmStop::Ask_Never ||
        (mode == Settings::ConfirmStop::Ask_Based_On_Game && !locked)) {
        return true;
    }
    NativeShell::Confirm(action, locked ? NativeShell::ConfirmExitLocked : NativeShell::ConfirmAsk);
    return false;
}

void App::OnStopGame() {
    if (Confirm(NativeShell::ConfirmStop)) {
        play_time_manager->Stop();
        // The library (with the new play time) reloads once emulation has stopped
        // (OnEmulationStopped): a scan now would run while the system shuts down. The shell's
        // closing sheet follows the session's stopping phase.
        if (!OnShutdownBegin()) {
            OnEmulationStopped();
        }
    }
}

void App::OnRestartGame() {
    if (!system->IsPoweredOn()) {
        return;
    }

    if (!CanBootGame(current_game_path)) {
        return; // Checked before the session is stopped, so its fence stays with it.
    }
    if (Confirm(NativeShell::ConfirmRestart)) {
        // The restarted game keeps the content provider and the boot fence of this session.
        keep_session_content = true;
        SCOPE_EXIT {
            keep_session_content = false;
        };
        // A copy: ShutdownGame clears the path.
        const std::string current_game = current_game_path;
        ShutdownGame();
        BootKeptSession(current_game, ApplicationAppletParameters());
        // The game window stayed up across the restart (keep_session_content).
        if (!emulation_running && !restarting) {
            HideGameWindow();
        }
    }
}

void App::OnExecuteProgram(std::size_t program_index) {
    const u64 previous_program_id = system->GetApplicationProcessProgramID();
    const std::string current_path = system->GetCurrentApplicationFilePath();

    LOG_INFO(Frontend, "ExecuteProgram requested, program_index={} previous_program_id={:016X}",
             program_index, previous_program_id);

    if (!CanBootGame(current_path)) {
        return; // Checked before the session is stopped, so its fence stays with it.
    }
    // The next program keeps the content provider and the boot fence of this session.
    keep_session_content = true;
    SCOPE_EXIT {
        keep_session_content = false;
    };
    ShutdownGame();

    auto params = ApplicationAppletParameters();
    params.program_index = static_cast<s32>(program_index);
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;

    if (previous_program_id > static_cast<u64>(Service::AM::AppletProgramId::MaxProgramId)) {
        params.previous_program_index =
            static_cast<s32>(previous_program_id - FileSys::GetBaseTitleID(previous_program_id));
        params.program_id = previous_program_id;
    }

    const std::string filename = current_path.empty() ? last_filename_booted : current_path;

    LOG_DEBUG(Frontend, "ExecuteProgram booting from path: {}", filename);

    BootKeptSession(filename, params);
    // The game window stayed up across the program change (keep_session_content).
    if (!emulation_running) {
        HideGameWindow();
    }
}

void App::RequestGameExit() {
    if (!system->IsPoweredOn()) {
        return;
    }
    system->SetExitRequested(true);
    system->GetAppletManager().RequestExit();
}

bool App::OnShutdownBegin() {
    if (!emulation_running) {
        return false;
    }

    AllowSleep();

    // Disable unlimited frame rate and turbo/slow modes
    Settings::values.use_speed_limit.SetValue(true);
    Settings::values.current_speed_mode = Settings::SpeedMode::Standard;

    if (system->IsShuttingDown()) {
        return false;
    }

    system->SetShuttingDown(true);

    RequestGameExit();
    // Still loading: no guest runs yet to take the exit request, so no grace period. The load
    // ends on the stop and the guest is not left to start into a session that is closing.
    if (emu_thread->Loading()) {
        emu_thread->ForceStop();
    }
    // Nothing more from the session's threads is shown (loading progress).
    *session_live = false;
    emu_thread->SetRunning(true);

    paused = false;
    // From here the thread's end cleans the session up (the queued call of BootGame's
    // `finished`; a synchronous restart may already run the next session when it arrives).
    stop_begun = true;
    ++generation; // Guest errors from here on belong to the stop.
    if (NativeShell::Started()) {
        NativeShell::GetHost().stopping = true;
    }
    game_window->UpdatePointer();
    NativeShell::SessionChanged();

    int shutdown_time = 1000;
    if (system->DebuggerEnabled()) {
        shutdown_time = 0;
    } else if (system->GetExitLocked()) {
        shutdown_time = 5000;
    }

    const u64 timer = ++timers->shutdown;
    const std::weak_ptr<bool> token{alive};
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, shutdown_time * NSEC_PER_MSEC),
                   dispatch_get_main_queue(), ^{
                     const auto here = token.lock();
                     if (here && *here && timer == timers->shutdown) {
                         OnEmulationStopTimeExpired();
                     }
                   });
    return true;
}

void App::OnEmulationStopTimeExpired() {
    if (emu_thread) {
        emu_thread->ForceStop();
    }
}

void App::ResumeForceStop(u64 of_session) {
    const std::weak_ptr<bool> token{alive};
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC),
                   dispatch_get_main_queue(), ^{
      const auto here = token.lock();
      if (!here || !*here || !stop_pending || of_session != session || !emu_thread ||
          emu_thread->Finished()) {
          return; // Cleaned up, or the thread's `finished` call is on its way.
      }
      if (emu_thread->Loading()) {
          ResumeForceStop(of_session);
          return;
      }
      LOG_INFO(Frontend, "Force Stop: the loading step has ended, stopping as Force Stop does");
      force_stop = true;
      OnEmulationStopped();
      force_stop = false;
    });
}

void App::OnEmulationStopped() {
    // Once per session (a queued thread-finished call can follow a synchronous ShutdownGame or
    // Force Stop).
    if (!stop_pending) {
        LOG_DEBUG(Frontend, "OnEmulationStopped: session already cleaned up");
        return;
    }
    // A loading step (disk shader cache, precache) is never cancelled: its workers use the
    // thread's stack and a lock it holds. It is asked to stop (before Loading() is read: a reload
    // then either shows here or does not start) and drains first.
    bool abandon = false;
    if (emu_thread && !emu_thread->Finished()) {
        emu_thread->ForceStop();
    }
    if (emu_thread && emu_thread->Loading() && !emu_thread->Finished()) {
        if (force_stop) {
            // The closing sheet stays up. The thread's `finished` call ends the stop; if the
            // teardown after the load hangs, the bounded Force Stop resumes (ResumeForceStop).
            LOG_INFO(Frontend, "Force Stop during loading: waiting for the loading step to end");
            ResumeForceStop(session);
            return;
        }
        LOG_INFO(Frontend, "Stop during loading: waiting for the loading step to end");
        for (int waited = 0; !emu_thread->WaitFinished(100) && emu_thread->Loading(); ++waited) {
            if (waited % 50 == 49) {
                LOG_WARNING(Frontend, "Still waiting for the loading step to end ({} s)",
                            (waited + 1) / 10);
            }
            // Quitting: after 30 s the process ends without tearing the session down (a
            // driver call that never returns); it is not cancelled.
            if (closing && waited >= 300) {
                LOG_ERROR(Frontend, "The loading step did not end; the session is abandoned");
                abandon = true;
                break;
            }
        }
    }
    stop_pending = false;
    ++generation;
    program_id = 0;
    renderer.clear();
    ++timers->shutdown; // The stop timer no longer counts.
    bool clean_stop = true;
    bool thread_gone = true;
    if (emu_thread) {
        *session_live = false;
        // Force Stop from the shell's closing sheet: the user has waited already.
        if (abandon) {
            clean_stop = false;
            thread_gone = false;
            (void)emu_thread.release();
        } else if (!emu_thread->WaitFinished(force_stop ? 2'000 : 10'000)) {
            LOG_ERROR(Frontend, "Emulation thread failed to stop, cancelling it");
            thread_gone = emu_thread->Cancel(5'000);
            if (thread_gone && emu_thread->Finished()) {
                // It shut the main process down after all while it was being cancelled.
                LOG_WARNING(Frontend, "Emulation thread stopped late, but by itself");
            } else {
                clean_stop = false;
                if (!thread_gone) {
                    LOG_ERROR(Frontend, "Emulation thread did not end when cancelled; abandoned");
                }
                // The main process was not shut down: guest threads may still call into the
                // thread object. It is never destroyed.
                (void)emu_thread.release();
            }
        }
        emu_thread.reset();
    }

    emulation_running = false;
    paused = false;

    if (timers->stats != nil) {
        dispatch_source_cancel(timers->stats);
        timers->stats = nil;
    }

    UpdateWindowTitle({});

    current_game_path.clear();

    if (clean_stop) {
        system->GetFrontendAppletHolder().SetCurrentAppletId(Service::AM::AppletId::None);

        // Enable all controllers
        system->HIDCore().SetSupportedStyleTag({Core::HID::NpadStyleSet::All});

        // The session's render view (and its layer) goes with it.
        game_window->ReleaseRenderTarget();

        Settings::RestoreGlobalState(system->IsPoweredOn());
        // Settings changed while the game ran that apply at the next game start.
        if (!system->IsPoweredOn() && Sw::ApplyPendingSettings()) {
            config->SaveAllValues();
        }
        system->HIDCore().ReloadInputDevices();
    }
    // (Not clean: the core is still on and its threads may run. What they use stays as it is:
    // the render view and its layer, the controllers, the settings they read.)
    game_window->UpdatePointer();

    // The emulation thread has shut the system down: lower the boot fence and run the reload
    // deferred while the game ran (also refreshes play times). Not while a boot replaces this
    // session, while quitting, or when the thread had to be abandoned (the system may still be
    // using the content then).
    if (clean_stop && system->RestartRequired()) {
        session_orphaned = true;
        LOG_CRITICAL(Frontend, "The stopped session left the emulator unusable: no further game "
                               "is started until MacGlantine is restarted");
        if (!closing) {
            library->OnBootOrphaned(true);
            NativeShell::RelaunchNeeded("The game stopped while it was starting. Relaunch "
                                        "MacGlantine before you start another game.");
        }
    } else if (!clean_stop) {
        // The core stays powered on with the old session's content: the fence stays up for good
        // (released only if the core is found off), and no further game is started.
        session_orphaned = true;
        LOG_WARNING(Frontend, "Emulation thread was abandoned: no further game is started and "
                              "the game list is not reloaded until MacGlantine is restarted");
        if (!closing) {
            // The fence comes down only if the thread is known to be gone and the core is
            // then found off.
            library->OnBootOrphaned(thread_gone);
            NativeShell::RelaunchNeeded("The game did not stop and had to be terminated. "
                                        "Relaunch MacGlantine before you start another game.");
        }
    } else if (!booting && !keep_session_content && !closing) {
        library->OnBootEnded();
    }

    if (NativeShell::Started()) {
        NativeShell::GetHost().stopping = false;
    }
    // "Uncapped" lasts one game session: the next game starts at the original frame rate.
    if (!Settings::values.use_speed_limit.GetValue()) {
        (void)Sw::ChangeSetting("use_speed_limit", "true", false);
        config->SaveAllValues();
    }
    // A restart or program change (also from a controller chord) keeps the game window.
    if (!quitting && !restarting && !keep_session_content) {
        HideGameWindow();
    }
    NativeShell::SessionChanged();
    NativeShell::SettingsChanged();
}

void App::ShutdownGame() {
    if (!emulation_running) {
        return;
    }
    play_time_manager->Stop();
    OnShutdownBegin();
    OnEmulationStopTimeExpired();
    OnEmulationStopped();
}

void App::OnApplicationChanged(u64 changed_program_id) {
    if (!emulation_running || changed_program_id == 0) {
        return;
    }

    std::string title_name;
    std::string title_version;

    const FileSys::PatchManager pm(changed_program_id, system->GetFileSystemController(),
                                   system->GetContentProvider());
    if (const auto metadata = pm.GetControlMetadata(); metadata.first != nullptr) {
        title_version = metadata.first->GetVersionString();
        title_name = metadata.first->GetApplicationName();
    }
    if (title_name.empty()) {
        title_name = fmt::format("{:016X}", changed_program_id);
    }

    // The title stats and the shell's session follow the new program.
    game_title = title_name;
    program_id = changed_program_id;
    NativeShell::SessionChanged();

    LOG_INFO(Frontend, "Now running: {:016X} | {} | {}", changed_program_id, title_name,
             title_version);

    UpdateWindowTitle(title_name);

    // Switch to record playtime for the running program
    play_time_manager->SetProgramId(changed_program_id);
}

// ---- The game window ------------------------------------------------------------------------------

void App::UpdateWindowTitle(const std::string& title) {
    game_window->SetTitle(title.empty() ? std::string{"MacGlantine"} : title);
}

void App::ShowGameWindow() {
    const bool was_visible = game_window->IsVisible();
    // UI-script test runs never take the focus (the user may be using the machine).
    const bool test_mode = NativeShell::Host::TestMode();
    // A restart or program change (window already up) does not pull the app forward while the
    // user is in another app.
    const bool activate = !test_mode && (!was_visible || NSApp.isActive);
    if (!was_visible || activate) {
        game_window->Show(activate);
    }
    // Every hand-off starts the shader count over (a restart does not pass Host::Boot).
    shaders = 0;
    NativeShell::GameWindow(game_window->View());
    NativeShell::SessionChanged();
}

void App::HideGameWindow() {
    // macOS full screen: hide only once the window has left it (the shell leaves it when the
    // stop begins); hiding during the exit animation would strand its Space.
    if (game_window->IsFullScreen() && !quitting) {
        NativeShell::LeaveFullScreen();
        const std::weak_ptr<bool> token{alive};
        __block int ticks = 0;
        dispatch_source_t wait = MakeTimer(50, [] {});
        dispatch_source_set_event_handler(wait, ^{
          const auto here = token.lock();
          if (here && *here && game_window->IsFullScreen() && ++ticks < 60) {
              return;
          }
          dispatch_source_cancel(wait);
          if (here && *here && !emulation_running) {
              HideGameWindow();
          }
        });
        dispatch_resume(wait);
        return;
    }
    game_window->Hide();
    // The bar goes with the game window: the pads are the game's again for the next start.
    if (NativeShell::Started()) {
        NativeShell::GetHost().TakePads(false);
    }
    NativeShell::GameWindow(nullptr);
}

void App::StatsTick() {
    if (emu_thread == nullptr || !system->IsPoweredOn()) {
        return;
    }
    if (stop_begun || (NativeShell::Started() && NativeShell::GetHost().stopping)) {
        return;
    }
    const auto results = system->GetAndResetPerfStats();
    const int shaders_building = system->GPU().ShaderNotify().ShadersBuilding();
    const double fps = results.average_game_fps;
    const double frame_ms = results.frametime * 1000.0;
    // Stats only in the title: nothing is drawn over the game for them.
    std::string stats;
    bool running = false;
    if (!game_window->IsLoadingComplete()) {
        stats.clear();
    } else if (!emu_thread->IsRunning()) {
        stats = "Paused";
    } else {
        running = true;
        stats = StatsText(fps, frame_ms);
    }
    game_window->SetTitle(stats.empty() ? game_title : game_title + " — " + stats);
    if (shaders_building != shaders) {
        shaders = shaders_building;
        NativeShell::ShadersBuilding(shaders_building);
    }
    // The performance HUD (off by default) takes the values this tick already has.
    if (NativeShell::Started() && running &&
        ShellSettings::values.hud_performance.GetValue() != Settings::HudPerformance::Off) {
        // With multicore the speed figure is wall time over wall time: -1 tells the HUD there
        // is none.
        NativeShell::Stats(fps, frame_ms,
                           Settings::values.use_multi_core.GetValue()
                               ? -1.0
                               : results.emulation_speed * 100.0);
    }
}

void App::SessionSettingsChanged() {
    game_window->UpdatePointer();
    NativeShell::SessionChanged();
}

void App::OnCaptureScreenshot() {
    if (emu_thread == nullptr || !emu_thread->IsRunning()) {
        return;
    }

    const u64 title_id = system->GetApplicationProcessProgramID();
    const std::string dir = Common::FS::GetEdenPathString(Common::FS::EdenPath::ScreenshotsDir);
    if (!Common::FS::CreateDir(Common::FS::ToU8String(dir))) {
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    const auto millis =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() %
        1000;
    std::tm local{};
    localtime_r(&seconds, &local);
    char date[32];
    std::strftime(date, sizeof(date), "%Y-%m-%d_%H-%M-%S", &local);
    game_window->CaptureScreenshot(
        fmt::format("{}/{:016x}_{}-{:03}.png", dir, title_id, date, millis));
}

// ---- Controller hotkeys ----------------------------------------------------------------------------

void App::ApplyControllerHotkeys() {
    std::vector<std::pair<std::string, std::string>> list;
    for (const auto& hotkey : ShellSettings::values.hotkeys) {
        list.emplace_back(hotkey.name, hotkey.controller_keyseq);
    }
    hotkeys->Set(list);
}

void App::OnToggleDockedMode() {
    const bool is_docked = Settings::IsDockedMode();
    auto* player_1 = system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
    auto* handheld = system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Handheld);

    if (!is_docked && handheld->IsConnected()) {
        // The handheld controller cannot be used in docked mode: a Pro Controller takes over.
        handheld->Disconnect();
        player_1->SetNpadStyleIndex(Core::HID::NpadStyleIndex::Fullkey);
        player_1->Connect();
    }

    Settings::values.use_docked_mode.SetValue(is_docked ? Settings::ConsoleMode::Handheld
                                                        : Settings::ConsoleMode::Docked);
    if (system->IsPoweredOn()) {
        system->GetAppletManager().OperationModeChanged();
    }
    NativeShell::SessionChanged();
    NativeShell::SettingsChanged();
}

void App::OnHotkey(const std::string& name, bool pads_taken) {
    // What needs a running game is ignored without one, and nothing fires into a boot or a
    // stop.
    const bool stopping = NativeShell::Started() && NativeShell::GetHost().stopping;
    const bool in_game = emulation_running && !booting && !stopping;
    if (pads_taken) {
        // Only the pause chord, only to resume, and only while the shell has the pads (its
        // pause card or game bar; not while a controller is being set up).
        if (in_game && emu_thread != nullptr && !emu_thread->IsRunning() &&
            NativeShell::Started() && NativeShell::GetHost().PadsTaken()) {
            OnStartGame();
        }
        return;
    }
    const auto volume_step = [](int volume, bool up) {
        int step = 5;
        if (up ? volume < 30 : volume <= 30) {
            step = 2;
        }
        if (up ? volume < 6 : volume <= 6) {
            step = 1;
        }
        return step;
    };
    if (name == "Game Bar") {
        if (in_game) {
            NativeShell::GameBarPad();
        }
    } else if (name == "Continue/Pause Emulation") {
        if (in_game) {
            OnPauseContinueGame();
        }
    } else if (name == "Stop Emulation") {
        if (in_game) {
            OnStopGame();
        }
    } else if (name == "Restart Emulation") {
        if (in_game && NativeShell::Started()) {
            NativeShell::GetHost().Restart();
        }
    } else if (name == "Capture Screenshot") {
        if (in_game) {
            OnCaptureScreenshot();
        }
    } else if (name == "Fullscreen") {
        if (in_game) {
            NativeShell::ToggleFullScreen();
        }
    } else if (name == "Audio Mute/Unmute") {
        Settings::values.audio_muted = !Settings::values.audio_muted;
        NativeShell::SessionChanged();
    } else if (name == "Audio Volume Down") {
        Settings::values.audio_muted = false;
        const auto volume = static_cast<s32>(Settings::values.volume.GetValue());
        Settings::values.volume.SetValue((std::max)(volume - volume_step(volume, false), 0));
        NativeShell::SessionChanged();
    } else if (name == "Audio Volume Up") {
        Settings::values.audio_muted = false;
        const auto volume = static_cast<s32>(Settings::values.volume.GetValue());
        Settings::values.volume.SetValue(volume + volume_step(volume, true));
        NativeShell::SessionChanged();
    } else if (name == "Toggle Framerate Limit") {
        Settings::ToggleStandardMode();
        NativeShell::SessionChanged();
    } else if (name == "Toggle Turbo Speed") {
        Settings::ToggleTurboMode();
        NativeShell::SessionChanged();
    } else if (name == "Toggle Slow Speed") {
        Settings::ToggleSlowMode();
        NativeShell::SessionChanged();
    } else if (name == "Change Docked Mode") {
        OnToggleDockedMode();
    } else if (name == "Change Adapting Filter") {
        auto filter = Settings::values.scaling_filter.GetValue();
        filter = Settings::ScalingFilter(u32(filter) + 1);
        if (u32(filter) > u32(Settings::EnumMetadata<Settings::ScalingFilter>::GetLast())) {
            filter = Settings::EnumMetadata<Settings::ScalingFilter>::GetFirst();
        }
        Settings::values.scaling_filter.SetValue(filter);
        NativeShell::SettingsChanged();
    } else if (name == "Change GPU Mode") {
        switch (Settings::values.gpu_accuracy.GetValue()) {
        case Settings::GpuAccuracy::Low:
            Settings::values.gpu_accuracy.SetValue(Settings::GpuAccuracy::High);
            break;
        case Settings::GpuAccuracy::High:
            Settings::values.gpu_accuracy.SetValue(Settings::GpuAccuracy::Low);
            break;
        }
        system->ApplySettings();
        NativeShell::SettingsChanged();
    } else if (name == "Toggle Mouse Panning") {
        Settings::values.mouse_panning = !Settings::values.mouse_panning;
        game_window->UpdatePointer();
        NativeShell::SettingsChanged();
    } else if (name == "Load/Remove Amiibo") {
        if (!in_game) {
            return;
        }
        auto* const amiibo = input_subsystem->GetVirtualAmiibo();
        if (amiibo->GetCurrentState() == InputCommon::VirtualAmiibo::State::TagNearby) {
            amiibo->CloseAmiibo();
            NativeShell::Message(0, "The amiibo was removed.");
        } else {
            NativeShell::ChooseAmiibo();
        }
    } else if (name == "Exit Glantine") {
        if (NativeShell::Started()) {
            NativeShell::Bridge::Queue([] {
                if (NativeShell::Started()) {
                    NativeShell::GetHost().Quit();
                }
            });
        }
    }
}

// ---- App ------------------------------------------------------------------------------------------

bool App::Quit(bool relaunch) {
    // Not from inside a boot attempt (its question may be up): the attempt would go on into an
    // app that is leaving.
    if (booting) {
        LOG_WARNING(Frontend, "Quit refused: a game is being started");
        return false;
    }
    // Asked first while a game runs and the settings say so.
    if (!Confirm(relaunch ? NativeShell::ConfirmRelaunch : NativeShell::ConfirmQuit)) {
        return false;
    }
    // Shutting a game down below must not start a library scan.
    closing = true;

    config->SaveAllValues();

    // Shutdown session if the emu thread is active...
    if (emu_thread != nullptr) {
        ShutdownGame();
    }

    game_window->Hide();
    if (session_orphaned) {
        return true; // Nothing is unloaded under a session that may still run (ExitAbandoned).
    }
    system->HIDCore().UnloadInputDevices();
    Network::Shutdown();
    return true;
}

void App::ExitAbandoned() {
    LOG_WARNING(Frontend, "Quitting with an abandoned session: the process ends without "
                          "tearing the emulator down");
    library->StopScan(true);
    config->SaveAllValues();
    NativeShell::AppQuitting();
    Common::Log::Stop();
    if (Sw::ConsumeRelaunchRequest()) {
        Sw::RelaunchNow();
    }
    _exit(0);
}

void App::AddGames(const std::vector<std::string>& paths) {
    if (library->AddGames(paths) == FrontendCommon::LibraryService::AddResult::NotSaved) {
        NativeShell::Message(1, "The configuration could not be saved, so the games were not "
                                "added.");
    }
    NativeShell::LibraryChanged();
}

void App::ActiveChanged(bool active) {
    if (active) {
        // The Dock icon was clicked or the app came forward: a window if none is visible.
        NativeShell::Reopen();
    }
    game_window->UpdatePointer();
    if (!emulation_running || emu_thread == nullptr || stop_begun) {
        return;
    }
    if (ShellSettings::values.pause_when_in_background.GetValue()) {
        if (emu_thread->IsRunning() && !active) {
            auto_paused = true;
            OnPauseGame();
        } else if (!emu_thread->IsRunning() && auto_paused && active) {
            auto_paused = false;
            OnStartGame();
        }
    }
    if (ShellSettings::values.mute_when_in_background.GetValue()) {
        if (!Settings::values.audio_muted && !active) {
            Settings::values.audio_muted = true;
            auto_muted = true;
        } else if (auto_muted && active) {
            Settings::values.audio_muted = false;
            auto_muted = false;
        }
        NativeShell::SessionChanged();
    }
}

void App::OpenFolder(u64 for_program_id, bool mods, const std::string& game_path) {
    std::filesystem::path path;
    if (mods) {
        path = Common::FS::GetEdenPath(Common::FS::EdenPath::LoadDir) /
               fmt::format("{:016X}", for_program_id);
    } else {
        const auto [user_save_size, device_save_size] = [&] {
            const FileSys::PatchManager pm{for_program_id, system->GetFileSystemController(),
                                           system->GetContentProvider()};
            const auto control = pm.GetControlMetadata().first;
            if (control != nullptr) {
                return std::make_pair(control->GetDefaultNormalSaveSize(),
                                      control->GetDeviceSaveDataSize());
            }
            const auto file = Core::GetGameFileFromPath(vfs, game_path);
            const auto loader = Loader::GetLoader(*system, file);
            FileSys::NACP nacp{};
            if (loader != nullptr) {
                loader->ReadControlData(nacp);
            }
            return std::make_pair(nacp.GetDefaultNormalSaveSize(), nacp.GetDeviceSaveDataSize());
        }();
        const bool has_user_save{user_save_size > 0};
        (void)device_save_size;

        const auto save_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::SaveDir);
        auto vfs_save_dir =
            vfs->OpenDirectory(Common::FS::PathToUTF8String(save_dir), FileSys::OpenMode::Read);
        Common::UUID user{};
        if (has_user_save) {
            // The only user's saves, or those of the user who plays.
            auto& profiles = system->GetProfileManager();
            const auto existing = profiles.FindExistingProfileUUIDs();
            if (existing.size() == 1) {
                user = existing.front();
            } else if (const auto current = profiles.GetUser(static_cast<std::size_t>(
                           Settings::values.current_user.GetValue()))) {
                user = *current;
            } else {
                NativeShell::Message(1, "Choose who plays first (Settings > Users).");
                return;
            }
        }
        const auto save_data_path = FileSys::SaveDataFactory::GetFullPath(
            {}, vfs_save_dir, FileSys::SaveDataSpaceId::User, FileSys::SaveDataType::Account,
            for_program_id, has_user_save ? user.AsU128() : u128{}, 0);
        path = Common::FS::ConcatPathSafe(save_dir, save_data_path);
        if (!Common::FS::CreateDirs(path)) {
            LOG_ERROR(Frontend, "Unable to create the directories for save data");
        }
    }

    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec)) {
        NativeShell::Message(1, mods ? "This game has no mod folder yet."
                                     : "The save data folder does not exist.");
        return;
    }
    LOG_INFO(Frontend, "Opening {} path for program_id={:016x}", mods ? "Mod Data" : "Save Data",
             for_program_id);
    NSString* folder = [NSString stringWithUTF8String:Common::FS::PathToUTF8String(path).c_str()];
    if (folder != nil) {
        [NSWorkspace.sharedWorkspace openURL:[NSURL fileURLWithPath:folder isDirectory:YES]];
    }
}

// ---- Firmware applets ------------------------------------------------------------------------------

bool App::FirmwareAppletsAvailable() const {
    return FirmwareManager::CheckFirmwarePresence(*system) && !emulation_running && !booting;
}

void App::LaunchFirmwareApplet(u64 raw_program_id,
                               std::optional<Service::NFP::CabinetMode> cabinet_mode) {
    const auto applet_program = Service::AM::AppletProgramId(raw_program_id);
    switch (FirmwareManager::VerifyFirmware(*system)) {
    case FirmwareManager::ErrorFirmwareMissing:
        NativeShell::Message(1, "No firmware is installed. Install it first (File > Install "
                                "Firmware).");
        return;
    case FirmwareManager::ErrorFirmwareCorrupted:
        NativeShell::Message(1, "The installed firmware is damaged. Install it again.");
        return;
    default:
        break;
    }
    const auto bis_system = system->GetFileSystemController().GetSystemNANDContents();
    const auto applet_nca =
        bis_system->GetEntry(u64(applet_program), FileSys::ContentRecordType::Program);
    if (!applet_nca) {
        NativeShell::Message(1, "The applet was not found. Install the firmware again.");
        return;
    }
    const auto applet_id = [applet_program] {
        using namespace Service::AM;
        switch (applet_program) {
        case AppletProgramId::OverlayDisplay:
            return AppletId::OverlayDisplay;
        case AppletProgramId::QLaunch:
            return AppletId::QLaunch;
        case AppletProgramId::Starter:
            return AppletId::Starter;
        case AppletProgramId::Auth:
            return AppletId::Auth;
        case AppletProgramId::Cabinet:
            return AppletId::Cabinet;
        case AppletProgramId::Controller:
            return AppletId::Controller;
        case AppletProgramId::DataErase:
            return AppletId::DataErase;
        case AppletProgramId::Error:
            return AppletId::Error;
        case AppletProgramId::NetConnect:
            return AppletId::NetConnect;
        case AppletProgramId::ProfileSelect:
            return AppletId::ProfileSelect;
        case AppletProgramId::SoftwareKeyboard:
            return AppletId::SoftwareKeyboard;
        case AppletProgramId::MiiEdit:
            return AppletId::MiiEdit;
        case AppletProgramId::Web:
            return AppletId::Web;
        case AppletProgramId::Shop:
            return AppletId::Shop;
        case AppletProgramId::PhotoViewer:
            return AppletId::PhotoViewer;
        case AppletProgramId::Settings:
            return AppletId::Settings;
        case AppletProgramId::OfflineWeb:
            return AppletId::OfflineWeb;
        case AppletProgramId::LoginShare:
            return AppletId::LoginShare;
        case AppletProgramId::WebAuth:
            return AppletId::WebAuth;
        case AppletProgramId::MyPage:
            return AppletId::MyPage;
        default:
            return AppletId::None;
        }
    }();
    if (applet_id == Service::AM::AppletId::None) {
        NativeShell::Message(1, "This applet is not one MacGlantine can start.");
        return;
    }
    system->GetFrontendAppletHolder().SetCurrentAppletId(applet_id);
    if (cabinet_mode) {
        system->GetFrontendAppletHolder().SetCabinetMode(*cabinet_mode);
    }
    BootGame(applet_nca->GetFullPath(), LibraryAppletParameters(u64(applet_program), applet_id));
}

// ---- Setup ----------------------------------------------------------------------------------------

std::string App::InstallKeys(const std::string& path) {
    std::string file = path;
    if (Common::FS::IsDir(Common::FS::ToU8String(path))) {
        file = Common::FS::PathToUTF8String(
            std::filesystem::path{Common::FS::ToU8String(path)} / "prod.keys");
    }
    // FirmwareManager::InstallKeys takes any *.keys file as prod.keys.
    if (std::filesystem::path{Common::FS::ToU8String(file)}.filename() != "prod.keys") {
        return "Choose the file named prod.keys (title.keys next to it is installed too).";
    }
    const FrontendCommon::LibraryService::Suspension suspension{*library};
    FirmwareManager::KeyInstallResult result;
    try {
        result = FirmwareManager::InstallKeys(file, "keys");
    } catch (const std::exception& error) {
        LOG_ERROR(Frontend, "Installing keys from {} failed: {}", file, error.what());
        return "The key files could not be copied.";
    }
    system->GetFileSystemController().CreateFactories(*vfs);
    library->Store()->Invalidate();
    library->Populate();
    if (!ContentManager::AreKeysPresent()) {
        LOG_WARNING(Frontend, "Decryption keys are missing: NCA, NSP and XCI games need them");
    }
    NativeShell::SettingsChanged();
    switch (result) {
    case FirmwareManager::KeyInstallResult::Success:
        return {};
    case FirmwareManager::KeyInstallResult::ErrorWrongFilename:
        return "Choose a file named prod.keys (title.keys next to it is copied too).";
    case FirmwareManager::KeyInstallResult::InvalidDir:
        return "The folder of the key file cannot be read.";
    case FirmwareManager::KeyInstallResult::ErrorFailedCopy:
        return "The key files could not be copied.";
    case FirmwareManager::KeyInstallResult::ErrorFailedInit:
        return "The keys were copied but could not be loaded. They may be damaged or outdated.";
    }
    return "The keys could not be installed.";
}

void App::InstallFirmware(const std::string& path) {
    using namespace NativeShell;
    const char* const kind = "firmware";
    const auto refuse = [kind](std::string_view reason) {
        TaskEvent(kind, "failed", -1.0, "Firmware was not installed", reason);
    };
    if (!ContentManager::AreKeysPresent()) {
        return refuse("Install the keys first: firmware is encrypted with them.");
    }
    const std::filesystem::path location{Common::FS::ToU8String(path)};
    std::error_code ec;
    const bool zip = Common::ToLower(location.extension().string()) == ".zip";
    if (!zip && !std::filesystem::is_directory(location, ec)) {
        return refuse("Choose a folder of firmware files (.nca) or a .zip of one.");
    }
    // Same order as the earlier installer: scans held off, the files installed (the factories
    // are recreated inside), then the library invalidated and reread.
    const FrontendCommon::LibraryService::Suspension suspension{*library};
    TaskBegin();
    SCOPE_EXIT {
        TaskEnd();
    };
    const char* const title = "Installing firmware";
    std::filesystem::path source = location;
    if (zip) {
        TaskEvent(kind, "running", -1.0, title, "Unpacking the archive…");
        source = FirmwareInstall::Unpack(location, [] { Bridge::PumpEvents(); });
        if (source.empty()) {
            return refuse("The ZIP file could not be unpacked.");
        }
    }
    double shown = -1.0;
    const auto outcome = FirmwareInstall::Install(
        *system, vfs, *provider, source, zip, [&](double fraction) {
            if (fraction - shown >= 0.01 || fraction >= 1.0) {
                shown = fraction;
                TaskEvent(kind, "running", fraction, title,
                          fraction < 0.9 ? "Copying the firmware files…"
                                         : "Checking the installed files…");
            }
            Bridge::PumpEvents();
            return TaskCancelled();
        });
    if (zip) {
        FirmwareInstall::RemoveUnpacked();
    }
    library->Store()->Invalidate();
    library->Populate();
    SettingsChanged();
    const bool installed = outcome.result == FirmwareInstall::Result::Success;
    TaskEvent(kind, installed ? "done" : "failed", 1.0,
              installed ? "Firmware installed" : "Firmware was not installed",
              FirmwareInstall::Describe(outcome, location.filename().string()));
}

} // namespace NativeHost
