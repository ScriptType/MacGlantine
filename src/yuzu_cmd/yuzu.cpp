// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <iterator>
#include <fstream>
#include <vector>
#include <csignal>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <regex>
#include <stop_token>
#include <string>
#include <thread>
#include "common/data_lock.h"
#include "common/fs/path_util.h"
#include "common/nx2_host_fault.h"
#include "common/polyfill_thread.h"
#include "common/settings_enums.h"
#include "common/start_request.h"
#include "core/launch_params.h"
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>

#include <fmt/ostream.h>

#include "common/logging.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/cpu_manager.h"
#include "core/crypto/key_manager.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/loader/loader.h"
#include "frontend_common/config.h"
#include "frontend_common/harness_hooks.h"
#include "input_common/drivers/keyboard.h"
#include "input_common/main.h"
#include "network/network.h"
#include "sdl_config.h"
#include "video_core/gpu.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "yuzu_cmd/emu_window/emu_window_sdl3.h"
#ifdef HAS_OPENGL
#include "yuzu_cmd/emu_window/emu_window_sdl3_gl.h"
#endif
#include "yuzu_cmd/emu_window/emu_window_sdl3_null.h"
#include "yuzu_cmd/emu_window/emu_window_sdl3_vk.h"
#include "yuzu_cmd/nx2_sampler.h"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#ifdef _WIN32
// windows.h needs to be included before shellapi.h
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include "common/windows/timer_resolution.h"
#endif

#ifdef _WIN32
extern "C" {
// tells Nvidia and AMD drivers to use the dedicated GPU by default on laptops with switchable
// graphics
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

static void OnStateChanged(const Network::RoomMember::State& state) {
    switch (state) {
    case Network::RoomMember::State::Idle:
        LOG_DEBUG(Network, "Network is idle");
        break;
    case Network::RoomMember::State::Joining:
        LOG_DEBUG(Network, "Connection sequence to room started");
        break;
    case Network::RoomMember::State::Joined:
        LOG_DEBUG(Network, "Successfully joined to the room");
        break;
    case Network::RoomMember::State::Moderator:
        LOG_DEBUG(Network, "Successfully joined the room as a moderator");
        break;
    default:
        break;
    }
}

static void OnNetworkError(const Network::RoomMember::Error& error) {
    switch (error) {
    case Network::RoomMember::Error::LostConnection:
        LOG_DEBUG(Network, "Lost connection to the room");
        break;
    case Network::RoomMember::Error::CouldNotConnect:
        LOG_ERROR(Network, "Error: Could not connect");
        exit(1);
        break;
    case Network::RoomMember::Error::NameCollision:
        LOG_ERROR(
            Network,
            "You tried to use the same nickname as another user that is connected to the Room");
        exit(1);
        break;
    case Network::RoomMember::Error::IpCollision:
        LOG_ERROR(Network, "You tried to use the same fake IP-Address as another user that is "
                           "connected to the Room");
        exit(1);
        break;
    case Network::RoomMember::Error::WrongPassword:
        LOG_ERROR(Network, "Room replied with: Wrong password");
        exit(1);
        break;
    case Network::RoomMember::Error::WrongVersion:
        LOG_ERROR(Network,
                  "You are using a different version than the room you are trying to connect to");
        exit(1);
        break;
    case Network::RoomMember::Error::RoomIsFull:
        LOG_ERROR(Network, "The room is full");
        exit(1);
        break;
    case Network::RoomMember::Error::HostKicked:
        LOG_ERROR(Network, "You have been kicked by the host");
        break;
    case Network::RoomMember::Error::HostBanned:
        LOG_ERROR(Network, "You have been banned by the host");
        break;
    case Network::RoomMember::Error::UnknownError:
        LOG_ERROR(Network, "UnknownError");
        break;
    case Network::RoomMember::Error::PermissionDenied:
        LOG_ERROR(Network, "PermissionDenied");
        break;
    case Network::RoomMember::Error::NoSuchUser:
        LOG_ERROR(Network, "NoSuchUser");
        break;
    }
}

static void OnMessageReceived(const Network::ChatEntry& msg) {
    std::cout << std::endl << msg.nickname << ": " << msg.message << std::endl << std::endl;
}

static void OnStatusMessageReceived(const Network::StatusMessageEntry& msg) {
    std::string message = [&]() {
        switch (msg.type) {
        case Network::IdMemberJoin:
            return fmt::format("{} has joined", msg.nickname);
        case Network::IdMemberLeave:
            return fmt::format("{} has left", msg.nickname);
        case Network::IdMemberKicked:
            return fmt::format("{} has been kicked", msg.nickname);
        case Network::IdMemberBanned:
            return fmt::format("{} has been banned", msg.nickname);
        case Network::IdAddressUnbanned:
            return fmt::format("{} has been unbanned", msg.nickname);
        default:
            return std::string{};
        }
    }();
    if (!message.empty())
        std::cout << std::endl << "* " << message << std::endl << std::endl;
}

struct SdlState {
    Core::System system{};
    // Must outlive emu_window, which keeps a pointer to it.
    InputCommon::InputSubsystem input_subsystem{};
    std::unique_ptr<EmuWindow_SDL3> emu_window;
    bool network_initialized{};
};

/// Loads and starts the one game of this process and joins the multiplayer room of `lp`.
static SDL_AppResult BootGame(SdlState* state, const std::string& filepath,
                              const Core::LaunchParams& lp) {
    std::signal(SIGPIPE, SIG_IGN); // As in the app (native_host/main.mm)
    Service::AM::FrontendAppletParameters load_parameters{
        .applet_id = Service::AM::AppletId::Application,
    };
    // Never two processes that write the same saves: one that was left behind may still end.
    if (const auto lock = Common::TakeDataLock(
            Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir), std::chrono::seconds{10});
        lock != Common::DataLock::Ours && lock != Common::DataLock::Unsupported) {
        LOG_CRITICAL(Frontend, "MacGlantine is already open, or its last game is still ending, "
                               "and only one may write the saves; {} is not booted", filepath);
        return SDL_APP_FAILURE;
    }
    if (!Common::ClearStartNumber(Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir))) {
        LOG_CRITICAL(Frontend, "The data folder cannot be written; {} is not booted", filepath);
        return SDL_APP_FAILURE;
    }
    const Core::SystemResultStatus load_result = state->system.Load(*state->emu_window, filepath, load_parameters);
    switch (load_result) {
    case Core::SystemResultStatus::Success:
        break; // Expected case
    case Core::SystemResultStatus::ErrorGetLoader:
        LOG_CRITICAL(Frontend, "Failed to obtain loader for {}!", filepath);
        return SDL_APP_FAILURE;
    case Core::SystemResultStatus::ErrorLoader:
        LOG_CRITICAL(Frontend, "Failed to load ROM!");
        return SDL_APP_FAILURE;
    case Core::SystemResultStatus::ErrorNotInitialized:
        LOG_CRITICAL(Frontend, "CPUCore not initialized");
        return SDL_APP_FAILURE;
    case Core::SystemResultStatus::ErrorVideoCore:
        LOG_CRITICAL(Frontend, "Graphics driver missing or broken \u2014 reinstall MacGlantine.");
        return SDL_APP_FAILURE;
    default:
        const u16 loader_id = u16(Core::SystemResultStatus::ErrorLoader);
        const u16 error_id = u16(load_result) - loader_id;
        LOG_CRITICAL(Frontend,
            "While attempting to load the ROM requested, an error occurred."
            "\n\nError Code: {:04X}-{:04X}\nError Description: {}",
            loader_id, error_id, Loader::ResultStatus(error_id));
        return SDL_APP_FAILURE;
    }

    if (Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan) {
        state->emu_window->SetRendererName(
            fmt::format("Vulkan: {}", state->system.Renderer().GetDeviceVendor()));
    }

    if (lp.use_multiplayer) {
        if (auto member = Network::GetRoomMember().lock()) {
            member->BindOnChatMessageReceived(OnMessageReceived);
            member->BindOnStatusMessageReceived(OnStatusMessageReceived);
            member->BindOnStateChanged(OnStateChanged);
            member->BindOnError(OnNetworkError);
            LOG_DEBUG(Network, "Start connection to {}:{} with nickname {}", lp.address, lp.port, lp.nickname);
            member->Join(lp.nickname, lp.address.c_str(), lp.port, 0, Network::NoPreferredIP, lp.password);
        } else {
            LOG_ERROR(Network, "Could not access RoomMember");
            return SDL_APP_FAILURE;
        }
    }

    // A host graphics fault (device lost, out of graphics memory) ends the run like a quit
    // request: the core has logged it. Set before the GPU starts (a fault while it starts or
    // loads its shaders counts too).
    // A chip that stands still only stops the guest and its sound (here, on the watchdog's
    // thread: the pause may wait for a core). Nothing quits by itself then.
    Common::HostFault::SetHandler([state](Common::HostFault::Kind kind, const std::string&) {
        if (kind == Common::HostFault::Kind::Standstill) {
            // The harness's quit file from now on here: the pause below may never end, and the
            // main thread may wait for it.
            if (const char* const quit = std::getenv("EDEN_NX2_QUIT_TRIGGER")) {
                std::thread{[quit] {
                    std::error_code error;
                    while (!std::filesystem::exists(quit, error)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds{100});
                    }
                    std::_Exit(Common::HostFault::StandstillExitCode);
                }}.detach();
            }
            state->system.SetShuttingDown(true); // silences the sound at once
            state->system.Pause();
            LOG_CRITICAL(Frontend, "The graphics chip stopped responding, the game is stopped. "
                                   "Save your work in other apps, quit, then restart the Mac.");
            return;
        }
        SDL_Event event{};
        event.type = SDL_EVENT_QUIT;
        SDL_PushEvent(&event);
    });
    // Core is loaded, start the GPU (makes the GPU contexts current to this thread)
    state->system.GPU().Start();
    state->system.GetCpuManager().OnGpuReady();

    if (Settings::values.use_disk_shader_cache.GetValue()) {
        // This thread loads: the quit trigger is read beside it and stops the load, then
        // SDL_AppIterate finds it again and quits.
        std::stop_source stop_loading;
        const std::jthread quit_watch{[&stop_loading](std::stop_token stop) {
            while (!stop.stop_requested() && !stop_loading.stop_requested()) {
                if (HarnessHooks::QuitTriggerFound()) {
                    stop_loading.request_stop();
                }
                std::this_thread::sleep_for(std::chrono::milliseconds{50});
            }
        }};
        state->system.Renderer().ReadRasterizer()->LoadDiskResources(
            state->system.GetShaderRecordId(state->system.GetApplicationProcessProgramID()),
            stop_loading.get_token(),
            [](VideoCore::LoadCallbackStage, size_t value, size_t total) {});
    }

    // don't do anything, SDL3 already exists for us :D
    state->system.RegisterExitCallback([] {});

    // QLaunch launched applications (should) now reload shader cache.
    static std::mutex shader_cache_reload_mutex;
    state->system.RegisterApplicationChangedCallback([state](u64 changed_program_id) {
        if (!Settings::values.use_disk_shader_cache.GetValue()) {
            return;
        }

        std::scoped_lock lk{shader_cache_reload_mutex};

        LOG_INFO(Frontend, "Reloading disk shader cache for {:016X}", changed_program_id);

        state->system.Pause();
        state->system.GPU().WaitForIdle();
        state->system.GPU().ObtainContext();

        state->system.Renderer().ReadRasterizer()->LoadDiskResources(
            state->system.GetShaderRecordId(changed_program_id), std::stop_token{},
            [](VideoCore::LoadCallbackStage, size_t, size_t) {});

        state->system.GPU().ReleaseContext();
        state->system.Run();
    });

    void(state->system.Run());
    if (state->system.DebuggerEnabled())
        state->system.InitializeDebugger();
    return SDL_APP_CONTINUE;
}

extern "C" SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    Nx2Sampler::StartFromEnvironment();
    // SDL calls SDL_AppIterate back to back by default, which kept a host core at 100% polling
    // input; 240 Hz is plenty for input and the key script.
    SDL_SetHint(SDL_HINT_MAIN_CALLBACK_RATE, "240");
    SdlState* state = new SdlState();
    *appstate = state;

#ifdef _WIN32
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        freopen("CONOUT$", "wb", stdout);
        freopen("CONOUT$", "wb", stderr);
    }
    // Raise the CRT's open-file limit like the Qt frontend: loose RomFS folders keep thousands of
    // files open through the VFS cache.
    _setmaxstdio(8192);
#elif defined(__unix__) || defined(__APPLE__)
    // Same for the open file limit (macOS shells default to 256).
    if (struct rlimit rl; getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rl.rlim_cur = std::min<rlim_t>(8192, rl.rlim_max);
        setrlimit(RLIMIT_NOFILE, &rl);
    }
#endif

    Common::Log::Initialize();
    Common::Log::SetColorConsoleBackendEnabled(true);
    Common::Log::Start();

    int option_index = 0;
#ifdef _WIN32
    int argc_w;
    auto argv_w = CommandLineToArgvW(GetCommandLineW(), &argc_w);
    if (argv_w == nullptr) {
        LOG_CRITICAL(Frontend, "Failed to get command line arguments");
        return SDL_APP_FAILURE;
    }
#else
    wchar_t **argv_w = nullptr;
#endif
    Core::LaunchParams lp = Core::ParseLaunchParams(state->system, argc, argv, argv_w);
#ifdef _WIN32
    LocalFree(argv_w);
#endif
    SdlConfig config{lp.config_path};

    Core::ApplyLaunchParams(lp);
    // The profiles were read before the config named the NAND folder: read them from there, and
    // open the user the command line or the config chose.
    state->system.GetProfileManager().ResetUserSaveFile();

    if (lp.filepath.empty()) {
        LOG_CRITICAL(Frontend, "Failed to load ROM: No ROM specified");
        return SDL_APP_FAILURE;
    }

    state->system.Initialize();
    state->network_initialized = Network::Init();
    if (!state->network_initialized) {
        return SDL_APP_FAILURE;
    }

    // Apply the command line arguments
    state->system.ApplySettings();
    Settings::LogNx2Config();

    switch (Settings::values.renderer_backend.GetValue()) {
#ifdef HAS_OPENGL
    case Settings::RendererBackend::OpenGL_GLSL:
    case Settings::RendererBackend::OpenGL_GLASM:
    case Settings::RendererBackend::OpenGL_SPIRV:
        state->emu_window = std::make_unique<EmuWindow_SDL3_GL>(&state->input_subsystem, state->system, lp.fullscreen);
        break;
#endif
    case Settings::RendererBackend::Vulkan:
        state->emu_window = std::make_unique<EmuWindow_SDL3_VK>(&state->input_subsystem, state->system, lp.fullscreen);
        break;
    case Settings::RendererBackend::Null:
        state->emu_window = std::make_unique<EmuWindow_SDL3_Null>(&state->input_subsystem, state->system, lp.fullscreen);
        break;
    default:
        LOG_CRITICAL(Frontend, "Invalid renderer backend");
        return SDL_APP_FAILURE;
    }

#ifdef _WIN32
    Common::Windows::SetCurrentTimerResolutionToMaximum();
    state->system.CoreTiming().SetTimerResolutionNs(Common::Windows::GetCurrentTimerResolution());
#endif

    state->system.SetContentProvider(std::make_unique<FileSys::ContentProviderUnion>());
    state->system.SetFilesystem(std::make_shared<FileSys::RealVfsFilesystem>());
    state->system.GetFileSystemController().CreateFactories(*state->system.GetFilesystem());
    state->system.GetUserChannel().clear();

    return BootGame(state, lp.filepath, lp);
}
double Nx2KeyClockSeconds(); // emu_window_sdl3.cpp

// EDEN_NX2_QUIT_TRIGGER (frontend_common/harness_hooks.h): quit as if the window were closed.
static void PollQuitTrigger(SdlState* state) {
    static bool sent = false;
    if (sent || !HarnessHooks::QuitTriggerFound()) {
        return;
    }
    SDL_Event event{};
    event.type = SDL_EVENT_QUIT;
    sent = SDL_PushEvent(&event);
}

extern "C" SDL_AppResult SDL_AppIterate(void *appstate) {
    SdlState *state = (SdlState *)appstate;
    HarnessHooks::RunKeyScript(state->input_subsystem, Nx2KeyClockSeconds());
    PollQuitTrigger(state);
    HarnessHooks::PollPauseTrigger(state->system);
    if (state->emu_window) {
        state->emu_window->ApplyPendingTitle();
    }
    return state->emu_window && state->emu_window->IsOpen() ? SDL_APP_CONTINUE : SDL_APP_SUCCESS;
}
extern "C" SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *event) {
    SdlState *state = (SdlState *)appstate;
    if (state->emu_window)
        state->emu_window->OnEvent(*event);
    return SDL_APP_CONTINUE;
}
#ifdef EDEN_PGO_GEN
// PGO training build (-fprofile-generate): compiler-rt's profile writer, called below.
extern "C" int __llvm_profile_dump(void);
#endif

extern "C" void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    SdlState *state = (SdlState *)appstate;
    if (!state) {
        return;
    }
    // With a chip that stands still the process ends here, without a word (a log may block) and
    // without tearing the emulator down: at once, or when the verdict comes while this shuts down.
    const auto end_if_chip_stands = [] {
        if (Common::HostFault::Standstill()) {
            std::_Exit(Common::HostFault::StandstillExitCode);
        }
    };
    // First: the handler pauses the state, which is taken down below. One that already runs was
    // called after a verdict, which the next line sees.
    Common::HostFault::SetHandler({});
    end_if_chip_stands();
    const std::jthread chip_guard{[&end_if_chip_stands](std::stop_token stop) {
        while (Common::StoppableTimedWait(stop, std::chrono::milliseconds{100})) {
            end_if_chip_stands();
        }
    }};
    state->system.DetachDebugger();
    // SDL calls this even when SDL_AppInit never powered the system on (no ROM given, --help or
    // --version): the kernel is uninitialised then, and Pause()/ShutdownMainProcess() would
    // dereference it.
    if (state->system.IsPoweredOn()) {
        state->system.Renderer().StopBuilds();
        void(state->system.Pause());
        state->system.ShutdownMainProcess();
    }
    end_if_chip_stands(); // the shutdown above has left the session as it was
    const bool network_initialized = state->network_initialized;
    delete state;
    if (network_initialized) {
        Network::Shutdown();
    }
#ifdef EDEN_PGO_GEN
    // Write the profile now, once the emulator is shut down: a crash or hang later in static
    // teardown would lose the runtime's atexit write. Dump also suppresses that second write.
    __llvm_profile_dump();
#endif
}

#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"
