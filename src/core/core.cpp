// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <iterator>
#include <memory>
#include <thread>
#include <utility>

#include <fmt/format.h>

#include "game_settings.h"
#include "common/cityhash.h"
#include "common/cpu_features.h"
#include "common/display_clock.h"
#include "audio_core/audio_core.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/memory_pressure.h"
#include "common/nx2_host_fault.h"
#include "common/nx2_mem_profile.h"
#include "common/adpf.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "common/string_util.h"
#include "core/arm/exclusive_monitor.h"
#include "core/core.h"

#include "launch_timestamp_cache.h"
#include "core/core_timing.h"
#include "core/cpu_manager.h"
#include "core/debugger/debugger.h"
#include "core/device_memory.h"
#include "core/file_sys/card_image.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/fs_filesystem.h"
#include "core/file_sys/nup_container.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/program_metadata.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/romfs_factory.h"
#include "core/file_sys/savedata_factory.h"
#include "core/file_sys/submission_package.h"
#include "core/file_sys/vfs/vfs_concat.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_resource_limit.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/am/frontend/applets.h"
#include "core/hle/service/am/process_creation.h"
#include "core/hle/service/apm/apm_controller.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/filesystem/romfs_controller.h"
#include "core/hle/service/filesystem/save_data_controller.h"
#include "core/hle/service/glue/glue_manager.h"
#include "core/hle/service/glue/time/static.h"
#include "core/hle/service/psc/time/static.h"
#include "core/hle/service/psc/time/steady_clock.h"
#include "core/hle/service/psc/time/system_clock.h"
#include "core/hle/service/psc/time/time_zone_service.h"
#include "core/hle/service/service.h"
#include "core/hle/service/services.h"
#include "core/hle/service/set/system_settings_server.h"
#include "core/hle/service/sm/sm.h"
#include "core/internal_network/closed_network_host.h"
#include "core/internal_network/network.h"
#include "core/loader/loader.h"
#include "core/loader/nup.h"
#include "core/memory.h"
#include "core/memory/cheat_engine.h"
#include "core/perf_stats.h"
#include "core/reporter.h"
#include "core/tools/freezer.h"
#include "core/tools/renderdoc.h"
#include "hid_core/hid_core.h"
#include "network/network.h"
#ifdef HAS_HYPERVISOR
#include "core/arm/hypervisor/hv_vm.h"
#endif
#include "video_core/host1x/host1x.h"
#include "video_core/draw_prep.h"
#include "video_core/nx2.h"
#include "video_core/nx2_tile_order.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_env.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_precache/shader_precache.h"
#include "video_core/video_core.h"

namespace Core {

std::atomic<u64> g_nx2_present_count{};
std::atomic<u64> g_nx2_skipped_draws{};
std::atomic<u64> g_nx2_waiting_draws{};
std::atomic<bool> g_nx2_trace_draw{};
std::atomic<bool> g_nx2_trace_active{};
std::atomic<u64> g_nx2_current_cs_hash{};
std::array<std::atomic<u64>, 8> g_nx2_watch_va{};
std::array<std::atomic<u64>, 8> g_nx2_watch_va_size{};
std::atomic<bool> g_nx2_cs_readback_on{};
std::array<std::atomic<u64>, 8> g_nx2_cs_rb_va{};
std::array<std::atomic<u64>, 8> g_nx2_cs_rb_size{};
std::array<std::atomic<u64>, 8> g_nx2_cs_rb_written{};
std::atomic<u32> g_nx2_cs_rb_count{};
std::atomic<u64> g_nx2_cond_evals{};
std::atomic<u64> g_nx2_cond_false{};
std::atomic<u64> g_nx2_cond_dropped_draws{};

FileSys::VirtualFile GetGameFileFromPath(const FileSys::VirtualFilesystem& vfs,
                                         const std::string& path) {
    // To account for split 00+01+etc files.
    std::string dir_name;
    std::string filename;
    Common::SplitPath(path, &dir_name, &filename, nullptr);

    if (filename == "00") {
        const auto dir = vfs->OpenDirectory(dir_name, FileSys::OpenMode::Read);
        std::vector<FileSys::VirtualFile> concat;

        for (u32 i = 0; i < 0x10; ++i) {
            const auto file_name = fmt::format("{:02X}", i);
            auto next = dir->GetFile(file_name);

            if (next != nullptr) {
                concat.push_back(std::move(next));
            } else {
                next = dir->GetFile(file_name);

                if (next == nullptr) {
                    break;
                }

                concat.push_back(std::move(next));
            }
        }

        return FileSys::ConcatenatedVfsFile::MakeConcatenatedFile(dir->GetName(),
                                                                  std::move(concat));
    }

    if (Common::FS::IsDir(path)) {
        return vfs->OpenFile(path + "/main", FileSys::OpenMode::Read);
    }

    return vfs->OpenFile(path, FileSys::OpenMode::Read);
}

// Detects the platform before the kernel memory layout and the guest clock are chosen.
bool IsSwitch2Program(const FileSys::VirtualFile& file, u64 program_id,
                      std::size_t program_index, System* system) {
    if (FileSys::NupContainer::IsNupFile(file)) {
        FileSys::NupContainer nup{file};
        const auto program = nup.SelectProgram();
        return program && program->switch2 == true;
    }
    const auto has_switch2_npdm = [system](const FileSys::VirtualDir& exefs, u64 id = 0) {
        if (system && id) {
            const FileSys::PatchManager patches{id, system->GetFileSystemController(),
                                                system->GetContentProvider()};
            if (const auto platform = patches.GetUpdatePlatform()) {
                return *platform;
            }
        }
        const auto npdm = exefs ? exefs->GetFile("main.npdm") : nullptr;
        FileSys::ProgramMetadata metadata;
        return npdm && metadata.Load(npdm) == Loader::ResultStatus::Success && metadata.IsSwitch2();
    };
    // By the name: identifying the file would read a whole NSP or XCI once more than the two
    // times it is read here and by its loader.
    const auto type = file != nullptr ? Loader::GuessFromFilename(file->GetName())
                                      : Loader::FileType::Unknown;
    if (type == Loader::FileType::NCA) {
        const FileSys::NCA nca{file};
        return nca.GetStatus() == Loader::ResultStatus::Success &&
               has_switch2_npdm(nca.GetExeFS(), nca.GetTitleId());
    }
    if (type == Loader::FileType::XCI || type == Loader::FileType::XCZ) {
        const FileSys::XCI xci{file, program_id, program_index};
        if (xci.GetStatus() == Loader::ResultStatus::Success) {
            const auto partition = xci.GetSecurePartitionNSP();
            const auto program = partition != nullptr
                                     ? partition->GetNCA(xci.GetProgramTitleID(),
                                                         FileSys::ContentRecordType::Program)
                                     : nullptr;
            return has_switch2_npdm(program ? program->GetExeFS() : nullptr, xci.GetProgramTitleID());
        }
        if (type == Loader::FileType::XCI) {
            return false;
        }
        // An .xcz can be PFS0-shaped: read it as an NSP below.
    }
    if (type == Loader::FileType::NSP || type == Loader::FileType::NSZ ||
        type == Loader::FileType::XCZ) {
        const FileSys::NSP nsp{file, program_id, program_index};
        if (nsp.GetStatus() != Loader::ResultStatus::Success) {
            return false;
        }
        auto exefs = nsp.GetExeFS();
        if (!nsp.IsExtractedType()) {
            const auto program =
                nsp.GetNCA(nsp.GetProgramTitleID(), FileSys::ContentRecordType::Program);
            exefs = program != nullptr ? program->GetExeFS() : nullptr;
        }
        return has_switch2_npdm(exefs, nsp.IsExtractedType() ? 0 : nsp.GetProgramTitleID());
    }
    // Switch 2 titles boot as a loose ExeFS, with main.npdm next to main.
    return has_switch2_npdm(file != nullptr ? file->GetContainingDirectory() : nullptr);
}

struct System::Impl {
    explicit Impl(System& system)
        : kernel{system}, fs_controller{system}, hid_core{kernel}, cpu_manager{system},
          reporter{system},
          applet_manager{std::make_unique<Service::AM::AppletManager>(system)},
          frontend_applets{system}, profile_manager{} {}

    u64 program_id;

    void Initialize(System& system) {
        device_memory.emplace();

        is_multicore = Settings::values.use_multi_core.GetValue();
        extended_memory_layout = Settings::values.memory_layout_mode.GetValue() != Settings::MemoryLayout::Memory_4Gb;

        core_timing.SetMulticore(is_multicore);
        core_timing.Initialize([&system]() { system.RegisterHostThread(); });

        // Create a default fs if one doesn't already exist.
        if (virtual_filesystem == nullptr) {
            virtual_filesystem = std::make_shared<FileSys::RealVfsFilesystem>();
        }
        if (content_provider == nullptr) {
            content_provider = std::make_unique<FileSys::ContentProviderUnion>();
        }

        // Create default implementations of applets if one is not provided.
        frontend_applets.SetDefaultAppletsIfMissing();

        auto const is_async_gpu = Settings::values.use_asynchronous_gpu_emulation.GetValue();

        kernel.SetMulticore(is_multicore);
        cpu_manager.SetMulticore(is_multicore);
        cpu_manager.SetAsyncGpu(is_async_gpu);
    }

    void ReinitializeIfNecessary(System& system) {
        const bool must_reinitialize =
            !device_memory.has_value() ||
            is_multicore != Settings::values.use_multi_core.GetValue() ||
            extended_memory_layout != (Settings::values.memory_layout_mode.GetValue() !=
                                       Settings::MemoryLayout::Memory_4Gb);

        if (!must_reinitialize) {
            return;
        }

        LOG_DEBUG(Kernel, "Re-initializing");

        is_multicore = Settings::values.use_multi_core.GetValue();
        extended_memory_layout =
            Settings::values.memory_layout_mode.GetValue() != Settings::MemoryLayout::Memory_4Gb;

        Initialize(system);
    }

    void RefreshTime(System& system) {
        if (!system.IsPoweredOn()) {
            return;
        }
        // One writer of the clock contexts: the UI's apply and glue's replay can meet at startup.
        std::scoped_lock refresh_lock{time_refresh_mutex};

        // The settings and time services start on the emulated cores, which only run once the
        // game has finished loading (shaders included). Waiting for them here froze the calling
        // (UI) thread for the whole loading screen when settings were applied during it. If they
        // are not up yet, the refresh is replayed when time:a registers (ReplayTimeSettings):
        // the time manager may already have read the settings from before this change.
        time_refresh_pending = true;
        auto& manager = system.ServiceManager();
        auto settings_service =
            manager.GetService<Service::Set::ISystemSettingsServer>("set:sys");
        auto static_service_a =
            manager.GetService<Service::Glue::Time::StaticService>("time:a");
        auto static_service_s =
            manager.GetService<Service::PSC::Time::StaticService>("time:s");
        if (!settings_service || !static_service_a || !static_service_s) {
            LOG_INFO(Core, "Time services not started yet, the time settings are applied when "
                           "they are");
            return;
        }
        time_refresh_pending = false;

        // First the clock the three below count from: set against one that is still behind (the Mac
        // slept, the player moved the offset), they would get the difference a second time with
        // its next update.
        static_service_a->PublishHostTime();

        std::shared_ptr<Service::PSC::Time::SystemClock> user_clock;
        static_service_a->GetStandardUserSystemClock(&user_clock);

        std::shared_ptr<Service::PSC::Time::SystemClock> local_clock;
        static_service_a->GetStandardLocalSystemClock(&local_clock);

        std::shared_ptr<Service::PSC::Time::SystemClock> network_clock;
        static_service_s->GetStandardNetworkSystemClock(&network_clock);

        std::shared_ptr<Service::Glue::Time::TimeZoneService> timezone_service;
        static_service_a->GetTimeZoneService(&timezone_service);

        Service::PSC::Time::LocationName name{};
        auto new_name = Settings::GetTimeZoneString(Settings::values.time_zone_index.GetValue());
        std::memcpy(name.data(), new_name.data(), (std::min)(name.size(), new_name.size()));

        timezone_service->SetDeviceLocationName(name);

        u64 time_offset = 0;
        if (Settings::values.custom_rtc_enabled) {
            time_offset = Settings::values.custom_rtc_offset.GetValue();
        }

        const auto posix_time = std::chrono::system_clock::now().time_since_epoch();
        const u64 current_time =
            +std::chrono::duration_cast<std::chrono::seconds>(posix_time).count();
        const u64 new_time = current_time + time_offset;

        Service::PSC::Time::SystemClockContext context{};
        settings_service->SetUserSystemClockContext(context);
        user_clock->SetCurrentTime(new_time);

        local_clock->SetCurrentTime(new_time);

        network_clock->GetSystemClockContext(&context);
        settings_service->SetNetworkSystemClockContext(context);
        network_clock->SetCurrentTime(new_time);
    }

    void Run() {
        std::unique_lock<std::mutex> lk(suspend_guard);

        if (Common::HostFault::Standstill()) {
            return; // the guest was stopped for good
        }
        kernel.SuspendEmulation(false);
        core_timing.SyncPause(false);
        is_paused.store(false, std::memory_order_relaxed);
    }

    void Pause() {
        std::unique_lock<std::mutex> lk(suspend_guard);

        core_timing.SyncPause(true);
        kernel.SuspendEmulation(true);
        is_paused.store(true, std::memory_order_relaxed);
    }

    bool IsPaused() const {
        return is_paused.load(std::memory_order_relaxed);
    }

    std::unique_lock<std::mutex> StallApplication() {
        std::unique_lock<std::mutex> lk(suspend_guard);
        kernel.SuspendEmulation(true);
        core_timing.SyncPause(true);
        return lk;
    }

    void UnstallApplication() {
        if (!IsPaused()) {
            core_timing.SyncPause(false);
            kernel.SuspendEmulation(false);
        }
    }

    void SetNVDECActive(bool is_nvdec_active) {
        nvdec_active = is_nvdec_active;
    }

    bool GetNVDECActive() {
        return nvdec_active;
    }

    void InitializeDebugger(System& system, u16 port) {
        debugger.emplace(system, port);
    }

    void InitializeKernel(System& system) {
        LOG_DEBUG(Core, "initialized OK");

        // Setting changes may require a full system reinitialization (e.g., disabling multicore).
        ReinitializeIfNecessary(system);
        kernel.Initialize();
    }

    SystemResultStatus SetupForApplicationProcess(System& system, Frontend::EmuWindow& emu_window) {
        host1x_core.emplace(system);
        VideoCore::CreateGPU(gpu_core, emu_window, system);
        if (!gpu_core)
            return SystemResultStatus::ErrorVideoCore;
        {
            // The effective renderer mode, after the application chose its CPU backend
            // (KProcess::InitializeInterfaces) and the GPU latched direct guest memory on it.
            // Draw prep as it runs: PrepChannel::Wanted also needs the Vulkan renderer.
            const bool verify = VideoCommon::GetPrepMode() == VideoCommon::PrepMode::Verify;
            const char* const prep =
                !VideoCommon::PrepChannel::Wanted() ? "off" : verify ? "verify" : "worker";
            const auto backend = Common::Nx2Direct::g_cpu_backend.load();
#ifdef HAS_HYPERVISOR
            // The VM as it is, not just the request: attached to the application's page table?
            const auto* application = kernel.ApplicationProcess();
            const auto& hv = Core::Hv::Vm::Get();
            const char* const vm_state =
                application != nullptr && hv.IsReady() &&
                        hv.IsAttached(application->GetPageTable().GetImpl())
                    ? "VM attached"
                    : "VM not attached";
#else
            const char* const vm_state = "not built";
#endif
            LOG_INFO(Core,
                     "Renderer mode: draw prep {}, direct storage buffers {}, CPU backend {} "
                     "(hypervisor {})",
                     prep,
                     VideoCommon::Nx2Direct::Enabled() ? "on" : "off",
                     backend == Common::Nx2Direct::CpuBackend::Hypervisor ? "hypervisor"
                     : backend == Common::Nx2Direct::CpuBackend::Unprotected
                         ? "dynarmic/nce"
                         : "unknown",
                     vm_state);
        }

        audio_core.emplace(system);

        service_manager = std::make_shared<Service::SM::ServiceManager>(kernel);
        services.emplace(service_manager, system, stop_event.get_token());

        is_powered_on = true;
        exit_locked = false;
        exit_requested = false;

        if (Settings::values.enable_renderdoc_hotkey) {
            renderdoc_api.emplace();
        }

        LOG_DEBUG(Core, "Initialized OK");

        return SystemResultStatus::Success;
    }

    SystemResultStatus Load(System& system, Frontend::EmuWindow& emu_window, const std::string& filepath, Service::AM::FrontendAppletParameters& params) {
        // One game per process: statics, memory and libraries still hold the last one's state. The
        // frontends start every further game in a new process (common/start_request.h).
        static std::atomic_bool used{};
        if (used.exchange(true)) {
            LOG_CRITICAL(Core, "Not loading {}: this process has had a game", filepath);
            return SystemResultStatus::ErrorUsed;
        }
        if (params.launch_type == Service::AM::LaunchType::FrontendInitiated) {
            fs_controller.InitTempStorage();
        }

        const bool switch2_program =
            virtual_filesystem != nullptr &&
            IsSwitch2Program(GetGameFileFromPath(virtual_filesystem, filepath), params.program_id,
                             params.program_index, &system);
        Settings::SetCurrentProgramIsSwitch2(switch2_program);
        // The session's memory levers, before its renderer exists.
        Common::MemProfile::Resolve();
        Common::HostFault::Reset();
        Common::MemoryPressure::Start();
        // The host present's cadence starts at 60 fps; a vi2 title's presents set its own.
        Common::DisplayClock::SetGuestSwap(1, 60);
        Settings::SetAstcRecompressionOverride(std::nullopt);

        // Switch 2 titles size their heap from the total memory and need the 12 GiB layout. Set it
        // as a per-game value, so RestoreGlobalState brings back the configured layout afterwards.
        if (switch2_program &&
            Settings::values.memory_layout_mode.GetValue() != Settings::MemoryLayout::Memory_12Gb) {
            LOG_INFO(Core, "Switch 2 program: using the 12 GiB memory layout");
            Settings::values.memory_layout_mode.SetGlobal(false);
            Settings::values.memory_layout_mode.SetValue(Settings::MemoryLayout::Memory_12Gb);
        }

        // The Switch 2 counter runs at 31.25 MHz and its SDK converts ticks with that constant
        // (nn::os::GetSystemTickFrequency, TickManager::ConvertToTimeSpan/ConvertToTick). At 19.2 MHz
        // every tick-based time in the game was off by 1.63x: elapsed times read short and a frame
        // deadline in ticks waited ~27 ms. EDEN_NX2_CNTFRQ=<Hz> overrides it (A/B tests).
        static const u64 forced_cntfrq = [] {
            const char* value = std::getenv("EDEN_NX2_CNTFRQ");
            return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
        }();
        const u64 cntfrq = forced_cntfrq != 0 ? forced_cntfrq
                           : switch2_program  ? Common::WallClock::Switch2CNTFRQ
                                              : Common::WallClock::CNTFRQ;
        Common::g_wall_clock.SetGuestCNTFRQ(cntfrq);
        LOG_INFO(Core, "Guest counter frequency: {} Hz", cntfrq);

        InitializeKernel(system);

        // The user the frontend chose since the profiles were read is the open one.
        profile_manager.OpenCurrentUser();

        if (params.applet_type == Service::AM::AppletType::Application) {
            current_application_filepath = filepath;
        }

        const auto file = GetGameFileFromPath(virtual_filesystem, filepath);

        // The CPU backend of this session: InitializeInterfaces sets it for an application.
        Common::Nx2Direct::g_cpu_backend.store(Common::Nx2Direct::CpuBackend::Unknown);

        // Create the application process
        Loader::ResultStatus load_result{};
        std::vector<u8> control;
        auto process = Service::AM::CreateApplicationProcess(control, app_loader, load_result, system, file, params.program_id, params.program_index);
        if (load_result != Loader::ResultStatus::Success) {
            LOG_CRITICAL(Core, "Failed to load ROM (Error {})!", load_result);
            // Its destructor finalizes the KProcess through the kernel: free it before the kernel
            // shuts down, as a normal stop does.
            process.reset();
            ShutdownMainProcess();
            return SystemResultStatus(u32(SystemResultStatus::ErrorLoader) + u32(load_result));
        }

        if (!app_loader) {
            LOG_CRITICAL(Core, "Failed to obtain loader for {}!", filepath);
            // The kernel is already initialized. Left running, it is destroyed with the System
            // after main() returns, when device memory is already gone, and exit crashes.
            process.reset();
            ShutdownMainProcess();
            return SystemResultStatus::ErrorGetLoader;
        }

        // A boot program that is not an application (QLaunch or another applet started from the
        // firmware) chooses no application backend: an unprotected session, decided before the
        // GPU exists. If it is the emulator process's first session, direct guest memory stays
        // off (legacy buffers) until a restart (VideoCommon::Nx2Direct decides once).
        if (Common::Nx2Direct::g_cpu_backend.load() == Common::Nx2Direct::CpuBackend::Unknown) {
            Common::Nx2Direct::g_cpu_backend.store(Common::Nx2Direct::CpuBackend::Unprotected);
            LOG_INFO(Core, "Boot program is not an application: no hypervisor CPU backend");
        }

        if (app_loader->ReadProgramId(params.program_id) != Loader::ResultStatus::Success) {
            LOG_ERROR(Core, "Failed to find program id for ROM!");
        }

        std::string name = "Unknown program";
        if (const auto title_status = app_loader->ReadTitle(name);
            title_status == Loader::ResultStatus::ErrorNoControl) {
            // Loose dumps and NSOs carry no control data: nothing is wrong with the game.
            LOG_INFO(Core, "The game has no control data (title)");
        } else if (title_status != Loader::ResultStatus::Success) {
            LOG_ERROR(Core, "Failed to read title for ROM!");
        }

        LOG_INFO(Core, "Loading {} ({:016X}) ...", name, params.program_id);

        // Expose program id to dump sites and other global readers.
        Settings::SetCurrentProgramID(params.program_id);
        system.EnterClosedNetwork(params.program_id);
        // The GPU threads' hot waits, before the GPU is set up below. The frontend applied the
        // per-game config before Load (MainWindow::BootGame).
        VideoCommon::Nx2Perf::ResolveHotWaits(Settings::values.gpu_hot_waits.GetValue());
#ifdef __APPLE__
        // KosmicKrisp keeps its PSO archives per namespace: each game loads and budgets only its
        // own. Set before the GPU (and the Vulkan device) is created below; overwritten when the
        // frontend loads another game in the same process.
        setenv("MESA_KK_PSO_NAMESPACE", fmt::format("{:016X}", params.program_id).c_str(), 1);
        // KosmicKrisp's record of the last commits, in case the graphics chip stands still. Not
        // over a value set by hand (empty: no record, and no watchdog that reads it).
        setenv("MESA_KK_RECORD",
               Common::FS::PathToUTF8String(
                   Common::FS::GetEdenPath(Common::FS::EdenPath::LogDir) / "gpu_record.bin")
                   .c_str(),
               0);
        // Low memory profile: KosmicKrisp compacts its PSO archives only when the game ends (no
        // replay, serializer or verification load while it runs: 0.2-0.5 GB). Not over a value
        // set by hand; taken back for a later Standard game in the same process.
        {
            static bool kk_compact_set = false;
            const char* const kk_compact = std::getenv("MESA_KK_COMPACT");
            if (Common::MemProfile::Get().low) {
                if (kk_compact == nullptr) {
                    setenv("MESA_KK_COMPACT", "exit", 1);
                    kk_compact_set = true;
                }
            } else if (kk_compact_set) {
                unsetenv("MESA_KK_COMPACT");
                kk_compact_set = false;
            }
        }
#endif

        // Track launch time for frontend launches
        LaunchTimestampCache::SaveLaunchTimestamp(params.program_id);

        // Make the process created be the application
        kernel.SetApplicationProcess(process->GetHandle());
        const u64 guest_id = process->GetProgramId();
        if (switch2_program && process->GetHandle()->IsSwitch2() && params.program_id != guest_id) {
            bool alias = FileSys::IsEditionPair(params.program_id, guest_id);
            if (app_loader->GetFileType() == Loader::FileType::NUP) {
                const auto& loader = static_cast<const Loader::AppLoader_NUP&>(*app_loader);
                alias = loader.HasEditionAlias() && loader.GetProgram()->program_id == guest_id;
            }
            if (alias) {
                edition = {params.program_id, guest_id};
                const auto save_dir = virtual_filesystem->OpenDirectory(
                    Common::FS::GetEdenPathString(Common::FS::EdenPath::SaveDir), FileSys::OpenMode::Read);
                save_program_id = FileSys::SaveDataFactory::ResolveSaveId(edition, save_dir);
            }
        }

        // The title's game files for the shader precache (its RomFS as the game opens it,
        // update and mods included), opened only if the precache is switched on.
        VideoCommon::ShaderPrecache::SetGameFiles(
            [this, process_id = process->GetProcessId()] {
                return OpenPrecacheGameFiles(process_id);
            });

        Tegra::TileOrder::Reset(); // (before the process runs)

        // Set up the rest of the system.
        SystemResultStatus init_result{SetupForApplicationProcess(system, emu_window)};
        if (init_result != SystemResultStatus::Success) {
            LOG_CRITICAL(Core, "Failed to initialize system (Error {})!", int(init_result));
            process.reset();
            ShutdownMainProcess();
            return init_result;
        }
        // Waiting for GPU before initializing CPU
        cpu_manager.Initialize();

        // Initialize cheat engine
        if (cheat_engine) {
            cheat_engine->Initialize();
        }

        // Register with applet manager
        // All threads are started, begin main process execution, now that we're in the clear
        applet_manager->CreateAndInsertByFrontendAppletParameters(std::move(process), params);

        if (Settings::values.gamecard_inserted) {
            if (Settings::values.gamecard_current_game) {
                fs_controller.SetGameCard(GetGameFileFromPath(virtual_filesystem, filepath));
            } else if (!Settings::values.gamecard_path.GetValue().empty()) {
                const auto& gamecard_path = Settings::values.gamecard_path.GetValue();
                fs_controller.SetGameCard(GetGameFileFromPath(virtual_filesystem, gamecard_path));
            }
        }

        perf_stats.emplace(params.program_id);
        // Reset counters and set time origin to current frame
        GetAndResetPerfStats();
        perf_stats->BeginSystemFrame();

        const FileSys::PatchManager pm(params.program_id, system.GetFileSystemController(), system.GetContentProvider());
        auto const metadata = pm.GetControlMetadata();
        std::string title_version = metadata.first != nullptr ? metadata.first->GetVersionString() : "";

        if (app_loader->ReadProgramId(program_id) != Loader::ResultStatus::Success) {
            LOG_ERROR(Core, "Failed to find program id for ROM");
        }

        GameSettings::LoadOverrides(program_id, gpu_core->Renderer());
        if (auto room_member = Network::GetRoomMember().lock()) {
            Network::GameInfo game_info;
            game_info.name = name;
            game_info.id = params.program_id;
            game_info.version = title_version;
            room_member->SendGameInfo(game_info);
        }
        return SystemResultStatus::Success;
    }

    /// The precache's view of a process's game files. `mods` changes when a mod folder of the
    /// title gains, loses or changes a file (path, size, write time) or an add-on is added,
    /// updated or switched off or on, so a mod swap of the same RomFS size builds again.
    VideoCommon::ShaderPrecache::GameFiles OpenPrecacheGameFiles(u64 process_id) {
        VideoCommon::ShaderPrecache::GameFiles files;
        std::shared_ptr<Service::FileSystem::SaveDataController> save_data;
        std::shared_ptr<Service::FileSystem::RomFsController> romfs;
        if (fs_controller.OpenProcess(&files.program_id, &save_data, &romfs, process_id)
                .IsError() ||
            !romfs) {
            return {};
        }
        files.romfs = romfs->OpenRomFSCurrentProcess();
        std::string identity;
        if (app_loader->GetFileType() == Loader::FileType::NUP) {
            const auto& nup = static_cast<const Loader::AppLoader_NUP&>(*app_loader);
            for (auto& [id, version, add_on] : nup.GetSeparateAddOns()) {
                identity += fmt::format("add-on:{:016x}:{}:{};", id, version, add_on->GetSize());
                files.add_ons.emplace_back(id, std::move(add_on));
            }
        }
        const auto add_dir = [&identity](auto&& self, const FileSys::VirtualDir& dir,
                                         const std::string& prefix) -> void {
            if (!dir) {
                return;
            }
            for (const auto& file : dir->GetFiles()) {
                std::error_code ec;
                const auto written = std::filesystem::last_write_time(
                    std::filesystem::path{file->GetFullPath()}, ec);
                fmt::format_to(std::back_inserter(identity), "{}{}:{}:{};", prefix,
                               file->GetName(), file->GetSize(),
                               ec ? 0 : written.time_since_epoch().count());
            }
            for (const auto& sub : dir->GetSubdirectories()) {
                self(self, sub, prefix + sub->GetName() + '/');
            }
        };
        const u64 mod_id = edition.host && files.program_id == edition.executable
                               ? FileSys::GetProgramFromPatchId(edition.host) : files.program_id;
        files.program_id = kernel.System().GetShaderRecordId(files.program_id);
        add_dir(add_dir, fs_controller.GetModificationLoadRoot(mod_id), "load/");
        add_dir(add_dir, fs_controller.GetSDMCModificationLoadRoot(mod_id), "sdmc/");
        if (const auto it = Settings::values.disabled_addons.find(mod_id);
            it != Settings::values.disabled_addons.end()) {
            for (const auto& name : it->second) {
                identity += "off:" + name + ';';
            }
        }
        files.mods = Common::CityHash64(identity.data(), identity.size());
        return files;
    }

    void ShutdownMainProcess() {
        if (Common::HostFault::Standstill()) {
            // The graphics chip finishes nothing any more: joining the GPU's threads or tearing
            // the device down could wait for ever. The guest and its sound stop, all else stays
            // as it is until the process ends (the frontend's quit).
            LOG_CRITICAL(Core, "Not shut down: the graphics chip stands still");
            SetShuttingDown(true);
            Pause();
            return;
        }
        // A stop just as the guest started (a stop during loading ends the load and releases the
        // cores): AM's start runs on a guest core and holds the applet manager's lock while it
        // sets up its window system. Ended there, the lock stays held and the window system
        // dangles. Its start takes milliseconds; it gets up to 5 s.
        if (cpu_manager.GuestReleased()) {
            int waited = 0;
            for (; waited < 500 && !applet_manager->Started(); ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds{10});
            }
            if (waited != 0) {
                LOG_INFO(Core, "Shutdown waited {} ms for AM's start", waited * 10);
            }
        }
        SetShuttingDown(true);
        VideoCommon::ShaderPrecache::SetGameFiles({});
        Common::ADPF::Shutdown();

        // Reset per-game flags
        Settings::values.use_squashed_iterated_blend = false;

        // The cheat VM runs on the timer thread, which keeps running through the teardown, and
        // reads keys through the service manager and memory through the process, both freed
        // below.
        cheat_engine.reset();

        is_powered_on = false;
        exit_locked = false;
        exit_requested = false;
        if (gpu_core)
            gpu_core->NotifyShutdown();

        stop_event.request_stop();
        core_timing.SyncPause(false);
        Network::CancelPendingSocketOperations();
        kernel.SuspendEmulation(true);
        kernel.CloseServices();
        applet_manager->StopLoop(); // Before the wait: AM's own thread is one of them.
        if (cpu_manager.GuestReleased()) {
            kernel.WaitGuestServiceExits();
        }
        kernel.ShutdownCores();
        // Join the guest core threads: ShutdownCores only makes each core's shutdown thread
        // runnable, and service processes (psc, glue, sm, ... on RunOnGuestCoreProcess) are not
        // in the process list it terminates, so a service startup could still run on a core.
        // Each core thread returns once its shutdown thread ran; a thread still waiting at the
        // GPU start barrier ends on the stop request. Joined while every subsystem still exists,
        // so whatever a core waits for (the GPU, audio, fs) can still answer.
        cpu_manager.Shutdown();
        // And the host service startups (audio, FS, ldn, nvservices, bsdsocket, vi): each
        // returns now that its loop stopped or its server is refused, or parks if it waits for a
        // service that will never register.
        kernel.WaitHostServiceStartups();
        // And the exit worker: a finished thread's last Close (KThread::FinishTermination) may
        // still run. A task that has not finished within 30 s ends the process (CRITICAL log).
        kernel.DrainExitWorker();
        services.reset();
        // Free the servers CloseServices stopped. Not earlier: until the guest core threads were
        // joined and the host startups ended, a service startup (glue's time manager reaching
        // psc's time:m) could still call into them. Not later: their handlers' destructors use sm (NFC's unmount
        // flush reads time:u) and the subsystems reset below (audio, GPU, host1x, fs).
        kernel.DestroyServices();
        closed_network_host.reset();
        Network::ClosedNetwork::Leave();
        // AM's loop objects are torn down here, with the cores joined and the servers freed (a
        // stop can end AM's thread before it unwinds), and an application AM never took is
        // dropped while its kernel exists. A guest thread the shutdown ended inside
        // AppletManager::SetWindowSystem anyway (AM's start took over 5 s) left the lock held or
        // its start half made: nothing of this system is used again. The manager is replaced (the frontend's calls into it must
        // not block on the dead lock; the old one is leaked). Nothing refuses a further boot: the log only asks for a restart.
        if (!applet_manager->EndSession()) {
            LOG_CRITICAL(Core, "AM was ended during its start: the emulator must be restarted "
                               "before another game");
            (void)applet_manager.release();
            applet_manager = std::make_unique<Service::AM::AppletManager>(kernel.System());
        }
        service_manager.reset();
        // Service and applet teardown may have queued exit tasks of their own.
        kernel.DrainExitWorker();
        fs_controller.Reset();
        core_timing.ClearPendingEvents();
        app_loader.reset();
        edition = {};
        save_program_id = 0;
        audio_core.reset();
        gpu_core.reset();
        Tegra::TileOrder::Report();
        host1x_core.reset();
        perf_stats.reset();
        debugger.reset();
        {
            // The general channel's event is a kernel object made on first use. Left for ~Impl,
            // it closed at exit on a kernel already shut down. Its queued data stays for the
            // next kernel, which remakes the event.
            std::scoped_lock lk{general_channel_mutex};
            general_channel_event.reset();
            general_channel_context.reset();
        }
        kernel.Shutdown();
        stop_event = {};
        Network::RestartSocketOperations();

        if (auto room_member = Network::GetRoomMember().lock()) {
            Network::GameInfo game_info{};
            room_member->SendGameInfo(game_info);
        }

        // Reset all glue registrations
        arp_manager.ResetAll();

        LOG_DEBUG(Core, "Shutdown OK");
    }

    bool IsShuttingDown() const {
        return is_shutting_down;
    }

    void SetShuttingDown(bool shutting_down) {
        is_shutting_down = shutting_down;
    }

    Loader::ResultStatus GetGameName(std::string& out) const {
        return app_loader ? app_loader->ReadTitle(out) : Loader::ResultStatus::ErrorNotInitialized;
    }

    PerfStatsResults GetAndResetPerfStats() {
        if (!perf_stats) {
            return {};
        }
        return perf_stats->GetAndResetStats(core_timing.GetGlobalTimeUs());
    }

    Timing::CoreTiming core_timing;
    Kernel::KernelCore kernel;
    /// RealVfsFilesystem instance
    FileSys::VirtualFilesystem virtual_filesystem;
    Service::FileSystem::FileSystemController fs_controller;
    Core::HID::HIDCore hid_core;
    CpuManager cpu_manager;
    Reporter reporter;
    /// Applets
    std::unique_ptr<Service::AM::AppletManager> applet_manager;
    Service::AM::Frontend::FrontendAppletHolder frontend_applets;
    /// APM (Performance) services
    Service::APM::Controller apm_controller{core_timing};
    /// Service State
    Service::Glue::ARPManager arp_manager;
    Service::Account::ProfileManager profile_manager;
    /// Network instance
    Network::NetworkInstance network_instance;
    Core::SpeedLimiter speed_limiter;
    ExecuteProgramCallback execute_program_callback;
    ExitCallback exit_callback;
    GuestErrorCallback guest_error_callback;
    ApplicationChangedCallback application_changed_callback;

    std::optional<Network::ClosedNetwork::Host> closed_network_host;
    std::optional<Service::Services> services;
    std::optional<Core::Debugger> debugger;
    std::optional<Service::KernelHelpers::ServiceContext> general_channel_context;
    std::optional<Service::Event> general_channel_event;
    std::optional<Core::PerfStats> perf_stats;
    std::optional<Tegra::Host1x::Host1x> host1x_core;
    std::optional<Core::DeviceMemory> device_memory;
    std::optional<AudioCore::AudioCore> audio_core;
    std::optional<Memory::CheatEngine> cheat_engine;
    std::optional<Tools::Freezer> memory_freezer;
    std::optional<Tools::RenderdocAPI> renderdoc_api;
    std::optional<Tegra::GPU> gpu_core;

    std::array<Core::GPUDirtyMemoryManager, Core::Hardware::NUM_CPU_CORES> gpu_dirty_memory_managers;
    std::vector<std::vector<u8>> user_channel;
    std::vector<std::vector<u8>> general_channel;

    std::array<u64, Core::Hardware::NUM_CPU_CORES> dynarmic_ticks{};
    std::array<u8, 0x20> build_id{};

    std::string current_application_filepath;

    /// Service manager
    std::shared_ptr<Service::SM::ServiceManager> service_manager;
    /// ContentProviderUnion instance
    std::unique_ptr<FileSys::ContentProviderUnion> content_provider;
    /// AppLoader used to load the current executing application
    std::unique_ptr<Loader::AppLoader> app_loader;
    FileSys::EditionIdentity edition;
    u64 save_program_id{};
    std::stop_source stop_event;

    mutable std::mutex suspend_guard;
    std::mutex general_channel_mutex;
    std::atomic_bool is_paused{};
    /// ApplySettings came before the time services were up: RefreshTime runs again once they are.
    std::atomic_bool time_refresh_pending{};
    std::mutex time_refresh_mutex;
    std::atomic_bool is_shutting_down{};
    std::atomic_bool is_powered_on{};
    bool is_multicore : 1 = false;
    bool extended_memory_layout : 1 = false;
    bool exit_locked : 1 = false;
    bool exit_requested : 1 = false;
    bool nvdec_active : 1 = false;

    void EnsureGeneralChannelInitialized(System& system) {
        if (!general_channel_event) {
            general_channel_context.emplace(system, "GeneralChannel");
            general_channel_event.emplace(*general_channel_context);
            if (!general_channel.empty()) {
                general_channel_event->Signal(kernel);
            }
        }
    }
};

System::System() : impl{std::make_unique<Impl>(*this)} {}

System::~System() {
    // Its thread registers with the kernel as it starts, and the kernel goes before it.
    impl->core_timing.Reset();
}

CpuManager& System::GetCpuManager() {
    return impl->cpu_manager;
}

const CpuManager& System::GetCpuManager() const {
    return impl->cpu_manager;
}

void System::Initialize() {
    impl->Initialize(*this);
}

void System::Run() {
    impl->Run();
}

void System::Pause() {
    impl->Pause();
}

bool System::IsPaused() const {
    return impl->IsPaused();
}

void System::ShutdownMainProcess() {
    impl->ShutdownMainProcess();
}

bool System::IsShuttingDown() const {
    return impl->IsShuttingDown();
}

void System::SetShuttingDown(bool shutting_down) {
    impl->SetShuttingDown(shutting_down);
}

void System::DetachDebugger() {
    if (impl->debugger) {
        impl->debugger->NotifyShutdown();
    }
}

std::unique_lock<std::mutex> System::StallApplication() {
    return impl->StallApplication();
}

void System::UnstallApplication() {
    impl->UnstallApplication();
}

void System::SetNVDECActive(bool is_nvdec_active) {
    impl->SetNVDECActive(is_nvdec_active);
}

bool System::GetNVDECActive() {
    return impl->GetNVDECActive();
}

void System::InitializeDebugger() {
    impl->InitializeDebugger(*this, Settings::values.gdbstub_port.GetValue());
}

SystemResultStatus System::Load(Frontend::EmuWindow& emu_window, const std::string& filepath,
                                Service::AM::FrontendAppletParameters& params) {
    return impl->Load(*this, emu_window, filepath, params);
}

bool System::IsPoweredOn() const {
    return impl->is_powered_on.load(std::memory_order::relaxed);
}

void System::PrepareReschedule(const u32 core_index) {
    impl->kernel.PrepareReschedule(core_index);
}

size_t System::GetCurrentHostThreadID() const {
    return impl->kernel.GetCurrentHostThreadID();
}

std::span<GPUDirtyMemoryManager> System::GetGPUDirtyMemoryManager() {
    return impl->gpu_dirty_memory_managers;
}

void System::GatherGPUDirtyMemory(std::function<void(PAddr, size_t)>& callback) {
    for (auto& manager : impl->gpu_dirty_memory_managers) {
        manager.Gather(callback);
    }
}

PerfStatsResults System::GetAndResetPerfStats() {
    return impl->GetAndResetPerfStats();
}

Kernel::PhysicalCore& System::CurrentPhysicalCore() {
    return impl->kernel.CurrentPhysicalCore();
}

const Kernel::PhysicalCore& System::CurrentPhysicalCore() const {
    return impl->kernel.CurrentPhysicalCore();
}

/// Gets the global scheduler
Kernel::GlobalSchedulerContext& System::GlobalSchedulerContext() {
    return impl->kernel.GlobalSchedulerContext();
}

/// Gets the global scheduler
const Kernel::GlobalSchedulerContext& System::GlobalSchedulerContext() const {
    return impl->kernel.GlobalSchedulerContext();
}

Kernel::KProcess* System::ApplicationProcess() {
    return impl->kernel.ApplicationProcess();
}

Core::DeviceMemory& System::DeviceMemory() {
    return *impl->device_memory;
}

const Core::DeviceMemory& System::DeviceMemory() const {
    return *impl->device_memory;
}

const Kernel::KProcess* System::ApplicationProcess() const {
    return impl->kernel.ApplicationProcess();
}

Memory::Memory& System::ApplicationMemory() {
    return impl->kernel.ApplicationProcess()->GetMemory();
}

const Core::Memory::Memory& System::ApplicationMemory() const {
    return impl->kernel.ApplicationProcess()->GetMemory();
}

Tegra::GPU& System::GPU() {
    return *impl->gpu_core;
}

const Tegra::GPU& System::GPU() const {
    return *impl->gpu_core;
}

Tegra::Host1x::Host1x& System::Host1x() {
    return *impl->host1x_core;
}

const Tegra::Host1x::Host1x& System::Host1x() const {
    return *impl->host1x_core;
}

VideoCore::RendererBase& System::Renderer() {
    return impl->gpu_core->Renderer();
}

const VideoCore::RendererBase& System::Renderer() const {
    return impl->gpu_core->Renderer();
}

Kernel::KernelCore& System::Kernel() {
    return impl->kernel;
}

const Kernel::KernelCore& System::Kernel() const {
    return impl->kernel;
}

HID::HIDCore& System::HIDCore() {
    return impl->hid_core;
}

const HID::HIDCore& System::HIDCore() const {
    return impl->hid_core;
}

AudioCore::AudioCore& System::AudioCore() {
    return *impl->audio_core;
}

const AudioCore::AudioCore& System::AudioCore() const {
    return *impl->audio_core;
}

Timing::CoreTiming& System::CoreTiming() {
    return impl->core_timing;
}

const Timing::CoreTiming& System::CoreTiming() const {
    return impl->core_timing;
}

Core::PerfStats& System::GetPerfStats() {
    return *impl->perf_stats;
}

const Core::PerfStats& System::GetPerfStats() const {
    return *impl->perf_stats;
}

Core::SpeedLimiter& System::SpeedLimiter() {
    return impl->speed_limiter;
}

const Core::SpeedLimiter& System::SpeedLimiter() const {
    return impl->speed_limiter;
}

u64 System::GetApplicationProcessProgramID() const {
    const auto* const process = impl->kernel.ApplicationProcess();
    return process != nullptr ? process->GetProgramId() : 0;
}

FileSys::EditionIdentity System::GetEditionIdentity() const {
    return impl->edition;
}

u64 System::GetSaveProgramId(u64 program_id) const {
    if (impl->edition.host && impl->edition.HostId(program_id) == impl->edition.host) {
        return impl->save_program_id;
    }
    return program_id;
}

u64 System::GetHostProgramId() const {
    return impl->edition.HostId(GetApplicationProcessProgramID());
}

u64 System::GetShaderRecordId(u64 program_id) const {
    return impl->edition.Resolve(program_id, [](u64 id) {
        const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir) /
                         fmt::format("{:016x}", id);
        // KK uses light tables. Only the matching direct-memory variant can seed its file;
        // an unrelated pipeline binary or another mode's records must not hide this one.
        const auto stem = VideoCommon::Nx2Direct::Enabled() ? "vulkan_direct" : "vulkan";
        std::error_code ec;
        auto path = dir / fmt::format("{}_lt.bin", stem);
        if (!std::filesystem::exists(path, ec)) {
            path = dir / fmt::format("{}.bin", stem);
        }
        return std::filesystem::file_size(path, ec) > 0 && !ec;
    });
}

u64 System::GetProgramIdForProcessId(u64 process_id) const {
    auto process = impl->kernel.GetProcessByProcessId(process_id);
    return process.IsNull() ? 0 : process->GetProgramId();
}

u64 System::ResolveCallerProgramId(u64 process_id) const {
    if (const auto program_id = this->GetProgramIdForProcessId(process_id); program_id != 0) {
        return program_id;
    }

    const auto fallback = this->GetApplicationProcessProgramID();
    LOG_WARNING(Core,
                "Could not resolve caller process_id={}, falling back to application {:016X}",
                process_id, fallback);
    return fallback;
}

Loader::ResultStatus System::GetGameName(std::string& out) const {
    return impl->GetGameName(out);
}

Loader::AppLoader& System::GetAppLoader() {
    return *impl->app_loader;
}

const Loader::AppLoader& System::GetAppLoader() const {
    return *impl->app_loader;
}

void System::SetFilesystem(FileSys::VirtualFilesystem vfs) {
    impl->virtual_filesystem = std::move(vfs);
}

FileSys::VirtualFilesystem System::GetFilesystem() const {
    return impl->virtual_filesystem;
}

void System::RegisterCheatList(const std::vector<Memory::CheatEntry>& list,
                               const std::array<u8, 32>& build_id, u64 main_region_begin,
                               u64 main_region_size) {
    impl->cheat_engine.emplace(*this, list, build_id);
    impl->cheat_engine->SetMainMemoryParameters(main_region_begin, main_region_size);
}

void System::SetFrontendAppletSet(Service::AM::Frontend::FrontendAppletSet&& set) {
    impl->frontend_applets.SetFrontendAppletSet(std::move(set));
}

Service::AM::Frontend::FrontendAppletHolder& System::GetFrontendAppletHolder() {
    return impl->frontend_applets;
}

const Service::AM::Frontend::FrontendAppletHolder& System::GetFrontendAppletHolder() const {
    return impl->frontend_applets;
}

Service::AM::AppletManager& System::GetAppletManager() {
    return *impl->applet_manager;
}

void System::SetContentProvider(std::unique_ptr<FileSys::ContentProviderUnion> provider) {
    impl->content_provider = std::move(provider);
}

FileSys::ContentProvider& System::GetContentProvider() {
    return *impl->content_provider;
}

const FileSys::ContentProvider& System::GetContentProvider() const {
    return *impl->content_provider;
}

FileSys::ContentProviderUnion& System::GetContentProviderUnion() {
    return *impl->content_provider;
}

const FileSys::ContentProviderUnion& System::GetContentProviderUnion() const {
    return *impl->content_provider;
}

Service::FileSystem::FileSystemController& System::GetFileSystemController() {
    return impl->fs_controller;
}

const Service::FileSystem::FileSystemController& System::GetFileSystemController() const {
    return impl->fs_controller;
}

void System::RegisterContentProvider(FileSys::ContentProviderUnionSlot slot,
                                     FileSys::ContentProvider* provider) {
    impl->content_provider->SetSlot(slot, provider);
}

const Reporter& System::GetReporter() const {
    return impl->reporter;
}

Service::Glue::ARPManager& System::GetARPManager() {
    return impl->arp_manager;
}

const Service::Glue::ARPManager& System::GetARPManager() const {
    return impl->arp_manager;
}

Service::APM::Controller& System::GetAPMController() {
    return impl->apm_controller;
}

const Service::APM::Controller& System::GetAPMController() const {
    return impl->apm_controller;
}

Network::ClosedNetwork::Host* System::GetClosedNetworkHost() {
    return impl->closed_network_host ? &*impl->closed_network_host : nullptr;
}

void System::EnterClosedNetwork(u64 program_id) {
    // The servers first: whoever sees that the network is closed may ask for them. They stay until the services are gone,
    // for sockets that outlive their application.
    if (Network::ClosedNetwork::IsFor(program_id) && !impl->closed_network_host) {
        impl->closed_network_host.emplace();
    }
    Network::ClosedNetwork::Enter(program_id);
}

Service::Account::ProfileManager& System::GetProfileManager() {
    return impl->profile_manager;
}

const Service::Account::ProfileManager& System::GetProfileManager() const {
    return impl->profile_manager;
}

void System::SetExitLocked(bool locked) {
    impl->exit_locked = locked;
}

bool System::GetExitLocked() const {
    return impl->exit_locked;
}

void System::SetExitRequested(bool requested) {
    impl->exit_requested = requested;
}

bool System::GetExitRequested() const {
    return impl->exit_requested;
}

void System::SetApplicationProcessBuildID(const CurrentBuildProcessID& id) {
    impl->build_id = id;
}

const System::CurrentBuildProcessID& System::GetApplicationProcessBuildID() const {
    return impl->build_id;
}

Service::SM::ServiceManager& System::ServiceManager() {
    return *impl->service_manager;
}

const Service::SM::ServiceManager& System::ServiceManager() const {
    return *impl->service_manager;
}

void System::RegisterCoreThread(std::size_t id) {
    impl->kernel.RegisterCoreThread(id);
}

void System::RegisterHostThread() {
    impl->kernel.RegisterHostThread();
}

bool System::IsMulticore() const {
    return impl->is_multicore;
}

bool System::DebuggerEnabled() const {
    return Settings::values.use_gdbstub.GetValue();
}

Core::Debugger& System::GetDebugger() {
    return *impl->debugger;
}

const Core::Debugger& System::GetDebugger() const {
    return *impl->debugger;
}

Tools::RenderdocAPI& System::GetRenderdocAPI() {
    return *impl->renderdoc_api;
}

void System::RunServer(std::unique_ptr<Service::ServerManager>&& server_manager) {
    return impl->kernel.RunServer(std::move(server_manager));
}

void System::RegisterExecuteProgramCallback(ExecuteProgramCallback&& callback) {
    impl->execute_program_callback = std::move(callback);
}

void System::ExecuteProgram(std::size_t program_index) {
    if (impl->execute_program_callback) {
        impl->execute_program_callback(program_index);
    } else {
        LOG_CRITICAL(Core, "execute_program_callback must be initialized by the frontend");
    }
}

const std::string& System::GetCurrentApplicationFilePath() const {
    return impl->current_application_filepath;
}

/// @brief Gets a reference to the user channel stack.
/// It is used to transfer data between programs.
std::vector<std::vector<u8>>& System::GetUserChannel() {
    return impl->user_channel;
}

std::vector<std::vector<u8>>& System::GetGeneralChannel() {
    return impl->general_channel;
}

void System::PushGeneralChannelData(std::vector<u8>&& data) {
    std::scoped_lock lk{impl->general_channel_mutex};
    impl->EnsureGeneralChannelInitialized(*this);
    const bool was_empty = impl->general_channel.empty();
    impl->general_channel.push_back(std::move(data));
    if (was_empty) {
        impl->general_channel_event->Signal(impl->kernel);
    }
}

bool System::TryPopGeneralChannel(std::vector<u8>& out_data) {
    std::scoped_lock lk{impl->general_channel_mutex};
    if (impl->general_channel.empty()) {
        return false;
    }
    impl->EnsureGeneralChannelInitialized(*this);
    out_data = std::move(impl->general_channel.back());
    impl->general_channel.pop_back();
    if (impl->general_channel.empty()) {
        impl->general_channel_event->Clear(impl->kernel);
    }
    return true;
}

Service::Event& System::GetGeneralChannelEvent() {
    std::scoped_lock lk{impl->general_channel_mutex};
    impl->EnsureGeneralChannelInitialized(*this);
    return *impl->general_channel_event;
}

void System::RegisterExitCallback(ExitCallback&& callback) {
    impl->exit_callback = std::move(callback);
}

void System::Exit() {
    if (impl->exit_callback) {
        impl->exit_callback();
    } else {
        LOG_CRITICAL(Core, "exit_callback must be initialized by the frontend");
    }
}

void System::RegisterGuestErrorCallback(GuestErrorCallback&& callback) {
    impl->guest_error_callback = std::move(callback);
}

void System::NotifyGuestError(std::string message) {
    if (impl->guest_error_callback) {
        impl->guest_error_callback(std::move(message));
    }
}

void System::RegisterApplicationChangedCallback(ApplicationChangedCallback&& callback) {
    impl->application_changed_callback = std::move(callback);
}

void System::NotifyApplicationChanged(u64 program_id) {
    //LOG_DEBUG(Core, "Running application changed to {:016X}", program_id);

    if (impl->application_changed_callback) {
        impl->application_changed_callback(program_id);
    }
}

void System::ReplayTimeSettings() {
    if (impl->time_refresh_pending.exchange(false)) {
        impl->RefreshTime(*this);
    }
}

void System::ApplySettings() {
    impl->RefreshTime(*this);

    if (IsPoweredOn()) {
        Renderer().RefreshBaseSettings();
        // Frontends switch docked/handheld through the settings; let the running game know.
        GetAppletManager().OperationModeChanged();
    }
}

} // namespace Core
