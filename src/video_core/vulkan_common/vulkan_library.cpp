// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

#include <fmt/format.h>

#include "common/dynamic_library.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/nx2_dep_edges.h"
#include "video_core/vulkan_common/vulkan_library.h"

namespace Vulkan {

namespace {
// The startup check's child process has no log: it also prints the driver lines to stderr, and
// the parent writes them to its log.
bool driver_report_to_stderr = false;

void DriverNote(Common::Log::Level level, const std::string& text) {
    Common::Log::FmtLogMessage(Common::Log::Class::Render_Vulkan, level, __FILE__, __LINE__,
                               "Driver", "{}", text);
    if (driver_report_to_stderr) {
        std::fprintf(stderr, "%s\n", text.c_str());
    }
}

[[noreturn]] void RefuseDriver(const std::string& reason) {
    DriverNote(Common::Log::Level::Critical, reason);
    throw std::runtime_error(reason);
}
} // Anonymous namespace

#ifdef __APPLE__
namespace {
// Metal compiles pipelines through one connection to the system compiler service, serially by
// default. MTLDevice is a per-process singleton, so setting shouldMaximizeConcurrentCompilation
// here also applies to the device KosmicKrisp opens later.
void MaximizeMetalConcurrentCompilation() {
    void* metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
    if (metal == nullptr) {
        return;
    }
    using CreateDevice = void* (*)();
    using RegisterSel = void* (*)(const char*);
    using SetBool = void (*)(void*, void*, bool);
    using GetBool = bool (*)(void*, void*);
    auto create = reinterpret_cast<CreateDevice>(dlsym(metal, "MTLCreateSystemDefaultDevice"));
    auto sel = reinterpret_cast<RegisterSel>(dlsym(RTLD_DEFAULT, "sel_registerName"));
    void* msg_send = dlsym(RTLD_DEFAULT, "objc_msgSend");
    if (create == nullptr || sel == nullptr || msg_send == nullptr) {
        return;
    }
    void* device = create();
    if (device == nullptr) {
        return;
    }
    reinterpret_cast<SetBool>(msg_send)(device, sel("setShouldMaximizeConcurrentCompilation:"),
                                        true);
    const bool enabled = reinterpret_cast<GetBool>(msg_send)(
        device, sel("shouldMaximizeConcurrentCompilation"));
    LOG_INFO(Render_Vulkan, "Metal concurrent pipeline compilation: {}", enabled ? "on" : "off");
}
enum class DriverSource { Bundled, Named, None };

// KosmicKrisp, as MacGlantine bundles it (Contents/Resources/vulkan/icd.d), is the only graphics
// driver: the bundled loader loads exactly that ICD, whatever the loader's driver variables say and
// whatever other ICDs are installed. A development bundle without it may name the ICD itself
// (VK_DRIVER_FILES) and the loader (LIBVULKAN_PATH). The loader's default search paths (Homebrew,
// /usr/local/share/vulkan, ~/.config/vulkan) are never used: without a named driver nothing loads.
DriverSource SelectDriver() {
    const auto icd = Common::FS::GetBundleDirectory() /
                     "Contents/Resources/vulkan/icd.d/kosmickrisp_icd.json";
    std::error_code ec;
    for (const char* name : {"VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT",
                             "VK_LOADER_DRIVERS_DISABLE"}) {
        unsetenv(name);
    }
    // No implicit layers from system folders (Homebrew, /usr/local/share/vulkan,
    // ~/.config/vulkan) either, unless the user asked for something else.
    setenv("VK_LOADER_LAYERS_DISABLE", "~implicit~", 0);
    if (std::filesystem::is_regular_file(icd, ec)) {
        setenv("VK_DRIVER_FILES", icd.c_str(), 1);
        DriverNote(Common::Log::Level::Info, fmt::format("Vulkan driver: bundled {}", icd.string()));
        return DriverSource::Bundled;
    }
    const char* const named = std::getenv("VK_DRIVER_FILES");
    if (named == nullptr || named[0] == '\0') {
        DriverNote(Common::Log::Level::Critical,
                   fmt::format("No bundled KosmicKrisp driver at {} and none named in "
                               "VK_DRIVER_FILES",
                               icd.string()));
        return DriverSource::None;
    }
    // Exactly one ICD manifest, as an absolute path: the loader also takes lists and directories,
    // and a relative path would mean another file once the GUI changed its working directory.
    const std::filesystem::path named_path{named};
    if (!named_path.is_absolute() || named_path.extension() != ".json" ||
        !std::filesystem::is_regular_file(named_path, ec)) {
        DriverNote(Common::Log::Level::Critical,
                   fmt::format("VK_DRIVER_FILES={} is not one absolute path to an ICD manifest",
                               named));
        return DriverSource::None;
    }
    DriverNote(Common::Log::Level::Warning,
               fmt::format("No bundled KosmicKrisp driver at {}; VK_DRIVER_FILES={}", icd.string(),
                           named));
    return DriverSource::Named;
}
} // Anonymous namespace
#endif

void ReportDriverToStderr() {
    driver_report_to_stderr = true;
}

VkPhysicalDevice SelectPhysicalDevice(const vk::Instance& instance,
                                      const vk::InstanceDispatch& dld) {
    // There is no device choice: the loader only sees the one driver, with its one device.
    const std::vector<VkPhysicalDevice> devices = instance.EnumeratePhysicalDevices();
    if (devices.empty()) {
        RefuseDriver("The graphics driver reports no device");
    }
    const vk::PhysicalDevice physical_device(devices.front(), dld);
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &driver;
    physical_device.GetProperties2(properties);
    const std::string description = fmt::format("{} {} ({})", driver.driverName,
                                                driver.driverInfo, properties.properties.deviceName);
#ifdef __APPLE__
    // Whoever swaps the bundle's driver gets what they swapped in; it is only named here.
    if (driver.driverID != VK_DRIVER_ID_MESA_KOSMICKRISP) {
        DriverNote(Common::Log::Level::Warning,
                   fmt::format("Graphics driver {} is not KosmicKrisp", description));
        return devices.front();
    }
#endif
    DriverNote(Common::Log::Level::Info, fmt::format("Graphics driver {}", description));
    return devices.front();
}

std::shared_ptr<Common::DynamicLibrary> OpenLibrary(
    [[maybe_unused]] Core::Frontend::GraphicsContext* context) {
    LOG_DEBUG(Render_Vulkan, "Looking for a Vulkan library");
#if defined(__ANDROID__) && defined(ARCHITECTURE_arm64)
    // Android manages its Vulkan driver from the frontend.
    return context->GetDriverLibrary();
#else
    auto library = std::make_shared<Common::DynamicLibrary>();
#ifdef __APPLE__
    MaximizeMetalConcurrentCompilation();
    // KosmicKrisp's MESA_KK_DEP_FENCES follows EDEN_NX2_DEP_EDGES unless it is set by hand (an
    // empty value counts as unset), so the two sides name the same dependency mode (off also turns
    // off the driver's command buffer drain). Before the loader opens the driver, which reads it
    // at device creation.
    if (const char* const kk_dep = std::getenv("MESA_KK_DEP_FENCES");
        kk_dep == nullptr || kk_dep[0] == '\0') {
        static constexpr const char* dep_modes[] = {"off", "safe", "full"};
        setenv("MESA_KK_DEP_FENCES", dep_modes[VideoCommon::DepCensus::EdgeLevel() % 3], 1);
    }
    // MESA_KK_GS_FOLD likewise from the fold_geometry setting of this game, always 0 or 1:
    // BufferCacheRuntime orders the draws the driver folds and reads the same variable.
    static const bool fold_by_hand = [] {
        const char* const kk_fold = std::getenv("MESA_KK_GS_FOLD");
        return kk_fold != nullptr && kk_fold[0] != '\0';
    }();
    if (!fold_by_hand) {
        setenv("MESA_KK_GS_FOLD", Settings::values.fold_geometry.GetValue() ? "1" : "0", 1);
    }
    DriverNote(Common::Log::Level::Info,
               fmt::format("Geometry programs in the vertex stage: MESA_KK_GS_FOLD={} ({})",
                           std::getenv("MESA_KK_GS_FOLD"),
                           fold_by_hand ? "set by hand" : "fold_geometry setting"));
    // The driver's caches (its shader disk caches and Metal pipeline archives) live with the
    // app's other caches unless a folder is named by hand. The driver makes only the last folder
    // of the path itself.
    if (const char* const named = std::getenv("MESA_SHADER_CACHE_DIR");
        named == nullptr || named[0] == '\0') {
        const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "mesa";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        setenv("MESA_SHADER_CACHE_DIR", dir.c_str(), 1);
    }
    const DriverSource driver = SelectDriver();
    if (driver == DriverSource::None) {
        return library; // Not opened: CreateInstance fails and the frontend reports it.
    }
    // The bundled loader; a development bundle may name another Vulkan loader. Never a driver
    // library directly (libMoltenVK used to be loadable that way).
    std::string loader =
        (Common::FS::GetBundleDirectory() / "Contents/Frameworks/libvulkan.1.dylib").string();
    if (const char* const named = std::getenv("LIBVULKAN_PATH");
        driver == DriverSource::Named && named != nullptr && named[0] != '\0') {
        const std::filesystem::path named_path{named};
        if (!named_path.is_absolute() || named_path.filename() != "libvulkan.1.dylib") {
            DriverNote(Common::Log::Level::Critical,
                       fmt::format("LIBVULKAN_PATH={} is not an absolute path to a Vulkan loader "
                                   "(libvulkan.1.dylib)",
                                   named));
            return library;
        }
        loader = named;
    }
    if (library->Open(loader.c_str())) {
        DriverNote(Common::Log::Level::Info, fmt::format("Vulkan loader: {}", loader));
    } else {
        DriverNote(Common::Log::Level::Critical,
                   fmt::format("Vulkan loader {} could not be opened", loader));
    }
#else
    std::string filename = Common::DynamicLibrary::GetVersionedFilename("vulkan", 1);
    LOG_DEBUG(Render_Vulkan, "Trying Vulkan library: {}", filename);
    if (!library->Open(filename.c_str())) {
        // Android devices may not have libvulkan.so.1, only libvulkan.so.
        filename = Common::DynamicLibrary::GetVersionedFilename("vulkan");
        LOG_DEBUG(Render_Vulkan, "Trying Vulkan library (second attempt): {}", filename);
        void(library->Open(filename.c_str()));
    }
#endif
    return library;
#endif
}

} // namespace Vulkan
