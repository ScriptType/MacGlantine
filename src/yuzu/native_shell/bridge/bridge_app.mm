// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// App lifecycle, commands, About data and the C++ -> Swift notifications.

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <pwd.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nx2_host_fault.h"
#include "common/nx2_switches.h"
#include "common/scm_rev.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/bridge/eg_shell.h"
#include "yuzu/native_shell/native_shell.h"

namespace NativeShell {
namespace {

std::unique_ptr<Host> g_host;
int g_queue_depth = 0;
/// A task (TaskBegin .. TaskEnd) runs on the main thread and pumps events.
int g_task_depth = 0;
bool g_task_cancel = false;
/// Queued work that arrived while a task ran: it runs when the task has ended.
std::vector<std::function<void()>> g_deferred;

bool EnvIsOne(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}

/// Calls `notify` once per event-loop pass however often it is requested.
template <typename Fn>
void Coalesce(bool& pending, Fn notify) {
    if (pending) {
        return;
    }
    pending = true;
    Bridge::Soon([&pending, notify] {
        pending = false;
        notify();
    });
}

std::string Sysctl(const char* name) {
    size_t size = 0;
    if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) {
        return {};
    }
    std::string value(size, '\0');
    if (sysctlbyname(name, value.data(), &size, nullptr, 0) != 0) {
        return {};
    }
    value.resize(std::strlen(value.c_str()));
    return value;
}

std::string Short(std::string_view hash) {
    return std::string{hash.substr(0, 10)};
}

/// Test variants are packaged as "MacGlantine <Tag>.app"; the tag is the variant.
std::string Variant() {
    NSString* name = [[[NSBundle mainBundle] bundlePath] lastPathComponent];
    std::string bundle = name != nil ? std::string{[[name stringByDeletingPathExtension] UTF8String]}
                                     : std::string{};
    constexpr std::string_view prefix = "MacGlantine ";
    return bundle.starts_with(prefix) ? bundle.substr(prefix.size()) : std::string{};
}

nlohmann::json AboutInfo() {
    nlohmann::json info;
    info["name"] = "MacGlantine";
    info["variant"] = Variant();
    info["version"] = std::string{Common::g_build_version};
    info["build"] = Short(Common::g_scm_rev);
    info["build_full"] = std::string{Common::g_scm_rev};
    info["branch"] = std::string{Common::g_scm_branch};
    info["description"] = std::string{Common::g_scm_desc};
    info["build_date"] = std::string{Common::g_build_date};
    info["compiler"] = std::string{Common::g_compiler_id};

    // Driver provenance written by tools/macos/package.sh (absent in a build-tree app).
    std::string driver, driver_detail;
    NSString* resources = [[NSBundle mainBundle] resourcePath];
    if (resources != nil) {
        std::ifstream file{std::string{[resources UTF8String]} + "/kosmickrisp_BUILD_INFO.json"};
        const auto build_info = nlohmann::json::parse(file, nullptr, false);
        if (build_info.is_object()) {
            const auto field = [&](const char* key) {
                const auto it = build_info.find(key);
                return it != build_info.end() && it->is_string() ? it->get<std::string>()
                                                                 : std::string{};
            };
            driver = "KosmicKrisp " + Short(field("patched_head"));
            driver_detail = "Mesa " + Short(field("mesa_sha")) + ", patch queue " +
                            Short(field("queue_head"));
            const auto dirty = build_info.find("queue_dirty");
            if (dirty != build_info.end() && dirty->is_boolean() && dirty->get<bool>()) {
                driver_detail += " (modified)";
            }
        }
    }
    info["driver"] = driver;
    info["driver_detail"] = driver_detail;
    // A package carries the licence texts of everything in it (tools/macos/licenses.py).
    std::string licenses;
    if (resources != nil) {
        licenses = std::string{[resources UTF8String]} + "/Licenses";
        std::error_code ec;
        if (!std::filesystem::is_directory(licenses, ec)) {
            licenses.clear();
        }
    }
    info["licenses"] = licenses;
    info["source_url"] = GLANTINE_SOURCE_URL;
    info["renderer"] = g_host ? g_host->RendererName() : std::string{};

    const NSOperatingSystemVersion os = [[NSProcessInfo processInfo] operatingSystemVersion];
    std::string os_text = "macOS " + std::to_string(os.majorVersion) + "." +
                          std::to_string(os.minorVersion);
    if (os.patchVersion != 0) {
        os_text += "." + std::to_string(os.patchVersion);
    }
    if (const auto build = Sysctl("kern.osversion"); !build.empty()) {
        os_text += " (" + build + ")";
    }
    info["os"] = os_text;
    info["machine"] = Sysctl("machdep.cpu.brand_string");

    std::string text = "MacGlantine";
    if (const auto variant = info["variant"].get<std::string>(); !variant.empty()) {
        text += " " + variant;
    }
    text += "\nBuild: " + std::string{Common::g_scm_rev} + " (" + Common::g_scm_branch + ")";
    text += "\nVersion: " + std::string{Common::g_build_version};
    text += "\nBuilt: " + std::string{Common::g_build_date};
    text += "\nCompiler: " + std::string{Common::g_compiler_id};
    if (!driver.empty()) {
        text += "\nDriver: " + driver + " (" + driver_detail + ")";
    }
    if (const auto renderer = info["renderer"].get<std::string>(); !renderer.empty()) {
        text += "\nRenderer: " + renderer;
    }
    text += "\nSystem: " + os_text + ", " + info["machine"].get<std::string>();
    info["copy_text"] = text;
    return info;
}

namespace fs = std::filesystem;

/// Crash reports of the real user (HOME may point elsewhere in test runs).
std::vector<std::pair<fs::path, s64>> CrashReports(size_t limit) {
    const passwd* user = getpwuid(getuid());
    if (user == nullptr || user->pw_dir == nullptr) {
        return {};
    }
    std::vector<std::pair<fs::path, s64>> reports;
    std::error_code ec;
    const fs::path dir = fs::path{user->pw_dir} / "Library/Logs/DiagnosticReports";
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        const std::string name = entry.path().filename().string();
        const std::string ext = entry.path().extension().string();
        if (!name.starts_with("glantine-") || (ext != ".ips" && ext != ".crash")) {
            continue;
        }
        struct stat info {};
        if (stat(entry.path().c_str(), &info) != 0) {
            continue;
        }
        reports.emplace_back(entry.path(), static_cast<s64>(info.st_mtimespec.tv_sec));
    }
    std::sort(reports.begin(), reports.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (reports.size() > limit) {
        reports.resize(limit);
    }
    return reports;
}

/// Run markers (<data>/native_shell/run-<pid>): written at start, removed when the app quits
/// normally (aboutToQuit). A marker of a process that is gone means it did not quit normally.
/// "last_launch" holds when the previous run started, so a crash report written after it (a
/// crash while quitting, after the marker was removed) also counts.
struct PreviousRun {
    bool crashed{};
    std::string report;
};
PreviousRun g_previous_run;
fs::path g_run_marker;

void RecordLaunch() {
    std::error_code ec;
    const fs::path dir = Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "native_shell";
    fs::create_directories(dir, ec);
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    s64 last_launch = now;
    if (std::ifstream file{dir / "last_launch"}; file) {
        file >> last_launch;
    }
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with("run-")) {
            continue;
        }
        const pid_t pid = static_cast<pid_t>(std::atoi(name.c_str() + 4));
        // A relaunch starts this process while the previous one is still quitting.
        if (pid > 0 && pid != getpid() && kill(pid, 0) == 0) {
            continue;
        }
        g_previous_run.crashed = true;
        fs::remove(entry.path(), ec);
    }
    const auto reports = CrashReports(1);
    if (!reports.empty()) {
        g_previous_run.report = reports.front().first.string();
        if (reports.front().second > last_launch && last_launch != now) {
            g_previous_run.crashed = true;
        }
    }
    if (!g_previous_run.crashed) {
        g_previous_run.report.clear();
    }
    std::ofstream{dir / "last_launch"} << now << '\n';
    g_run_marker = dir / ("run-" + std::to_string(getpid()));
    std::ofstream{g_run_marker} << now << '\n';
    if (g_previous_run.crashed) {
        LOG_WARNING(Frontend, "native shell: the previous run did not quit normally (report: {})",
                    g_previous_run.report.empty() ? "none" : g_previous_run.report);
    }
}

/// The game view of the last hand-off (not retained; cleared when the game window hides).
NSView* g_game_view = nil;

/// The largest Metal layer under `view` (the game's; a host app may have small ones of its own).
void FindMetalLayer(NSView* view, CAMetalLayer** found, NSView** owner, int* count) {
    const auto consider = [&](CALayer* layer) {
        if (![layer isKindOfClass:CAMetalLayer.class]) {
            return;
        }
        ++*count;
        const auto area = [](CALayer* of) { return of.bounds.size.width * of.bounds.size.height; };
        if (*found == nil || area(layer) > area(*found)) {
            *found = static_cast<CAMetalLayer*>(layer);
            *owner = view;
        }
    };
    consider(view.layer);
    // (The view may have a container layer that holds the Metal layer.)
    for (CALayer* sub in view.layer.sublayers) {
        consider(sub);
    }
    for (NSView* child in view.subviews) {
        FindMetalLayer(child, found, owner, count);
    }
}

/// One line per session, shortly after the first frame: how the layer the game is presented in
/// is set up (after the driver made its swapchain on it). The same line whichever host app made the view,
/// so the two can be compared.
void LogGameLayer() {
    if (g_game_view == nil) {
        return;
    }
    NSView* owner = nil;
    CAMetalLayer* layer = nil;
    int count = 0;
    FindMetalLayer(g_game_view, &layer, &owner, &count);
    if (layer == nil) {
        LOG_WARNING(Frontend, "native shell: game layer: no CAMetalLayer under the game view");
        return;
    }
    const auto name = [](CGColorSpaceRef space) {
        NSString* text = space != nullptr ? CFBridgingRelease(CGColorSpaceCopyName(space)) : nil;
        return std::string{text != nil ? text.UTF8String : "none"};
    };
    NSWindow* window = owner.window;
    LOG_INFO(Frontend,
             "native shell: game layer: pixelFormat={} colorspace={} framebufferOnly={} "
             "presentsWithTransaction={} displaySync={} maxDrawables={} nextDrawableTimeout={} "
             "edr={} edrMetadata={} opaque={} contentsScale={} gravity={} drawable={}x{} "
             "bounds={}x{} needsDisplayOnBoundsChange={} autoresizing={} masksToBounds={} "
             "delegate={} | view: redrawPolicy={} placement={} opaque={} flipped={} "
             "wantsUpdateLayer={} viewLayer={} | window: colorspace={} scale={} screenHz={} "
             "occlusion={} metalLayers={}",
             static_cast<unsigned long>(layer.pixelFormat), name(layer.colorspace),
             layer.framebufferOnly, layer.presentsWithTransaction, layer.displaySyncEnabled,
             static_cast<unsigned long>(layer.maximumDrawableCount),
             layer.allowsNextDrawableTimeout, layer.wantsExtendedDynamicRangeContent,
             layer.EDRMetadata != nil, layer.opaque, layer.contentsScale,
             layer.contentsGravity.UTF8String, layer.drawableSize.width,
             layer.drawableSize.height, layer.bounds.size.width, layer.bounds.size.height,
             layer.needsDisplayOnBoundsChange, static_cast<unsigned>(layer.autoresizingMask),
             layer.masksToBounds, layer.delegate != nil,
             static_cast<long>(owner.layerContentsRedrawPolicy),
             static_cast<long>(owner.layerContentsPlacement), owner.opaque, owner.flipped,
             owner.wantsUpdateLayer, NSStringFromClass(owner.layer.class).UTF8String,
             name(window.colorSpace.CGColorSpace),
             window.backingScaleFactor,
             static_cast<long>(window.screen.maximumFramesPerSecond),
             static_cast<unsigned long>(window.occlusionState), count);
}

void RecordCleanExit() {
    std::error_code ec;
    if (!g_run_marker.empty()) {
        fs::remove(g_run_marker, ec);
    }
}

} // namespace

Host& GetHost() {
    return *g_host;
}

bool Started() {
    return g_host != nullptr;
}

void Shutdown() {
    g_host.reset();
}

void Start(HostApp& app, bool own_saves) {
    g_host = std::make_unique<Host>(app);
    RecordLaunch();
    if (own_saves) {
        Bridge::MoveInRecover();
    }
    SeatControllers();
    eg_shell_start();
}

void AppQuitting() {
    RecordCleanExit();
}

void GameWindow(void* ns_view) {
    if (!g_host) {
        return;
    }
    g_host->game_window_shown = ns_view != nullptr;
    g_game_view = (__bridge NSView*)ns_view;
    // Swift takes the NSWindow from the view.
    eg_shell_game_window(ns_view);
}

void SessionChanged() {
    static bool pending = false;
    Coalesce(pending, [] { eg_shell_session_changed(); });
}

void LibraryChanged() {
    static bool pending = false;
    Coalesce(pending, [] { eg_shell_library_changed(); });
}

void SettingsChanged() {
    static bool pending = false;
    Coalesce(pending, [] { eg_shell_settings_changed(); });
}

void ModalChanged(bool active) {
    eg_shell_modal_changed(active);
}

void Reopen() {
    eg_shell_reopen();
}

void* DockMenu() {
    return eg_shell_dock_menu();
}

void ContinueActivity(const std::string& id) {
    eg_shell_continue_activity(id.c_str());
}

void OpenGame(const std::string& path) {
    eg_shell_open_game(path.c_str());
}

void Message(int level, const std::string& text) {
    eg_shell_message(level, text.c_str());
}

void Confirm(ConfirmAction action, int reason) {
    eg_shell_confirm(action, reason);
}

void Loading(int stage, u64 value, u64 total) {
    if (stage < 0) {
        // A moment after the first frame: the view has its place in the window by then.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
          LogGameLayer();
        });
    }
    eg_shell_loading(stage, value, total);
}

void ShadersBuilding(int count) {
    eg_shell_shaders_building(count);
}

void Stats(double fps, double frame_ms, double speed) {
    eg_shell_stats(fps, frame_ms, speed);
}

void ScreenshotSaved(const std::string& path) {
    eg_shell_screenshot_saved(path.c_str());
}

void CoverCaptured(const std::string& path) {
    eg_shell_cover_captured(path.c_str());
}

void LoadFailed(const std::string& title, const std::string& path, const LoadFailure& failure) {
    LOG_WARNING(Frontend, "native shell: {} did not start: {} [{}] {}", path, failure.reason,
                failure.code, failure.detail);
    const nlohmann::json info{{"title", title},
                              {"path", path},
                              {"reason", failure.reason},
                              {"code", failure.code},
                              {"detail", failure.detail},
                              {"kind", failure.kind}};
    eg_shell_load_failed(
        info.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
}

void GuestError(const std::string& text) {
    eg_shell_guest_error(text.c_str());
}

void GraphicsFault(int kind) {
    eg_shell_graphics_fault(kind);
}

void RelaunchNeeded(const std::string& text) {
    eg_shell_relaunch_needed(text.c_str());
}

void NextQuestion(NextWait what) {
    eg_shell_next_question(what);
}

void ToggleFullScreen() {
    eg_shell_toggle_full_screen();
}

void LeaveFullScreen() {
    eg_shell_leave_full_screen();
}

void GameBarPad() {
    eg_shell_game_bar_pad();
}

void ChooseAmiibo() {
    eg_shell_choose_amiibo();
}

void PadStep(PadStepKind step) {
    eg_shell_pad_step(step);
}

void TaskEvent(std::string_view kind, std::string_view state, double fraction,
               std::string_view title, std::string_view detail) {
    const nlohmann::json event{{"kind", kind},
                               {"state", state},
                               {"fraction", fraction},
                               {"title", title},
                               {"detail", detail}};
    eg_shell_task(event.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
}

void TaskBegin() {
    if (g_task_depth++ == 0) {
        g_task_cancel = false;
    }
}

void TaskEnd() {
    if (--g_task_depth > 0) {
        return;
    }
    // In the order they were asked for.
    auto deferred = std::move(g_deferred);
    g_deferred.clear();
    for (auto& work : deferred) {
        Bridge::Queue(std::move(work));
    }
}

bool TaskRunning() {
    return g_task_depth > 0;
}

bool TaskCancelled() {
    return g_task_cancel;
}

void TaskCancel() {
    if (g_task_depth > 0) {
        g_task_cancel = true;
    }
}

namespace Bridge {

void PumpEvents() {
    @autoreleasepool {
        // A bounded number per call: the work that pumps goes on even under a stream of events.
        for (int i = 0; i < 64; ++i) {
            NSEvent* event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                untilDate:nil
                                                   inMode:NSDefaultRunLoopMode
                                                  dequeue:YES];
            if (event == nil) {
                break;
            }
            [NSApp sendEvent:event];
        }
        [NSApp updateWindows];
        [CATransaction flush];
    }
}

void Queue(std::function<void()> work) {
    // A dialog the work opens is brought forward only when the app was active when the action
    // began (never steal focus for work that runs while the user is in another app).
    const bool was_active = [NSApp isActive];
    Invoke([work = std::move(work), was_active]() mutable {
        if (!g_host) {
            return;
        }
        if (g_task_depth > 0) {
            // Reached from the events a running task pumps: the core is in the task's hands.
            g_deferred.push_back(std::move(work));
            return;
        }
        if (g_queue_depth++ == 0) {
            ModalChanged(true);
        }
        RaiseDialogOpenedByWork(was_active);
        work();
        if (--g_queue_depth == 0) {
            if (!GetHost().Opening()) { // Else the start goes on: its picture stays
                ModalChanged(false);
            }
            SessionChanged();
        }
    });
}

} // namespace Bridge
} // namespace NativeShell

using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Queue;
using NativeShell::Bridge::Str;

extern "C" {

void eg_free(void* pointer) {
    std::free(pointer);
}

bool eg_session_game_window_frame(double* frame) {
    return NativeShell::Started() && frame != nullptr && GetHost().GameWindowFrame(frame);
}

void eg_app_quit(void) {
    Queue([] { GetHost().Quit(); });
}

void eg_app_relaunch(void) {
    Queue([] {
        if (NativeShell::Bridge::ModalActive() || GetHost().Busy()) {
            LOG_WARNING(Frontend, "native shell: Relaunch refused (dialog open, or a game is "
                                  "starting or stopping)");
            return;
        }
        GetHost().Relaunch();
    });
}

void eg_app_next_answer(bool stop) {
    if (NativeShell::Started()) {
        GetHost().AnswerNext(stop);
    }
}

void eg_app_update_relaunch(void) {
    LOG_INFO(Frontend, "native shell: an update is being installed; no other instance is opened");
    Common::Nx2Switches::SuppressRelaunch();
}

void eg_app_update_relaunch_cancelled(void) {
    Common::Nx2Switches::AllowRelaunch();
}

bool eg_app_modal_active(void) {
    return NativeShell::Bridge::ModalActive();
}

bool eg_app_chip_stands(void) {
    return Common::HostFault::Standstill();
}

bool eg_app_glass_at_start(void) {
    return NativeShell::EnvIsOne("EDEN_NX2_NATIVE_SHELL_GLASS");
}

bool eg_app_bar_forced(void) {
    return NativeShell::EnvIsOne("EDEN_NX2_NATIVE_SHELL_BAR");
}

char* eg_app_log_json(void) {
    const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::LogDir);
    const std::string file = Common::FS::PathToUTF8String(dir / "glantine_log.txt");
    return DupJson({{"dir", Common::FS::PathToUTF8String(dir)},
                    {"file", file},
                    {"previous", file + ".old.txt"}});
}

char* eg_app_crash_reports_json(int32_t limit) {
    auto list = nlohmann::json::array();
    for (const auto& [path, time] :
         NativeShell::CrashReports(static_cast<size_t>(std::max(limit, 0)))) {
        list.push_back({{"path", path.string()}, {"time", time}});
    }
    return DupJson(list);
}

char* eg_app_previous_run_json(void) {
    return DupJson({{"crashed", NativeShell::g_previous_run.crashed},
                    {"report", NativeShell::g_previous_run.report}});
}

char* eg_app_about_json(void) {
    return DupJson(NativeShell::AboutInfo());
}

uint32_t eg_command_state(const char* id) {
    const auto state = GetHost().State(Str(id));
    if (!state) {
        return 0;
    }
    return EG_COMMAND_KNOWN | (state->enabled ? EG_COMMAND_ENABLED : 0u) |
           (state->checked ? EG_COMMAND_CHECKED : 0u);
}

void eg_command_perform(const char* id, const char* argument) {
    Queue([id = Str(id), argument = Str(argument)] {
        if (!GetHost().Perform(id, argument)) {
            LOG_WARNING(Frontend, "native shell: command {} unknown or disabled", id);
        }
    });
}

char* eg_command_list_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& command : GetHost().Commands()) {
        list.push_back({{"id", command.id}, {"title", command.title}});
    }
    return DupJson(list);
}

} // extern "C"
