// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// MacGlantine without Qt: AppKit's application, the native host app (app.h) and the
// SwiftUI/AppKit shell on top of it.

#import <AppKit/AppKit.h>
#import <CoreSpotlight/CoreSpotlight.h>

#include <climits>
#include <clocale>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

#include "common/fs/path_util.h"
#include "common/nx2_switches.h"
#include "common/start_request.h"
#include "common/settings.h"
#include "frontend_common/shell_settings.h"
#include "native_host/app.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/native_shell.h"
#include "yuzu/startup_checks.h"

namespace {

/// Quit from outside the menu (Dock, logout, Apple event, SIGTERM) takes the shell's quit
/// path, so a running game is shut down and asked about like from the menu.
void QueueQuit() {
    NativeShell::Bridge::Queue([] {
        if (NativeShell::Started()) {
            NativeShell::GetHost().Quit();
        }
    });
}

/// A bundle made for tests names its sandbox home in its Info.plist. Started with another home (a
/// second instance that macOS did not hand the environment to) it would play on the live saves.
/// The shipped Info.plist has no such key.
bool OutsideTestHome() {
    NSString* const wanted = [NSBundle.mainBundle objectForInfoDictionaryKey:@"GlantineTestHome"];
    if (wanted == nil) {
        return false;
    }
    for (const char* name : {"HOME", "CFFIXED_USER_HOME"}) {
        const char* const value = std::getenv(name);
        if (value == nullptr || std::strcmp(value, wanted.UTF8String) != 0) {
            return true;
        }
    }
    return false;
}

} // namespace

@interface EGAppDelegate : NSObject <NSApplicationDelegate>
@property(nonatomic) NativeHost::App* app;
@end

@implementation EGAppDelegate

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    if (_app != nullptr && NativeShell::Started()) {
        QueueQuit();
    }
    // The app ends by leaving its run loop (main below), never through terminate:.
    return NSTerminateCancel;
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return NO;
}

/// Finder "Open With" and drops on the Dock icon.
- (void)application:(NSApplication*)application openURLs:(NSArray<NSURL*>*)urls {
    std::vector<std::string> paths;
    for (NSURL* url in urls) {
        if (url.isFileURL && url.path != nil) {
            paths.emplace_back(url.path.UTF8String);
        }
    }
    NativeHost::App* const app = _app;
    if (app == nullptr || paths.empty()) {
        return;
    }
    NativeShell::Bridge::Queue([app, paths] {
        if (NativeShell::Started()) {
            app->OpenFiles(paths);
        }
    });
}

- (BOOL)applicationShouldHandleReopen:(NSApplication*)sender hasVisibleWindows:(BOOL)visible {
    if (NativeShell::Started()) {
        NativeShell::Reopen();
    }
    return NO;
}

/// Right-click on the Dock icon: "Continue ‹game›" / "Resume ‹game›" (the shell's DockMenu.swift).
- (NSMenu*)applicationDockMenu:(NSApplication*)sender {
    if (!NativeShell::Started()) {
        return nil;
    }
    return (__bridge NSMenu*)NativeShell::DockMenu();
}

/// A Spotlight result of the app was chosen (the shell's Spotlight.swift indexes the games).
- (BOOL)application:(NSApplication*)application
    continueUserActivity:(NSUserActivity*)activity
      restorationHandler:(void (^)(NSArray<id<NSUserActivityRestoring>>*))restorationHandler {
    if (![activity.activityType isEqualToString:CSSearchableItemActionType]) {
        return NO;
    }
    id identifier = activity.userInfo[CSSearchableItemActivityIdentifier];
    if (![identifier isKindOfClass:[NSString class]] || !NativeShell::Started()) {
        return NO;
    }
    NativeShell::ContinueActivity([(NSString*)identifier UTF8String]);
    return YES;
}

- (void)applicationDidBecomeActive:(NSNotification*)notification {
    if (_app != nullptr && NativeShell::Started()) {
        _app->ActiveChanged(true);
    }
}

- (void)applicationDidResignActive:(NSNotification*)notification {
    if (_app != nullptr && NativeShell::Started()) {
        _app->ActiveChanged(false);
    }
}

- (BOOL)applicationSupportsSecureRestorableState:(NSApplication*)app {
    return YES;
}

@end

int main(int argc, char* argv[]) {
    // Before anything reads or opens a file of the user.
    if (OutsideTestHome()) {
        _exit(78);
    }
    Common::Nx2Switches::LoadAtStartup(argv);
    Common::Nx2Switches::RegisterUiLinkage(ShellSettings::values.linkage);
    // Before the first thread and any child process: they do not see it. After LoadAtStartup.
    Common::TakenRequest taken = Common::TakeStartRequest();
    if (taken.number != 0) {
        // Before anything that can take time or fail: the instance before this one watches for it.
        const auto folder = Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir);
        switch (Common::LookAtStart(folder, taken.number)) {
        case Common::StartLook::Void: // The other one has given up or was quit, or a game started
        case Common::StartLook::Taken:
            _exit(0);
        case Common::StartLook::Unreadable:
            taken.unreadable = true;
            break;
        case Common::StartLook::Go:
            Common::WriteStartRecord(
                folder, taken.number,
                taken.refused ? Common::StartWord::Refused : Common::StartWord::Arrived,
                taken.refused ? Common::RefusedVersion : u8{0});
        }
    }

    bool has_broken_vulkan = false;
    std::string vulkan_report;
    bool is_child = false;
    if (CheckEnvVars(&is_child)) {
        return 0;
    }
    // Not for an instance that goes on for another one: that one waits for it to stand, and the
    // check has no limit when the graphics hang.
    const bool perform_vulkan_check =
        Settings::values.perform_vulkan_check.GetValue() && !taken.request;
    if (StartupChecks(argv[0], &has_broken_vulkan, &vulkan_report, perform_vulkan_check)) {
        return 0;
    }

    // Raise the open file limit (game files, and one descriptor per watched folder).
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rl.rlim_cur = std::min<rlim_t>(1048576, rl.rlim_max);
        setrlimit(RLIMIT_NOFILE, &rl);
    }

    // Relative paths become absolute before the working directory changes.
    char resolved[PATH_MAX];
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-u") == 0 || std::strcmp(argv[i], "-input-profile") == 0) {
            ++i;
        } else if (argv[i][0] != '-' && argv[i][0] != '/' && realpath(argv[i], resolved)) {
            argv[i] = strdup(resolved);
        }
    }
    // Started from Finder the working directory is "/": the folder of the bundle instead.
    const auto bin_path = Common::FS::GetBundleDirectory() / "..";
    chdir(Common::FS::PathToUTF8String(bin_path).c_str());

    @autoreleasepool {
        [NSApplication sharedApplication];
        EGAppDelegate* delegate = [[EGAppDelegate alloc] init];
        NSApp.delegate = delegate;

        // AppKit sets the locale from the system's; number formatting in generated shaders and
        // config files needs "C".
        std::setlocale(LC_ALL, "C");

        // Ctrl-C ends at once; the first SIGTERM quits like the menu, a second one kills.
        std::signal(SIGINT, [](int) { _exit(1); });
        // A write to a connection the other side has closed fails with EPIPE instead of ending the
        // app. The game's own sends say so themselves (network.cpp); OpenSSL writes by itself.
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGTERM, SIG_IGN);
        dispatch_source_t terminate =
            dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGTERM, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(terminate, ^{
          std::signal(SIGTERM, SIG_DFL);
          QueueQuit();
        });
        dispatch_resume(terminate);

        {
            NativeHost::App app{has_broken_vulkan, vulkan_report,
                                taken.request.has_value() || taken.refused};
            delegate.app = &app;
            app.Start(argc, argv, taken);
            [NSApp run];
            // The run loop was left by Host::Quit: a normal end.
            NativeShell::AppQuitting();
            delegate.app = nullptr;
        }
        dispatch_source_cancel(terminate);
    }
    return 0;
}
