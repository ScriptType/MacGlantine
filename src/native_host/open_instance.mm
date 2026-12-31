// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#import <AppKit/AppKit.h>

#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

#include <crt_externs.h>
#include <unistd.h>

#include "common/nx2_host_fault.h"
#include "common/nx2_switches.h"
#include "native_host/open_instance.h"

namespace NativeHost {

std::string WhyNotOpen(const Common::StartRequest& request) {
    if (Common::HostFault::Standstill()) {
        return chip_stands;
    }
    NSURL* const bundle = NSBundle.mainBundle.bundleURL;
    if (![bundle.pathExtension isEqualToString:@"app"] ||
        access(NSBundle.mainBundle.executablePath.fileSystemRepresentation, X_OK) != 0) {
        return "MacGlantine was moved or deleted while it was open. Quit it, then open it again "
               "from where it is now.";
    }
    const auto& own = Common::Nx2Switches::OwnEnvironment();
    if (Common::TestOnLiveInstallation(
            own, [NSBundle.mainBundle objectForInfoDictionaryKey:@"GlantineTestHome"] != nil)) {
        return "A test must not open another instance of a live installation.";
    }
    if (Common::StartEnvironment(Common::Nx2Switches::NextEnvironment(), request).empty()) {
        return "The game hands over too much data for a new start.";
    }
    return {};
}

void OpenInstance(const Common::StartRequest& request, bool activate,
                  std::function<void(const std::string& error, int process)> answered) {
    NSMutableDictionary<NSString*, NSString*>* const environment = [NSMutableDictionary dictionary];
    for (const auto& [name, value] :
         Common::StartEnvironment(Common::Nx2Switches::NextEnvironment(), request)) {
        NSString* const key = [NSString stringWithUTF8String:name.c_str()];
        NSString* const text = [NSString stringWithUTF8String:value.c_str()];
        if (key != nil && text != nil) { // Not UTF-8: left out
            environment[key] = text;
        }
    }
    // macOS also hands on this process's environment as it is now, below what is named here (seen
    // with a test app). What the new instance must not get, such as a switch the player has removed
    // from their file since the start, is taken out until macOS has answered every request: it reads
    // the environment only when it starts the program, and a second request waits for the first.
    static std::vector<std::pair<std::string, std::string>> held;
    static int unanswered;
    ++unanswered;
    for (char** entry = *_NSGetEnviron(); *entry != nullptr; ++entry) {
        const std::string_view text{*entry};
        const auto equals = text.find('=');
        const std::string name{text.substr(0, equals)};
        NSString* const key = [NSString stringWithUTF8String:name.c_str()];
        if (equals != std::string_view::npos && (key == nil || environment[key] == nil)) {
            held.emplace_back(name, text.substr(equals + 1));
        }
    }
    for (const auto& [name, value] : held) {
        unsetenv(name.c_str());
    }
    NSWorkspaceOpenConfiguration* const configuration = [NSWorkspaceOpenConfiguration configuration];
    configuration.createsNewApplicationInstance = YES;
    configuration.activates = activate;
    configuration.addsToRecentItems = NO;
    // Else macOS shows an error of its own and answers only when the player has closed it. Its
    // question about a program from the internet comes in any case.
    configuration.promptsUserIfNeeded = NO;
    configuration.environment = environment;
    if (activate) { // Needs no answer; macOS may still leave another app in front
        [NSApp yieldActivationToApplicationWithBundleIdentifier:NSBundle.mainBundle.bundleIdentifier];
    }
    [NSWorkspace.sharedWorkspace
        openApplicationAtURL:NSBundle.mainBundle.bundleURL
               configuration:configuration
           completionHandler:^(NSRunningApplication* app, NSError* error) {
             dispatch_async(dispatch_get_main_queue(), ^{
               if (--unanswered == 0) {
                   for (const auto& [name, value] : held) {
                       setenv(name.c_str(), value.c_str(), 0);
                   }
                   held.clear();
               }
               std::string text;
               if (app == nil || error != nil) {
                   NSString* const reason = error.localizedDescription;
                   text = reason != nil ? reason.UTF8String : "macOS gave no reason.";
               } else if (activate) {
                   [NSApp yieldActivationToApplication:app];
               }
               // An app that was downloaded and never moved runs from a temporary folder of macOS (it
               // is in the path); another instance may not open from there.
               if (!text.empty() && [NSBundle.mainBundle.bundlePath containsString:@"/AppTranslocation/"]) {
                   text = "macOS runs MacGlantine from a temporary folder, because it was not moved "
                          "after the download. Quit it, move it to the Applications folder, then "
                          "open it again.";
               }
               answered(text, text.empty() ? app.processIdentifier : 0);
             });
           }];
}

} // namespace NativeHost
