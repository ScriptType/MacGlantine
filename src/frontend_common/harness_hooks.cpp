// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#include "common/logging.h"
#include "core/core.h"
#include "frontend_common/harness_hooks.h"
#include "input_common/drivers/keyboard.h"
#include "input_common/main.h"

namespace HarnessHooks {

void RunKeyScript(InputCommon::InputSubsystem& input_subsystem, double elapsed) {
    struct KeyEvent {
        double seconds; // when frame is 0
        u64 frame;      // "f<frame>:code": after that many presents
        int code;
    };
    static const std::vector<KeyEvent> script = [] {
        std::vector<KeyEvent> events;
        if (const char* text = std::getenv("EDEN_NX2_KEY_SCRIPT")) {
            // "@<file>" reads the list from a file: long scripts in the environment slow down
            // every getenv in the process.
            std::string list{text};
            if (!list.empty() && list[0] == '@') {
                std::ifstream file{list.substr(1)};
                list.assign(std::istreambuf_iterator<char>{file}, {});
            }
            size_t start = 0;
            while (start < list.size()) {
                const size_t end = (std::min)(list.find(',', start), list.size());
                const std::string item = list.substr(start, end - start);
                if (const size_t colon = item.find(':'); colon != std::string::npos) {
                    const std::string when = item.substr(0, colon);
                    const int code = std::stoi(item.substr(colon + 1));
                    if (!when.empty() && when[0] == 'f') {
                        events.push_back({0.0, std::stoull(when.substr(1)), code});
                    } else {
                        events.push_back({std::stod(when), 0, code});
                    }
                }
                start = end + 1;
            }
        }
        return events;
    }();
    // EDEN_NX2_KEY_LIVE=<file>: lines appended to that file are applied as they arrive, one
    // SDL scancode per line (negative releases), so a test driver can react to the screen.
    // "<code>@<presents>" presses the key and releases it once that many more presents are done.
    static const char* const live_path = std::getenv("EDEN_NX2_KEY_LIVE");
    if (live_path != nullptr) {
        struct AutoRelease {
            int code;
            u64 pressed_at;
            u64 release_at;
        };
        static std::vector<AutoRelease> auto_releases;
        static std::streamoff live_offset = 0;
        std::ifstream live{live_path};
        if (live && live.seekg(live_offset)) {
            std::string line;
            while (std::getline(live, line)) {
                if (live.eof()) {
                    break; // partial line: read it again once it is complete
                }
                live_offset = live.tellg();
                if (line.empty()) {
                    continue;
                }
                const int code = std::atoi(line.c_str());
                const u64 now = Core::g_nx2_present_count.load();
                if (const size_t at = line.find('@'); at != std::string::npos && code > 0) {
                    const u64 hold = std::strtoull(line.c_str() + at + 1, nullptr, 10);
                    LOG_INFO(Frontend, "Live key: press key {} (frame {}) hold {} presents", code,
                             now, hold);
                    input_subsystem.GetKeyboard()->PressKey(static_cast<std::size_t>(code));
                    auto_releases.push_back({code, now, now + hold});
                    continue;
                }
                LOG_INFO(Frontend, "Live key: {} key {} (frame {})", code < 0 ? "release" : "press",
                         code < 0 ? -code : code, now);
                if (code < 0) {
                    input_subsystem.GetKeyboard()->ReleaseKey(static_cast<std::size_t>(-code));
                } else if (code > 0) {
                    input_subsystem.GetKeyboard()->PressKey(static_cast<std::size_t>(code));
                }
            }
        }
        const u64 now = Core::g_nx2_present_count.load();
        std::erase_if(auto_releases, [&](const AutoRelease& pending) {
            if (now < pending.release_at) {
                return false;
            }
            LOG_INFO(Frontend, "Live key: release key {} (frame {}, held {} presents)",
                     pending.code, now, now - pending.pressed_at);
            input_subsystem.GetKeyboard()->ReleaseKey(static_cast<std::size_t>(pending.code));
            return true;
        });
    }
    static size_t next = 0;
    const u64 frame = Core::g_nx2_present_count.load();
    while (next < script.size() && (script[next].frame != 0 ? script[next].frame <= frame
                                                            : script[next].seconds <= elapsed)) {
        const int code = script[next].code;
        LOG_INFO(Frontend, "Key script: {} key {} at {:.1f} s (frame {})",
                 code < 0 ? "release" : "press", code < 0 ? -code : code, elapsed, frame);
        if (code < 0) {
            input_subsystem.GetKeyboard()->ReleaseKey(static_cast<std::size_t>(-code));
        } else {
            input_subsystem.GetKeyboard()->PressKey(static_cast<std::size_t>(code));
        }
        ++next;
    }
}

bool QuitTriggerFound() {
    static const char* const path = std::getenv("EDEN_NX2_QUIT_TRIGGER");
    static auto next = std::chrono::steady_clock::now();
    if (path == nullptr || std::chrono::steady_clock::now() < next) {
        return false;
    }
    next = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    std::error_code error;
    if (std::filesystem::exists(path, error)) {
        LOG_INFO(Frontend, "Quit trigger {} found", path);
        return true;
    }
    return false;
}

std::optional<std::string> TakeNextBoot() {
    static std::string remaining = [] {
        const char* const sequence = std::getenv("EDEN_NX2_BOOT_SEQUENCE");
        return std::string{sequence != nullptr ? sequence : ""};
    }();
    if (remaining.empty()) {
        return std::nullopt;
    }
    const auto end = remaining.find('|');
    std::string next = remaining.substr(0, end);
    remaining.erase(0, end == std::string::npos ? end : end + 1);
    if (const char* const trigger = std::getenv("EDEN_NX2_QUIT_TRIGGER")) {
        std::error_code error;
        std::filesystem::remove(trigger, error);
    }
    return next;
}

void PollPauseTrigger(Core::System& system) {
    static const char* const path = std::getenv("EDEN_NX2_PAUSE_TRIGGER");
    static auto next = std::chrono::steady_clock::now();
    static bool paused = false;
    if (path == nullptr || !system.IsPoweredOn() || std::chrono::steady_clock::now() < next) {
        return;
    }
    next = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    std::error_code error;
    const bool want = std::filesystem::exists(path, error);
    if (error || want == paused) { // an error keeps the state (looked at again next time)
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    if (want) {
        system.Pause();
    } else {
        system.Run();
    }
    paused = want;
    LOG_INFO(Frontend, "Pause trigger: {} ({} ms)", want ? "paused" : "resumed",
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

} // namespace HarnessHooks
