// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Tools of the File and Develop menus (eg_bridge.h, "Tools"): the data folders, integrity checks
// of the installed contents and of a game file, and amiibo files for a running game. No UI
// toolkit: the checks report through the task events, the rest returns values.

#include <filesystem>
#include <string>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/core.h"
#include "frontend_common/content_manager.h"
#include "frontend_common/data_manager.h"
#include "input_common/drivers/virtual_amiibo.h"
#include "input_common/main.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

namespace {

using NativeShell::GetHost;
using NativeShell::TaskEvent;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::Str;

constexpr const char* VerifyKind = "verify";

/// The checks read the content the core has registered: only while the app is idle.
bool MayVerify(const char* failed_title) {
    if (GetHost().Idle()) {
        return true;
    }
    TaskEvent(VerifyKind, "failed", -1.0, failed_title,
              "Stop any running game before verifying files.");
    return false;
}

/// Progress of a check as task events, at most one per percent; true when Cancel was asked for.
struct Progress {
    const char* title;
    double shown{-1.0};

    bool operator()(std::size_t total, std::size_t done) {
        const double fraction =
            total != 0 ? static_cast<double>(done) / static_cast<double>(total) : 0.0;
        if (fraction - shown >= 0.01) {
            shown = fraction;
            TaskEvent(VerifyKind, "running", fraction, title, "Verifying files…");
        }
        NativeShell::Bridge::PumpEvents();
        return NativeShell::TaskCancelled();
    }
};

} // namespace

extern "C" {

char* eg_app_folders_json(void) {
    using Common::FS::EdenPath;
    namespace DataManager = FrontendCommon::DataManager;
    const auto path = [](EdenPath which) { return Common::FS::GetEdenPathString(which); };
    return NativeShell::Bridge::DupJson({
        {"data", path(EdenPath::EdenDir)},
        {"nand", path(EdenPath::NANDDir)},
        {"sdmc", path(EdenPath::SDMCDir)},
        {"mods", path(EdenPath::LoadDir)},
        {"logs", path(EdenPath::LogDir)},
        {"screenshots", path(EdenPath::ScreenshotsDir)},
        // Data the user can clean up (Settings > Library & Data): every user's save data, the
        // shader caches of all games, the mods and cheats.
        {"saves", DataManager::GetDataDir(DataManager::DataDir::Saves).string()},
        {"shaders", path(EdenPath::ShaderDir)},
    });
}

void eg_tools_verify_installed(void) {
    NativeShell::Bridge::Queue([] {
        const char* const title = "Checking installed contents";
        if (!MayVerify("The contents were not checked")) {
            return;
        }
        NativeShell::TaskBegin();
        TaskEvent(VerifyKind, "running", 0.0, title, "Verifying files…");
        const auto failed = ContentManager::VerifyInstalledContents(
            GetHost().System(), GetHost().Provider(), Progress{title});
        const bool cancelled = NativeShell::TaskCancelled();
        NativeShell::TaskEnd();
        if (cancelled) {
            TaskEvent(VerifyKind, "failed", 1.0, "Verification canceled",
                      "Not all files were checked.");
        } else if (failed.empty()) {
            TaskEvent(VerifyKind, "done", 1.0, "Installed contents verified",
                      "All installed files passed integrity checks.");
        } else {
            TaskEvent(VerifyKind, "failed", 1.0, "Some installed files are damaged",
                      fmt::format("{} failed verification: {}",
                                  failed.size() == 1 ? "1 file" : fmt::format("{} files", failed.size()),
                                  fmt::join(failed, ", ")));
        }
    });
}

void eg_tools_verify_game(const char* path) {
    NativeShell::Bridge::Queue([file = Str(path)] {
        const char* const title = "Verifying game file";
        if (file.empty() || !MayVerify("Game file not verified")) {
            return;
        }
        NativeShell::TaskBegin();
        TaskEvent(VerifyKind, "running", 0.0, title, "Verifying files…");
        const auto result =
            ContentManager::VerifyGameContents(GetHost().System(), file, Progress{title});
        const bool cancelled = NativeShell::TaskCancelled();
        NativeShell::TaskEnd();
        using ContentManager::GameVerificationResult;
        if (cancelled) {
            TaskEvent(VerifyKind, "failed", 1.0, "Verification canceled",
                      "The file was not completely checked.");
        } else if (result == GameVerificationResult::Success) {
            TaskEvent(VerifyKind, "done", 1.0, "Game file verified",
                      "Integrity check passed.");
        } else if (result == GameVerificationResult::Failed) {
            TaskEvent(VerifyKind, "failed", 1.0, "Game file is incomplete or damaged",
                      "Integrity check failed. The file may be incomplete—try dumping or copying "
                      "it again.");
        } else if (result == GameVerificationResult::MissingKeys) {
            TaskEvent(VerifyKind, "failed", 1.0, "Cannot verify this file",
                      "Console keys are missing or outdated. Install current keys in File > Install "
                      "Keys, then verify again. The file itself may be fine.");
        } else {
            TaskEvent(VerifyKind, "failed", 1.0, "Cannot verify this file",
                      "This file has no checksums, or is packed in a form that cannot be checked. "
                      "The file itself may be fine.");
        }
    });
}

int32_t eg_amiibo_state(void) {
    if (!NativeShell::Started() || !GetHost().GameRunning()) {
        return EG_AMIIBO_NONE;
    }
    using State = InputCommon::VirtualAmiibo::State;
    switch (GetHost().Input().GetVirtualAmiibo()->GetCurrentState()) {
    case State::WaitingForAmiibo:
        return EG_AMIIBO_WANTED;
    case State::TagNearby:
        return EG_AMIIBO_PRESENT;
    default:
        return EG_AMIIBO_NONE;
    }
}

char* eg_amiibo_load(const char* path) {
    if (!NativeShell::Started() || !GetHost().GameRunning()) {
        return Dup("No game is running.");
    }
    using Info = InputCommon::VirtualAmiibo::Info;
    switch (GetHost().Input().GetVirtualAmiibo()->LoadAmiibo(Str(path))) {
    case Info::Success:
        return Dup("");
    case Info::NotAnAmiibo:
        return Dup("This file is not an amiibo.");
    case Info::UnableToLoad:
        return Dup("The file could not be read, or it is in use.");
    case Info::WrongDeviceState:
        return Dup("The game is not looking for an amiibo right now.");
    default:
        return Dup("The amiibo could not be loaded.");
    }
}

void eg_amiibo_remove(void) {
    if (NativeShell::Started() && GetHost().GameRunning()) {
        GetHost().Input().GetVirtualAmiibo()->CloseAmiibo();
    }
}

} // extern "C"
