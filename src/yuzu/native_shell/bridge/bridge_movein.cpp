// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Move-in (eg_bridge.h, "Move-in"): other emulators' data on this Mac (frontend_common/move_in).

#include <charconv>
#include <system_error>
#include <unordered_map>

#include <fmt/format.h>

#include "common/fs/path_util.h"
#include "core/core.h"
#include "core/launch_timestamp_cache.h"
#include "frontend_common/content_manager.h"
#include "frontend_common/firmware_manager.h"
#include "frontend_common/move_in.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

using NativeShell::GetHost;
using NativeShell::TaskEvent;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Invoke;
using NativeShell::Bridge::Queue;
using NativeShell::Bridge::Str;

namespace {

std::string Hex(u64 program_id) {
    return fmt::format("{:016X}", program_id);
}

std::string Utf8(const std::filesystem::path& path) {
    return Common::FS::PathToUTF8String(path);
}

/// The library's titles by program id.
std::unordered_map<u64, std::string> LibraryTitles() {
    std::unordered_map<u64, std::string> out;
    for (const auto& game : GetHost().LibraryGames()) {
        const auto entry = nlohmann::json::parse(game.entry_json, nullptr, false);
        if (!entry.is_object()) {
            continue;
        }
        const auto hex = entry.value("program_id", std::string{});
        u64 id = 0;
        const auto [end, error] = std::from_chars(hex.data(), hex.data() + hex.size(), id, 16);
        if (error == std::errc{} && id != 0) {
            out.emplace(id, entry.value("title", std::string{}));
        }
    }
    return out;
}

bool NonEmptyDir(const std::filesystem::path& dir) {
    std::error_code ec;
    return !dir.empty() && std::filesystem::is_directory(dir, ec) &&
           !std::filesystem::is_empty(dir, ec) && !ec;
}

MoveIn::Context Context() {
    MoveIn::Context context;
    context.title = [titles = LibraryTitles()](u64 program_id) {
        const auto it = titles.find(program_id);
        return it != titles.end() ? it->second : std::string{};
    };
    context.have_save = [](u64 program_id, bool device) {
        return NonEmptyDir(MoveIn::OurSaveDir(GetHost().System(), program_id, device));
    };
    return context;
}

nlohmann::json ToJson(const MoveIn::Source& source) {
    auto users = nlohmann::json::array();
    for (const auto& user : source.users) {
        users.push_back({{"id", user.id}, {"name", user.name}});
    }
    const auto user_name = [&source](const std::string& id) {
        for (const auto& user : source.users) {
            if (user.id == id) {
                return user.name;
            }
        }
        return std::string{};
    };
    auto saves = nlohmann::json::array();
    for (const auto& save : source.saves) {
        saves.push_back({{"program_id", Hex(save.program_id)},
                         {"title", save.title},
                         {"source_user", save.user},
                         {"source_user_name", user_name(save.user)},
                         {"device", save.device},
                         {"bytes", save.bytes},
                         {"conflict", save.conflict}});
    }
    auto play_time = nlohmann::json::array();
    for (const auto& entry : source.play_time) {
        play_time.push_back({{"program_id", Hex(entry.program_id)},
                             {"title", entry.title},
                             {"seconds", entry.seconds},
                             {"last_played", entry.last_played}});
    }
    auto folders = nlohmann::json::array();
    for (const auto& folder : source.game_folders) {
        folders.push_back(Utf8(folder));
    }
    return {{"source", source.id},
            {"name", source.name},
            {"root", Utf8(source.root)},
            {"running", source.running},
            {"keys", !source.keys.empty()},
            {"firmware", !source.firmware.empty()},
            {"firmware_files", source.firmware.size()},
            {"firmware_version", source.firmware_version},
            {"users", users},
            {"last_user", source.last_user},
            {"saves", saves},
            {"play_time", play_time},
            {"game_folders", folders}};
}

constexpr const char* TaskKind = "movein";

/// The app as the copy sees it (main thread, inside a task or at start).
MoveIn::Target Target() {
    MoveIn::Target target;
    target.have_keys = [] { return ContentManager::AreKeysPresent(); };
    target.install_keys = [](const std::filesystem::path& prod_keys) {
        return GetHost().InstallKeys(Utf8(prod_keys));
    };
    target.keys_changed = [] { GetHost().ContentChanged(); };
    target.have_firmware = [] { return FirmwareManager::CheckFirmwarePresence(GetHost().System()); };
    target.install_firmware = [](const std::filesystem::path& folder) {
        return GetHost().InstallFirmwareFolder(Utf8(folder), [](double) {
            NativeShell::Bridge::PumpEvents();
            return NativeShell::TaskCancelled();
        });
    };
    target.firmware_changed = [] { GetHost().ContentChanged(); };
    target.snapshot = [](u64 program_id, const std::string& title) {
        return GetHost().HistoryBeforeMoveIn(program_id, title);
    };
    target.save_dir = [](u64 program_id, bool device) {
        return MoveIn::OurSaveDir(GetHost().System(), program_id, device);
    };
    target.play_time = [](u64 program_id) { return GetHost().PlayTime(program_id); };
    target.set_play_time = [](u64 program_id, u64 seconds) {
        GetHost().SetPlayTime(program_id, seconds);
    };
    target.last_played = [](u64 program_id) {
        return Core::LaunchTimestampCache::GetLastLaunched(program_id);
    };
    target.set_last_played = [](u64 program_id, s64 timestamp) {
        Core::LaunchTimestampCache::SetLastLaunched(program_id, timestamp);
    };
    target.game_folders = [] {
        std::vector<std::string> out;
        for (const auto& folder : GetHost().GameFolders()) {
            out.push_back(folder.path);
        }
        return out;
    };
    target.set_game_folders = [](const std::vector<std::string>& paths) {
        const auto previous = GetHost().GameFolders();
        std::vector<NativeShell::GameFolder> folders;
        for (const auto& path : paths) {
            // A new folder is scanned with its subfolders (Ryujinx always scans them).
            NativeShell::GameFolder folder{path, true};
            for (const auto& known : previous) {
                if (known.path == path) {
                    folder = known;
                }
            }
            folders.push_back(folder);
        }
        GetHost().SetGameFolders(folders);
        if (!GetHost().SaveConfigChecked()) {
            GetHost().SetGameFolders(previous);
            GetHost().SaveConfig();
            return false;
        }
        GetHost().LibraryRefresh();
        NativeShell::SettingsChanged();
        return true;
    };
    target.progress = [](double fraction, const std::string& detail) {
        TaskEvent(TaskKind, "running", fraction, "Importing", detail);
        NativeShell::Bridge::PumpEvents();
        return NativeShell::TaskCancelled();
    };
    return target;
}

/// Move-in changes the core's content and the library: only while the app is idle.
bool MayChange(const char* failed_title) {
    const bool idle = GetHost().Idle();
    if (idle && GetHost().OwnSaves()) {
        return true;
    }
    TaskEvent(TaskKind, "failed", -1.0, failed_title,
              idle ? GetHost().SavesInUse()
                   : "Stop any running game before importing data.");
    return false;
}

MoveIn::Choice ParseChoice(const std::string& text) {
    MoveIn::Choice choice;
    const auto json = nlohmann::json::parse(text, nullptr, false);
    if (!json.is_object()) {
        return choice;
    }
    const auto flag = [&json](const char* key) {
        const auto it = json.find(key);
        return it == json.end() || !it->is_boolean() || it->get<bool>();
    };
    const auto text_of = [&json](const char* key) {
        const auto it = json.find(key);
        return it != json.end() && it->is_string() ? it->get<std::string>() : std::string{};
    };
    choice.source = text_of("source");
    choice.user = text_of("user");
    choice.keys = flag("keys");
    choice.firmware = flag("firmware");
    choice.saves = flag("saves");
    choice.play_time = flag("play_time");
    choice.game_folders = flag("game_folders");
    return choice;
}

} // namespace

namespace NativeShell::Bridge {

void MoveInRecover() {
    const auto message = MoveIn::RecoverAtStart(Target());
    if (!message.empty()) {
        // After the shell has started.
        Invoke([message] { NativeShell::Message(1, message); });
    }
}

} // namespace NativeShell::Bridge

extern "C" {

char* eg_movein_scan_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& source : MoveIn::Scan(MoveIn::ProbeRoot(), Context())) {
        list.push_back(ToJson(source));
    }
    return DupJson(list);
}

void eg_movein_run(const char* choice_json) {
    Queue([choice = ParseChoice(Str(choice_json))] {
        if (!MayChange("Nothing was imported")) {
            return;
        }
        NativeShell::TaskBegin();
        TaskEvent(TaskKind, "running", 0.0, "Importing", "Scanning files…");
        const auto outcome = MoveIn::Run(choice, Context(), Target());
        NativeShell::TaskEnd();
        std::string detail = outcome.summary;
        for (const auto& note : outcome.notes) {
            detail += "\n" + note;
        }
        TaskEvent(TaskKind, outcome.ok ? "done" : "failed", 1.0,
                  outcome.ok          ? "Imported"
                  : outcome.cancelled ? "Import stopped"
                  : outcome.id.empty() ? "Nothing was imported"
                                       : "Import did not finish",
                  detail);
        // Play time and last played are read by the library's scan.
        GetHost().LibraryRefresh();
        NativeShell::SettingsChanged();
    });
}

void eg_movein_undo(void) {
    Queue([] {
        if (!MayChange("The import was not undone")) {
            return;
        }
        NativeShell::TaskBegin();
        TaskEvent(TaskKind, "running", -1.0, "Undoing the import", "Restoring previous files…");
        std::vector<std::string> kept;
        const auto error = MoveIn::Undo(Target(), &kept);
        NativeShell::TaskEnd();
        std::string detail = error;
        if (error.empty()) {
            detail = kept.empty() ? "Everything has been restored to how it was before import."
                                  : "Undone, except saves that were played after import:";
            for (const auto& note : kept) {
                detail += "\n" + note;
            }
        }
        TaskEvent(TaskKind, error.empty() ? "done" : "failed", 1.0,
                  error.empty() ? "Import undone" : "The import was not undone", detail);
        GetHost().LibraryRefresh();
        NativeShell::SettingsChanged();
    });
}

char* eg_movein_state_json(void) {
    return Dup(MoveIn::StateJson());
}

} // extern "C"
