// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Library (eg_bridge.h, "Library"): the GameLibrary entries the library service holds, and
// the actions on them.

#include <charconv>
#include <system_error>

#include <fmt/format.h>

#include "common/fs/file.h"
#include "common/fs/fs_util.h"
#include "common/fs/path_util.h"
#include "frontend_common/game_library.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Queue;
using NativeShell::Bridge::Str;

namespace {

/// "0400C3F00006E000" -> id; 0 for anything else.
u64 ProgramId(const char* hex) {
    const std::string text = Str(hex);
    u64 id = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id, 16);
    return error == std::errc{} && end == text.data() + text.size() ? id : 0;
}

std::vector<std::string> StringList(const char* json) {
    std::vector<std::string> out;
    const auto list = nlohmann::json::parse(Str(json), nullptr, false);
    if (list.is_array()) {
        for (const auto& item : list) {
            if (item.is_string()) {
                out.push_back(item.get<std::string>());
            }
        }
    }
    return out;
}

} // namespace

extern "C" {

char* eg_library_games_json(void) {
    const auto store = GetHost().LibraryStore();
    auto list = nlohmann::json::array();
    for (const auto& game : GetHost().LibraryGames()) {
        auto entry = nlohmann::json::parse(game.entry_json, nullptr, false);
        if (!entry.is_object()) {
            continue;
        }
        // Picture chain: the user's cover, the game's own icon, the automatic cover, else the
        // shell's generated cover. Cover keys carry the file time: the shell caches by key.
        const u64 program_id = ProgramId(entry.value("program_id", std::string{}).c_str());
        const auto icon = entry.value("icon", std::string{});
        std::string icon_path;
        std::string icon_source;
        bool auto_allowed = false;
        if (store != nullptr) {
            const auto use_cover = [&](const GameLibrary::Store::Cover& cover, const char* source) {
                icon_path = Common::FS::PathToUTF8String(cover.path);
                entry["icon"] = fmt::format("cover-{:016x}-{}-{}", program_id, source, cover.mtime);
                icon_source = source;
            };
            if (const auto cover = store->FindCover(program_id, false)) {
                use_cover(*cover, "user");
            } else if (!icon.empty()) {
                icon_path = Common::FS::PathToUTF8String(store->IconPath(icon));
                icon_source = "game";
            } else if (const auto automatic = store->FindCover(program_id, true)) {
                use_cover(*automatic, "auto");
            }
            auto_allowed = icon.empty() && store->AutoCoverAllowed(program_id);
        }
        entry["icon_path"] = icon_path;
        entry["icon_source"] = icon_source;
        entry["cover_auto_allowed"] = auto_allowed;
        entry["group"] = game.group;
        entry["favorite"] = game.favorite;
        entry["removable"] = game.removable;
        // Save history (eg_bridge.h "Save history").
        const auto history = GetHost().LibraryHistory(program_id);
        entry["last_session"] = history.last_session;
        entry["last_session_played"] = history.last_session_played;
        entry["last_picture"] = history.last_picture;
        list.push_back(std::move(entry));
    }
    return DupJson(list);
}

bool eg_library_set_cover(const char* program_id, const char* path, bool automatic) {
    const u64 id = ProgramId(program_id);
    const auto store = GetHost().LibraryStore();
    if (id == 0 || store == nullptr) {
        return false;
    }
    std::vector<u8> bytes;
    if (const std::string file = Str(path); !file.empty()) {
        const auto data = Common::FS::ReadStringFromFile(Common::FS::ToU8String(file),
                                                         Common::FS::FileType::BinaryFile);
        if (data.empty()) {
            return false;
        }
        bytes.assign(data.begin(), data.end());
    }
    const bool ok = store->SetCover(id, bytes, automatic);
    Queue([] { NativeShell::LibraryChanged(); });
    return ok;
}

bool eg_library_scanning(void) {
    return GetHost().LibraryScanning();
}

void eg_library_refresh(void) {
    Queue([] { GetHost().LibraryRefresh(); });
}

char* eg_library_recent_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& path : GetHost().LibraryRecent()) {
        list.push_back(path);
    }
    return DupJson(list);
}

void eg_library_add(const char* paths_json) {
    Queue([paths = StringList(paths_json)] { GetHost().LibraryAdd(paths); });
}

void eg_library_remove(const char* path) {
    Queue([file = Str(path)] { GetHost().LibraryRemove(file); });
}

void eg_library_set_favorite(const char* program_id, bool favorite) {
    Queue([id = ProgramId(program_id), favorite] { GetHost().LibrarySetFavorite(id, favorite); });
}

void eg_library_set_user_title(const char* path, const char* program_id, const char* title) {
    Queue([file = Str(path), id = ProgramId(program_id), name = Str(title)] {
        GetHost().LibrarySetUserTitle(file, id, name);
    });
}

void eg_library_set_addon_enabled(const char* program_id, const char* name, const char* version,
                                  bool enabled) {
    Queue([id = ProgramId(program_id), addon = Str(name), addon_version = Str(version), enabled] {
        if (!GetHost().LibrarySetAddOnEnabled(id, addon, addon_version, enabled)) {
            NativeShell::Message(1, fmt::format("The add-on “{}” could not be changed.", addon));
        }
    });
}

void eg_library_open_save_data(const char* program_id, const char* path) {
    Queue([id = ProgramId(program_id), file = Str(path)] { GetHost().LibraryOpenSaveData(id, file); });
}

void eg_library_open_mod_folder(const char* program_id, const char* path) {
    Queue([id = ProgramId(program_id), file = Str(path)] { GetHost().LibraryOpenModFolder(id, file); });
}

char* eg_library_shader_cache_path(const char* program_id) {
    const u64 id = ProgramId(program_id);
    if (id == 0) {
        return Dup("");
    }
    const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir) /
                     fmt::format("{:016x}", id);
    return Dup(Common::FS::PathToUTF8String(dir));
}

} // extern "C"
