// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Users (eg_bridge.h, "Users"): the console's user profiles (names, pictures, which one plays).
// Only the account service's ProfileManager and the settings; no UI toolkit.
//
// Removing a user removes the profile, not its save data (the saves stay in the user's folder
// in the NAND), so a removed user can be put back with the same id and finds its saves again.

#include <algorithm>
#include <filesystem>
#include <string>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/uuid.h"
#include "core/core.h"
#include "core/hle/service/acc/profile_manager.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

namespace {

using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Str;
using Service::Account::ProfileManager;

constexpr std::size_t MaxNameBytes = 32;

ProfileManager& Profiles() {
    return GetHost().System().GetProfileManager();
}

std::filesystem::path ImagePath(const Common::UUID& uuid) {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir) /
           fmt::format("system/save/8000000000000010/su/avators/{}.jpg", uuid.FormattedString());
}

std::string Name(const ProfileManager& profiles, const Common::UUID& uuid) {
    Service::Account::ProfileBase profile{};
    if (!profiles.GetProfileBase(uuid, profile)) {
        return {};
    }
    return Common::StringFromFixedZeroTerminatedBuffer(
        reinterpret_cast<const char*>(profile.username.data()), profile.username.size());
}

/// Users are changed while the app is idle: a running game has its user open.
const char* Refusal() {
    if (!NativeShell::Started()) {
        return "MacGlantine is still starting.";
    }
    if (GetHost().Orphaned()) {
        return "Relaunch MacGlantine first (the previous game had to be force-stopped).";
    }
    if (!GetHost().Idle()) {
        return "Stop the running game to edit user profiles.";
    }
    if (!GetHost().OwnSaves()) {
        return GetHost().SavesInUse();
    }
    return nullptr;
}

/// The name as the profile stores it: trimmed, at most 32 bytes of whole UTF-8 characters.
std::string CleanName(std::string name) {
    const auto first = name.find_first_not_of(" \t\n");
    const auto last = name.find_last_not_of(" \t\n");
    name = first == std::string::npos ? std::string{} : name.substr(first, last - first + 1);
    if (name.size() > MaxNameBytes) {
        std::size_t end = MaxNameBytes;
        while (end > 0 && (static_cast<unsigned char>(name[end]) & 0xC0) == 0x80) {
            --end; // Not inside a character
        }
        name.resize(end);
    }
    return name;
}

std::optional<Common::UUID> ParseUuid(const std::string& text) {
    // FormattedString form: 8-4-4-4-12 hex digits.
    std::string hex;
    for (const char c : text) {
        if (c != '-') {
            hex.push_back(c);
        }
    }
    if (hex.size() != 32 ||
        !std::all_of(hex.begin(), hex.end(), [](unsigned char c) { return std::isxdigit(c); })) {
        return std::nullopt;
    }
    const Common::UUID uuid{text};
    return uuid.IsValid() ? std::optional{uuid} : std::nullopt;
}

/// Copies a prepared JPEG to the user's picture ("" = leave the picture as it is).
bool StoreImage(const Common::UUID& uuid, const std::string& source) {
    if (source.empty()) {
        return true;
    }
    const auto target = ImagePath(uuid);
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
        LOG_ERROR(Frontend, "User picture folder {}: {}", target.parent_path().string(),
                  ec.message());
        return false;
    }
    std::filesystem::copy_file(std::filesystem::path{Common::FS::ToU8String(source)}, target,
                               std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        LOG_ERROR(Frontend, "User picture {}: {}", target.string(), ec.message());
        return false;
    }
    return true;
}

void Saved() {
    Profiles().WriteUserSaveFile();
    GetHost().SaveConfig();
    NativeShell::SettingsChanged();
}

} // namespace

extern "C" {

char* eg_users_json(void) {
    auto& profiles = Profiles();
    auto users = nlohmann::json::array();
    const std::size_t count = profiles.GetUserCount();
    for (std::size_t index = 0; index < count; ++index) {
        const auto uuid = profiles.GetUser(index);
        if (!uuid) {
            continue;
        }
        const auto image = ImagePath(*uuid);
        std::error_code ec;
        users.push_back({{"index", index},
                         {"uuid", uuid->FormattedString()},
                         {"name", Name(profiles, *uuid)},
                         {"image", std::filesystem::is_regular_file(image, ec)
                                       ? Common::FS::PathToUTF8String(image)
                                       : std::string{}}});
    }
    const char* refusal = Refusal();
    return DupJson({{"current", std::clamp<int>(Settings::values.current_user.GetValue(), 0,
                                                std::max<int>(static_cast<int>(count) - 1, 0))},
                    {"max", Service::Account::MAX_USERS},
                    {"locked", refusal != nullptr ? refusal : ""},
                    {"users", std::move(users)}});
}

char* eg_users_add(const char* name_text, const char* image_path, const char* uuid_text) {
    if (const char* refusal = Refusal()) {
        return Dup(refusal);
    }
    auto& profiles = Profiles();
    const std::string name = CleanName(Str(name_text));
    if (name.empty()) {
        return Dup("Enter a username.");
    }
    if (profiles.GetUserCount() >= Service::Account::MAX_USERS) {
        return Dup("Up to 8 user profiles are supported.");
    }
    // An id is given when a removed user is put back.
    Common::UUID uuid = Common::UUID::MakeRandom();
    if (const std::string wanted = Str(uuid_text); !wanted.empty()) {
        const auto parsed = ParseUuid(wanted);
        if (!parsed || profiles.UserExists(*parsed)) {
            return Dup("Could not restore this user.");
        }
        uuid = *parsed;
    }
    if (profiles.CreateNewUser(uuid, name).IsError()) {
        return Dup("Could not add user.");
    }
    const bool image = StoreImage(uuid, Str(image_path));
    Saved();
    return Dup(image ? "" : "User added, but the profile picture couldn't be saved.");
}

char* eg_users_rename(const char* uuid_text, const char* name_text) {
    if (const char* refusal = Refusal()) {
        return Dup(refusal);
    }
    auto& profiles = Profiles();
    const auto uuid = ParseUuid(Str(uuid_text));
    const std::string name = CleanName(Str(name_text));
    Service::Account::ProfileBase profile{};
    if (!uuid || !profiles.GetProfileBase(*uuid, profile)) {
        return Dup("This user no longer exists.");
    }
    if (name.empty()) {
        return Dup("Enter a username.");
    }
    profile.username.fill(0);
    std::copy(name.begin(), name.end(), profile.username.begin());
    if (!profiles.SetProfileBase(*uuid, profile)) {
        return Dup("The name could not be changed.");
    }
    Saved();
    return Dup("");
}

char* eg_users_set_image(const char* uuid_text, const char* image_path) {
    if (const char* refusal = Refusal()) {
        return Dup(refusal);
    }
    const auto uuid = ParseUuid(Str(uuid_text));
    if (!uuid || !Profiles().UserExists(*uuid)) {
        return Dup("This user no longer exists.");
    }
    if (!StoreImage(*uuid, Str(image_path))) {
        return Dup("The picture could not be saved.");
    }
    NativeShell::SettingsChanged();
    return Dup("");
}

char* eg_users_remove(const char* uuid_text) {
    if (const char* refusal = Refusal()) {
        return Dup(refusal);
    }
    auto& profiles = Profiles();
    const auto uuid = ParseUuid(Str(uuid_text));
    const auto index = uuid ? profiles.GetUserIndex(*uuid) : std::nullopt;
    if (!index) {
        return Dup("This user no longer exists.");
    }
    if (profiles.GetUserCount() <= 1) {
        return Dup("At least one user profile is required.");
    }
    const int current = Settings::values.current_user.GetValue();
    if (!profiles.RemoveProfileAtIndex(*index)) {
        return Dup("The user could not be removed.");
    }
    // The user who plays stays the same person; if that one was removed, the first plays.
    if (current == static_cast<int>(*index)) {
        Settings::values.current_user = 0;
    } else if (current > static_cast<int>(*index)) {
        Settings::values.current_user = current - 1;
    }
    Saved();
    profiles.ResetUserSaveFile();
    return Dup("");
}

void eg_users_select(int32_t index) {
    if (Refusal() != nullptr) {
        return;
    }
    const auto count = static_cast<int>(Profiles().GetUserCount());
    if (index < 0 || index >= count) {
        return;
    }
    Settings::values.current_user = index;
    GetHost().SaveConfig();
    NativeShell::SettingsChanged();
}

} // extern "C"
