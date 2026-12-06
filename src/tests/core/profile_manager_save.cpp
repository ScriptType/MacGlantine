// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <system_error>

#include <catch2/catch_test_macros.hpp>

#include "common/fs/path_util.h"
#include "common/settings.h"
#include "common/uuid.h"
#include "core/hle/service/acc/profile_manager.h"

namespace {

using Common::FS::EdenPath;
using Service::Account::ProfileManager;

// A NAND of its own in the temporary folder; the path is put back afterwards.
struct NandFixture {
    NandFixture() {
        std::random_device random;
        do {
            nand = std::filesystem::temp_directory_path() /
                   ("eden-profile-save-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(nand));
        Common::FS::SetEdenPath(EdenPath::NANDDir, nand);
        Settings::values.current_user = 0;
    }
    ~NandFixture() {
        std::error_code error;
        std::filesystem::create_directories(previous_nand, error);
        Common::FS::SetEdenPath(EdenPath::NANDDir, previous_nand);
        Settings::values.current_user = previous_user;
        std::filesystem::remove_all(nand, error);
    }

    std::filesystem::path ProfilesDat() const {
        return nand / "system/save/8000000000000010/su/avators/profiles.dat";
    }

    const std::filesystem::path previous_nand = Common::FS::GetEdenPath(EdenPath::NANDDir);
    const s32 previous_user = Settings::values.current_user.GetValue();
    std::filesystem::path nand;
};

// profiles.dat was removed and then written in place, so a process that ended in between left it
// missing or empty, and the next start made a new random user: every game lost its save.
TEST_CASE("profiles.dat is replaced whole", "[core][acc]") {
    NandFixture fixture;
    std::optional<Common::UUID> first;
    {
        ProfileManager manager;
        first = manager.GetUser(0);
        REQUIRE(first.has_value());
        REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
        manager.WriteUserSaveFile();
    }
    const auto temporary = std::filesystem::path{fixture.ProfilesDat().string() + ".tmp"};
    CHECK_FALSE(std::filesystem::exists(temporary));

    // A write that a kill stopped part way leaves its temporary behind: the users are as before.
    std::ofstream{temporary, std::ios::binary | std::ios::trunc} << "part of a write";
    {
        ProfileManager manager;
        CHECK(manager.GetUserCount() == 2);
        CHECK(manager.GetUser(0) == first);
        REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Third").IsSuccess());
        manager.WriteUserSaveFile();
    }
    CHECK_FALSE(std::filesystem::exists(temporary));
    ProfileManager manager;
    CHECK(manager.GetUserCount() == 3);
    CHECK(manager.GetUser(0) == first);
}

TEST_CASE("A truncated profiles.dat is kept beside the new one", "[core][acc]") {
    NandFixture fixture;
    const auto path = fixture.ProfilesDat();
    std::filesystem::create_directories(path.parent_path());
    std::ofstream{path, std::ios::binary | std::ios::trunc} << "short";

    std::optional<Common::UUID> made;
    {
        ProfileManager manager;
        REQUIRE(manager.GetUserCount() == 1);
        made = manager.GetUser(0);
    }
    const auto unreadable = std::filesystem::path{path.string() + ".unreadable"};
    REQUIRE(std::filesystem::exists(unreadable));
    CHECK(std::filesystem::file_size(unreadable) == 5);

    ProfileManager manager;
    CHECK(manager.GetUserCount() == 1);
    CHECK(manager.GetUser(0) == made);
}

// A profiles.dat that is there but won't open still names the users whose saves are on disk.
TEST_CASE("A profiles.dat that won't open is left alone", "[core][acc]") {
    NandFixture fixture;
    const auto path = fixture.ProfilesDat();
    // A folder in its place: something is there, but not a file that can be read.
    REQUIRE(std::filesystem::create_directories(path / "held"));
    const auto saves = fixture.nand / "user/save/0000000000000000/11111111111111111111111111111111";
    REQUIRE(std::filesystem::create_directories(saves / "01007EF00011E000"));
    std::ofstream{saves / "01007EF00011E000/game_data.sav"} << "save";

    ProfileManager manager;
    CHECK(manager.GetOpenUserCount() == 1);
    REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
    manager.WriteUserSaveFile();
    CHECK(std::filesystem::exists(path / "held"));
    CHECK_FALSE(std::filesystem::exists(path.string() + ".tmp"));
    CHECK(manager.FindOrphanedProfiles().empty());
    CHECK(std::filesystem::exists(saves / "01007EF00011E000/game_data.sav"));
}

// ResetUserSaveFile read the users back closed; the frontends reset once the config names the
// NAND, so a game found no open user. A reset now opens the current user, and makes the default
// one on an empty NAND, as the constructor does. (Tests of upstream's profile_manager_reset.cpp.)
TEST_CASE("A profile reset on an empty NAND makes and opens the default user", "[core][acc]") {
    NandFixture fixture;
    ProfileManager manager;
    // The configured NAND holds no profiles yet.
    std::error_code error;
    std::filesystem::remove_all(fixture.nand / "system", error);

    manager.ResetUserSaveFile();
    CHECK(manager.GetUserCount() == 1);
    CHECK(manager.GetOpenUserCount() == 1);
}

TEST_CASE("A profile reset opens the current user", "[core][acc]") {
    NandFixture fixture;
    ProfileManager manager;
    REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
    manager.WriteUserSaveFile();
    REQUIRE(manager.GetUserCount() == 2);

    Settings::values.current_user = 1;
    manager.ResetUserSaveFile();
    REQUIRE(manager.GetOpenUserCount() == 1);
    const auto second = manager.GetUser(1);
    REQUIRE(second.has_value());
    CHECK(manager.GetOpenUsers()[0] == *second);
    CHECK(manager.GetLastOpenedUser() == *second);

    // Another user chosen afterwards (the shell's user list) is the only open one at the next boot.
    Settings::values.current_user = 0;
    manager.OpenCurrentUser();
    REQUIRE(manager.GetOpenUserCount() == 1);
    CHECK(manager.GetOpenUsers()[0] == *manager.GetUser(0));
    CHECK(manager.GetLastOpenedUser() == *manager.GetUser(0));
}

} // namespace
