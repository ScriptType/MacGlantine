// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/loader/deconstructed_rom_directory.h"
#include "tests/core/nup_test_builder.h"

namespace {

using Dir = std::shared_ptr<FileSys::VectorVfsDirectory>;

Dir MakeDir(const Dir& parent, std::string name) {
    auto dir = std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector<FileSys::VirtualFile>{}, std::vector<FileSys::VirtualDir>{}, std::move(name),
        parent);
    if (parent) {
        parent->AddDirectory(dir);
    }
    return dir;
}

FileSys::VirtualFile AddFile(const Dir& dir, std::string name, std::vector<u8> data) {
    auto file = std::make_shared<FileSys::VectorVfsFile>(std::move(data), std::move(name), dir);
    dir->AddFile(file);
    return file;
}

FileSys::VirtualFile AddExeFS(const Dir& package, std::size_t main_size) {
    const auto exefs = MakeDir(package, "exefs");
    AddFile(exefs, "main.npdm", Tests::MakeNpdm(true));
    return AddFile(exefs, "main", std::vector<u8>(main_size, 0x5a));
}

} // namespace

TEST_CASE("A loose dump's display version comes from its newest product tag", "[core][loader]") {
    const auto game = MakeDir(nullptr, "game");
    const auto main = AddExeFS(game, 0x100);
    const auto romfs = MakeDir(game, "romfs");
    const auto resource = MakeDir(MakeDir(romfs, "System"), "Resource");
    AddFile(resource, "ResourceSizeTable.Product.110.rsizetable.zs", {1});
    std::string version;
    SECTION("The resource size table alone") {
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        REQUIRE(loader.ReadDisplayVersion(version) == Loader::ResultStatus::Success);
        CHECK(version == "1.1.0");
    }
    SECTION("A newer game data list") {
        const auto game_data = MakeDir(romfs, "GameData");
        AddFile(game_data, "GameDataList.Product.320.byml.zs", {1});
        AddFile(game_data, "GameDataList.Product.32x.byml.zs", {1});
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        REQUIRE(loader.ReadDisplayVersion(version) == Loader::ResultStatus::Success);
        CHECK(version == "3.2.0");
    }
}

// Some base dumps carry only the executable and leave every file in an update.
TEST_CASE("A loose base without a RomFS uses the newest update's of the same build",
          "[core][loader]") {
    const auto root = MakeDir(nullptr, "root");
    const auto main = AddExeFS(MakeDir(root, "base"), 0x300);
    const auto updates = MakeDir(root, "updates");
    const auto old_update = MakeDir(updates, "65536");
    AddFile(MakeDir(old_update, "romfs"), "old.bin", {1});
    const auto update = MakeDir(updates, "655360");
    AddFile(MakeDir(update, "romfs"), "data.bin", {1, 2, 3});
    MakeDir(updates, "notes");
    AddFile(MakeDir(MakeDir(updates, "999999_old"), "romfs"), "backup.bin", {1});
    FileSys::VirtualFile romfs;
    SECTION("Same build: the update's data is used") {
        AddExeFS(update, 0x300);
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        REQUIRE(loader.ReadRomFS(romfs) == Loader::ResultStatus::Success);
        // The newest update's, not the older one's.
        const auto extracted = FileSys::ExtractRomFS(romfs);
        REQUIRE(extracted != nullptr);
        CHECK(extracted->GetFile("data.bin") != nullptr);
        CHECK(extracted->GetFile("old.bin") == nullptr);
    }
    SECTION("An update without an executable cannot be compared: refused") {
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        CHECK(loader.ReadRomFS(romfs) == Loader::ResultStatus::ErrorNoRomFS);
    }
    SECTION("Another build: refused") {
        AddExeFS(update, 0x400);
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        CHECK(loader.ReadRomFS(romfs) == Loader::ResultStatus::ErrorNoRomFS);
    }
    SECTION("A RomFS next to the base wins") {
        AddExeFS(update, 0x400);
        AddFile(MakeDir(std::static_pointer_cast<FileSys::VectorVfsDirectory>(
                            main->GetContainingDirectory()->GetParentDirectory()),
                        "romfs"),
                "base.bin", {7});
        Loader::AppLoader_DeconstructedRomDirectory loader{main};
        CHECK(loader.ReadRomFS(romfs) == Loader::ResultStatus::Success);
    }
}
