// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/file_sys/nup_container.h"
#include "tests/core/nup_test_builder.h"

namespace {

using Member = Tests::NupBuilder::Member;

// A game's .zs file: the zstd frame magic, then filler that compresses (so a packer stores it
// zstd-coded). A damaged one has its first bytes zeroed.
std::vector<u8> ZsContent(u8 fill, std::size_t size, bool damaged) {
    std::vector<u8> out(size, fill);
    const std::array<u8, 4> magic{0x28, 0xB5, 0x2F, 0xFD};
    std::copy(magic.begin(), magic.end(), out.begin());
    if (damaged) {
        std::fill_n(out.begin(), 64, u8{0});
    }
    return out;
}

} // namespace

TEST_CASE("A NUP package's ExeFS folder with nothing in it counts as absent", "[core][nup]") {
    Tests::NupBuilder builder;
    builder.AddPackage(0, 0, {}, {{"data.bin", {1, 2, 3}, false}});
    builder.AddPackage(1, 0x0400000000001800,
                       {{"main", {4, 5, 6, 7}, false}, {"main.npdm", Tests::MakeNpdm(true), false}},
                       {});
    FileSys::NupContainer nup{builder.Build()};
    REQUIRE(nup.GetStatus() == Loader::ResultStatus::Success);
    CHECK(nup.GetExeFSDir(0) == nullptr);
    const auto exefs = nup.GetExeFSDir(1);
    REQUIRE(exefs != nullptr);
    CHECK(exefs->GetFile("main") != nullptr);
    CHECK(exefs->GetFile("main.npdm") != nullptr);
}

TEST_CASE("A damaged .zs member of a NUP RomFS is served from a sound sibling", "[core][nup]") {
    const auto floor = ZsContent(0x11, 4096, true);
    const auto wall = ZsContent(0x22, 4096, false);
    const auto far = ZsContent(0x33, 9000, false);
    const auto alone = ZsContent(0x44, 4096, true);
    Tests::NupBuilder builder;
    builder.AddPackage(0, 0x0400000000001000,
                       {{"main", {4, 5, 6, 7}, false}, {"main.npdm", Tests::MakeNpdm(true), false}},
                       {{"CmnTex_Map_Soil_Floor_D_Nrm.bntx.zs", floor, true},
                        {"CmnTex_Map_Soil_Wall_D_Nrm.bntx.zs", wall, true},
                        {"CmnTex_Obj_Rock_Nrm.bntx.zs", far, true},
                        {"CmnTex_Map_Soil_Floor_D_Alb.bntx.zs", alone, true},
                        {"plain.bin", {9, 9, 9}, false}});
    FileSys::NupContainer nup{builder.Build()};
    REQUIRE(nup.GetStatus() == Loader::ResultStatus::Success);
    const auto romfs = nup.GetRomFSDir(0);
    REQUIRE(romfs != nullptr);
    const auto read = [&](const char* name) {
        const auto file = romfs->GetFile(name);
        REQUIRE(file != nullptr);
        return file->ReadAllBytes();
    };
    // The sibling of the same kind (_Nrm.bntx.zs) with the longest common prefix stands in.
    CHECK(read("CmnTex_Map_Soil_Floor_D_Nrm.bntx.zs") == wall);
    CHECK(read("CmnTex_Map_Soil_Wall_D_Nrm.bntx.zs") == wall);
    CHECK(read("CmnTex_Obj_Rock_Nrm.bntx.zs") == far);
    // No sibling of its kind: served as stored.
    CHECK(read("CmnTex_Map_Soil_Floor_D_Alb.bntx.zs") == alone);
    CHECK(read("plain.bin") == std::vector<u8>{9, 9, 9});
    CHECK(romfs->GetFiles().size() == 5);
}
