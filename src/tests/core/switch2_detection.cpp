// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/core.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "tests/core/nup_test_builder.h"

namespace {

// An "extracted" NSP: a PFS0 that holds the ExeFS files themselves (main, main.npdm).
FileSys::VirtualFile MakeExtractedNsp(const std::vector<u8>& npdm, std::string name) {
    const std::vector<std::pair<std::string, std::vector<u8>>> members{
        {"main", std::vector<u8>(0x100, 0x5a)}, {"main.npdm", npdm}};
    std::string strings;
    std::vector<u8> entries;
    std::vector<u8> data;
    for (const auto& [member, bytes] : members) {
        const u64 offset = data.size();
        const u64 size = bytes.size();
        const u32 string_offset = static_cast<u32>(strings.size());
        std::array<u8, 0x18> entry{};
        std::memcpy(entry.data(), &offset, 8);
        std::memcpy(entry.data() + 8, &size, 8);
        std::memcpy(entry.data() + 16, &string_offset, 4);
        entries.insert(entries.end(), entry.begin(), entry.end());
        strings += member;
        strings.push_back('\0');
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    strings.resize((strings.size() + 15) & ~std::size_t{15}, '\0');
    std::vector<u8> out(0x10);
    std::memcpy(out.data(), "PFS0", 4);
    const u32 count = static_cast<u32>(members.size());
    const u32 strings_size = static_cast<u32>(strings.size());
    std::memcpy(out.data() + 4, &count, 4);
    std::memcpy(out.data() + 8, &strings_size, 4);
    out.insert(out.end(), entries.begin(), entries.end());
    out.insert(out.end(), strings.begin(), strings.end());
    out.insert(out.end(), data.begin(), data.end());
    return std::make_shared<FileSys::VectorVfsFile>(std::move(out), std::move(name));
}

FileSys::VirtualFile MakeLooseMain(bool switch2) {
    auto dir = std::make_shared<FileSys::VectorVfsDirectory>();
    auto main = std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(0x100, 0x5a), "main", dir);
    dir->AddFile(main);
    dir->AddFile(
        std::make_shared<FileSys::VectorVfsFile>(Tests::MakeNpdm(switch2), "main.npdm", dir));
    // The directory owns the files; a static keeps it alive for the file's parent pointer.
    static std::vector<FileSys::VirtualDir> keep;
    keep.push_back(dir);
    return main;
}

} // namespace

// The platform is detected before the kernel memory layout and the guest clock are chosen. Only
// NUP containers and loose dumps were looked at; an NSP or XCI of a Switch 2 title booted with
// the Switch 1 layout and clock.
TEST_CASE("Switch 2 programs are detected in loose dumps and NUP containers", "[core][loader]") {
    CHECK(Core::IsSwitch2Program(MakeLooseMain(true)));
    CHECK_FALSE(Core::IsSwitch2Program(MakeLooseMain(false)));
    CHECK_FALSE(Core::IsSwitch2Program(nullptr));

    for (const bool switch2 : {true, false}) {
        Tests::NupBuilder builder;
        builder.AddPackage(0, 0x0400000000001000,
                           {{"main", {4, 5, 6, 7}, false},
                            {"main.npdm", Tests::MakeNpdm(switch2), false}},
                           {});
        CHECK(Core::IsSwitch2Program(builder.Build()) == switch2);
    }

    // A base packed without an executable: the update's program decides.
    Tests::NupBuilder update_only;
    update_only.AddPackage(0, 0, {}, {{"data.bin", {1}, false}});
    update_only.AddPackage(1, 0x0400000000001800,
                           {{"main", {4, 5, 6, 7}, false},
                            {"main.npdm", Tests::MakeNpdm(true), false}},
                           {});
    CHECK(Core::IsSwitch2Program(update_only.Build()));

    // The update's executable is the one that boots when it has one.
    Tests::NupBuilder edition;
    edition.AddPackage(0, 0x0100000000001000,
                       {{"main", {4, 5, 6, 7}, false},
                        {"main.npdm", Tests::MakeNpdm(false), false}},
                       {});
    edition.AddPackage(1, 0x0400000000001800,
                       {{"main", {4, 5, 6, 7}, false},
                        {"main.npdm", Tests::MakeNpdm(true), false}},
                       {});
    CHECK(Core::IsSwitch2Program(edition.Build()));
}

TEST_CASE("Switch 2 programs are detected in NSP containers", "[core][loader]") {
    CHECK(Core::IsSwitch2Program(MakeExtractedNsp(Tests::MakeNpdm(true), "game.nsp")));
    CHECK_FALSE(Core::IsSwitch2Program(MakeExtractedNsp(Tests::MakeNpdm(false), "game.nsp")));
    // A container that cannot be read is not taken for a Switch 2 program (and does not crash),
    // with or without a folder around it.
    const auto garbage = [](std::string name) {
        return std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(0x400, 0xa5),
                                                        std::move(name));
    };
    CHECK_FALSE(Core::IsSwitch2Program(garbage("broken.nsp")));
    CHECK_FALSE(Core::IsSwitch2Program(garbage("broken.nsz")));
    CHECK_FALSE(Core::IsSwitch2Program(garbage("broken.xci")));
    CHECK_FALSE(Core::IsSwitch2Program(garbage("broken.xcz")));
}
