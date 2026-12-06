// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "core/file_sys/romfs.h"
#include "core/file_sys/system_archive/system_archive.h"
#include "core/file_sys/vfs/vfs.h"

// An id that is no system archive we know used to reach fmt with a null name (process abort).
TEST_CASE("An unknown system archive is not synthesized", "[core][system_archive]") {
    FileSys::VirtualFile archive;
    REQUIRE_NOTHROW(archive = FileSys::SystemArchive::SynthesizeSystemArchive(0x0100000000007FFF));
    CHECK(archive == nullptr);
}

// Switch 2 system data (ids 04...) is not installed with Switch 1 firmware, and titles abort when
// it cannot be mounted: an empty archive is served.
TEST_CASE("Missing Switch 2 system data is an empty archive", "[core][system_archive]") {
    const auto archive = FileSys::SystemArchive::SynthesizeSystemArchive(0x0400000000000849);
    REQUIRE(archive != nullptr);
    const auto root = FileSys::ExtractRomFS(archive);
    REQUIRE(root != nullptr);
    CHECK(root->GetFiles().empty());
    CHECK(root->GetSubdirectories().empty());
}
