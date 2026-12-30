// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2.h"

namespace {
size_t UsedSlots() {
    return static_cast<size_t>(std::ranges::count_if(Tegra::g_nx2_semaphore_regions, [](const auto& slot) { return slot.load() != 0; }));
}
} // namespace

TEST_CASE("NX2 semaphore regions: hundreds of regions are kept", "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    // Mario Kart World and Ocarina of Time register more than 500 two-page regions.
    constexpr u64 Base = 0x2212c47000ULL;
    for (u64 i = 0; i < 600; ++i) {
        REQUIRE(Tegra::Nx2AddSemaphoreRegion(Base + i * 0x2000));
    }
    REQUIRE(Tegra::g_nx2_semaphore_region_drops.load() == 0);
    for (u64 i = 0; i < 600; ++i) {
        REQUIRE(Tegra::Nx2IsSemaphoreRegion(Base + i * 0x2000));
        REQUIRE_FALSE(Tegra::Nx2IsSemaphoreRegion(Base + i * 0x2000 + 0x1000));
    }
    // Adding one again takes no second slot.
    REQUIRE(Tegra::Nx2AddSemaphoreRegion(Base));
    REQUIRE(UsedSlots() == 600);
    for (u64 i = 0; i < 600; i += 2) {
        Tegra::Nx2RemoveSemaphoreRegion(Base + i * 0x2000);
    }
    for (u64 i = 0; i < 600; ++i) {
        REQUIRE(Tegra::Nx2IsSemaphoreRegion(Base + i * 0x2000) == (i % 2 == 1));
    }
    Tegra::Nx2ClearSemaphoreRegions();
    REQUIRE(UsedSlots() == 0);
}

TEST_CASE("NX2 semaphore regions: made and destroyed regions leave no slots behind",
          "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    constexpr u64 Base = 0x213ab47000ULL;
    for (u64 round = 0; round < 200'000; ++round) {
        const u64 start = Base + round * 0x2000;
        REQUIRE(Tegra::Nx2AddSemaphoreRegion(start));
        if (round >= 8) {
            Tegra::Nx2RemoveSemaphoreRegion(start - 8 * 0x2000);
        }
    }
    REQUIRE(Tegra::g_nx2_semaphore_region_drops.load() == 0);
    for (u64 round = 200'000 - 8; round < 200'000; ++round) {
        REQUIRE(Tegra::Nx2IsSemaphoreRegion(Base + round * 0x2000));
    }
    Tegra::Nx2ClearSemaphoreRegions();
}

TEST_CASE("NX2 semaphore regions: a full table counts what it drops", "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    constexpr u64 Base = 0x100000000ULL;
    for (u64 i = 0; i < Tegra::Nx2MaxSemaphoreRegions; ++i) {
        REQUIRE(Tegra::Nx2AddSemaphoreRegion(Base + i * 0x2000));
    }
    REQUIRE_FALSE(Tegra::Nx2AddSemaphoreRegion(Base + Tegra::Nx2MaxSemaphoreRegions * 0x2000));
    REQUIRE(Tegra::g_nx2_semaphore_region_drops.load() == 1);
    for (u64 i = 0; i < Tegra::Nx2MaxSemaphoreRegions; ++i) {
        REQUIRE(Tegra::Nx2IsSemaphoreRegion(Base + i * 0x2000));
    }
    Tegra::Nx2ClearSemaphoreRegions();
    REQUIRE(Tegra::g_nx2_semaphore_region_drops.load() == 0);
}

TEST_CASE("NX2 semaphore mirror: a second-page release maps to the same word of the first page",
          "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    constexpr u64 Start = 0x2212c47000ULL;
    REQUIRE(Tegra::Nx2AddSemaphoreRegion(Start));
    REQUIRE(Tegra::Nx2SemaphoreMirror(Start + 0x1000) == Start);
    REQUIRE(Tegra::Nx2SemaphoreMirror(Start + 0x1ffc) == Start + 0xffc);
    REQUIRE(Tegra::Nx2SemaphoreMirror(Start + 0x10) == 0);   // the first page itself
    REQUIRE(Tegra::Nx2SemaphoreMirror(Start + 0x2000) == 0); // past the region
    REQUIRE(Tegra::Nx2SemaphoreMirror(0x800) == 0);
    REQUIRE(Tegra::Nx2InSemaphoreFirstPage(Start + 0xffc));
    REQUIRE_FALSE(Tegra::Nx2InSemaphoreFirstPage(Start + 0x1000));
    Tegra::Nx2RemoveSemaphoreRegion(Start);
    REQUIRE(Tegra::Nx2SemaphoreMirror(Start + 0x1000) == 0);
    Tegra::Nx2ClearSemaphoreRegions();
}
