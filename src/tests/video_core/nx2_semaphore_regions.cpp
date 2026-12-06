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

TEST_CASE("NX2 mirror shadow: mirrored values of words with direct releases stay out of guest "
          "memory",
          "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    auto& shadow = Tegra::Nx2MirrorShadow::Get();
    constexpr u64 Gpu = 0x213ab47000ULL;  // first page of a region
    constexpr u64 Device = 0x8123000ULL; // its device address
    REQUIRE(Tegra::Nx2AddSemaphoreRegion(Gpu));
    REQUIRE_FALSE(shadow.Any());
    // Only words with a direct release divert; a release outside a first page is none.
    REQUIRE_FALSE(shadow.Diverts(Device + 0x10));
    shadow.NoteDirectRelease(Device + 0x2010, Gpu + 0x2010, 1);
    REQUIRE_FALSE(shadow.Diverts(Device + 0x2010));
    shadow.NoteDirectRelease(Device + 0x10, Gpu + 0x10, 7);
    REQUIRE(shadow.Diverts(Device + 0x10));
    REQUIRE(shadow.Diverts(Device + 0x12)); // the same word
    REQUIRE_FALSE(shadow.Diverts(Device + 0x14));

    // A mirrored 12 while guest memory holds 7: GPU acquires see 12 until the guest word changes.
    shadow.Set(Device + 0x10, 12, 7);
    REQUIRE(shadow.Any());
    REQUIRE(shadow.Read(Device + 0x10, 7) == 12U);
    REQUIRE_FALSE(shadow.Read(Device + 0x14, 7));
    REQUIRE_FALSE(shadow.Read(Device + 0x10, 8)); // a CPU write or direct release is newer
    REQUIRE_FALSE(shadow.Read(Device + 0x10, 7)); // and the mirrored value is gone for good

    // A direct release drops the mirrored value.
    shadow.Set(Device + 0x10, 20, 8);
    shadow.NoteDirectRelease(Device + 0x10, Gpu + 0x10, 9);
    REQUIRE_FALSE(shadow.Read(Device + 0x10, 9));

    Tegra::Nx2ClearSemaphoreRegions();
    REQUIRE_FALSE(shadow.Any());
    REQUIRE_FALSE(shadow.Diverts(Device + 0x10));
}

TEST_CASE("NX2 mirror shadow: a combining release keeps the mirrored value combined",
          "[video_core]") {
    Tegra::Nx2ClearSemaphoreRegions();
    auto& shadow = Tegra::Nx2MirrorShadow::Get();
    constexpr u64 Gpu = 0x213ab49000ULL;
    constexpr u64 Device = 0x8200000ULL;
    REQUIRE(Tegra::Nx2AddSemaphoreRegion(Gpu));
    const auto max_with = [](u32 payload) {
        return [payload](u32 current) { return (std::max)(current, payload); };
    };
    // No mirrored value: what guest memory holds is what acquires see.
    REQUIRE(shadow.NoteCombinedRelease(Device, Gpu, 3, 5, max_with(5)) == 5);
    REQUIRE(shadow.Diverts(Device));
    // Mirrored 40 over guest 5; a max release of 9 takes guest memory to 9, acquires still see 40.
    shadow.Set(Device, 40, 5);
    REQUIRE(shadow.NoteCombinedRelease(Device, Gpu, 5, 9, max_with(9)) == 40);
    REQUIRE(shadow.Read(Device, 9) == 40U);
    // A max release of 50 passes the mirrored value.
    REQUIRE(shadow.NoteCombinedRelease(Device, Gpu, 9, 50, max_with(50)) == 50);
    REQUIRE(shadow.Read(Device, 50) == 50U);

    // A release on the GPU timeline lands later: until then the word shows the old mirrored
    // value, after it the combined one, and the write itself does not drop it.
    shadow.Set(Device, 60, 50);
    shadow.SetAfter(Device, 70, 55, 60, 50);
    REQUIRE(shadow.Read(Device, 50) == 60U);
    shadow.NoteDirectRelease(Device, Gpu, 55);
    REQUIRE(shadow.Read(Device, 55) == 70U);
    REQUIRE_FALSE(shadow.Read(Device, 50)); // the write landed: the old guest value is no state
    Tegra::Nx2ClearSemaphoreRegions();
}
