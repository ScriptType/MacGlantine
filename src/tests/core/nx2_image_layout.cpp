// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/nx2_image_layout.h"

namespace {

constexpr std::array<u32, 16> ColorPreference{
    0, 2, (2160U - 1) << 16 | (3840U - 1), 0, 7, 240, 1, 1,
};

}

TEST_CASE("Native color image requirements accept page-aligned storage", "[nx2_image_layout]") {
    const auto layout = Service::Nx2CalculateNativeImageRequirements(ColorPreference, 1);
    REQUIRE(layout.width == 3840);
    REQUIRE(layout.height == 2160);
    REQUIRE(layout.pitch == 0x3C00);
    REQUIRE(layout.block_height_log2 == 7);
    REQUIRE(layout.size == 0x1FE0000);
    REQUIRE(layout.alignment == 0x1000);
    REQUIRE(0x1000 + layout.size <= 0x3000000);
    // The layout of the image itself keeps its block alignment.
    REQUIRE(Service::Nx2CalculateImageLayout(ColorPreference.data()).alignment == 0x2000);
}

TEST_CASE("RGB10A2 window buffers accept page-aligned offsets", "[nx2_image_layout]") {
    const std::array<u32, 16> preference{
        0, 2, (1440U - 1) << 16 | (2560U - 1), 0, 7, 160, 4, 1,
    };
    const auto layout = Service::Nx2CalculateNativeImageRequirements(preference, 1);
    REQUIRE(layout.pitch == 0x2800);
    REQUIRE(layout.size == 0xF00000);
    REQUIRE(layout.alignment == 0x1000);
    REQUIRE(Service::Nx2CalculateImageLayout(preference.data()).alignment == 0x2000);
}

TEST_CASE("Format-2 window buffers accept page-aligned offsets", "[nx2_image_layout]") {
    auto preference = ColorPreference;
    preference[7] = 2;
    const auto layout = Service::Nx2CalculateNativeImageRequirements(preference, 1);
    REQUIRE(layout.pitch == 0x3C00);
    REQUIRE(layout.block_height_log2 == 7);
    REQUIRE(layout.size == 0x1FE0000);
    REQUIRE(layout.alignment == 0x1000);
    REQUIRE((0x5FA2000 & (layout.alignment - 1)) == 0);
    REQUIRE((0x7F83000 & (layout.alignment - 1)) == 0);
    REQUIRE((0x7F83800 & (layout.alignment - 1)) != 0);
}

TEST_CASE("Other native images keep their block alignment", "[nx2_image_layout]") {
    // A pool of several images, another block-format variant, and words past the seventh.
    REQUIRE(Service::Nx2CalculateNativeImageRequirements(ColorPreference, 2).alignment == 0x2000);
    auto preference = ColorPreference;
    preference[7] = 3;
    REQUIRE(Service::Nx2CalculateNativeImageRequirements(preference, 1).alignment == 0x2000);
    preference = ColorPreference;
    preference[9] = 1;
    REQUIRE(Service::Nx2CalculateNativeImageRequirements(preference, 1).alignment == 0x2000);
}
