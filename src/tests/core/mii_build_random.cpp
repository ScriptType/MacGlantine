// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/mii/mii_types.h"
#include "core/hle/service/mii/types/core_data.h"
#include "core/hle/service/mii/types/raw_data.h"

using namespace Service::Mii;

// The 18-entry random tables are ordered gender, race, age; BuildRandom indexed them as
// 3 * age + 9 * gender + race and so drew a Mii's parts from another row's choices.
TEST_CASE("BuildRandom draws from the table row of its gender, race and age", "[core][mii]") {
    for (u32 gender = 0; gender < 2; ++gender) {
        for (u32 race = 0; race < 3; ++race) {
            for (u32 age = 0; age < 3; ++age) {
                const std::size_t index = 9 * gender + 3 * race + age;
                const auto& faceline = RawData::RandomMiiFaceline.at(index);
                REQUIRE(faceline.gender == gender);
                REQUIRE(faceline.race == race);
                REQUIRE(faceline.age == age);
                const auto& hair = RawData::RandomMiiHairType.at(index);
                const auto& eye = RawData::RandomMiiEyeType.at(index);
                for (int round = 0; round < 64; ++round) {
                    CoreData data{};
                    data.BuildRandom(static_cast<Age>(age), static_cast<Gender>(gender),
                                     static_cast<Race>(race));
                    const auto in = [](const auto& row, u32 value) {
                        // GetRandomValue's range includes its maximum, so the entry after the
                        // row's last value is drawn too.
                        const auto end = row.values.begin() + row.values_count + 1;
                        return std::find(row.values.begin(), end, value) != end;
                    };
                    CHECK(in(faceline, static_cast<u32>(data.GetFacelineType())));
                    CHECK(in(hair, static_cast<u32>(data.GetHairType())));
                    CHECK(in(eye, static_cast<u32>(data.GetEyeType())));
                }
            }
        }
    }
}
