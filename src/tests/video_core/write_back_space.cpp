// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/texture_cache/write_back_space.h"

namespace {
/// An address space that maps one GPU range, to one device range or to two.
struct FakeMemory {
    u64 gpu{};
    u64 device{};
    u64 size{};
    bool one_range{true};

    std::optional<u64> GpuToCpuAddress(u64 address) const {
        if (address < gpu || address - gpu >= size) {
            return std::nullopt;
        }
        return device + (address - gpu);
    }
    bool IsContinuousRange(u64 address, u64 length) const {
        return one_range && address >= gpu && length <= size - (address - gpu);
    }
};
using Live = std::vector<std::pair<size_t, std::shared_ptr<FakeMemory>>>;
} // Anonymous namespace

TEST_CASE("A downloaded image is written back through its own address space",
          "[video_core][write_back_space]") {
    const auto own = std::make_shared<FakeMemory>(0x10000, 0x500000, 0x4000);
    const auto other = std::make_shared<FakeMemory>(0x10000, 0x900000, 0x4000);
    const Live live{{7, other}, {3, own}};
    bool fallback = true;
    // Its own address space, whatever the image's shape and whoever else maps the range.
    REQUIRE(VideoCommon::ChooseWriteBackMemory<FakeMemory>(live, 3, false, 0x10000, 0x500000,
                                                          0x4000, fallback) == own);
    REQUIRE_FALSE(fallback);
}

TEST_CASE("A closed address space's image is written back only through a full, single mapping",
          "[video_core][write_back_space]") {
    const auto elsewhere = std::make_shared<FakeMemory>(0x10000, 0x900000, 0x4000);
    const auto partial = std::make_shared<FakeMemory>(0x10000, 0x500000, 0x2000);
    const auto split = std::make_shared<FakeMemory>(0x10000, 0x500000, 0x4000, false);
    const auto same = std::make_shared<FakeMemory>(0x10000, 0x500000, 0x4000);
    bool fallback = false;

    // Other memory at the image's GPU address, part of the image, or more than one device range:
    // nobody writes it.
    const Live none{{1, elsewhere}, {2, partial}, {4, split}};
    REQUIRE(VideoCommon::ChooseWriteBackMemory<FakeMemory>(none, 3, true, 0x10000, 0x500000, 0x4000,
                                                          fallback) == nullptr);
    REQUIRE_FALSE(fallback);

    const Live with_same{{1, elsewhere}, {2, partial}, {4, split}, {5, same}};
    REQUIRE(VideoCommon::ChooseWriteBackMemory<FakeMemory>(with_same, 3, true, 0x10000, 0x500000,
                                                          0x4000, fallback) == same);
    REQUIRE(fallback);

    // A sparse, non-contiguous or remapped image never goes through a fallback.
    REQUIRE(VideoCommon::ChooseWriteBackMemory<FakeMemory>(with_same, 3, false, 0x10000, 0x500000,
                                                          0x4000, fallback) == nullptr);
    REQUIRE_FALSE(fallback);
}
