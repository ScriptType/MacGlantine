// SPDX-License-Identifier: GPL-3.0-or-later

#include <bit>
#include <limits>
#include <tuple>
#include <catch2/catch_test_macros.hpp>

#include "video_core/buffer_cache/buffer_cache_base.h"

TEST_CASE("Compute storage bindings cover every shader descriptor and mask bit",
          "[video_core][compute_storage]") {
    using State = VideoCommon::BufferCacheChannelInfo;
    constexpr size_t count = std::tuple_size_v<decltype(State::compute_storage_buffers)>;
    STATIC_REQUIRE(count == Shader::Info::MAX_SSBOS);
    STATIC_REQUIRE(count <= std::numeric_limits<decltype(State::enabled_compute_storage_buffers)>::digits);
    STATIC_REQUIRE(count <= std::numeric_limits<decltype(State::written_compute_storage_buffers)>::digits);
    std::array<VideoCommon::Binding, count> bindings{};
    u64 enabled{};
    u64 written{};
    for (u32 index = 0; index < count; ++index) {
        bindings[index].size = index + 1;
        enabled |= u64{1} << index;
        written |= u64{index % 2} << index;
    }
    size_t visited{};
    while (enabled != 0) {
        const u32 index = static_cast<u32>(std::countr_zero(enabled));
        REQUIRE(bindings[index].size == index + 1);
        REQUIRE(((written >> index) & 1) == index % 2);
        enabled &= enabled - 1;
        ++visited;
    }
    REQUIRE(visited == count);
}

TEST_CASE("NVN storage descriptor slots are bank 0 from 0x110 + stage * 0x100, 16 bytes each",
          "[video_core]") {
    using VideoCommon::IsNvnStorageSlot;
    // Stage 4 (fragment): sixteen slots, 0x510 to 0x600.
    REQUIRE(IsNvnStorageSlot(4, 0, 0x510, false, false, true, 0x1000));
    REQUIRE(IsNvnStorageSlot(4, 0, 0x5f0, false, false, true, 0x600));
    REQUIRE(IsNvnStorageSlot(4, 0, 0x600, false, false, true, 0x1000));
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x610, false, false, true, 0x1000)); // past the stage's
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x500, false, false, true, 0x1000)); // stage 3's last
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x518, false, false, true, 0x1000)); // a slot's size word
    REQUIRE_FALSE(IsNvnStorageSlot(4, 1, 0x510, false, false, true, 0x1000)); // another bank
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x510, true, false, true, 0x1000));  // a table's entry
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x510, false, true, true, 0x1000));  // written
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x510, false, false, false, 0x1000)); // bank not bound
    REQUIRE_FALSE(IsNvnStorageSlot(4, 0, 0x5f0, false, false, true, 0x5ff)); // bank ends in it
    REQUIRE(IsNvnStorageSlot(0, 0, 0x110, false, false, true, 0x120));
    REQUIRE_FALSE(IsNvnStorageSlot(0, 0, 0x100, false, false, true, 0x1000));
}

TEST_CASE("An NVN slot's declared size only extends a native binding", "[video_core]") {
    using VideoCommon::NvnDeclaredSizeExtends;
    constexpr u64 Bare = u64{64} << 20;
    constexpr u64 Layout = u64{512} << 20;
    REQUIRE(NvnDeclaredSizeExtends(u64{130} << 20, Bare, Layout));
    REQUIRE(NvnDeclaredSizeExtends(Layout, Bare, Layout));
    REQUIRE_FALSE(NvnDeclaredSizeExtends(Bare, Bare, Layout));       // not more than the bare range
    REQUIRE_FALSE(NvnDeclaredSizeExtends(0x1000, Bare, Layout));     // smaller: the bare range stays
    REQUIRE_FALSE(NvnDeclaredSizeExtends(Layout + 1, Bare, Layout)); // past the mapping
    REQUIRE_FALSE(NvnDeclaredSizeExtends((u64{1} << 32) | (u64{130} << 20), Bare, Layout)); // no size
    REQUIRE_FALSE(NvnDeclaredSizeExtends(0, Bare, Layout));
}
