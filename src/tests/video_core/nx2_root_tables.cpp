// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#include "video_core/engines/maxwell_3d.h"

namespace {
using RootTables = Tegra::Engines::Maxwell3D::RootTables;

constexpr u32 SelectArgument(u32 table, u32 byte_offset) {
    return table | (byte_offset << 8);
}
} // Anonymous namespace

TEST_CASE("NX2 root tables: a select and its loads write consecutive words", "[video_core]") {
    RootTables tables;
    REQUIRE_FALSE(tables.loaded);
    // Mario Kart World: table 0, byte offset 0, eight words a select.
    tables.Select(SelectArgument(0, 0));
    for (u32 i = 0; i < 8; ++i) {
        tables.Load(0x1000 + i);
    }
    REQUIRE(tables.loaded);
    for (u32 i = 0; i < 8; ++i) {
        REQUIRE(tables.words[i] == 0x1000 + i);
    }
    REQUIRE(tables.words[8] == 0);
    REQUIRE(tables.dirty_begin == 0);
    REQUIRE(tables.dirty_end == 8);

    // Tables 1-7 lie one after another, 64 words each (banks 25-31 at byte n * 256 of bank 17).
    tables.Select(SelectArgument(7, 0xf8));
    tables.Load(0xaaaa);
    tables.Load(0xbbbb);
    tables.Load(0xcccc); // past the table: dropped
    REQUIRE(tables.words[7 * 64 + 62] == 0xaaaa);
    REQUIRE(tables.words[7 * 64 + 63] == 0xbbbb);
    REQUIRE(tables.dirty_end == RootTables::NumWords);
    tables.Select(SelectArgument(3, 0x10));
    tables.Load(0x33);
    REQUIRE(tables.words[3 * 64 + 4] == 0x33);
}

TEST_CASE("NX2 root tables: unaligned and out of range loads are dropped", "[video_core]") {
    RootTables tables;
    tables.Select(SelectArgument(2, 0x21));
    tables.Load(0x1234);
    REQUIRE_FALSE(tables.loaded);
    REQUIRE(std::ranges::all_of(tables.words, [](u32 word) { return word == 0; }));
    // The select's fields: table in bits 0-2, byte offset in bits 8-15; the rest is ignored.
    tables.Select(0xffff'00f8U | SelectArgument(0, 4));
    REQUIRE(tables.selected == 0);
    REQUIRE(tables.offset == 4);
    tables.Select(0xffff'0000U | SelectArgument(1, 4));
    tables.Load(0x77);
    REQUIRE(tables.words[1 * 64 + 1] == 0x77);
}

TEST_CASE("NX2 root tables: only changed words move the version and the dirty range",
          "[video_core]") {
    RootTables tables;
    // The first load makes the tables loaded although it writes the zero the word holds.
    tables.Select(SelectArgument(0, 8));
    tables.Load(0);
    REQUIRE(tables.loaded);
    const u64 first_version = tables.version;
    REQUIRE(first_version != 0);
    REQUIRE(tables.dirty_begin == 2);
    REQUIRE(tables.dirty_end == 3);
    // A packet took the words.
    tables.dirty_begin = RootTables::NumWords;
    tables.dirty_end = 0;
    // The same eight words again (each frame's blit parameters): nothing to send or stream.
    tables.Select(SelectArgument(0, 8));
    tables.Load(0);
    REQUIRE(tables.version == first_version);
    REQUIRE(tables.dirty_end == 0);
    tables.Select(SelectArgument(0, 8));
    tables.Load(5);
    REQUIRE(tables.version != first_version);
    REQUIRE(tables.dirty_begin == 2);
    REQUIRE(tables.dirty_end == 3);
    // The back's mirror takes a packet's words the same way.
    RootTables mirror;
    mirror.Store(tables.dirty_begin, &tables.words[tables.dirty_begin],
                 tables.dirty_end - tables.dirty_begin);
    REQUIRE(mirror.loaded);
    REQUIRE(mirror.words == tables.words);
    // Two channels' tables never share a version: the stream slices are kept for all channels.
    REQUIRE(mirror.version != tables.version);
}
