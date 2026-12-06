// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstring>
#include <map>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "common/paged_scalar.h"

namespace {

constexpr u64 PageSize = 0x1000;

// Guest pages backed by host pages that are not neighbours: each page sits in the middle of its
// own block of canary bytes, so a copy that runs past a page end changes a canary instead of the
// next guest page.
struct PagedMemory {
    struct Block {
        std::array<u8, PageSize> before;
        std::array<u8, PageSize> page;
        std::array<u8, PageSize> after;
    };

    void Map(u64 page_address, u8 fill) {
        auto block = std::make_unique<Block>();
        block->before.fill(0xcc);
        block->page.fill(fill);
        block->after.fill(0xcc);
        blocks[page_address] = std::move(block);
    }

    u8* Translate(u64 address) {
        const auto it = blocks.find(address & ~(PageSize - 1));
        return it == blocks.end() ? nullptr : it->second->page.data() + (address & (PageSize - 1));
    }

    bool CanariesIntact() const {
        for (const auto& [address, block] : blocks) {
            for (const auto* canary : {&block->before, &block->after}) {
                for (const u8 byte : *canary) {
                    if (byte != 0xcc) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Mapped later than the page after it, so the two host pages are in the other order.
    std::map<u64, std::unique_ptr<Block>> blocks;
};

template <typename T>
T Read(PagedMemory& memory, u64 address) {
    return Common::ReadPagedScalar<T>(address, [&](u64 part) { return memory.Translate(part); });
}

template <typename T>
void Write(PagedMemory& memory, u64 address, T value) {
    Common::WritePagedScalar(address, value, [&](u64 part) { return memory.Translate(part); });
}

TEST_CASE("Scalars across a 4 KiB boundary are read and written page by page",
          "[common][paged_scalar]") {
    PagedMemory memory;
    memory.Map(0x11000, 0x22);
    memory.Map(0x10000, 0x11);

    CHECK(Read<u32>(memory, 0x10ffe) == 0x22221111U);
    CHECK(Read<u64>(memory, 0x10ffd) == 0x2222222222111111ULL);
    CHECK(Read<u16>(memory, 0x10fff) == 0x2211U);
    CHECK(Read<u32>(memory, 0x10ffc) == 0x11111111U);
    CHECK(Read<u32>(memory, 0x11000) == 0x22222222U);

    Write<u32>(memory, 0x10ffe, 0xa4a3a2a1U);
    CHECK(memory.Translate(0x10ffe)[0] == 0xa1);
    CHECK(memory.Translate(0x10fff)[0] == 0xa2);
    CHECK(memory.Translate(0x11000)[0] == 0xa3);
    CHECK(memory.Translate(0x11001)[0] == 0xa4);
    CHECK(memory.Translate(0x10ffd)[0] == 0x11);
    CHECK(memory.Translate(0x11002)[0] == 0x22);
    CHECK(Read<u32>(memory, 0x10ffe) == 0xa4a3a2a1U);

    Write<u64>(memory, 0x10ff9, 0x0807060504030201ULL);
    CHECK(Read<u64>(memory, 0x10ff9) == 0x0807060504030201ULL);
    CHECK(memory.Translate(0x10fff)[0] == 0x07);
    CHECK(memory.Translate(0x11000)[0] == 0x08);
    CHECK(memory.CanariesIntact());
}

TEST_CASE("An unmapped page reads zero and drops its part of a write", "[common][paged_scalar]") {
    PagedMemory memory;
    memory.Map(0x10000, 0x11);
    memory.Map(0x13000, 0x33);

    // Unmapped second page.
    CHECK(Read<u32>(memory, 0x10ffe) == 0x00001111U);
    CHECK(Read<u64>(memory, 0x10ffb) == 0x0000001111111111ULL);
    Write<u32>(memory, 0x10ffe, 0xa4a3a2a1U);
    CHECK(memory.Translate(0x10ffe)[0] == 0xa1);
    CHECK(memory.Translate(0x10fff)[0] == 0xa2);
    CHECK(memory.Translate(0x10ffd)[0] == 0x11);

    // Unmapped first page.
    CHECK(Read<u32>(memory, 0x12ffe) == 0x33330000U);
    Write<u64>(memory, 0x12ffd, 0x0807060504030201ULL);
    CHECK(memory.Translate(0x13000)[0] == 0x04);
    CHECK(memory.Translate(0x13004)[0] == 0x08);
    CHECK(memory.Translate(0x13005)[0] == 0x33);

    // Both unmapped, and the last bytes of the address space: the rest does not wrap to page 0.
    memory.Map(0, 0x55);
    CHECK(Read<u64>(memory, 0x20ffc) == 0);
    Write<u64>(memory, 0x20ffc, ~0ULL);
    CHECK(Read<u32>(memory, ~0ULL - 1) == 0);
    Write<u32>(memory, ~0ULL - 1, ~0U);
    CHECK(Read<u32>(memory, 0) == 0x55555555U);
    CHECK(memory.CanariesIntact());
}

} // namespace
