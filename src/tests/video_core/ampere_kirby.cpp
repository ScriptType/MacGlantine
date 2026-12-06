// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

TEST_CASE("Ampere reciprocal accepts the captured uniform source form", "[video_core][ampere]") {
    for (const u32 source : {6U, 7U, 8U, 22U, 27U, 63U}) {
        const std::array<Instruction, 2> code{{
            {{0x00187d08, source, 0x08001000, 0x000e6600}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        const u32 mapped = source < 22 ? 216 + source : source < 28 ? 218 + source : 255;
        REQUIRE(lowered.instructions.front() ==
                (0x5080000000070000ULL | 24ULL | (u64{mapped} << 8) | (4ULL << 20)));
    }
    const std::array<Instruction, 2> code{{
        {{0x00181d08, 8, 0x08001000, 0x000e6600}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    const auto predicated = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(predicated));
    REQUIRE(((predicated.instructions.front() >> 16) & 15) == 1);
    auto invalid = code;
    invalid[0].words[1] = 64;
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(invalid)));
    // -UR8 (bit 63): the negated source goes through scratch R251.
    auto negated = code;
    negated[0].words[1] = 0x80000008U;
    const auto negated_lowered = LowerToMaxwell(negated);
    REQUIRE(static_cast<bool>(negated_lowered));
    REQUIRE(((negated_lowered.instructions[negated_lowered.instructions.size() - 2] >> 8) & 0xff) == 251);
    for (const u32 mode : {0x08001200U, 0x08011000U}) {
        invalid = code;
        invalid[0].words[2] = mode;
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(invalid)));
    }
}

TEST_CASE("Ampere clip-state tests are taken as false", "[video_core][ampere]") {
    const std::array<Instruction, 2> code{{
        {{0x0000780d, 0xc4321111, 0x03fe0000, 0x000fc800}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.instructions.size() == 1); // writes PT: only the EXIT remains
}

TEST_CASE("Ampere floating comparisons accept uniform sources without losing FTZ",
          "[video_core][ampere]") {
    const std::array<Instruction, 2> code{{
        {{0xff007c0b, 4, 0x0bf1c000, 0x001fe400}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.instructions.front() ==
            (0x5bb0000000070000ULL | 7ULL | (255ULL << 8) | (220ULL << 20) | (7ULL << 39) |
             (1ULL << 47) | (12ULL << 48)));
    auto alias = code;
    alias[0].words[0] = 0xdc007c0b;
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(alias)));
}

TEST_CASE("Ampere local loads preserve register addresses and predicates", "[video_core][ampere]") {
    for (const u32 mode : {0x00100000U, 0x00300000U}) {
        for (const u32 type : {4U, 5U, 6U}) {
            const std::array<Instruction, 2> code{{
                {{0x12102983, 0x2000, mode | (type << 9), 0x000e2200}},
                {{0x0000794d, 0, 0x03800000, 0}},
            }};
            const auto lowered = LowerToMaxwell(code);
            REQUIRE(static_cast<bool>(lowered));
            // Local memory is emulated a word at a time: one 32-bit LDL per register. An address
            // register among the destinations (R18 in R16-R19) is copied to R252 first.
            const u32 words = 1U << (type - 4);
            const bool aliased = 18 < 16 + words;
            REQUIRE(lowered.instructions.size() == words + 1 + (aliased ? 1 : 0));
            if (aliased)
                REQUIRE(lowered.instructions.front() ==
                        (0x5c98000000020000ULL | 252ULL | (15ULL << 39) | (18ULL << 20)));
            for (u32 word = 0; word < words; ++word)
                REQUIRE(lowered.instructions[word + (aliased ? 1 : 0)] ==
                        (0xef40000000020000ULL | (16ULL + word) | ((aliased ? 252ULL : 18ULL) << 8) |
                         ((0x20ULL + 4 * word) << 20) | (4ULL << 48)));
        }
    }
}

TEST_CASE("Ampere local spills preserve vector widths and zero-register stores",
          "[video_core][ampere]") {
    for (const u32 type : {4U, 5U, 6U}) {
        for (const bool zero : {false, true}) {
            const u32 source = zero ? 255U : 4U;
            const std::array<Instruction, 2> code{{
                {{0xff007387, source | (0x20U << 8), 0x00100000U | (type << 9), 0x000fe200}},
                {{0x0000794d, 0, 0x03800000, 0}},
            }};
            const auto lowered = LowerToMaxwell(code);
            REQUIRE(static_cast<bool>(lowered));
            // One 32-bit STL per register; RZ is stored as is.
            const u32 components = 1U << (type - 4);
            REQUIRE(lowered.instructions.size() == components + 1);
            for (u32 word = 0; word < components; ++word)
                REQUIRE(lowered.instructions[word] ==
                        (0xef50000000070000ULL | (zero ? 255ULL : 4ULL + word) | (255ULL << 8) |
                         ((0x20ULL + 4 * word) << 20) | (4ULL << 48)));
        }
    }
}

TEST_CASE("Ampere local vector spills reject unaligned registers and scratch aliasing",
          "[video_core][ampere]") {
    // A 64-bit spill of R5:R6 (not an aligned pair).
    const std::array<Instruction, 2> misaligned{{
        {{0xff007387, 0x405, 0x00100a00, 0x000fe200}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(misaligned)));
    // R248 is lowering scratch.
    const std::array<Instruction, 2> scratch{{
        {{0xff007387, 248, 0x00100800, 0x000fe200}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(scratch)));
}

TEST_CASE("Ampere warp reductions retain their operation and active-lane mask",
          "[video_core][ampere]") {
    for (const u32 mode : {0xc000U, 0x14000U, 0x4000U}) {
        const std::array<Instruction, 2> code{{
            {{0x030673c4, 0, mode, 0x000ea200}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        REQUIRE(lowered.instructions.size() == 195);
        REQUIRE(lowered.instructions.front() ==
                (0x50d8000000070000ULL | 250ULL | (7ULL << 39) | (7ULL << 45) | (1ULL << 48)));
        const u64 operation = mode == 0xc000 ? 0x5c10000000070000ULL
                              : mode == 0x14000
                                  ? 0x5c20000000070000ULL | (15ULL << 39)
                                  : 0x5c40000000070000ULL | (1ULL << 41) | (7ULL << 48);
        const u64 merge = operation | 222ULL | (222ULL << 8) | (251ULL << 20);
        REQUIRE(std::count(lowered.instructions.begin(), lowered.instructions.end(), merge) == 32);
    }
}

TEST_CASE("Ampere warp reductions reject unsupported modes and uniform destinations",
          "[video_core][ampere]") {
    for (const u32 destination : {63U}) {
        const std::array<Instruction, 2> code{{
            {{0x030073c4U | (destination << 16), 0, 0x4000, 0x000ea200}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(code)));
    }
}

TEST_CASE("Ampere warp match supports 32-bit and 64-bit sources", "[video_core][ampere]") {
    for (const u32 width : {1U, 2U}) {
        const u32 source = width == 1 ? 5U : 4U;
        const std::array<Instruction, 2> code{{
            {{0x00ff73a1U | (source << 24), 0, width == 2 ? 0x200U : 0U, 0x000e2400}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        REQUIRE(lowered.instructions.size() == 8ULL + 2ULL * width);
        const u64 shuffle = 0xef10000000070000ULL | 251ULL | (u64{source} << 8) | (250ULL << 20) |
                            (1ULL << 29) | (31ULL << 34) | (7ULL << 48);
        REQUIRE(std::find(lowered.instructions.begin(), lowered.instructions.end(), shuffle) !=
                lowered.instructions.end());
    }
}

TEST_CASE("Ampere warp match still rejects unsupported modes", "[video_core][ampere]") {
    for (const u32 mode : {0x200U, 0x8000U}) {
        const std::array<Instruction, 2> code{{
            {{0x05ff73a1, 0, mode, 0x000e2400}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(code)));
    }
}

TEST_CASE("Ampere uniform W-scale reads use the Maxwell special registers",
          "[video_core][ampere]") {
    for (const u32 special : {30U, 31U}) {
        const std::array<Instruction, 2> code{{
            {{0x000479c3, 0, special << 8, 0x000e7000}},
            {{0x0000794d, 0, 0x03800000, 0}},
        }};
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        const u64 read = 0xf0c8000000070000ULL | 220ULL | (u64{special} << 20);
        REQUIRE(std::find(lowered.instructions.begin(), lowered.instructions.end(), read) !=
                lowered.instructions.end());
    }
}
TEST_CASE("Ampere shared atomic OR preserves its operation and predicate", "[video_core][ampere]") {
    const std::array<Instruction, 2> code{{
        {{0x05ff838c, 3, 0x03000000, 0x0011e200}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.instructions.front() == (0xec00000000000000ULL | (8ULL << 16) | 255ULL |
                                             (5ULL << 8) | (3ULL << 20) | (6ULL << 52)));
}

TEST_CASE("Ampere segmented constant loads preserve their addressing mode",
          "[video_core][ampere]") {
    const std::array<Instruction, 2> code{{
        {{0x00067b82, 0x200, 0x8a00, 0x000e7000}},
        {{0x0000794d, 0, 0x03800000, 0}},
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.instructions.front() == (0xef90000000000000ULL | (7ULL << 16) | 6ULL |
                                             (8ULL << 20) | (2ULL << 44) | (5ULL << 48)));
}
} // namespace
