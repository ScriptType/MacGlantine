// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "core/arm/nce/interpreter_visitor.h"
#include "core/core.h"
#include "core/memory.h"

TEST_CASE("AArch64 zero register does not alias the saved context", "[arm_memory]") {
    Core::System system;
    Core::Memory::Memory memory{system};
    std::array<u64, 33> guarded_regs{};
    guarded_regs.front() = 0x1234;
    guarded_regs.back() = 0x5678;
    std::span<u64, 31> regs{guarded_regs.data() + 1, 31};
    std::array<u128, 32> vectors{};
    u64 sp = 0x8000;
    const u64 pc = 0x1000;
    Core::InterpreterVisitor visitor{memory, regs, vectors, sp, pc};
    using Reg = Core::InterpreterVisitor::Reg;

    REQUIRE(visitor.GetReg(Reg::ZR) == 0);
    visitor.SetReg(Reg::ZR, ~u64{});
    REQUIRE(guarded_regs.front() == 0x1234);
    REQUIRE(guarded_regs.back() == 0x5678);
    REQUIRE(sp == 0x8000);
    visitor.SetReg(Reg::R30, 0xabc);
    REQUIRE(regs[30] == 0xabc);
    REQUIRE(visitor.GetReg(Reg::R30) == 0xabc);
}

TEST_CASE("Unsupported AArch64 fault instructions preserve the context", "[arm_memory]") {
    Core::System system;
    Core::Memory::Memory memory{system};
    std::array<u64, 31> regs{};
    regs.fill(0xaabbccdd);
    std::array<u128, 32> vectors{};
    const auto original = regs;
    u64 sp = 0x8000;

    // ADD, NOP, LDADD and CAS must return to the existing fault handler unchanged.
    for (const u32 instruction : {0x91000400U, 0xd503201fU, 0xf8200022U, 0xc8a17c02U}) {
        INFO("Instruction: " << instruction);
        REQUIRE_FALSE(Core::ExecuteMemoryInstruction(memory, instruction, regs, vectors, sp, 0x1000));
        REQUIRE(regs == original);
        REQUIRE(sp == 0x8000);
    }
}

TEST_CASE("AArch64 SIMD lane stores select exactly the addressed bytes", "[arm_memory]") {
    const auto check = [](bool Q, u32 opcode, bool S, u32 size, size_t offset, size_t bytes) {
        const auto lane = Core::DecodeSimdStoreLane(Q, opcode, S, size);
        REQUIRE(lane);
        REQUIRE(lane->offset == offset);
        REQUIRE(lane->size == bytes);
        REQUIRE(lane->offset + lane->size <= 16);
    };
    check(false, 0, false, 0, 0, 1);
    check(true, 0, true, 3, 15, 1);
    check(false, 1, true, 2, 6, 2);
    check(true, 1, true, 2, 14, 2);
    // The two ST1 instructions observed in Mario Kart World: S[2] and S[1].
    check(true, 2, false, 0, 8, 4);
    check(false, 2, true, 0, 4, 4);
    check(false, 2, false, 1, 0, 8);
    check(true, 2, false, 1, 8, 8);
    REQUIRE_FALSE(Core::DecodeSimdStoreLane(false, 1, false, 1));
    REQUIRE_FALSE(Core::DecodeSimdStoreLane(false, 1, false, 3));
    REQUIRE_FALSE(Core::DecodeSimdStoreLane(false, 2, true, 1));
    REQUIRE_FALSE(Core::DecodeSimdStoreLane(false, 2, false, 2));
    REQUIRE_FALSE(Core::DecodeSimdStoreLane(false, 3, false, 0));
}

