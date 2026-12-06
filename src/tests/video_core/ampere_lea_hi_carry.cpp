// SPDX-License-Identifier: GPL-3.0-or-later

// LEA.HI with a carry-out predicate: the lowered Maxwell code is run by a small evaluator and
// compared with the instruction's semantics. The reference is Mesa NAK's OpLea / OpLeaX fold
// (src/nouveau/compiler/nak/ir.rs), which NAK's hardware tests compare against the GPU. The
// evaluator follows upstream 5718d20f6c (Fandry96); each opcode it runs is the Maxwell frontend's
// translation (integer_add, integer_shift_right, integer_funnel_shift, integer_compare, ...).

#include <algorithm>
#include <array>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr Instruction Exit{{0x0000794d, 0, 0x03800000, 0}};

struct LeaResult {
    u32 value{};
    bool carry{};
};

// dst = high word of (a_high:a << shift) + b (+ carry in with .X), carry = the 32-bit sum's.
// sign_extend is this lowering's reading of bit 73 with Rc = RZ: Ra's sign fills the high word.
LeaResult ReferenceLeaHi(u32 a, u32 a_high, u32 b, u32 shift, bool extended, bool carry_in,
                         bool sign_extend = false) {
    if (sign_extend) {
        a_high = static_cast<s32>(a) < 0 ? 0xffffffffU : 0U;
    }
    const u64 wide = (u64{a_high} << 32) | a;
    const u32 shift_result = static_cast<u32>(wide >> (32 - shift));
    u64 sum = u64{shift_result} + b;
    bool overflow = (sum >> 32) != 0;
    if (extended) {
        sum = u64{static_cast<u32>(sum)} + (carry_in ? 1U : 0U);
        overflow |= (sum >> 32) != 0;
    }
    return {static_cast<u32>(sum), overflow};
}

struct MaxwellEvaluator {
    std::array<u32, 256> regs{};
    std::array<bool, 8> preds{true, false, true, false, true, false, true, true};
    std::array<std::array<u32, 16>, 18> cbufs{};
    bool carry_flag{};

    MaxwellEvaluator() {
        for (u32 i = 0; i < 255; ++i) {
            regs[i] = 0x10000000U + i;
        }
    }

    u32 Read(u32 reg) const {
        return reg == 255 ? 0U : regs[reg];
    }
    void Write(u32 reg, u32 value) {
        if (reg != 255) {
            regs[reg] = value;
        }
    }
    bool Pred(u32 guard) const {
        return preds[guard & 7] != ((guard & 8) != 0);
    }

    void Run(const std::vector<u64>& code) {
        for (const u64 word : code) {
            const auto bits = [&](u32 bit, u32 count) -> u32 {
                return static_cast<u32>((word >> bit) & ((u64{1} << count) - 1));
            };
            if ((word >> 52) == 0xe30) { // EXIT
                return;
            }
            if (!Pred(bits(16, 4))) {
                continue;
            }
            const u32 dest = bits(0, 8), a = bits(8, 8), b = bits(20, 8);
            if ((word >> 56) == 0x01) { // MOV32I
                Write(dest, bits(20, 32));
            } else if ((word >> 56) == 0x04) { // LOP32I
                const u32 imm = bits(20, 32), op = bits(53, 2);
                REQUIRE(op != 3);
                Write(dest, op == 0 ? Read(a) & imm : op == 1 ? Read(a) | imm : Read(a) ^ imm);
            } else if ((word >> 48) == 0x4c98) { // MOV from a constant buffer
                const u32 offset = bits(20, 14), buffer = bits(34, 5);
                REQUIRE(buffer < cbufs.size());
                REQUIRE(offset < cbufs[buffer].size());
                Write(dest, cbufs[buffer][offset]);
            } else if ((word >> 48) == 0x5c98) { // MOV
                Write(dest, Read(b));
            } else if ((word >> 48) == 0x38e8) { // P2R
                const u32 mask = bits(20, 7);
                u32 packed = 0;
                for (u32 i = 0; i < 7; ++i) {
                    packed |= u32{preds[i]} << i;
                }
                Write(dest, (Read(a) & ~mask) | (packed & mask));
            } else if ((word >> 48) == 0x38f0) { // R2P
                const u32 value = Read(a), mask = bits(20, 7);
                for (u32 i = 0; i < 7; ++i) {
                    if (mask & (1U << i)) {
                        preds[i] = ((value >> i) & 1U) != 0;
                    }
                }
            } else if ((word >> 48) == 0x5ca0) { // SEL
                Write(dest, Pred(bits(39, 4)) ? Read(a) : Read(b));
            } else if (((word >> 48) & 0xfffe) == 0x3828) { // SHR by an immediate
                const u32 shift = bits(20, 19), value = Read(a);
                const bool is_signed = bits(48, 1) != 0;
                REQUIRE(bits(39, 1) == 0);
                if (shift >= 32) {
                    Write(dest, is_signed && static_cast<s32>(value) < 0 ? 0xffffffffU : 0U);
                } else {
                    Write(dest, is_signed ? static_cast<u32>(static_cast<s32>(value) >> shift)
                                          : value >> shift);
                }
            } else if ((word >> 48) == 0x36f8) { // SHF.L by an immediate
                REQUIRE(bits(37, 2) == 0);
                REQUIRE(bits(50, 1) == 0);
                const u32 shift = (std::min)(bits(20, 19), 32U);
                const u64 packed = (u64{Read(bits(39, 8))} << 32) | Read(a);
                Write(dest, static_cast<u32>((packed << shift) >> 32));
            } else if ((word >> 48) == 0x5c10 || (word >> 48) == 0x5c11) { // IADD
                const bool x = bits(43, 1) != 0, cc = bits(47, 1) != 0;
                REQUIRE_FALSE((x && cc));
                REQUIRE(bits(49, 1) == 0);
                const u32 left = Read(a), right = bits(48, 1) ? 0U - Read(b) : Read(b);
                // GetCarryFromOp of the first IAdd; .X adds the flag afterwards.
                const u64 sum = u64{left} + right;
                Write(dest, static_cast<u32>(sum) + (x && carry_flag ? 1U : 0U));
                if (cc) {
                    carry_flag = (sum >> 32) != 0;
                }
            } else if ((word >> 52) == 0x5b6) { // ISETP
                const u32 compare = bits(49, 3);
                REQUIRE(bits(48, 1) == 0);
                REQUIRE(bits(45, 2) == 0);
                REQUIRE((compare == 1 || compare == 5));
                const u32 left = Read(a), right = Read(b);
                const bool result = (compare == 1 ? left < right : left != right) && Pred(bits(39, 4));
                REQUIRE(bits(0, 3) == 7);
                preds[bits(3, 3)] = result;
            } else {
                FAIL("Maxwell opcode the evaluator does not know: " << std::hex << word);
            }
        }
        FAIL("no EXIT");
    }
};

constexpr std::array<u32, 8> Boundary{
    0x00000000U, 0x00000001U, 0x7fffffffU, 0x80000000U,
    0xfffffffeU, 0xffffffffU, 0x12345678U, 0xedcba988U,
};
constexpr std::array<u32, 6> Shifts{0U, 1U, 2U, 16U, 30U, 31U};

// words[2]: Rc | sign-extend << 9 | .X << 10 | shift << 11 | .HI | carry out << 17 | carry in << 23
// (the carry in is a predicate with its negation in bit 3; 15 is what instructions without .X hold).
u32 Word2(u32 rc, u32 shift, u32 carry_out, bool extended, u32 carry_in = 15, bool sign_extend = false) {
    return rc | (u32{sign_extend} << 9) | (u32{extended} << 10) | (shift << 11) | (1U << 16) |
           (carry_out << 17) | (carry_in << 23);
}

std::vector<u64> Lower(const Instruction& instruction) {
    const auto lowered = LowerToMaxwell(std::array{instruction, Exit});
    INFO(lowered.error);
    REQUIRE(static_cast<bool>(lowered));
    return lowered.instructions;
}

TEST_CASE("Ampere LEA.HI carry out: register form over shifts and boundary values",
          "[video_core][ampere][lea_hi]") {
    for (const u32 shift : Shifts) {
        for (const bool extended : {false, true}) {
            // LEA.HI[.X] R1, P1, R2, R3, R4, shift[, P2]
            const auto code =
                Lower({{0x02017211, 3, Word2(4, shift, 1, extended, extended ? 2U : 15U), 0x000fe400}});
            for (const u32 a : Boundary) {
                for (const u32 a_high : Boundary) {
                    for (const u32 b : Boundary) {
                        for (const bool carry_in : {false, true}) {
                            MaxwellEvaluator eval;
                            eval.regs[2] = a;
                            eval.regs[3] = b;
                            eval.regs[4] = a_high;
                            eval.preds[2] = carry_in;
                            eval.Run(code);
                            const auto ref = ReferenceLeaHi(a, a_high, b, shift, extended, carry_in);
                            CAPTURE(shift, extended, a, a_high, b, carry_in);
                            REQUIRE(eval.regs[1] == ref.value);
                            REQUIRE(eval.preds[1] == ref.carry);
                            REQUIRE(eval.preds[2] == carry_in);
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("Ampere LEA.HI carry out: zero and sign-extended high words",
          "[video_core][ampere][lea_hi]") {
    for (const u32 shift : Shifts) {
        for (const bool sign_extend : {false, true}) {
            // LEA.HI R1, P0, R2, R3, RZ, shift
            const auto code =
                Lower({{0x02017211, 3, Word2(255, shift, 0, false, 15, sign_extend), 0x000fe400}});
            for (const u32 a : Boundary) {
                for (const u32 b : Boundary) {
                    MaxwellEvaluator eval;
                    eval.regs[2] = a;
                    eval.regs[3] = b;
                    eval.Run(code);
                    const auto ref = ReferenceLeaHi(a, 0, b, shift, false, false, sign_extend);
                    CAPTURE(shift, sign_extend, a, b);
                    REQUIRE(eval.regs[1] == ref.value);
                    REQUIRE(eval.preds[0] == ref.carry);
                }
            }
        }
    }
}

TEST_CASE("Ampere LEA.HI carry out: immediate, constant buffer and uniform addends",
          "[video_core][ampere][lea_hi]") {
    for (const u32 a_high : Boundary) {
        for (const u32 b : Boundary) {
            for (const bool carry_in : {false, true}) {
                CAPTURE(a_high, b, carry_in);
                {
                    // LEA.HI.X R1, P2, R2, b, R3, 0, PT or !PT
                    const auto code = Lower(
                        {{0x02017811, b, Word2(3, 0, 2, true, carry_in ? 7U : 15U), 0x000fe400}});
                    MaxwellEvaluator eval;
                    eval.regs[3] = a_high;
                    eval.Run(code);
                    const auto ref = ReferenceLeaHi(eval.regs[2], a_high, b, 0, true, carry_in);
                    REQUIRE(eval.regs[1] == ref.value);
                    REQUIRE(eval.preds[2] == ref.carry);
                }
                {
                    // LEA.HI.X R1, P0, R17, c[3][0], RZ, 30, P2 (the form Pokopia's shaders use)
                    Instruction cbuf{{0x11017a11, 0x00c00000, Word2(255, 30, 0, true, 2), 0x000fe400}};
                    const auto code = Lower(cbuf);
                    MaxwellEvaluator eval;
                    eval.regs[17] = a_high;
                    eval.cbufs[3][0] = b;
                    eval.preds[2] = carry_in;
                    eval.Run(code);
                    const auto ref = ReferenceLeaHi(a_high, 0, b, 30, true, carry_in);
                    REQUIRE(eval.regs[1] == ref.value);
                    REQUIRE(eval.preds[0] == ref.carry);
                }
                {
                    // LEA.HI.X RZ, P4, R2, UR5, R3, 0, P2: only the carry is kept
                    const auto code =
                        Lower({{0x02ff7c11, 5, Word2(3, 0, 4, true, 2), 0x000fe400}});
                    MaxwellEvaluator eval;
                    eval.regs[3] = a_high;
                    eval.regs[221] = b; // UR5
                    eval.preds[2] = carry_in;
                    eval.Run(code);
                    REQUIRE(eval.preds[4] == ReferenceLeaHi(0, a_high, b, 0, true, carry_in).carry);
                }
            }
        }
    }
}

TEST_CASE("Ampere LEA.HI carry out into the instruction's own guard",
          "[video_core][ampere][lea_hi]") {
    for (const u32 guard : {0U, 8U}) {
        for (const bool extended : {false, true}) {
            // @P0 or @!P0: LEA.HI[.X] R1, P0, R2, R3, R4, 0[, P0]
            const auto code = Lower({{0x02010211U | (guard << 12), 3,
                                      Word2(4, 0, 0, extended, extended ? 0U : 15U), 0x000fe400}});
            for (const bool p0 : {false, true}) {
                for (const u32 a_high : Boundary) {
                    for (const u32 b : Boundary) {
                        MaxwellEvaluator eval;
                        eval.regs[1] = 0xdeadbeefU;
                        eval.regs[3] = b;
                        eval.regs[4] = a_high;
                        eval.preds[0] = p0;
                        eval.Run(code);
                        CAPTURE(guard, extended, p0, a_high, b);
                        if (p0 != (guard != 0)) {
                            const auto ref = ReferenceLeaHi(0, a_high, b, 0, extended, p0);
                            REQUIRE(eval.regs[1] == ref.value);
                            REQUIRE(eval.preds[0] == ref.carry);
                        } else {
                            REQUIRE(eval.regs[1] == 0xdeadbeefU);
                            REQUIRE(eval.preds[0] == p0);
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("Ampere uniform LEA.HI carry out goes through R239 and keeps the predicates",
          "[video_core][ampere][lea_hi]") {
    for (const u32 up : {0U, 2U, 6U}) {
        const u32 mask = 1U << (6 - up);
        // ULEA.HI.X UR4, UPn, UR5, UR7, UR6, 0, UPn and ULEA.HI UR4, UPn, UR5, 0xffffffff, UR6, 0
        const auto reg = Lower({{0x05047291, 7, Word2(6, 0, up, true, up), 0x000fe400}});
        const auto imm = Lower({{0x05047891, 0xffffffffU, Word2(6, 0, up, false), 0x000fe400}});
        for (const u32 a_high : Boundary) {
            for (const u32 b : Boundary) {
                for (const u32 packed : {0x12340000U, 0x1234007fU, 0x12340055U}) {
                    CAPTURE(up, a_high, b, packed);
                    MaxwellEvaluator eval;
                    eval.regs[222] = a_high; // UR6
                    eval.regs[223] = b;      // UR7
                    eval.regs[239] = packed;
                    const auto preds = eval.preds;
                    eval.Run(reg);
                    const auto ref = ReferenceLeaHi(0, a_high, b, 0, true, (packed & mask) != 0);
                    REQUIRE(eval.regs[220] == ref.value);
                    REQUIRE(eval.regs[239] == ((packed & ~mask) | (ref.carry ? mask : 0U)));
                    REQUIRE(eval.preds == preds);

                    MaxwellEvaluator eval_imm;
                    eval_imm.regs[222] = a_high;
                    eval_imm.regs[239] = packed;
                    eval_imm.Run(imm);
                    const auto ref_imm = ReferenceLeaHi(0, a_high, 0xffffffffU, 0, false, false);
                    REQUIRE(eval_imm.regs[220] == ref_imm.value);
                    REQUIRE(eval_imm.regs[239] == ((packed & ~mask) | (ref_imm.carry ? mask : 0U)));
                    REQUIRE(eval_imm.preds == preds);
                }
            }
        }
    }
}

TEST_CASE("Ampere LEA.HI carry out rejects a negated addend and a uniform guard",
          "[video_core][ampere][lea_hi]") {
    // LEA.HI R1, P1, R2, -R3, R4, 0
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(
        std::array{Instruction{{0x02017211, 0x80000003, Word2(4, 0, 1, false), 0x000fe400}}, Exit})));
    // @UP1 ULEA.HI UR4, UP0, UR5, UR7, UR6, 0
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(
        std::array{Instruction{{0x05041291, 7, Word2(6, 0, 0, false), 0x000fe400}}, Exit})));
}

} // namespace
