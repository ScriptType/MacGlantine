// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <vector>
#include "shader_recompiler/frontend/ampere/instruction.h"

namespace Shader::Ampere {
struct RegisterPressure {
    Instruction instruction;
    std::vector<u64> prefix, suffix;
    bool valid = true;
};
inline u64 NativeRegisterCopy(u32 destination_bank, u32 destination, u32 source_bank, u32 source) {
    return 0x5c98000000070000ULL | (u64{10} << 44) | destination | (u64{destination_bank} << 8) |
           (u64{source_bank} << 10) | (u64{source} << 20);
}
struct RegisterOperand {
    u32 bit, count; // its 8-bit field, and how many consecutive registers it names
};
// The register operands of an instruction, wide ones with all their registers; false for one
// this table does not know.
inline bool RegisterOperands(const Instruction& input, std::vector<RegisterOperand>& operands) {
    const auto operand = [&](u32 bit, u32 count = 1) { operands.push_back({bit, count}); };
    const u32 opcode = input.Bits(0, 12);
    switch (opcode) {
    case 0xc3e: // F2FP.PACK_AB with a uniform: the result in Rd, the high half from Ra (or RZ).
        operand(16);
        operand(24);
        break;
    case 0xb66: // TLD 1D at level zero: up to two channels in Rd, Rd+1, the coordinate in Ra.
        if (input.Bits(61, 3) != 0 || input.Bits(76, 5) || input.Bits(87, 3) != 1 ||
            input.Bits(64, 8) != 255 || std::popcount(input.Bits(72, 4)) > 2) {
            return false;
        }
        operand(16, static_cast<u32>(std::popcount(input.Bits(72, 4))));
        operand(24);
        break;
    case 0xa02:
    case 0x802:
    case 0xb08:
    case 0xd08:
    case 0x908:
    case 0x919:
    case 0xa13:
    case 0xc13:
    case 0xd00:
    case 0xd06:
    case 0xd09:
    case 0xa45:
        operand(16);
        break;
    case 0xa0c:
    case 0x804:
    case 0x80b:
    case 0x80c:
    case 0x434:
    case 0x634:
    case 0xa0b:
    case 0xc0b:
    case 0xc0c:
    case 0x3c2: // R2UR: bits 16 to 23 name the uniform register written, Ra is the source
        operand(24);
        break;
    case 0x20c:
    case 0x20b:
    case 0x234:
        operand(24);
        operand(32);
        break;
    case 0x803: // P2R: Rd and the merge source Ra
    case 0x807:
    case 0xa07:
    case 0xc07:
    case 0x808:
    case 0x920:
    case 0xa08:
    case 0xc08:
    case 0x809: // FMNMX with an immediate second source
    case 0x923:
    case 0x820:
    case 0xa20:
    case 0xc20: // FMUL with a uniform second source
    case 0x421:
    case 0x832:
    case 0xa32:
    case 0x430:
    case 0x630:
    case 0x840:
    case 0x821:
    case 0xa21:
    case 0xe21:
    case 0xa09:
    case 0xc09:
    case 0x80a:
    case 0xa0a:
    case 0xc0a:
        operand(16);
        operand(24);
        break;
    case 0x207:
    case 0x208:
    case 0x220:
    case 0x221:
    case 0x209:
    case 0x232:
    case 0x240:
    case 0x20a:
    case 0x217:
        operand(16);
        operand(24);
        operand(32);
        break;
    case 0x805:
        operand(16, 2);
        break;
    case 0xc17:
    case 0x817:
    case 0xa17:
        operand(16);
        operand(24);
        break;
    case 0xa24:
    case 0xc24: // IMAD with a uniform multiplier: Rd, Ra and the addend Rc are registers
    case 0xa23:
    case 0xc23: // FFMA with a uniform multiplier: Rd, Ra and the addend Rc are registers
    case 0x623:
    case 0x423:
        operand(16);
        operand(24);
        operand(64);
        break;
    case 0x621:
        operand(16);
        operand(24);
        break;
    case 0xe24: // IMAD with a uniform addend: Rd, Ra and the multiplier in Rc's field
        operand(16);
        operand(24);
        operand(64);
        break;
    case 0x321:
        operand(16, input.Bits(74, 2) + 1);
        operand(24);
        operand(32);
        break;
    case 0x322:
        operand(24);
        operand(32, input.Bits(74, 2) + 1);
        break;
    case 0x927:
        operand(24);
        operand(32);
        break;
    case 0x9a8: // ATOMG: result in Rd, data operand at bit 32.
        operand(16);
        operand(32);
        break;
    case 0x38d: // ATOMS.CAS: result in Rd, address in Ra, compare in Rb, new value in Rc.
        operand(16);
        operand(24);
        operand(32);
        operand(64);
        break;
    case 0xf60: { // TEX with a uniform handle: the packed coordinates, level, offsets and reference
                  // lie in Ra and Rb, the results in Rd and the second destination.
        constexpr std::array<u32, 8> coordinates{1, 2, 3, 3, 2, 3, 0, 4};
        const u32 coords = coordinates[input.Bits(61, 3)], lod = input.Bits(87, 3);
        const u32 channels = static_cast<u32>(std::popcount(input.Bits(72, 4)));
        if (channels == 0 || coords == 0) {
            return false;
        }
        const u32 count = coords + (lod == 2 || lod == 3 || lod == 6 || lod == 7) + input.Bits(76, 1) +
                          input.Bits(78, 1);
        const u32 in_a = count <= 4 ? (count + 1) / 2 : coords;
        const bool half = input.Bits(79, 1) != 0, split = input.Bits(64, 8) != 255;
        const u32 width = half ? 1 : 2, results = half ? (channels + 1) / 2 : channels;
        operand(16, split ? (std::min)(results, width) : results);
        operand(24, in_a);
        if (count > in_a) operand(32, count - in_a);
        if (split && results > width) operand(64, results - width);
        break;
    }
    case 0x36d: // TXD.B: as below, with the handle in Ra before the coordinates.
    case 0xb6c:
    case 0xf6c: { // TXD: results in Rd/Rd+1 and the second destination, coordinates in Ra (Ra+2
                  // is the layer of ARRAY_2D), gradients in Rb..Rb+3.
        const u32 channels = static_cast<u32>(std::popcount(input.Bits(72, 4)));
        operand(16, (std::min)((std::max)(channels, 1U), 2U));
        operand(24, (input.Bits(61, 3) == 5 ? 3 : 2) + (opcode == 0x36d ? 1 : 0));
        operand(32, 4);
        if (channels > 2) {
            operand(64, channels - 2);
        }
        break;
    }
    case 0x224:
    case 0x223:
        operand(16);
        operand(24);
        operand(32);
        operand(64);
        break;
    case 0x81a:
        operand(16);
        operand(24);
        break;
    case 0x308:
    case 0x202:
    case 0x243:
    case 0x245:
    case 0x305:
    case 0x306:
    case 0x307:
    case 0x213:
    case 0x300:
    case 0x301:
    case 0x304:
    case 0x309:
        operand(16);
        operand(32);
        break;
    case 0x23e:
        operand(16);
        operand(input.Bits(78, 1) ? 64 : 24);
        operand(32);
        break;
    case 0xa3e:
        operand(16);
        operand(input.Bits(78, 1) ? 64 : 24);
        break;
    case 0x905:
    case 0xb05:
    case 0xd05:
    case 0xc45: // I2FP with a uniform source
        operand(16);
        break;
    case 0x59f:
        operand(24, input.Bits(61, 3) == 1 ? 1 : input.Bits(61, 3) >= 4 ? 3 : 2);
        operand(32);
        break;
    case 0x98e:
        operand(24, input.Bits(72, 1) ? 2 : 1);
        operand(32, input.Bits(73, 3) == 2 || input.Bits(73, 3) == 5 ? 2 : 1);
        break;
    case 0x310:
    case 0x312:
        operand(16, input.Bits(75, 2) == 3 ? 2 : 1);
        operand(32, input.Bits(84, 2) == 3 ? 2 : 1);
        break;
    case 0xa28:
    case 0x629:
        operand(16, 2);
        operand(24, 2);
        break;
    case 0x228:
        operand(16, 2);
        operand(24, 2);
        operand(32, 2);
        break;
    case 0x22b:
        operand(16, 2);
        operand(24, 2);
        operand(32, 2);
        operand(64, 2);
        break;
    case 0xa2b:
    case 0x62b:
    case 0x229:
        operand(16, 2);
        operand(24, 2);
        operand(64, 2);
        break;
    case 0x21a:
    case 0x21b:
        operand(16);
        operand(24);
        operand(32);
        break;
    case 0x433:
    case 0x633:
        operand(16);
        operand(24);
        break;
    case 0x233:
        operand(16);
        operand(24);
        operand(32);
        break;
    case 0x810:
    case 0xa10:
    case 0xc10:
    case 0x812:
    case 0xa12: // LOP3.LUT, constant buffer and uniform B: no register in B's field
    case 0xc12:
    case 0x824:
    case 0x823:
    case 0x831:
    case 0x424:
    case 0x624:
    case 0x431:
    case 0x631:
    case 0xa31:
    case 0xe23:
    case 0x822:
    case 0x816:
        operand(16);
        operand(24);
        operand(64);
        break;
    case 0x230:
    case 0x231:
    case 0x226:
        operand(16);
        operand(24);
        operand(32);
        operand(64);
        break;
    case 0x419:
    case 0x619:
    case 0x819:
    case 0xc19: // SHF with a uniform shift amount: Rd and the low and high words are registers
        operand(16);
        operand(24);
        operand(64);
        break;
    case 0x210:
    case 0x211:
    case 0x212:
    case 0x219: // SHF, register form: Rd, low word, shift amount, high word
        operand(16);
        operand(24);
        operand(32);
        operand(64);
        break;
    case 0xa11:
    case 0x811:
    case 0xc11:
        operand(16);
        operand(24);
        operand(64);
        break;
    case 0x225:
    case 0x227:
    case 0x625:
    case 0x825:
        operand(16, opcode == 0x227 ? 1 : 2);
        operand(24);
        if (opcode == 0x225 || opcode == 0x227) {
            operand(32);
            operand(64, 2);
        }
        if (opcode == 0x625)
            operand(64);
        if (opcode == 0x825)
            operand(64, 2);
        break;
    case 0xe25: // IMAD.WIDE with a uniform addend pair: Rd:Rd+1, Ra, Rb
        operand(16, 2);
        operand(24);
        operand(64);
        break;
    case 0x83b:
        operand(16, 1U << input.Bits(72, 2));
        operand(24);
        break;
    case 0x23c:
        operand(16, 2);
        operand(24, input.Bits(75, 1) ? 4 : 2);
        operand(32, input.Bits(75, 1) ? 2 : 1);
        operand(64, 2);
        break;
    case 0x388:
    case 0x984:
    case 0x988: {
        const u32 width = input.Bits(73, 3), count = width == 6 ? 4 : width == 5 ? 2 : 1;
        operand(opcode == 0x984 ? 16 : 32, count);
        operand(24);
        break;
    }
    case 0x387:
    case 0x983:
    case 0x987: {
        const u32 width = input.Bits(73, 3), count = width == 6 ? 4 : width == 5 ? 2 : 1;
        operand(opcode == 0x983 ? 16 : 32, count);
        operand(24);
        break;
    }
    case 0xb82: { // LDC with an index register: Rd (a pair when 64-bit) and the index Ra
        const u32 width = input.Bits(73, 3);
        operand(16, width == 5 ? 2 : 1);
        operand(24);
        break;
    }
    case 0x381:
    case 0x386:
    case 0x980:
    case 0x981:
    case 0x986: {
        const u32 width = input.Bits(73, 3), count = width == 6 ? 4 : width == 5 ? 2 : 1;
        operand(opcode == 0x386 || opcode == 0x986 ? 32 : 16, count);
        operand(24, opcode == 0x381 || opcode == 0x386 || input.Bits(90, 1) ||
                            (opcode == 0x980 && !input.Bits(91, 1)) ? 2 : 1);
        break;
    }
    default:
        return false;
    }
    return true;
}
// The registers of texture and surface operations the table above does not know, laid out as their
// lowering reads them. They are checked against the uniform registers, never shadowed.
inline void TextureOperands(const Instruction& input, std::vector<RegisterOperand>& operands) {
    const u32 opcode = input.Bits(0, 12), dimension = input.Bits(61, 3);
    const u32 channels = static_cast<u32>(std::popcount(input.Bits(72, 4)));
    const auto bit = [&](u32 position) { return input.Bits(position, 1); };
    const auto results = [&] {
        const bool split = input.Bits(64, 8) != 255, half = bit(79) != 0;
        const u32 first = split ? (std::min)(channels, 2U) : channels;
        operands.push_back({16, half ? (first + 1) / 2 : first});
        if (split && channels > 2) operands.push_back({64, half ? 1 : channels - 2});
    };
    // Up to four values are halved over Ra and Rb; with more, or unpacked, the coordinates keep Ra.
    const auto sources = [&](u32 coordinates, u32 others, bool packed = true) {
        const u32 count = coordinates + others;
        const u32 in_a = packed && count <= 4 ? (count + 1) / 2 : coordinates;
        operands.push_back({24, in_a});
        operands.push_back({32, count - in_a});
    };
    const u32 surface = dimension >= 4 ? 3 : dimension >= 2 ? 2 : 1;
    switch (opcode) {
    case 0x361: case 0xb60: case 0xf60: { // TEX
        constexpr std::array<u32, 8> coordinates{1, 2, 3, 3, 2, 3, 0, 4};
        const u32 lod = input.Bits(87, 3);
        const bool has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
        results();
        sources(coordinates[dimension], (opcode == 0x361) + has_lod + bit(76) + bit(78),
                opcode != 0x361 || bit(60));
        break;
    }
    case 0x367: case 0xb66: case 0xf66: // TLD
        results();
        sources(dimension == 0 ? 1 : dimension == 1 ? 2 : 3,
                (opcode == 0x367) + (input.Bits(87, 3) == 3) + bit(76) + bit(78));
        break;
    case 0x364: case 0xb63: case 0xf63: // TLD4 (bits 76-77 = 2: offsets of each tap, two registers)
        results();
        sources(dimension == 5 ? 3 : 2,
                (opcode == 0x364) + (input.Bits(76, 2) == 2 ? 2 : bit(76)) + bit(78));
        break;
    case 0x36a: case 0xb69: case 0xf69: { // TMML
        const u32 coordinates = (std::min)(dimension + 1, 3U);
        const bool all_in_a = opcode == 0x36a || input.Bits(32, 8) == 255;
        results();
        operands.push_back({24, all_in_a ? coordinates : (coordinates + 1) / 2});
        operands.push_back({32, all_in_a ? 1 : coordinates / 2});
        break;
    }
    case 0x36d: // TXD.B
        results();
        operands.push_back({24, dimension == 5 ? 4U : 3U});
        operands.push_back({32, 4});
        break;
    case 0x998: case 0xb97: // SULD.P
        operands.push_back({16, channels});
        operands.push_back({24, surface});
        break;
    case 0x99c: case 0xb9b: case 0xf9b: // SUST.P
        operands.push_back({24, surface});
        operands.push_back({32, channels});
        break;
    case 0x99a: case 0xb9d: case 0x394: case 0x593: case 0x3a0: // SULD.D, SUST.D, SUATOM, SURED
        operands.push_back({24, surface});
        break;
    default:
        break;
    }
}
// Preserve high guest registers in SSA while borrowing aligned low quartets
// for one native instruction. The expanded instruction owns its temporary bank.
inline RegisterPressure PrepareRegisterPressure(const Instruction& input, u32 reserved) {
    RegisterPressure result{input};
    std::vector<RegisterOperand> operands;
    if (reserved < 4 || reserved > 246 || (reserved & 3) || !RegisterOperands(input, operands)) {
        result.valid = false;
        return result;
    }
    std::array<bool, 256> used{};
    std::array<bool, 64> groups{};
    for (const auto [bit, count] : operands) {
        const u32 reg = input.Bits(bit, 8);
        if (reg == 255)
            continue;
        if (reg + count > 255 ||
            (reg < reserved && reg + count > reserved) ||
            (reg >= reserved && reg / 4 != (reg + count - 1) / 4)) {
            result.valid = false;
            return result;
        }
        for (u32 component = 0; component < count; ++component) {
            used[reg + component] = true;
            if (reg + component >= reserved)
                groups[(reg + component) / 4] = true;
        }
    }
    std::array<u32, 64> mapped{};
    for (u32 group = 0; group < groups.size(); ++group) {
        if (!groups[group])
            continue;
        u32 borrow = reserved;
        while (borrow >= 4) {
            borrow -= 4;
            if (!used[borrow] && !used[borrow + 1] && !used[borrow + 2] && !used[borrow + 3])
                break;
        }
        if (used[borrow] || used[borrow + 1] || used[borrow + 2] || used[borrow + 3]) {
            result.valid = false;
            return result;
        }
        mapped[group] = borrow;
        for (u32 component = 0; component < 4; ++component) {
            const u32 low = borrow + component, high = group * 4 + component;
            used[low] = true;
            result.prefix.push_back(NativeRegisterCopy(2, low, 0, low));
            result.prefix.push_back(NativeRegisterCopy(0, low, 1, high));
            result.suffix.push_back(NativeRegisterCopy(1, high, 0, low));
            result.suffix.push_back(NativeRegisterCopy(0, low, 2, low));
        }
    }
    for (const auto [bit, count] : operands) {
        const u32 reg = input.Bits(bit, 8);
        if (reg == 255 || !groups[reg / 4])
            continue;
        const u32 replacement = mapped[reg / 4] + reg % 4;
        const u32 word = bit / 32, shift = bit % 32;
        result.instruction.words[word] =
            (result.instruction.words[word] & ~(255U << shift)) | (replacement << shift);
    }
    return result;
}
} // namespace Shader::Ampere
