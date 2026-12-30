// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2023 merryhime <https://mary.rs>
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <optional>
#include <signal.h>
#include <unistd.h>
#include <span>

#include "core/hle/kernel/k_thread.h"
#include "core/memory.h"
#include "common/logging.h"
#include "core/arm/nce/visitor_base.h"

namespace Core {

namespace Memory {
class Memory;
}

struct SimdStoreLane {
    size_t offset;
    size_t size;
};

std::optional<SimdStoreLane> DecodeSimdStoreLane(bool Q, u32 opcode, bool S, u32 size);

/// Whether the guest may store to the page of `address` (asked only for a store over a page's end).
using StorablePage = bool (*)(u64 address);

class InterpreterVisitor final : public VisitorBase {
public:
    explicit InterpreterVisitor(Core::Memory::Memory& memory, std::span<u64, 31> regs,
                                std::span<u128, 32> fpsimd_regs, u64& sp, const u64& pc,
                                StorablePage storable = nullptr)
        : m_memory(memory), m_regs(regs), m_fpsimd_regs(fpsimd_regs), m_sp(sp), m_pc(pc),
          m_storable(storable) {}
    ~InterpreterVisitor() override = default;

    enum class MemOp {
        Load,
        Store,
        Prefetch,
    };

    u128 GetVec(Vec v);
    u64 GetReg(Reg r);
    u64 GetSp();
    u64 GetPc();

    void SetVec(Vec v, u128 value);
    void SetReg(Reg r, u64 value);
    void SetSp(u64 value);

    u64 ExtendReg(size_t bitsize, Reg reg, Imm<3> option, u8 shift);

    // Loads and stores - Load/Store Exclusive
    bool Ordered(size_t size, bool L, bool o0, Reg Rn, Reg Rt);
    bool STLLR(Imm<2> size, Reg Rn, Reg Rt) override;
    bool STLR(Imm<2> size, Reg Rn, Reg Rt) override;
    bool LDLAR(Imm<2> size, Reg Rn, Reg Rt) override;
    bool LDAR(Imm<2> size, Reg Rn, Reg Rt) override;

    // Loads and stores - Load register (literal)
    bool LDR_lit_gen(bool opc_0, Imm<19> imm19, Reg Rt) override;
    bool LDR_lit_fpsimd(Imm<2> opc, Imm<19> imm19, Vec Vt) override;

    // Loads and stores - Load/Store register pair
    bool STP_LDP_gen(Imm<2> opc, bool not_postindex, bool wback, Imm<1> L, Imm<7> imm7, Reg Rt2,
                     Reg Rn, Reg Rt) override;
    bool STP_LDP_fpsimd(Imm<2> opc, bool not_postindex, bool wback, Imm<1> L, Imm<7> imm7, Vec Vt2,
                        Reg Rn, Vec Vt) override;

    // Loads and stores - Load/Store register (immediate)
    bool RegisterImmediate(bool wback, bool postindex, size_t scale, u64 offset, Imm<2> size,
                           Imm<2> opc, Reg Rn, Reg Rt);
    bool STRx_LDRx_imm_1(Imm<2> size, Imm<2> opc, Imm<9> imm9, bool not_postindex, Reg Rn,
                         Reg Rt) override;
    bool STRx_LDRx_imm_2(Imm<2> size, Imm<2> opc, Imm<12> imm12, Reg Rn, Reg Rt) override;
    bool STURx_LDURx(Imm<2> size, Imm<2> opc, Imm<9> imm9, Reg Rn, Reg Rt) override;

    bool SIMDImmediate(bool wback, bool postindex, size_t scale, u64 offset, MemOp memop, Reg Rn,
                       Vec Vt);
    bool STR_imm_fpsimd_1(Imm<2> size, Imm<1> opc_1, Imm<9> imm9, bool not_postindex, Reg Rn,
                          Vec Vt) override;
    bool STR_imm_fpsimd_2(Imm<2> size, Imm<1> opc_1, Imm<12> imm12, Reg Rn, Vec Vt) override;
    bool LDR_imm_fpsimd_1(Imm<2> size, Imm<1> opc_1, Imm<9> imm9, bool not_postindex, Reg Rn,
                          Vec Vt) override;
    bool LDR_imm_fpsimd_2(Imm<2> size, Imm<1> opc_1, Imm<12> imm12, Reg Rn, Vec Vt) override;
    bool STUR_fpsimd(Imm<2> size, Imm<1> opc_1, Imm<9> imm9, Reg Rn, Vec Vt) override;
    bool LDUR_fpsimd(Imm<2> size, Imm<1> opc_1, Imm<9> imm9, Reg Rn, Vec Vt) override;

    // Loads and stores - Load/Store register (register offset)
    bool RegisterOffset(size_t scale, u8 shift, Imm<2> size, Imm<1> opc_1, Imm<1> opc_0, Reg Rm,
                        Imm<3> option, Reg Rn, Reg Rt);
    bool STRx_reg(Imm<2> size, Imm<1> opc_1, Reg Rm, Imm<3> option, bool S, Reg Rn,
                  Reg Rt) override;
    bool LDRx_reg(Imm<2> size, Imm<1> opc_1, Reg Rm, Imm<3> option, bool S, Reg Rn,
                  Reg Rt) override;

    bool SIMDOffset(size_t scale, u8 shift, Imm<1> opc_0, Reg Rm, Imm<3> option, Reg Rn, Vec Vt);
    bool STR_reg_fpsimd(Imm<2> size, Imm<1> opc_1, Reg Rm, Imm<3> option, bool S, Reg Rn,
                        Vec Vt) override;
    bool LDR_reg_fpsimd(Imm<2> size, Imm<1> opc_1, Reg Rm, Imm<3> option, bool S, Reg Rn,
                        Vec Vt) override;

    bool ST1_sngl_1(bool Q, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn, Vec Vt) override;
    bool ST1_sngl_2(bool Q, Reg Rm, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn,
                    Vec Vt) override;

    // Loads and stores - Advanced SIMD Store multiple structures (ST1 to ST4 of whole registers)
    bool STx_mult_1(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) override;
    bool STx_mult_2(bool Q, Reg Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) override;

    // Loads and stores - Advanced SIMD Store single structure (ST2 to ST4 of one lane)
    bool ST2_sngl_1(bool Q, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn, Vec Vt) override;
    bool ST2_sngl_2(bool Q, Reg Rm, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn,
                    Vec Vt) override;
    bool ST3_sngl_1(bool Q, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn, Vec Vt) override;
    bool ST3_sngl_2(bool Q, Reg Rm, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn,
                    Vec Vt) override;
    bool ST4_sngl_1(bool Q, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn, Vec Vt) override;
    bool ST4_sngl_2(bool Q, Reg Rm, Imm<2> upper_opcode, bool S, Imm<2> size, Reg Rn,
                    Vec Vt) override;

private:
    bool StoreSingleLane(bool Q, Imm<2> opcode, bool S, Imm<2> size, Reg Rn, Vec Vt,
                         std::optional<Reg> postindex);
    bool StoreWholeRegisters(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt,
                             std::optional<Reg> postindex);
    bool StoreLanes(u32 registers, bool Q, Imm<2> opcode, bool S, Imm<2> size, Reg Rn, Vec Vt,
                    std::optional<Reg> postindex);
    bool StoreStructure(std::span<const u8> bytes, Reg Rn, std::optional<Reg> postindex);
    Core::Memory::Memory& m_memory;
    std::span<u64, 31> m_regs;
    std::span<u128, 32> m_fpsimd_regs;
    u64& m_sp;
    const u64& m_pc;
    StorablePage m_storable;
};

std::optional<u64> ExecuteMemoryInstruction(Core::Memory::Memory& memory, u32 instruction,
                                          std::span<u64, 31> regs,
                                          std::span<u128, 32> fpsimd_regs, u64& sp, u64 pc,
                                          StorablePage storable = nullptr);

#ifdef HAS_NCE
std::optional<u64> MatchAndExecuteOneInstruction(Core::Memory::Memory& memory, mcontext_t* context,
                                                 fpsimd_context* fpsimd_context);
#endif

} // namespace Core
