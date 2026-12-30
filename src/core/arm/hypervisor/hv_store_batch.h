// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>

#include "common/common_types.h"

namespace Core::Memory {
class Memory;
}

namespace Core::Hv::StoreBatch {

/// The guest state a batch reads and changes: the general registers, PC and NZCV (bits 31:28).
struct State {
    std::array<u64, 31> x;
    u64 pc;
    u32 nzcv;
};

/// Recognised guest code: a function whose instruction words match one of the patterns.
struct Code {
    u64 base;
    std::span<const u32> words;
};

/// The recognised memset/memcpy holding the store `insn` at `pc`, if any. Remembers verdicts per
/// thread by {pc, insn, Vm::CodeGeneration()}, so other stores skip the pattern scan.
std::optional<Code> Recognise(Core::Memory::Memory& memory, u64 pc, u32 insn);

/**
 * At a precise-store fault in recognised code (state.pc: the faulting store; fault_page: its
 * 4 KiB page, which the GPU caches protect): runs that code from there for as long as its stores
 * stay in fault_page and its loads read pages the guest reads natively, writes the stored bytes
 * back through Memory::WriteBlock (the caches see exactly the written intervals) and leaves state
 * at the instruction boundary it stopped at. Returns the instructions run; 0 changes nothing, and
 * the caller emulates the single store as before.
 *
 * EDEN_NX2_HV_BATCH_CHECK=<n> (debug): every n-th batch is also run by a Dynarmic interpreter
 * from the same state for the same number of instructions, and registers, PC, flags and the
 * stored bytes are compared. A mismatch is logged, and the reference result is the one kept.
 */
u64 Run(Core::Memory::Memory& memory, const Code& code, State& state, u64 fault_page,
        std::size_t core);

/// A straight-line run of plain stores and register-only integer instructions starting at a
/// faulting store outside recognised code, as decoded from its instruction words alone: how many
/// instructions it may take and which registers they read or write.
struct RunPlan {
    u32 length;    ///< Instructions decoded before the first one a run stops at
    u32 gpr_mask;  ///< General registers (bit n: Xn) read or written
    u32 simd_mask; ///< SIMD&FP registers stored (bit n: Qn)
    bool sp;       ///< SP is a store base or an ADD/SUB operand
};

/// The run starting at the store `insn` at `pc` if it holds at least two stores, else nothing
/// (the single-store emulation is cheaper). Remembers verdicts per thread by {pc, insn,
/// Vm::CodeGeneration()}; a run decodes the instruction words afresh.
std::optional<RunPlan> PlanRun(Core::Memory::Memory& memory, u64 pc, u32 insn);

/// The guest state a straight-line run reads and changes. Only the registers of the plan's masks
/// (and SP if it asks) need to be valid.
struct RunState {
    std::array<u64, 31> x;
    u64 sp;
    u64 pc;
    u32 nzcv;
    std::array<u128, 32> v;
};

/**
 * At a precise-store fault (state.pc: the faulting store, fault_page: its 4 KiB page, which the
 * GPU caches protect): runs the plan's instructions from there until one is not a plain store or
 * register-only integer instruction, or a store's page is neither natively writable nor
 * cache-protected (or is traced, or leased to the GPU, or holds the run's code), or more than 4 pages were stored to.
 * Loads, branches, barriers, exclusives, release stores and SP writes end the run, and so does
 * code on a page the guest could not execute. The stores are then applied in program order, each
 * register's bytes with one Memory write of its size (8-byte halves for Q registers), so the
 * caches see exactly the written intervals, aligned stores stay single-copy atomic and aliased
 * pages see the stores in order. State is left at the instruction boundary the run stopped at.
 * Returns the instructions run; 0 changes nothing. EDEN_NX2_HV_BATCH_CHECK covers these runs.
 */
u64 RunStraight(Core::Memory::Memory& memory, const RunPlan& plan, RunState& state,
                u64 fault_page, std::size_t core);

} // namespace Core::Hv::StoreBatch
