// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <string>
#include <string_view>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace Core::Hv::Gprof {

/**
 * Guest-code sampling profiler (EDEN_NX2_GUEST_PROF=<hz>, measurement only).
 *
 * A sampler thread kicks every vCPU that is inside hv_vcpu_run at <hz> with hv_vcpus_exit; the
 * vCPU records its registers and frame-pointer chain on the cancel exit and resumes. Data aborts
 * are histogrammed by ELR and FAR page, and the host time from each exit to the next run is
 * summed by exit kind. Samples stream to <dir>/samples.bin (EDEN_NX2_GUEST_PROF_DIR, default
 * ./gprof). Trigger files in <dir>: `start` resets the aggregates, `dump` writes them with the
 * modules, their symbols and code, and the owners of the pages seen (then `dump.done`).
 */
bool Enabled();

/// Starts the sampler thread once.
void Start(Core::System& system);

struct Sample {
    s64 t_ns;
    u64 tid;
    u32 core;
    u32 el; ///< 0: stopped in guest code, 1: in the EL1 stub.
    u64 pc;
    u64 elr; ///< ELR_EL1: the guest PC for a stop in the stub.
    u64 sp;
    u64 pstate;
    u64 tpidrro;
    std::array<u64, 31> x;
    u32 frames;
    u32 reserved;
    std::array<u64, 16> stack; ///< Return addresses from the frame records.
};

enum class Exit : u32 {
    PreciseStore,
    CachedWrite, ///< Write fault on a cache-protected page, resolved by unprotecting.
    CachedRead,
    StaleTlb,
    Violation,
    PreciseBatch, ///< A precise store that ran a batch of a recognised memset/memcpy.
    Transfer,     ///< A store fault that gave a GPU-written page to the CPU and retried natively.
    PreciseRun,   ///< A precise store that ran a straight-line run of stores (no recognised code).
    Count,
};

enum class Cost : u32 {
    None,
    Cancel,
    Vtimer,
    Interrupt,
    SysReg,
    Wfx,
    PreciseStore,
    CachedFault,
    DataOther,
    InstructionAbort,
    PreciseBatch,
    Transfer,
    Count,
};

/// The sampler asked this core for a sample (consumes the request).
bool TakeRequest(size_t core);
void AddSample(const Sample& sample);
void AddExit(size_t core, Exit kind, u64 elr, u64 far);
void AddCost(size_t core, Cost kind, u64 ns);
void AddRun(size_t core, u64 ns);
/// The vCPU `vcpu` of the core runs guest code (kickable) or not.
void SetInGuest(size_t core, u64 vcpu, bool in_guest);
void SetInLoop(size_t core, bool in_loop);
/// The thread has no name noted yet.
bool NeedThreadName(u64 tid);
void NoteThread(u64 tid, std::string name);
/// A guest region the dump classifies by name (e.g. the syncpoint pages).
void NoteRegion(std::string_view name, u64 address, u64 size);

} // namespace Core::Hv::Gprof
