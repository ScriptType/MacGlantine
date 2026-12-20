// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// EDEN_NX2_COH_WITNESS (census builds of a run; design-witness.md): which candidate ranges under
// a storage binding a shader really loaded from or stored to. A program built with
// Info::write_bound_check while `row` is set gets the witness layout of its check buffer and
// marks every storage load, store and atomic in it. Words (u32):
//   [0, MAX_SSBOS)                          per binding: the largest end offset written (the write
//                                           bound check's word)
//   Base(b) + i,        i in [0, SLOTS)     interval i of binding b: its first offset
//   Base(b) + SLOTS + i                     ... and the offset past its last byte (both written by
//                                           the host before the operation; lo == hi: none)
//   Base(b) + 2 SLOTS                       bit i: a load overlapped interval i; bit 31
//                                           (USED): the program loaded from the binding
//   Base(b) + 2 SLOTS + 1                   bit i: a store or an atomic did; bit 31: it stored
//   Base(b) + 2 SLOTS + 2, + 3              the routed loads' envelope: the largest ~start and
//                                           the largest end (0, 0: none)
//   Base(b) + 2 SLOTS + 4, + 5              the routed stores' and atomics' envelope, likewise
// A routed access (a global load, store or atomic, whose storage buffer is picked at run time)
// marks no interval: it widens its binding's envelope with two atomics. An envelope that stays
// clear of a candidate proves it untouched; one that meets it proves nothing (counted).
// A program reads a binding's intervals once, at its start, and marks each access with one
// atomic or: the driver bounds every storage access with a branch, and a stage with too many
// of them is refused (KosmicKrisp's MESA_KK_MAX_STAGE_PHIS).
// Intervals 0 to K - 1 are the candidates. Interval K is the control: the image the binding's
// base lies in, which the shader is expected to touch; a hit there shows that the marks work
// (a run in which no candidate is hit proves nothing without it).
// Offsets are bytes from the binding's start, as the shader's storage instructions have them.
//
// Graphics stages (`graphics` set): one row per draw, shared by the pipeline's stages, as a
// storage buffer of its own in descriptor set 1, binding 0. The same layout with
// GSTAGES x MAX_SSBOS row bindings: stage s (Shader::Stage, vertex 0 to fragment 4), binding b
// is row binding s * MAX_SSBOS + b.

#include <atomic>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::CohWitness {

/// Set once, before any program is built (the renderer, from the switch).
inline std::atomic<bool> row{false};

inline constexpr u32 K = 4;
inline constexpr u32 SLOTS = K + 1;
/// In a hits word: the program accessed the binding at all (whatever the intervals)
inline constexpr u32 USED = 0x80000000U;
inline constexpr u32 BINDINGS = static_cast<u32>(Info::MAX_SSBOS);
inline constexpr u32 STRIDE = 2 * SLOTS + 6;
/// In a binding's block: the routed loads' envelope (two words); the routed stores' follows
inline constexpr u32 ROUTED_READ = 2 * SLOTS + 2;
inline constexpr u32 ROUTED_WRITE = 2 * SLOTS + 4;
inline constexpr u32 WORDS = BINDINGS + BINDINGS * STRIDE;

/// The first word of row binding `row_binding`'s block in a row of `header` row bindings.
[[nodiscard]] constexpr u32 RowBase(u32 header, u32 row_binding) noexcept {
    return header + row_binding * STRIDE;
}
[[nodiscard]] constexpr u32 Base(u32 binding) noexcept {
    return RowBase(BINDINGS, binding);
}

/// Set once, before any graphics program is built (the renderer, when its boot self-test of
/// the second descriptor set passed).
inline std::atomic<bool> graphics{false};

inline constexpr u32 GSTAGES = 5;
inline constexpr u32 GBINDINGS = GSTAGES * BINDINGS;
inline constexpr u32 GWORDS = GBINDINGS + GBINDINGS * STRIDE;

} // namespace Shader::CohWitness
