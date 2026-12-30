// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
// EDEN_NX2_BOOK_SAVE_READS=1 (diagnosis form, EDEN_NX2_BOOK=decide, hypervisor): a count, nothing acts on it. Of the bytes that fences save out of
// buffer copies (rule X), how many lie in pages that a core of the game touches before they are saved again; and whether a core reads
// the target of a copy of the game (rule D) before a fence after that copy is signalled: until then it would be late without the
// mirror (what memory had at the source is written there at once), and is late today where the chip had not finished the source. After a landing its pages get the hypervisor's
// first-access trace (Hv::Vm::ArmReadTrace): one fault for each page and landing, then the page is open. =plant: every 1,000th page is also
// read by the emulator itself, and each of these must be counted (planted = caught).
// A completion that is written at once, without a fence (a semaphore release that owes nothing), does not end that time.
// Not seen: reads by the emulator for services and kernel copies, by a second guest address of the same memory, a read after a store
// that came first (until the next landing arms the page again), and which bytes of a page were read.
#include "common/common_types.h"
#include <span>
#include <utility>
namespace VideoCommon::SaveReads {
#ifdef NX2_COH_DIAG
extern const bool on;
/// A run of bytes that has come to memory: its place in the backing, its device address.
struct Run {
    u64 place, device, size;
};
/// The core's side. `pages`: device pages to trace; how many were newly armed. `touch`: takes the trace off as a fault does; false: none stood.
void SetHook(u64 (*arm)(void*, std::span<const u64> pages), bool (*touch)(void*, u64 device), void* context) noexcept;
/// From here on this thread notes what LandTicket and MirrorLands write, until Saved or Mirrored takes it.
void Listen() noexcept;
void Wrote(u64 place, u64 device, u64 size) noexcept;
/// The bytes since the last call were a fence's save / anything else's / a copy's mirror.
void Saved(bool fence) noexcept;
void Mirrored() noexcept;
/// The bytes since the last call are the part of a copy's target that memory gets only with a later fence.
void Owed() noexcept;
/// All saves of one fence have landed, and it is not signalled yet: the pages are traced now.
void Arm() noexcept;
/// A fence that the game can see is being recorded: its number. / It is signalled now.
[[nodiscard]] u64 Fence() noexcept;
void Signalled(u64 fence) noexcept;
/// A traced page was touched, by a core.
void Touched(u64 place, bool write) noexcept;
void Picture() noexcept;
/// EDEN_NX2_EARLY_DONE: a report will bring bytes to this memory page (its device page). / A fence with reports on these pages is being made: they
/// are traced from now on. A touch before the page is shut is a read before the "done" (Common::EarlyDone::g_saves.early_reads). / They are in.
void ReportAt(u64 page, u64 device) noexcept;
void ReportsDue(std::span<const u64> pages) noexcept;
void ReportsIn(std::span<const u64> pages) noexcept;
#else
inline constexpr bool on = false;
inline void Listen() noexcept {} // (the book's code names these in the normal build with the book too, behind `on`)
inline void Wrote(u64, u64, u64) noexcept {}
inline void Saved(bool) noexcept {}
inline void Mirrored() noexcept {}
inline void Owed() noexcept {}
inline void Arm() noexcept {}
inline void Picture() noexcept {}
#endif
} // namespace VideoCommon::SaveReads
