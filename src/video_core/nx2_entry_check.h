// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

/// Does everything that holds or shows bytes of guest memory enter the book (CohBook::Feed::Entered), before its first byte?
///
/// Diagnosis form only, EDEN_NX2_COH_ENTRY=0 turns it off; in the shipping form every call is empty. It decides nothing.
/// What exists and what the chip touches is not asked of the entrance: it is seen in the Vulkan calls themselves
/// (nx2_entry_spy.inc). Whatever the chip touches must have entered before that command was recorded, or be excluded by
/// name. The line "coh_entry" has the counts, each fault a line of its own (the first 12 of a kind).
/// EDEN_NX2_PLANT_ENTRY=image,buffer,window,save,leave,move,late[:n] leaves out every nth (64) of these.
namespace VideoCommon::EntryCheck {
/// (Inline: a save whose bytes the game sent along. Queue: a batch of saves that waits for the chip)
/// (Shader: a program made of guest code. Report: a query's result whose value comes later. Only the book hears of these two)
enum class Holder : u8 { Image, Buffer, Window, Save, Inline, Queue, Shader, Report };
/// In place of a host image: the save is a buffer copy's
constexpr u64 OfBuffer = ~u64{0};

/// Why a host image or buffer does not enter.
enum class Why : u8 {
    Entered, ///< (it does)
    Staging, ///< Bytes on their way to or from guest memory, for one operation
    Derived, ///< Made out of others that have entered, anew when they change
    Scratch, ///< Of one operation of the emulator
    Tables,  ///< The emulator's own constants
    Query,   ///< Counters; their results reach guest memory as reports
    Present, ///< Of the window on the host's screen
    Test,
    Count,
};
/// Who reads what the chip copied for the host, if that brings nothing to guest memory.
enum class Reader : u8 { DrawParameters, Diagnosis, Count };
enum class Plant : u8 { Image, Buffer, Window, Save, Leave, Move, Late, Count };

#ifdef NX2_COH_DIAG
// ---- The entrance's side
void Entered(Holder kind, u64 handle, u64 number, u64 begin, u64 end) noexcept;
void AddedHandle(u64 handle, u64 other) noexcept;
/// The image's memory, if that is a list. Kept until it has another one.
using EachRange = std::function<void(u64 begin, u64 end)>;
void Listed(u64 handle, std::shared_ptr<const void> pages, void (*each)(const void* pages, const EachRange& fn)) noexcept;
void Left(u64 handle) noexcept;
/// A save or a queue, by its address: it lives from here to there.
void Begins(Holder kind, const void* life) noexcept;
void Ends(Holder kind, const void* life) noexcept;
void Excluded(u64 handle, Why why, bool download) noexcept;
/// Whether this one is to be left out.
[[nodiscard]] bool Planted(Plant plant) noexcept;
/// Planted: this one does not enter (one left out stays out) / does not leave.
[[nodiscard]] bool LeavesOut(Holder kind, u64 handle) noexcept;
[[nodiscard]] bool Stays(u64 handle) noexcept;
/// For what the book has no name for: windows and saves.
[[nodiscard]] u64 NewNumber() noexcept;

// ---- The other side
void Made(u64 handle, bool image, u64 bytes) noexcept;
void Freed(u64 handle) noexcept;
/// The recording thread has recorded a command / the worker carries the next one out, or throws `count` away.
void Recorded() noexcept;
void Executes(u64 count = 1) noexcept;
/// Worker, in a command: it touches the resource (`how`, for the lines) / copies `size` bytes at `offset` of a buffer (an
/// image: all) out of it.
void Touched(u64 handle, const char* how) noexcept;
void CopiedOut(u64 source, u64 target, u64 offset, u64 size) noexcept;
/// A buffer copy that is recorded later, together with others (Scheduler::RecordBatchedBufferCopy): its place is where it was
/// asked for. Its source may leave before it is recorded: a buffer that was joined does.
struct Asked {
    Asked() noexcept;
    u64 at;
};
void CarriesOut(u64 source, u64 target, u64 offset, u64 size, Asked asked) noexcept;
/// Recording thread: a descriptor of the operation being set up names the buffer.
void Bound(u64 buffer) noexcept;
/// The copies recorded while one lives are for `reader`, no saves. A diagnosis may read what has left.
struct NoSave {
    explicit NoSave(Reader reader) noexcept;
    ~NoSave();
    Reader outer{}; ///< Of the one it lies in: its stretch goes on behind this one
};

/// The texture cache's own word of where an image it uses lies. Compared with what its birth or its last new list said.
void Placed(u64 handle, std::span<const std::pair<u64, u64>> ranges) noexcept;
/// Once a picture, on the recording thread / at the end of the session, before anything is destroyed.
void Frame() noexcept;
void End() noexcept;
void SelfTest() noexcept;
#else
inline void Entered(Holder, u64, u64, u64, u64) noexcept {}
inline void AddedHandle(u64, u64) noexcept {}
inline void Left(u64) noexcept {}
inline void Begins(Holder, const void*) noexcept {}
inline void Ends(Holder, const void*) noexcept {}
inline void Excluded(u64, Why, bool) noexcept {}
[[nodiscard]] constexpr bool Planted(Plant) noexcept {
    return false;
}
[[nodiscard]] constexpr bool LeavesOut(Holder, u64) noexcept {
    return false;
}
[[nodiscard]] constexpr bool Stays(u64) noexcept {
    return false;
}
[[nodiscard]] constexpr u64 NewNumber() noexcept {
    return 0;
}
inline void Recorded() noexcept {}
inline void Executes(u64 = 1) noexcept {}
inline void Bound(u64) noexcept {}
struct Asked {};
inline void End() noexcept {}
inline void SelfTest() noexcept {}
template <class... T>
constexpr void Listed(T&&...) noexcept {}
using EachRange = std::function<void(u64 begin, u64 end)>;
struct NoSave {
    explicit NoSave(Reader) noexcept {}
};
#endif

/// Says aloud that `resource`, a new host image or buffer, does not enter. `download`: the host reads it.
template <class T>
[[nodiscard]] T HostOnly(Why why, T resource, bool download = false) {
    Excluded(reinterpret_cast<u64>(*resource), why, download);
    return resource;
}
} // namespace VideoCommon::EntryCheck
