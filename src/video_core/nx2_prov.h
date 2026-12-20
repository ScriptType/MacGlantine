// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Provenance recorder (EDEN_NX2_PROV=<dir>): while the draw-trace window is open
// (EDEN_NX2_DRAW_TRACE trigger file), records what happens along the chain
// guest CPU submit -> pushbuffer -> macro/native indirect -> draw/dispatch -> GPU output,
// plus guest CPU reads of GPU-written memory, as JSONL (<dir>/w<NNN>.jsonl, one record per
// line: {"k":<kind>,"s":<seq>,"p":<present>,...}). Off when EDEN_NX2_PROV is unset: every
// hook is one branch on Enabled()/On().
//
// A window file: {"k":"win","ev":"begin"} when the trigger rises, the records, {"k":"win",
// "ev":"end"} when it falls; then EDEN_NX2_PROV_DRAIN presents (default 4) in which only late
// results of the window's work are written (Recording() but not On(): indirect args, readbacks),
// then {"k":"win","ev":"close"} (with "cut":true when the process exits with the file open).
// Records are in seq order except those written with WriteReserved (their seq was taken before
// records written while they were built): sort by "s".
//
// "p" is the guest present count (Core::g_nx2_present_count) when the record was written, not
// the present of the work: records written by the split GPU thread's front as it parses (sub,
// pbe, pbd, pbf, nat, natrej, front mac, cpy of front engines) carry a lower p than the draws
// they lead to, by the split's queue depth (usually 0-2 presents). Match chains by seq links,
// not by p. Origin ids (sub/pbe/mac fields) are always of the record's own window or 0: see
// CurrentOrigin().

#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "common/common_types.h"

namespace VideoCommon::Prov {

namespace detail {
inline std::atomic<bool> g_on{false};
} // namespace detail

/// EDEN_NX2_PROV is set (static, read once).
bool Enabled();

/// A window is open: Enabled() and the draw-trace trigger is active for the current present.
/// Cheap (relaxed atomic load). Hooks must check this before building a record.
inline bool On() {
    return detail::g_on.load(std::memory_order_relaxed);
}

/// A window file is open: On(), or the drain after the window's end (late results only).
bool Recording();

/// The current (or last) window's number, 1-based; 0 before the first window.
u64 Window();

/// Called once per present by the trace gate (Nx2DrawTraceActive) with the trigger state;
/// opens/closes windows on edges and runs the listeners below. Runs on the rasterizer thread
/// (the split GPU thread's back), at its first draw/dispatch after the present count changed.
/// Listeners run there too, without the recorder's lock held (they may Write/Rec). The window
/// listeners run with On() true both at begin (after the begin record) and at end (before the
/// end record), so their records land in the window.
void OnPresent(u64 present, bool trigger_active);

/// Next global record sequence number (monotonic across threads).
u64 NextSeq();

/// Writes one record. `body` is the JSON object content after the common fields, without
/// braces and without a leading comma (e.g. R"("vs":"0123","n":300)"), or empty.
/// Thread-safe; drops the record and writes one {"k":"trunc"} when the window budget
/// (EDEN_NX2_PROV_MAX_MB, default 512) is exceeded. Returns the record's seq (0 if dropped
/// or no window file is open, see Recording()).
u64 Write(std::string_view kind, std::string_view body);

/// Write with a seq taken earlier by NextSeq() (a record whose id other records written while
/// it was built must carry, e.g. a draw's id for the buffer writes it makes). Returns `seq`, or
/// 0 if dropped.
u64 WriteReserved(u64 seq, std::string_view kind, std::string_view body);

/// fmt convenience: Rec("drw", R"("vs":"{:016x}","n":{})", vs, n).
template <typename... Args>
u64 Rec(std::string_view kind, fmt::format_string<Args...> format, Args&&... args) {
    if (!On()) {
        return 0;
    }
    return Write(kind, fmt::format(format, std::forward<Args>(args)...));
}

/// True the first time `key` is seen in the current window (interned records, e.g. "rt").
bool Intern(u64 key);

/// Last-writer interval map over device addresses (DAddr), cleared at window begin.
/// `kind`: 0 = descriptor write range (candidate), 1 = explicit copy, 2 = inline/CPU-emulated
/// write, 3 = observed GPU store. `seq` is the writer record's seq.
struct Writer {
    u64 seq;
    u32 kind;
    u64 begin;
    u64 end;
};
void NoteWrite(u64 daddr, u64 size, u32 kind, u64 seq);
/// Most recent writer overlapping [daddr, daddr + size), if any in this window.
std::optional<Writer> LastWriter(u64 daddr, u64 size);

/// Where the work running on this thread came from: the ids (seqs) of its submission (`sub`),
/// pushbuffer entry (`pbe`) and macro call (`mac`), 0 if unknown. Set where that work is
/// parsed and carried into deferred work (the split GPU thread's ring) instead of read from a
/// shared "current" value later. `window` is the Window() it was set in: CurrentOrigin() resets
/// an origin of another window to {0, 0, 0, Window()} on access, so ids set before a window
/// (or carried across its begin through the ring) never reach its records. Construct with
/// Window() as the last member.
struct Origin {
    u64 sub;
    u64 pbe;
    u64 mac;
    u64 window;
};
Origin& CurrentOrigin();

/// Seq of the draw/dispatch being configured on this thread (0 outside one): the writer of the
/// buffer ranges its bindings mark written.
u64& CurrentWriter();

/// Seq of the `drw` record of the draw being prepared/recorded on this (rasterizer) thread, 0 if
/// none (set by RasterizerVulkan::PrepareDraw; the record itself is written when it returns).
u64 CurrentDrawSeq();
void SetCurrentDrawSeq(u64 seq);

/// Resources bound by the draw/dispatch being configured on this thread, collected while the
/// buffer/texture caches bind them and taken (as JSON arrays) by its drw/dsp record.
void ClearBindings();
void NoteSsbo(u32 stage, u64 va, u64 daddr, u64 size, bool written);
void NoteImage(u64 va, bool written);
/// A sampled view (`kind` 0 = texture, 1 = texture buffer, 2 = image buffer) of shader stage
/// `stage` (5 = compute): drw/dsp "tex".
void NoteTexture(u32 stage, u64 va, u32 kind);
/// [[stage,va,size,written,last_writer_seq,device_address],...]
std::string TakeSsbos();
/// [[va,written],...]
std::string TakeImages();
/// [[stage,va,kind],...]
std::string TakeTextures();

/// Listeners (e.g. the HV read census arms its traps): called with true at window begin and
/// false at window end; present listeners for every present while Recording() (the drain
/// included: check On() before starting new work there); close listeners once before a window
/// file closes (Recording() still true; for records of work whose results will not be read).
void AddWindowListener(std::function<void(bool begin)> listener);
void AddPresentListener(std::function<void(u64 present)> listener);
void AddCloseListener(std::function<void()> listener);

/// Hex helper for addresses/hashes in record bodies.
inline std::string Hex(u64 value) {
    return fmt::format("{:x}", value);
}

/// FNV-1a over bytes (fingerprints of parameters, pushbuffer words, constant buffers).
inline u64 Hash(const void* data, size_t size, u64 hash = 0xcbf29ce484222325ULL) {
    const auto* bytes = static_cast<const u8*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ bytes[i]) * 0x100000001b3ULL;
    }
    return hash;
}

/// A JSON string literal (quoted, escaped).
std::string Quote(std::string_view text);

} // namespace VideoCommon::Prov
