// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/nx2_direct_hook.h"
#include "core/core.h"
#include "video_core/cache_types.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "shader_recompiler/coh_witness.h"
#include "video_core/nx2_dep_census.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon::CohCensus {

namespace {

using DepCensus::Access;

constexpr u64 PAGE_BITS = 12;
constexpr u64 PAGE_SIZE = u64{1} << PAGE_BITS;
constexpr u64 WHOLE = ~u64{0};

// ---- Output -----------------------------------------------------------------------------------

std::mutex out_mutex;
std::FILE* out_file = nullptr;
bool out_failed = false;

void Out(const std::string& line) noexcept {
    std::scoped_lock lock{out_mutex};
    if (out_file == nullptr) {
        if (out_failed) {
            return;
        }
        const char* const path = std::getenv("EDEN_NX2_COH_CENSUS");
        out_file = path != nullptr ? std::fopen(path, "w") : nullptr;
        if (out_file == nullptr) {
            out_failed = true;
            LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_CENSUS: cannot write {}", path ? path : "");
            return;
        }
        std::setvbuf(out_file, nullptr, _IOFBF, 1 << 16);
        const std::string hdr = "{\"t\":\"hdr\",\"v\":2}\n";
        std::fwrite(hdr.data(), 1, hdr.size(), out_file);
    }
    std::fwrite(line.data(), 1, line.size(), out_file);
    std::fputc('\n', out_file);
}

void OutFlush() noexcept {
    std::scoped_lock lock{out_mutex};
    if (out_file != nullptr) {
        std::fflush(out_file);
    }
}

u32 ProbeLimit() noexcept {
    static const u32 limit = [] {
        const char* const value = std::getenv("EDEN_NX2_COH_PROBE");
        return value != nullptr && value[0] != '\0'
                   ? static_cast<u32>(std::strtoul(value, nullptr, 10))
                   : 3U;
    }();
    return limit;
}

/// EDEN_NX2_COH_PROBE_DA: the device page whose images alone are probed (~0: every image).
u64 ProbePage() noexcept {
    static const u64 page = [] {
        const char* const value = std::getenv("EDEN_NX2_COH_PROBE_DA");
        return value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 16) >> 12
                                                    : ~u64{0};
    }();
    return page;
}

// ---- Device memory ----------------------------------------------------------------------------

const u8* phys_base = nullptr;
u64 phys_size = 0;
const u8* (*phys_pointer)(void*, u64) = nullptr;
void* phys_context = nullptr;
/// One byte per page of the backing: the oracle may hold state there (an image covers it, or
/// a buffer copy was written by the GPU there). Set, never cleared: a filter for store notes.
std::unique_ptr<std::atomic<u8>[]> interest;
u64 interest_pages = 0;

struct Seg {
    u64 off;  ///< offset in the resource
    u64 phys; ///< offset in the backing
    u64 size;
};

/// The backing runs of [device_addr, device_addr + size) (unmapped pages left out).
std::vector<Seg> Translate(u64 device_addr, u64 size) {
    std::vector<Seg> segs;
    if (phys_pointer == nullptr || size == 0) {
        return segs;
    }
    const u64 end = device_addr + size;
    for (u64 at = device_addr; at < end;) {
        const u64 next = (std::min)(end, (at | (PAGE_SIZE - 1)) + 1);
        const u8* const host = phys_pointer(phys_context, at);
        if (host != nullptr && host >= phys_base && host < phys_base + phys_size) {
            const u64 phys = static_cast<u64>(host - phys_base);
            if (!segs.empty() && segs.back().phys + segs.back().size == phys &&
                segs.back().off + segs.back().size == at - device_addr) {
                segs.back().size += next - at;
            } else {
                segs.push_back({at - device_addr, phys, next - at});
            }
        }
        at = next;
    }
    return segs;
}

void MarkInterest(u64 phys, u64 size) noexcept {
    if (!interest || size == 0) {
        return;
    }
    const u64 last = (std::min)((phys + size - 1) >> PAGE_BITS, interest_pages - 1);
    for (u64 page = phys >> PAGE_BITS; page <= last; ++page) {
        if (interest[page].load(std::memory_order_relaxed) == 0) {
            interest[page].store(1, std::memory_order_release);
        }
    }
}

bool AnyInterest(u64 phys, u64 size) noexcept {
    if (!interest || size == 0) {
        return false;
    }
    const u64 last = (std::min)((phys + size - 1) >> PAGE_BITS, interest_pages - 1);
    for (u64 page = phys >> PAGE_BITS; page <= last; ++page) {
        if (interest[page].load(std::memory_order_acquire) != 0) {
            return true;
        }
    }
    return false;
}

// ---- Registry (any thread) --------------------------------------------------------------------

// Worker-only. Empty spans mean strict whole-range comparison (including on
// unsupported layouts). Only an independently swizzled marker can exclude bytes.
struct Payload {
    std::vector<std::pair<u64, u64>> spans;

    template <class Visit>
    u64 Each(u64 begin, u64 end, Visit visit) const {
        if (begin >= end) return 0;
        if (spans.empty()) {
            visit(begin, end);
            return end - begin;
        }
        u64 bytes = 0;
        auto it = std::lower_bound(spans.begin(), spans.end(), begin,
                                   [](auto span, u64 at) { return span.second <= at; });
        for (; it != spans.end() && it->first < end; ++it) {
            const u64 lo = (std::max)(begin, it->first), hi = (std::min)(end, it->second);
            visit(lo, hi);
            bytes += hi - lo;
        }
        return bytes;
    }
    // Judge once per piece, even if it straddles several padding runs. Watches
    // below still get the exact intersections rather than that piece's hull.
    template <class Judge>
    u64 Compare(u64 lo, u64 hi, Judge judge) const {
        u64 first = hi;
        const u64 live = Each(lo, hi, [&](u64 a, u64) { first = (std::min)(first, a); });
        if (live) judge(first, hi);
        return live;
    }
};

struct Res {
    u8 type = 0; ///< 1: buffer cache copy, 2: image
    u64 rid = 0;
    u64 handle = 0;
    u64 device_addr = 0;
    u64 size = 0;
    std::vector<Seg> segs;
    ImageDesc image;
    mutable std::optional<Payload> payload;
    std::atomic<u8> order{0};          ///< 0: as born; 1 native, 2 Maxwell (ImageOrder, any thread)
    mutable u8 payload_order = 0;      ///< worker only: the order `payload` was computed for
    // Worker only
    u32 index = 0;        ///< image index (from 1) once the oracle saw it
    bool gone = false;    ///< its death was processed
    u64 ops = 0;          ///< buffers: operations the oracle saw on it
    u64 cells_epoch = 0;  ///< buffers: `touches` holds for this epoch of the cell map
    bool touches = false; ///< ... a cell lies in its range
};

std::mutex registry_mutex;
std::unordered_map<u64, std::shared_ptr<Res>> registry;
std::atomic<u64> registry_epoch{1};
u64 next_rid = 1;

// ---- Pending events (any thread -> recording thread -> worker) --------------------------------

enum EventKind : u8 {
    EvStore,
    EvLanding,
    EvImageDead,
    EvBufferDead,
    EvPresent,
    EvUpload,
    EvEmit,
    EvMirrorSrc, ///< the next mirror landings copied guest memory from device range `a`
    EvDrawInfo,  ///< the draws that follow: flags bit 0, they can write depth and stencil
    EvGuestOp,   ///< a guest operation begins: its number in `aux`, its kind in `sub`
    EvGuestEmpty, ///< the open guest operation's draw or dispatch does nothing (a zero count)
    EvGuestBytes, ///< the open guest operation writes these bytes by a copy out of staging
};
/// EvLanding's source (Event::sub)
enum LandKind : u8 { LandBuffer, LandImage, LandMirror };

std::mutex pending_mutex;
std::vector<Event> pending;
std::atomic<bool> has_pending{false};
std::atomic<u64> noted_present{0};
std::atomic<u32> flush_serial{0};
thread_local u32 t_flush_id = 0; ///< the CPU-read flush this thread's landings belong to
void (*recorder_drain)(void*) = nullptr;
void* recorder_context = nullptr;
/// Recording thread: the number of its open guest operation, and the targets a guest clear
/// accepted in it (NoteGuestClear)
u32 rec_gop = 0;
std::atomic<u64> gop_off_recorder{0};
/// Host store sections (census ids): the calling thread's open one (0: none yet), and whether
/// the emits it sends now are that section's publishes
thread_local u32 t_section = 0;
thread_local bool t_section_publish = false;
std::atomic<u32> next_section{0};
u32 rec_clear_slots = 0;

bool OnRecorder() noexcept {
    return Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder;
}

/// After a note on the recording thread: it is recorded now, in order with the commands the
/// thread records around it (a note of another thread waits for the next drain).
void Order() noexcept {
    if (recorder_drain != nullptr && OnRecorder()) {
        recorder_drain(recorder_context);
    }
}

void Push(const Event& event) noexcept {
    try {
        std::scoped_lock lock{pending_mutex};
        pending.push_back(event);
        has_pending.store(true, std::memory_order_release);
    } catch (...) {
    }
}

/// One event per backing run of the device range.
/// EDEN_NX2_COH_WATCH=<device address> (diagnostic): every event pushed over that device page
/// is logged with its thread, as are the ends of the store sections it names.
const u64 watch_page = [] {
    const char* value = std::getenv("EDEN_NX2_COH_WATCH");
    return value != nullptr ? std::strtoull(value, nullptr, 16) >> 12 : ~u64{0};
}();
thread_local u32 t_watch_section = 0;

void PushRange(u8 kind, u8 sub, u16 flags, u32 aux, u64 device_addr, u64 size,
               bool filter) noexcept {
    if (phys_pointer == nullptr || size == 0) {
        return;
    }
    if (watch_page != ~u64{0} && device_addr >> 12 <= watch_page &&
        (device_addr + size - 1) >> 12 >= watch_page) [[unlikely]] {
        const u8* const host = phys_pointer(phys_context, device_addr);
        LOG_INFO(Render_Vulkan,
                 "coh watch: ev {} sub {} flags {:#x} aux {} dev {:#x}+{} phys {:#x} thread {:#x} "
                 "recorder {} section {} publishing {}",
                 kind, sub, flags, aux, device_addr, size,
                 host != nullptr ? static_cast<u64>(host - phys_base) : ~u64{0},
                 reinterpret_cast<u64>(pthread_self()), OnRecorder() ? 1 : 0, t_section,
                 t_section_publish ? 1 : 0);
        if (kind == EvStore && aux != 0) {
            t_watch_section = aux;
        }
    }
    const u64 end = device_addr + size;
    u64 run_phys = 0;
    u64 run_addr = 0;
    u64 run_size = 0;
    const auto flush = [&] {
        if (run_size != 0 && (!filter || AnyInterest(run_phys, run_size))) {
            Push({kind, sub, flags, aux, run_phys, run_size, run_addr});
        }
        run_size = 0;
    };
    for (u64 at = device_addr; at < end;) {
        const u64 next = (std::min)(end, (at | (PAGE_SIZE - 1)) + 1);
        const u8* const host = phys_pointer(phys_context, at);
        if (host == nullptr || host < phys_base || host >= phys_base + phys_size) {
            flush();
        } else {
            const u64 phys = static_cast<u64>(host - phys_base);
            if (run_size != 0 && run_phys + run_size == phys) {
                run_size += next - at;
            } else {
                flush();
                run_phys = phys;
                run_addr = at;
                run_size = next - at;
            }
        }
        at = next;
    }
    flush();
}

// ---- Probe requests and the current operation (worker <-> recording thread) --------------------

std::mutex probe_mutex;
std::vector<ProbeRequest> probe_requests;
std::atomic<u32> probe_waiting{0};
CurrentOp current_op; ///< recording thread, read by NoteDirectConflict on the same thread

/// A new session began (SetMemory: a renderer was made): the worker starts over at its next
/// entry (SessionCheck).
std::atomic<bool> session_reset{false};

// ---- The oracle (worker thread only) ----------------------------------------------------------

/// The DMA copy whose mirror landings follow (EvMirrorSrc).
struct MirrorCtx {
    u64 src = 0;
    u64 dst = 0;
    u64 size = 0;
    bool stale = false;
    bool live = false;
} mirror_ctx;

constexpr u32 V_RAM = 0;
constexpr u32 V_BUF = 1;
constexpr u32 V_IMG = 2;
constexpr u32 NV = 18; ///< guest memory, the buffer copy and up to 16 images over one range

enum Bridge : u8 {
    BridgeNone,
    BridgeUpload,   ///< from guest memory (a staging copy)
    BridgeDownload, ///< a write-back landing
    BridgeCopy,     ///< a GPU copy between two views of the same bytes
    BridgeConst,    ///< an equal constant fill or clear of both
    BridgeHelper,   ///< a helper pass or dispatch whose source is not captured (assumed current)
    BridgeInit,     ///< the cache initialised the image itself (assumed current)
};
constexpr const char* BRIDGE_NAMES[] = {"none", "upload", "download", "copy",
                                        "const", "helper", "init"};

enum Cls : u8 {
    ClsSr, ClsSw, ClsBr, ClsOb, ClsUx, ClsSs, ClsWb, ClsFi, ClsEv, ClsMe, ClsXe, NumCls,
};
constexpr const char* CLS_NAMES[] = {"sr", "sw", "br", "ob", "ux", "ss",
                                     "wb", "fi", "ev", "me", "xe"};

struct CellState {
    std::array<u32, NV - V_IMG> img{};        ///< image index per image slot (0: free)
    std::array<u64, NV> mint{};               ///< the last guest write through each view
    std::array<u32, NV> msite{};              ///< ... and its site
    std::array<std::array<u64, NV>, NV> have{}; ///< have[v][w]: v holds w's writes up to this
    std::array<std::array<u64, NV>, NV> seen{}; ///< w's write a read through v reported as bridged
    std::array<u8, NV> bridge{};              ///< how each view last became current
    u64 const_seq = 0; ///< the newest write was a full constant one (of const_value)
    u32 const_value = 0;
    u32 ram_flush = 0; ///< the flush whose landing last wrote guest memory here
    u8 ram_from = 0;   ///< ... and the view it came from
    bool overflow = false; ///< more images than slots
    bool buf_used = false; ///< a GPU operation went through the buffer copy here
    /// EDEN_NX2_COH: per view the order number of the fabric's last emit and the oracle's clock
    /// when it came; the views whose last write was of unproven extent (the oracle's own
    /// over-claim: not held against the fabric); and the write last reported as not emitted
    std::array<u64, NV> emit_order{}; ///< guest memory and the buffer copy (an image: Img)
    std::array<u64, NV> emit_at{};
    u32 unproven_mask = 0;
    u64 missing_seen = 0;
    /// Guest memory and the buffer copy (an image: Img), on the op clock: the view's last
    /// write or possible write, the last materialisation into it (with its site) and the
    /// arrival of its last emit. An emit that finds a materialisation and no write since the
    /// emit before it is an extra one ("xe").
    std::array<u64, 2> w_op{};
    std::array<u64, 2> m_op{};
    std::array<u64, 2> e_op{};
    std::array<u32, 2> m_site{};
    std::array<u8, 2> m_bridge{};
    std::array<u64, 2> x_op{}; ///< the arrival of the "maybe" emit that made it a candidate
    /// The event batch count when each view last wrote: a write before the latest batch has
    /// all the emits noted before it at the worker
    std::array<u64, NV> mint_batch{};
    bool operator==(const CellState&) const = default;
};
struct Cell {
    u64 end = 0;
    CellState s;
};
std::map<u64, Cell> cells;
u64 cells_epoch = 1;
u64 seq = 0; ///< the content clock: one tick per operation that writes
/// Counts every change of a cell's state: an image read again at the same count, with nothing
/// to report the first time, has nothing to report.
u64 state_epoch = 1;
u64 emit_clock = 0;        ///< orders the fabric's emits
u64 op_clock = 0;          ///< one tick per oracle operation (BeginOp)
bool mint_unproven = false; ///< the mint being applied is of unproven extent
bool access_unproven = false; ///< the access being applied is of unproven extent, base inside
u64 passes_seen = 0;
bool fabric_seen = false;   ///< the fabric emits (EDEN_NX2_COH): its emits are checked

/// Buffer copy bytes the GPU wrote outside any image, not written back since: an image made
/// there later inherits them as the buffer's newer write.
struct BufMint {
    u64 end;
    u64 seq;
    u32 site;
    bool cpu_after;
    bool unprot; ///< a CPU read fault unprotected its pages since (stores there go unseen)
    u8 bound = 0; ///< the write's range was an upper bound (GopWrite::bounded): 1 a computed
                  ///< bound, 2 a copy out of an image of unknown footprint
};
std::map<u64, BufMint> buf_mints;
void DropBufMints(u64 begin, u64 end);

struct Img {
    std::shared_ptr<Res> res;
    u64 key = 0; ///< stable across runs
    bool alive = true;
    u64 read_epoch = 0; ///< state_epoch of its last read that reported nothing
    u32 probes = 0;     ///< content probes asked for it
    /// EDEN_NX2_COH: as CellState's for the other views
    u64 emit_order = 0;
    u64 emit_at = 0;
    u64 w_op = 0;
    u64 m_op = 0;
    u64 e_op = 0;
    u32 m_site = 0;
    u8 m_bridge = 0;
};
std::vector<Img> images; ///< index - 1
/// EDEN_NX2_COH_DIR: the last clear command through the image (a load op's: the pass's
/// area as its rect), for the comparison of a constant entry
struct ImgClear {
    u64 seq = 0; ///< the number its cells were minted at (0: none yet)
    s32 x = 0;
    s32 y = 0;
    u32 width = 0;
    u32 height = 0;
    u32 area_width = 0; ///< the host pass's render area
    u32 area_height = 0;
    u32 level = 0;
    u32 layer_begin = 0;
    u32 layer_end = 0;
    bool command = false; ///< a clear command inside the pass (not a load op)
    bool full = false;    ///< by the oracle it covers the image
    bool zero = false;    ///< its texels are zero: a colour value that is zero in every
                          ///< channel the image's format stores (and certain to be
                          ///< written: not a predicated command's)
    std::array<u32, 4> value{}; ///< a colour clear's value (raw words, RGBA)
};
/// (kept beside the images, not in Img: the functions that make and move images keep the
/// shape their profile has)
std::unordered_map<u32, ImgClear> image_clears; ///< by image index
const ImgClear& ClearOf(u32 index) {
    static const ImgClear none{};
    const auto it = image_clears.find(index);
    return it != image_clears.end() ? it->second : none;
}

std::unordered_map<u64, u32> image_by_rid;
std::unordered_map<u64, std::shared_ptr<Res>> worker_cache;
u64 worker_cache_epoch = 0;

struct SiteInfo {
    u16 code;
    u64 shader;
};
std::vector<SiteInfo> sites; ///< id - 1
std::map<std::pair<u16, u64>, u32> site_ids;

struct Pair {
    u64 id = 0;
    u32 image = 0;
    u32 party = 0; ///< a site id, or an image index (party_image)
    bool party_image = false;
    bool linked = false;
    u32 probes = 0;
    u64 probe_present = 0;
    s64 link_offset = 0; ///< the linked binding's base relative to the image's first byte
    u64 link_bound = 0;  ///< ... and its bound size (0: no link, or open-ended)
};
std::unordered_map<u64, Pair> pairs;

struct Agg {
    std::array<u32, NumCls> count{};
    /// ... of them with the acting view holding no write newer than the one it lacks (its
    /// bytes there differ from the other view's only if it is stale; otherwise it also holds
    /// newer bytes, its own or a third view's, and which of the two the guest means is open)
    std::array<u32, NumCls> pure{};
    /// ... of them from an access of unproven extent whose base lies in the image (taken as
    /// reaching it: an over-claim if the shader stops short)
    std::array<u32, NumCls> unproven{};
    std::array<u64, NumCls> bytes{};
    u32 reader_site = 0;
    u32 writer_site = 0;
    u8 other = 0; ///< 'r' guest memory, 'b' buffer copy, 'i' image
    u8 dir = 0;   ///< 'b' the buffer side acted, 'i' the image side, 'm' no image involved
    u8 bridge = 0;
};
std::map<std::pair<u64, u8>, Agg> present_events; ///< by pair key and direction

struct Counters {
    u64 passes = 0, draws = 0, dispatches = 0, copies = 0, fills = 0, clears = 0;
    u64 helper_draws = 0, helper_dispatches = 0;
    u64 mint_img = 0, mint_buf = 0, mint_ram = 0;
    u64 reads = 0, stores = 0, landings = 0, uploads = 0, upload_bytes = 0;
    u64 unproven = 0, overflow = 0, scattered = 0, landing_nosnap = 0, site_miss = 0;
    u64 init_fills = 0;
    u64 up_ok = 0; ///< reads coherent through an upload from guest memory (not listed by pair)
    u64 mirror_stale = 0; ///< DMA mirrors whose source copy held bytes its guest memory lacked
    u64 cand_dropped = 0; ///< missing or extra emit candidates past the list's size
    std::array<u64, 2> retired{}; ///< device unmaps; GPU-newer bytes dropped with them
    /// GPU state lost (count, bytes): by an upload from guest memory, under a CPU store
    std::array<u64, 8> gsl{};
    /// The staging uploads over GPU-newer buffer bytes (gsl "up", not compared), by the GPU
    /// write's extent: count and bytes for an exact write, a computed bound, an image copy of
    /// unknown footprint (both upper bounds: likely an over-claim), and cells under images
    std::array<u64, 8> gsl_staging{};
} counters;

struct PassAttachment {
    u32 image = 0; ///< index, 0: untracked
    u16 code = 0;
    u8 coh = 0;
    u32 level = 0;
    u32 layer_begin = 0;
    u32 layer_end = 0;
};
std::vector<PassAttachment> pass;
bool pass_written = false;
bool pass_depth_minted = false; ///< the pass's depth and stencil target was written by a draw
bool draw_depth_write = true;   ///< the draws being applied can write depth and stencil
bool draw_rasterizes = true;    ///< ... and rasterize (else they write no target)
u8 draw_color_slots = 0xff;     ///< ... and write these colour slots
u32 pass_colors_minted = 0;     ///< the pass's colour attachments (by position) a draw wrote
bool capture_seen = false;      ///< a captured draw or dispatch reached the oracle
std::vector<PassMeta> pass_meta; ///< the next pass's attachments (WorkerPassMeta)
u32 pass_area_width = 0;
u32 pass_area_height = 0;
/// What the oracle keeps of the capture of the draw / dispatch being reported (the capture
/// itself may be gone by the time the accesses are: a dispatch hands it on first)
struct CaptureRef {
    const SiteTable* sites = nullptr;
    std::vector<u16> ordinals;
    std::vector<DepCensus::DirPiece> dir; ///< EDEN_NX2_COH_DIR: its verdicts of the reads
    u32 dir_handovers = 0;                ///< ... and the hand-overs before them
    std::vector<DepCensus::WitnessCandidates> witness; ///< EDEN_NX2_COH_WITNESS: the candidates
    u32 witness_id = 0;                                ///< ... and the row they went into
    size_t accesses = 0;
    bool set = false;

    void Take(const DepCensus::Capture* capture) {
        set = capture != nullptr;
        sites = set ? capture->sites : nullptr;
        accesses = set ? capture->accesses.size() : 0;
        if (set) {
            ordinals = capture->ordinals;
            dir = capture->dir;
            dir_handovers = capture->dir_handovers;
            witness = capture->witness;
            witness_id = capture->witness_id;
        } else {
            ordinals.clear();
            dir.clear();
            dir_handovers = 0;
            witness.clear();
            witness_id = 0;
        }
    }
};
CaptureRef draw_capture;
CaptureRef dispatch_capture;

/// Downloads recorded and not landed yet: what the source held when it was copied.
struct Snapshot {
    u64 begin;
    u64 end;
    u32 view; ///< V_BUF, or V_IMG with `image`
    u32 image;
    std::array<u64, NV> have;
    std::array<u32, NV - V_IMG> img;
    u64 seq;
};
std::vector<Snapshot> snapshots;

/// The pairs and classes the current operation reported (each once).
std::vector<std::pair<u64, u8>> op_reported;
u64 present_now = 0;
u64 lines_since_flush = 0;

u64 Fnv(u64 hash, u64 value) noexcept {
    for (int i = 0; i < 8; ++i) {
        hash = (hash ^ ((value >> (i * 8)) & 0xff)) * 0x100000001b3ULL;
    }
    return hash;
}

u32 SiteId(u16 code, u64 shader) {
    const auto [it, inserted] = site_ids.try_emplace({code, shader}, 0U);
    if (inserted) {
        sites.push_back({code, shader});
        it->second = static_cast<u32>(sites.size());
        Out(fmt::format(R"({{"t":"site","s":{},"k":{},"st":{},"ix":{},"sh":"{:016x}"}})",
                        it->second, code >> 11, (code >> 8) & 7, code & 0xff, shader));
    }
    return it->second;
}

u64 SiteKey(u32 site) noexcept {
    if (site == 0 || site > sites.size()) {
        return 0;
    }
    return Fnv(Fnv(0xcbf29ce484222325ULL, sites[site - 1].code), sites[site - 1].shader);
}

std::shared_ptr<Res> Lookup(u64 handle) {
    const u64 epoch = registry_epoch.load(std::memory_order_acquire);
    if (epoch != worker_cache_epoch) {
        worker_cache.clear();
        worker_cache_epoch = epoch;
    }
    const auto it = worker_cache.find(handle);
    if (it != worker_cache.end()) {
        return it->second;
    }
    std::shared_ptr<Res> res;
    {
        std::scoped_lock lock{registry_mutex};
        const auto found = registry.find(handle);
        if (found != registry.end()) {
            res = found->second;
        }
    }
    worker_cache.emplace(handle, res);
    return res;
}

void SplitAt(u64 at) {
    auto it = cells.upper_bound(at);
    if (it == cells.begin()) {
        return;
    }
    --it;
    if (it->first < at && at < it->second.end) {
        Cell right = it->second;
        it->second.end = at;
        cells.emplace_hint(std::next(it), at, right);
    }
}

bool AnyCell(u64 begin, u64 end) {
    auto it = cells.upper_bound(begin);
    if (it != cells.begin() && std::prev(it)->second.end > begin) {
        return true;
    }
    return it != cells.end() && it->first < end;
}

template <typename F>
void ForCells(u64 begin, u64 end, F&& func) {
    if (begin >= end || !AnyCell(begin, end)) {
        return;
    }
    SplitAt(begin);
    SplitAt(end);
    for (auto it = cells.lower_bound(begin); it != cells.end() && it->first < end; ++it) {
        func(it->first, it->second);
    }
}

bool Valid(const CellState& s, u32 v) noexcept {
    for (u32 w = 0; w < NV; ++w) {
        if (s.mint[w] > s.have[v][w]) {
            return false;
        }
    }
    return true;
}

u32 SlotOf(const CellState& s, u32 image) noexcept {
    for (u32 i = 0; i < s.img.size(); ++i) {
        if (s.img[i] == image) {
            return V_IMG + i;
        }
    }
    return NV;
}

u8 ViewChar(u32 v) noexcept {
    return v == V_RAM ? 'r' : v == V_BUF ? 'b' : 'i';
}

Pair& PairOf(u32 image, u32 party, bool party_image) {
    party_image &= party != 0 && party <= images.size();
    const u64 key = (u64{image} << 33) | (u64{party_image} << 32) | party;
    const auto [it, inserted] = pairs.try_emplace(key);
    if (inserted) {
        u64 id = 0xcbf29ce484222325ULL;
        id = Fnv(id, image != 0 ? images[image - 1].key : 0);
        id = Fnv(id, party_image ? images[party - 1].key : SiteKey(party));
        it->second = {id & 0xffffffffffffULL, image, party, party_image, false, 0, 0, 0, 0};
    }
    return it->second;
}

std::array<u32, 2> probes_requested{}; ///< image and buffer side or guest memory; two images

void RequestProbe(Pair& pair, u32 site, u8 cls) {
    // Per run (each one drains the GPU): image pairs, which are many, have their own budget
    const u32 max_probes = pair.party_image ? 80 : 200;
    u32& requested = probes_requested[pair.party_image ? 1 : 0];
    // The probe compares an image with the buffer copy and guest memory, or two images of one
    // shape. An image gets a few of the unknown-extent kind and twice the pair limit of the
    // others.
    const auto same_shape = [&] {
        const ImageDesc& a = images[pair.image - 1].res->image;
        const ImageDesc& b = images[pair.party - 1].res->image;
        return a.width == b.width && a.height == b.height && a.depth == b.depth &&
               a.format == b.format && a.levels == b.levels && a.layers == b.layers;
    };
    if (pair.image == 0 || (pair.party_image && !same_shape()) ||
        pair.probes >= ProbeLimit() || requested >= max_probes ||
        (pair.probes != 0 && present_now < pair.probe_present + 30) ||
        images[pair.image - 1].probes >= ProbeLimit() * (cls == ClsUx ? 1U : 2U)) {
        return;
    }
    if (cls != ClsSr && cls != ClsUx && !pair.party_image) {
        // A CPU store or a transfer as the other party: only its stale reads are probed
        const u8 kind = pair.party != 0 && pair.party <= sites.size()
                            ? static_cast<u8>(sites[pair.party - 1].code >> 11)
                            : u8{KindNone};
        if (kind == KindNone || kind == KindCpu || kind == KindInline || kind == KindUpload ||
            kind == KindDownload) {
            return;
        }
    }
    if (ProbePage() != ~u64{0} &&
        (images[pair.image - 1].res->image.cpu_addr >> PAGE_BITS) != ProbePage()) {
        return;
    }
    ++requested;
    ++images[pair.image - 1].probes;
    const Img& image = images[pair.image - 1];
    ++pair.probes;
    pair.probe_present = present_now;
    const u64 shader = site != 0 && site <= sites.size() &&
                               (sites[site - 1].code >> 11) <= KindIndirect
                           ? sites[site - 1].shader
                           : 0;
    try {
        std::scoped_lock lock{probe_mutex};
        probe_requests.push_back(
            {pair.id, image.res->image.gpu_addr, image.res->image.guest_size,
             pair.party_image ? images[pair.party - 1].res->image.gpu_addr : 0, pair.link_offset,
             pair.link_bound, pair.image, site, shader, cls, present_now, image.res->image.id,
             pair.party_image ? images[pair.party - 1].res->image.id : ~u32{0}});
        probe_waiting.store(static_cast<u32>(probe_requests.size()), std::memory_order_release);
    } catch (...) {
    }
}

/// One event: view `v` (acted on by `site`) against view `w` in the cell.
void Report(u64 begin, const Cell& cell, u32 v, u32 w, u8 cls, u32 site, u8 bridge = 0) {
    const CellState& s = cell.s;
    const bool v_image = v >= V_IMG;
    const bool w_image = w >= V_IMG;
    u32 image = 0;
    u32 party = 0;
    bool party_image = false;
    u8 dir = 'm';
    if (v_image && w_image && v != w) {
        // Two images over the same bytes: a class of its own (the texture cache's alias
        // handling, not the image/buffer links)
        image = s.img[v - V_IMG];
        party = s.img[w - V_IMG];
        party_image = true;
        dir = 'x';
    } else if (v_image) {
        image = s.img[v - V_IMG];
        party = w == v ? site : s.msite[w];
        dir = 'i';
    } else if (w_image) {
        image = s.img[w - V_IMG];
        party = site;
        dir = 'b';
    } else {
        party = site;
    }
    if (cls == ClsBr && !party_image && party != 0 && party <= sites.size()) {
        // Uploads of CPU-written textures and buffers: the caches' everyday bridge
        const u8 kind = static_cast<u8>(sites[party - 1].code >> 11);
        if (kind == KindCpu || kind == KindInline) {
            ++counters.up_ok;
            return;
        }
    }
    Pair& pair = PairOf(image, party, party_image);
    const u64 key = (u64{image} << 33) | (u64{party_image} << 32) | party;
    Agg& agg = present_events[{key, dir}];
    const std::pair<u64, u8> mark{key ^ (u64{dir} << 56), cls};
    if (std::ranges::find(op_reported, mark) == op_reported.end()) {
        op_reported.push_back(mark);
        ++agg.count[cls];
        // Pure: the acting view holds no write (its own or one it took over from a third
        // view, such as CPU stores it uploaded) newer than the one it lacks
        bool pure = v != w;
        for (u32 u = 0; pure && u < NV; ++u) {
            pure = u == w || s.mint[u] <= s.mint[w] || s.have[v][u] < s.mint[u];
        }
        agg.pure[cls] += pure ? 1 : 0;
        // Unproven: the access's extent is a guess (its base lies in the image), or the newer
        // write is one (a guessed extent, or a CPU read fault taken as a store)
        agg.unproven[cls] += access_unproven || (w < NV && ((s.unproven_mask >> w) & 1) != 0);
    }
    agg.bytes[cls] += cell.end - begin;
    agg.reader_site = site;
    agg.writer_site = w < NV ? s.msite[w] : 0;
    agg.other = ViewChar(dir == 'b' ? v : w);
    agg.dir = dir;
    if (cls == ClsBr || cls == ClsXe) {
        agg.bridge = bridge;
    }
    if (cls == ClsSr || cls == ClsSw || cls == ClsUx || cls == ClsSs || cls == ClsWb ||
        cls == ClsFi) {
        RequestProbe(pair, site, cls);
    }
}

/// A link line, once per image and buffer-side site.
void NoteLink(u32 image, u32 site, u64 device_addr, u64 bound_end, u64 reach_end, bool unproven,
              bool write, u8 view) {
    Pair& pair = PairOf(image, site, false);
    if (pair.linked) {
        return;
    }
    pair.linked = true;
    const ImageDesc& desc = images[image - 1].res->image;
    pair.link_offset = static_cast<s64>(device_addr) - static_cast<s64>(desc.cpu_addr);
    pair.link_bound = bound_end == WHOLE || view != V_BUF ? 0 : bound_end - device_addr;
    Out(fmt::format(R"({{"t":"link","id":"{:012x}","i":{},"s":{},"v":"{}","da":"{:x}","bound":{},)"
                    R"("reach":{},"w":{},"off":{},"p":{}}})",
                    pair.id, image, site, static_cast<char>(ViewChar(view)), device_addr,
                    bound_end == WHOLE ? -1 : static_cast<s64>(bound_end - device_addr),
                    unproven ? -1 : static_cast<s64>(reach_end - device_addr), write ? 1 : 0,
                    static_cast<s64>(device_addr) - static_cast<s64>(desc.cpu_addr),
                    present_now));
}

/// Missing-emit candidates (ReadCell), settled after the next batch of events (MeSettle).
struct MeCandidate {
    u64 begin;
    u64 end;
    u32 view;  ///< 0 guest memory, 1 buffer copy, else 2 + the image's index
    u32 other; ///< likewise: the view whose emit is the newer one
    u64 other_order;
    u64 mint;
    u32 site;
    u64 batch;
};
std::vector<MeCandidate> me_candidates;
u64 event_batches = 0;

/// Extra-emit candidates: an emit that only may be followed by a write ("maybe") found a
/// materialisation and no write of its view. Its write may still come (the emit of a draw
/// can reach the worker before the draw): settled when the second draw or dispatch after its
/// arrival comes (its own is the first at the latest) and the view was not written (XeSettle).
struct XeCandidate {
    u64 begin;
    u64 end;
    u32 view; ///< 0 guest memory, 1 buffer copy, else 2 + the image's index
    u64 op;   ///< the op clock at the emit's arrival
    u64 draw; ///< the draw clock then
};
std::vector<XeCandidate> xe_candidates;
u64 draw_clock = 0; ///< draws and dispatches the worker applied

/// The op clock stamps of view `v` (xe), and the batch of its write (me).
void StampWrite(CellState& s, u32 v) {
    s.mint_batch[v] = event_batches;
    if (v < V_IMG) {
        s.w_op[v] = op_clock;
    } else if (s.img[v - V_IMG] != 0) {
        images[s.img[v - V_IMG] - 1].w_op = op_clock;
    }
}
void StampMaterialised(CellState& s, u32 v, u32 site, u8 bridge) {
    if (v < V_IMG) {
        s.m_op[v] = op_clock;
        s.m_site[v] = site;
        s.m_bridge[v] = bridge;
    } else if (s.img[v - V_IMG] != 0) {
        Img& img = images[s.img[v - V_IMG] - 1];
        img.m_op = op_clock;
        img.m_site = site;
        img.m_bridge = bridge;
    }
}

// ---- Matching by guest operation (EDEN_NX2_COH) ------------------------------------------------

/// A guest write the oracle saw in the open guest operation's commands
struct GopWrite {
    u8 view;     ///< V_RAM (a direct window), V_BUF or V_IMG
    bool proven; ///< of proven extent
    bool op_cmd; ///< by the operation's own draw or dispatch
    u8 bounded;  ///< its range is an upper bound: 1 the shader computes its writes' bound,
                 ///< 2 a copy out of an image whose footprint the oracle does not know
    u32 image;   ///< V_IMG: its index
    u64 begin;   ///< else: its backing range
    u64 end;
    u32 site;
};
/// An emit through a GPU view that reached the worker in the open guest operation
struct GopEmit {
    u8 view;
    bool certain;
    u8 kind; ///< Coh::Kind
    bool matched;
    u32 gop;
    u64 handle; ///< V_IMG
    u64 begin;
    u64 end;
};
/// A guest clear's emit whose clear was not recorded in its own operation (deferred to a
/// pass's load op)
struct PendingClear {
    u64 handle;
    u32 gop;
};
std::vector<GopWrite> gop_writes;
std::vector<GopEmit> gop_emits;
std::vector<PendingClear> pending_clears;
/// A report's emit into a window whose copy its operation did not record: a counter value the
/// GPU resolves later (the query cache's SyncWrites, a deferred occlusion report). Matched by
/// range with that copy's write in a later operation, as a deferred clear is by its image.
struct PendingReport {
    u64 begin;
    u64 end;
    u32 gop;
    u64 remaining; ///< bytes not yet copied (a timestamped report: two 8-byte copies)
};
std::vector<PendingReport> pending_reports;
/// The query cache's copies of resolved values into windows (NoteReportCopy): only a write
/// inside one of these realises a pending report
std::vector<std::pair<u64, u64>> report_copies;
/// Guest bytes the open operation writes by a copy out of a staging buffer (NoteGuestBytes):
/// the copy from that buffer and offset whose destination lies inside them, taken once
struct Staged {
    u64 begin; ///< backing range
    u64 end;
    u64 src_key; ///< the source buffer (DepCensus key) and offset
    u64 src_offset;
};
std::vector<Staged> gop_staged;
u64 gop_staged_key = 0; ///< the source of the next EvGuestBytes ranges
u64 gop_staged_offset = 0;
/// The publish check (EDEN_NX2_COH), by 4 KiB page of the backing over all of guest memory:
/// every CPU store, publish and consumer, unfiltered. A page holds its obligations: the
/// stores on it whose publish has not come, each with its bytes, clock and state.
/// - Other: not a host store (a trap, an inline write, a report, a block write); any publish
///   over its bytes covers them.
/// - Undecided: a host store whose section has not said yet whether it is marked; Collected:
///   it was not (the gather publishes it: a publish of unproven extent over its bytes);
///   Marked: its section's end publishes it (only that publish or its take-back covers it);
///   Dropped: its section ended without that publish (a missing publish, whatever consumes).
/// ObUndecidedCovered: undecided, and a publish of unproven extent went over its bytes; that
/// cover holds only if the store turns out collected (a marked one waits for its section).
enum ObState : u8 { ObOther, ObUndecided, ObCollected, ObMarked, ObDropped, ObUndecidedCovered };
struct Obligation {
    u64 begin; ///< backing range, inside the page
    u64 end;
    u64 clock;
    u32 section;
    u8 state;
    u8 kind; ///< the store's kind
};
struct PagePending {
    u64 dev = 0;   ///< the page's device address (of the last store noted there)
    u64 noted = 0; ///< the newest clock a consumer was noted for
    std::vector<Obligation> obs;
    /// (diagnostics for an mp line) publishes over the page, and the last of them
    u32 pubs = 0;
    u8 pub_kind = 0xff;
    u8 pub_flags = 0; ///< bit 0 certain, bit 1 a section's
};
std::unordered_map<u64, PagePending> pages_pending;
/// The pages where a section has undecided or marked host stores (its end decides them)
std::unordered_map<u32, std::vector<u64>> section_pages;
u64 page_clock = 0;
/// Guest memory consumed while a CPU store on it was pending: judged once it can be (8 guest
/// operations on, and no host store it waits for is still in its section; all that are left
/// at the end of the run)
struct PublishCandidate {
    u64 begin;
    u64 end;
    u64 store; ///< the newest clock among the page's obligations when it was consumed
    u32 gop;
    u32 site;
    u8 kind;
    u8 op_kind; ///< the consuming operation's kind
    u64 dev;    ///< the page's device address
    u8 epoch;   ///< the page's write epoch state when it was consumed (Coh::EpochStateAt)
};
std::vector<PublishCandidate> publish_candidates;
bool gop_final = false; ///< the run ends: every candidate is judged now

u32 gop_cur = 0;
u32 gop_first = 0; ///< the first operation matched (the command capture ran from then on)
u8 gop_kind = 0;
bool gop_suppress = false; ///< the write being applied is matched by its own rule
bool gop_op_cmd = false;   ///< the guest operation's own draw or dispatch is being applied
u8 gop_bounded = 0;        ///< the write being applied has an upper bound for its range (GopWrite)
constexpr size_t FabricKinds = 12;
struct Coverage {
    u64 gops = 0;
    u64 writes = 0, writes_matched = 0, writes_unproven = 0, ome = 0;
    u64 writes_unproven_helper = 0; ///< ... of them helper passes and copies
    u64 omp = 0, omp_bytes = 0;     ///< range writes covered in part, and their uncovered bytes
    u64 omp_bounded = 0;            ///< ... not counted: the write's range is an upper bound
    u64 omp_extent = 0;             ///< ... not counted: a copy out of an image, footprint unknown
    u64 emits_wrong_op = 0;         ///< emits that reached the worker outside their operation
    std::array<u64, FabricKinds> emits{}, emits_matched{}, emits_possible{}, emits_extra{};
    u64 oxe = 0, emits_untracked = 0;
    u64 clears_waiting = 0, clears_realised = 0, clears_unrealised = 0, clears_no_emit = 0;
    u64 reports_waiting = 0, reports_realised = 0; ///< (the rest are unrealised at the end)
    /// ... dropped unrealised: expired (no copy 4096 guest operations on), evicted (past the
    /// list's 4096), superseded (a newer report emit for the same bytes)
    u64 reports_expired = 0, reports_evicted = 0, reports_superseded = 0;
    u64 staged_taken = 0;     ///< snapshot copies the recording thread named (NoteGuestBytes)
    u64 gop_off_recorder = 0; ///< operation notes from another thread (not taken)
    u64 zero_on_load = 0;
    u64 alias_fills = 0; ///< a clear operation's constant fill of a buffer range with no emit
    /// CPU stores (events, any range): noted; pages published, host stores taken back, pages
    /// consumed while pending, and of those never published
    u64 cpu_stores = 0, cpu_published = 0, cpu_void = 0, cpu_consumed_pending = 0, mp = 0;
    std::array<u64, 12> mp_by{}; ///< by store kind
    u64 mp_final = 0;           ///< ... of them judged at the end of the run
    /// Still pending by stores other than host stores, on a page whose write epoch was open
    /// for a guest write both when it was consumed and at the judgement (writable without a
    /// trap: RAM there is pending until the close publishes it). Not counted in mp; plan
    /// stage 2 makes a consumer close first.
    u64 mp_open = 0;
    std::array<u64, 12> mp_open_by{};
    /// ... pending only by collected host stores at the end of the run (their gather never
    /// came). Not counted in mp: listed.
    u64 mp_collected = 0;
    /// Host stores whose section ended without their publish (marked, neither published nor
    /// taken back): a dropped publish, consumed or not
    u64 sec_dropped = 0;
    u64 cpu_consumed_unproven = 0; ///< pending pages read by an access of unproven extent
    u64 cpu_cand_dropped = 0;   ///< candidates past the list's 16384
    std::array<u64, 12> cpu_by{};     ///< the stores by kind
    std::array<u64, 12> cpu_pub_by{}; ///< what published them: by the publish's fabric kind
    u64 empty_ops = 0;   ///< draws and dispatches with a zero count (they write nothing)
    u64 lines = 0;
    std::map<std::string, u64> ome_by; ///< by view and site kind
} cov;

void GopLine(const char* cls, u32 gop, u8 view, u32 image, u64 begin, u64 end, u32 site,
             u32 kind, const std::string& others);

template <typename F>
void ForPages(u64 begin, u64 end, F&& f) {
    if (end <= begin) {
        return;
    }
    for (u64 page = begin >> PAGE_BITS; page <= (end - 1) >> PAGE_BITS; ++page) {
        f(page);
    }
}

/// [begin, end) clipped to `page`
std::pair<u64, u64> InPage(u64 page, u64 begin, u64 end) {
    return {(std::max)(begin, page << PAGE_BITS), (std::min)(end, (page + 1) << PAGE_BITS)};
}

constexpr u8 ObGone = 0xff;

/// The obligations of `p` over [begin, end): `to(ob)` gives the new state of the bytes inside
/// the range (ObGone: covered, they go; its own state: unchanged)
template <typename F>
void Cover(PagePending& p, u64 begin, u64 end, F&& to) {
    std::vector<Obligation> kept;
    kept.reserve(p.obs.size() + 2);
    for (const Obligation& ob : p.obs) {
        const u8 state = ob.end <= begin || end <= ob.begin ? ob.state : to(ob);
        if (state == ob.state) {
            kept.push_back(ob);
            continue;
        }
        if (ob.begin < begin) {
            Obligation head = ob;
            head.end = begin;
            kept.push_back(head);
        }
        if (state != ObGone) {
            Obligation mid = ob;
            mid.begin = (std::max)(ob.begin, begin);
            mid.end = (std::min)(ob.end, end);
            mid.state = state;
            kept.push_back(mid);
        }
        if (end < ob.end) {
            Obligation tail = ob;
            tail.begin = end;
            kept.push_back(tail);
        }
    }
    p.obs = std::move(kept);
}

/// A CPU store on [begin, end) (any kind but a read fault, an unmap and a take-back);
/// `section`: a host store's store section
void PageStore(u64 begin, u64 end, u64 device_addr, u8 kind, bool host, u32 section) {
    if (Coh::mode == Coh::Mode::Off) {
        return; // (no fabric, no publishes: nothing to check)
    }
    ++cov.cpu_stores;
    ++cov.cpu_by[(std::min<size_t>)(kind, cov.cpu_by.size() - 1)];
    ++page_clock;
    ForPages(begin, end, [&](u64 page) {
        PagePending& p = pages_pending[page];
        p.dev = (device_addr & ~(PAGE_SIZE - 1)) + ((page - (begin >> PAGE_BITS)) << PAGE_BITS);
        const auto [b, e] = InPage(page, begin, end);
        p.obs.push_back({b, e, page_clock, section,
                         host ? u8{ObUndecided} : u8{ObOther}, kind});
        if (host && section != 0) {
            std::vector<u64>& pages = section_pages[section];
            if (pages.empty() || pages.back() != page) {
                pages.push_back(page);
            }
        }
    });
}

void ErasePageIfDone(std::unordered_map<u64, PagePending>::iterator it) {
    if (it->second.obs.empty()) {
        pages_pending.erase(it);
    }
}

/// The host stores of section `section` on [begin, end) did not happen
void PageVoid(u64 begin, u64 end, u32 section) {
    ForPages(begin, end, [&](u64 page) {
        const auto it = pages_pending.find(page);
        if (it == pages_pending.end()) {
            return;
        }
        const size_t before = it->second.obs.size();
        const auto [b, e] = InPage(page, begin, end);
        Cover(it->second, b, e, [&](const Obligation& ob) {
            return ob.state != ObOther && ob.section == section ? ObGone : ob.state;
        });
        cov.cpu_void += before != it->second.obs.size() ? 1 : 0;
        ErasePageIfDone(it);
    });
}

/// The host stores of section `section` on [begin, end) are marked
void PageMarked(u64 begin, u64 end, u32 section) {
    ForPages(begin, end, [&](u64 page) {
        const auto it = pages_pending.find(page);
        if (it == pages_pending.end()) {
            return;
        }
        for (Obligation& ob : it->second.obs) {
            if ((ob.state == ObUndecided || ob.state == ObUndecidedCovered) &&
                ob.section == section && ob.begin < end && begin < ob.end) {
                ob.state = ObMarked; // (a provisional cover does not hold for it)
            }
        }
    });
}

/// Section `section` ended: its undecided host stores were collected, its marked ones that
/// are still there lost their publish
void SectionEnded(u32 section) {
    const auto pages = section_pages.find(section);
    if (pages == section_pages.end()) {
        return;
    }
    for (const u64 page : pages->second) {
        const auto it = pages_pending.find(page);
        if (it == pages_pending.end()) {
            continue;
        }
        // Collected: a provisional cover holds now
        std::erase_if(it->second.obs, [section](const Obligation& ob) {
            return ob.section == section && ob.state == ObUndecidedCovered;
        });
        for (Obligation& ob : it->second.obs) {
            if (ob.section != section) {
                continue;
            }
            if (ob.state == ObUndecided) {
                ob.state = ObCollected;
            } else if (ob.state == ObMarked) {
                ob.state = ObDropped;
                ++cov.sec_dropped;
                GopLine("msd", gop_cur, V_RAM, 0, ob.begin, ob.end, 0, ob.kind,
                        fmt::format("dev {:x} section {}", it->second.dev, section));
            }
        }
    }
    for (const u64 page : pages->second) {
        if (const auto it = pages_pending.find(page); it != pages_pending.end()) {
            ErasePageIfDone(it);
        }
    }
    section_pages.erase(pages);
}

/// The mapping is gone: nothing is pending there any more, nor judged
void PageRetire(u64 begin, u64 end) {
    ForPages(begin, end, [&](u64 page) { pages_pending.erase(page); });
    std::erase_if(publish_candidates, [&](const PublishCandidate& cand) {
        return cand.begin < end && begin < cand.end;
    });
}

/// Guest memory's publish on [begin, end):
/// - a host store section's own (`section`) covers that section's stores;
/// - any covers the other stores' bytes it spans;
/// - one of unproven extent (the gather, a batch, an epoch's close) also covers undecided
///   and collected host stores; a certain one of another kind does not (it publishes its
///   own bytes, not a host store's);
/// - a marked host store is covered only by its own section's publish.
void PagePublish(u64 begin, u64 end, bool certain, u8 kind, u32 section) {
    ForPages(begin, end, [&](u64 page) {
        const auto it = pages_pending.find(page);
        if (it == pages_pending.end()) {
            return;
        }
        PagePending& p = it->second;
        const auto [b, e] = InPage(page, begin, end);
        const size_t before = p.obs.size();
        Cover(p, b, e, [&](const Obligation& ob) -> u8 {
            if (section != 0 && ob.section == section && ob.state != ObOther) {
                return ObGone; // its own section's publish
            }
            switch (ob.state) {
            case ObOther:
                return ObGone;
            case ObCollected:
                return certain ? ob.state : ObGone;
            case ObUndecided:
                return certain ? ob.state : u8{ObUndecidedCovered};
            default:
                return ob.state;
            }
        });
        ++p.pubs;
        p.pub_kind = kind;
        p.pub_flags = static_cast<u8>((certain ? 1 : 0) | (section != 0 ? 2 : 0));
        if (p.obs.size() != before || p.obs.empty()) {
            ++cov.cpu_pub_by[(std::min<size_t>)(kind, cov.cpu_pub_by.size() - 1)];
        }
        if (p.obs.empty()) {
            ++cov.cpu_published;
        }
        ErasePageIfDone(it);
    });
}

/// Guest memory on [begin, end) is taken as a source (an upload, a read through a window);
/// `proven`: by an access of proven extent (else only counted)
void PagesConsumed(u64 begin, u64 end, u32 site, bool proven = true) {
    if (!fabric_seen) {
        return;
    }
    ForPages(begin, end, [&](u64 page) {
        const auto it = pages_pending.find(page);
        if (it == pages_pending.end()) {
            return;
        }
        PagePending& p = it->second;
        const auto [b, e] = InPage(page, begin, end);
        u64 newest = 0;
        u8 kind = 0;
        for (const Obligation& ob : p.obs) {
            if (ob.end <= b || e <= ob.begin) {
                continue; // (other bytes of the page)
            }
            if (ob.clock > newest) {
                newest = ob.clock;
                kind = ob.state == ObOther ? ob.kind : u8{StoreHost};
            }
        }
        if (newest == 0 || p.noted == newest) {
            return;
        }
        if (!proven) {
            ++cov.cpu_consumed_unproven;
            return;
        }
        p.noted = newest;
        ++cov.cpu_consumed_pending;
        if (publish_candidates.size() < 16384) {
            publish_candidates.push_back({b, e, newest, gop_cur, site, kind, gop_kind, p.dev,
                                          Coh::EpochStateAt(p.dev)});
        } else {
            ++cov.cpu_cand_dropped;
        }
    });
}

void GopWrote(u32 view, u32 image, u64 begin, u64 end, u32 site, bool proven) {
    if (!fabric_seen || gop_suppress || gop_writes.size() >= 65536) {
        return;
    }
    const u8 v = static_cast<u8>(view >= V_IMG ? V_IMG : view);
    if (!gop_writes.empty()) {
        const GopWrite& last = gop_writes.back();
        if (last.view == v && last.image == image && last.begin == begin && last.end == end &&
            last.proven == proven) {
            return;
        }
    }
    gop_writes.push_back({v, proven, gop_op_cmd, gop_bounded, image, begin, end, site});
}

struct BufferView;
void GopWroteRuns(const BufferView& view, u32 site);

constexpr const char* GOP_VIEW = "rbi";

/// `others`: what stood on the other side in the operation (a missing emit: its emits; an
/// extra one: its writes), the first few as view, image or backing address, and kind
void GopLine(const char* cls, u32 gop, u8 view, u32 image, u64 begin, u64 end, u32 site,
             u32 kind, const std::string& others) {
    // (the first of each class, view, operation kind and kind in full; 600 lines in all)
    static std::map<u64, u32> seen;
    const u64 key = (u64{static_cast<u8>(cls[1])} << 40) | (u64{static_cast<u8>(cls[2])} << 32) |
                    (u64{view} << 24) |
                    (u64{gop_kind} << 16) | kind;
    if (cov.lines >= 600 || ++seen[key] > 40) {
        return;
    }
    ++cov.lines;
    Out(fmt::format(R"({{"t":"gop","c":"{}","op":{},"ok":{},"v":"{}","i":{},"ph":"{:x}","n":{},)"
                    R"("s":{},"k":{},"p":{},"o":"{}"}})",
                    cls, gop, gop_kind, GOP_VIEW[view], image, begin, end - begin, site, kind,
                    present_now, others));
}

/// The open guest operation ends (the next one's note came, or the run ends): its writes
/// against its emits.
void GopSettle() {
    if (!fabric_seen || !capture_seen) {
        // (before the command capture runs the oracle sees no write to match)
        gop_writes.clear();
        gop_emits.clear();
        gop_staged.clear();
        return;
    }
    // Guest memory consumed with a store pending: judged against the obligations it met (not
    // a later store's), 8 operations on, once no host store among them is still in its
    // section (an undecided or marked one: its thread can be held in the caches' locks while
    // the GPU thread goes on), and all at the end of the run
    if (!publish_candidates.empty()) {
        size_t kept = 0;
        const u8 kind_now = gop_kind;
        for (const PublishCandidate& cand : publish_candidates) {
            if (!gop_final && gop_cur < cand.gop + 8) {
                publish_candidates[kept++] = cand;
                continue;
            }
            const auto it = pages_pending.find(cand.begin >> PAGE_BITS);
            if (it == pages_pending.end()) {
                continue; // published
            }
            const PagePending& p = it->second;
            bool in_section = false, other = false, collected = false, dropped = false;
            u8 kind = 0;
            for (const Obligation& ob : p.obs) {
                if (ob.clock > cand.store || ob.end <= cand.begin || cand.end <= ob.begin) {
                    continue; // (a later store, or other bytes: not what the consumer met)
                }
                in_section |= ob.state == ObUndecided || ob.state == ObMarked ||
                              ob.state == ObUndecidedCovered;
                other |= ob.state == ObOther;
                collected |= ob.state == ObCollected;
                dropped |= ob.state == ObDropped;
                kind = ob.state == ObOther ? ob.kind : u8{StoreHost};
            }
            if (!in_section && !other && !collected && !dropped) {
                continue; // published
            }
            if (!gop_final && (in_section || (collected && !other && !dropped))) {
                publish_candidates[kept++] = cand; // (its section or its gather has to come)
                continue;
            }
            const size_t by = (std::min<size_t>)(kind, cov.mp_by.size() - 1);
            // An open guest epoch at the consumer and now excuses only other stores
            const bool open = !in_section && !dropped && !collected &&
                              (cand.epoch & 1) != 0 && (Coh::EpochStateAt(cand.dev) & 1) != 0;
            const bool only_collected = collected && !other && !dropped && !in_section;
            const char* cls = "mp";
            if (open) {
                ++cov.mp_open;
                ++cov.mp_open_by[by];
                cls = "mpo";
            } else if (only_collected) {
                ++cov.mp_collected;
                cls = "mpc";
            } else {
                ++cov.mp;
                cov.mp_final += gop_final ? 1 : 0;
                ++cov.mp_by[by];
            }
            std::string obs;
            for (size_t i = 0; i < p.obs.size() && i < 4; ++i) {
                const Obligation& ob = p.obs[i];
                obs += fmt::format("{}{:x}+{} s{} st{} k{} c{}", i != 0 ? "; " : "",
                                   ob.begin & (PAGE_SIZE - 1), ob.end - ob.begin, ob.section,
                                   ob.state, ob.kind, ob.clock <= cand.store ? "<=" : ">");
            }
            gop_kind = cand.op_kind; // (the line names the consumer's operation kind)
            GopLine(cls, cand.gop, V_RAM, 0, cand.begin, cand.end, cand.site, kind,
                    fmt::format("dev {:x} epoch {}/{} pubs {} last k{} f{} | {}", cand.dev,
                                cand.epoch, Coh::EpochStateAt(cand.dev), p.pubs, p.pub_kind,
                                p.pub_flags, obs));
            gop_kind = kind_now;
        }
        publish_candidates.resize(kept);
    }
    ++cov.gops;
    if (gop_first == 0) {
        gop_first = (std::max)(gop_cur, 1U);
    }
    // An image emit names its image by handle: resolved now (an image no command named and
    // the oracle does not track stays 0)
    std::vector<u32> emit_image(gop_emits.size(), 0);
    std::vector<u8> untracked(gop_emits.size(), 0);
    for (size_t i = 0; i < gop_emits.size(); ++i) {
        const GopEmit& e = gop_emits[i];
        if (e.view != V_IMG) {
            continue;
        }
        const std::shared_ptr<Res> res = Lookup(e.handle);
        if (!res || res->type != 2 || res->image.scattered) {
            untracked[i] = 1;
        } else {
            emit_image[i] = res->index;
        }
    }
    const auto emits_text = [&] {
        std::string out;
        for (size_t i = 0; i < gop_emits.size() && i < 10; ++i) {
            const GopEmit& e = gop_emits[i];
            out += e.view == V_IMG
                       ? fmt::format("{}i{}k{}{}", out.empty() ? "" : " ", emit_image[i], e.kind,
                                     e.certain ? "c" : "")
                       : fmt::format("{}{}{:x}+{}k{}{}", out.empty() ? "" : " ", GOP_VIEW[e.view],
                                     e.begin, e.end - e.begin, e.kind, e.certain ? "c" : "");
        }
        return out;
    };
    const auto writes_text = [&] {
        std::string out;
        for (size_t i = 0; i < gop_writes.size() && i < 10; ++i) {
            const GopWrite& w = gop_writes[i];
            out += w.view == V_IMG
                       ? fmt::format("{}i{}{}", out.empty() ? "" : " ", w.image,
                                     w.proven ? "" : "u")
                       : fmt::format("{}{}{:x}+{}{}", out.empty() ? "" : " ", GOP_VIEW[w.view],
                                     w.begin, w.end - w.begin, w.proven ? "" : "u");
        }
        return out;
    };
    for (const GopWrite& w : gop_writes) {
        ++cov.writes;
        const u32 site_kind =
            w.site != 0 && w.site <= sites.size() ? sites[w.site - 1].code >> 11 : 0U;
        // A guest clear's constant fill of a buffer range: the clear alias fill, which gives
        // the buffer copy the cleared image's bytes (a materialisation: the image's emit is
        // the guest write)
        const bool alias_fill = gop_kind == 2 && site_kind == KindFill && w.view != V_IMG;
        bool matched = false;
        // (a range write: what of it the operation's emits cover)
        std::vector<std::pair<u64, u64>> covered;
        for (size_t i = 0; i < gop_emits.size(); ++i) {
            GopEmit& e = gop_emits[i];
            if (e.gop != gop_cur || e.view != w.view ||
                (w.view == V_IMG ? emit_image[i] != w.image
                                 : !(e.begin < w.end && w.begin < e.end))) {
                continue;
            }
            if (alias_fill) {
                continue; // an emit for the fill: the materialisation minted (extra)
            }
            e.matched = true;
            matched = true; // (every emit over it is matched: no break)
            if (w.view != V_IMG) {
                covered.emplace_back((std::max)(e.begin, w.begin), (std::min)(e.end, w.end));
            }
        }
        if (matched && w.view != V_IMG && w.proven) {
            std::ranges::sort(covered);
            u64 at = w.begin;
            u64 missing = 0;
            for (const auto& [begin, end] : covered) {
                missing += begin > at ? begin - at : 0;
                at = (std::max)(at, end);
            }
            missing += w.end > at ? w.end - at : 0;
            if (missing > 64 && w.bounded == 2) {
                ++cov.omp_extent;
            } else if (missing > 64 && w.bounded != 0) {
                ++cov.omp_bounded;
            } else if (missing > 64) {
                ++cov.omp;
                cov.omp_bytes += missing;
                GopLine("omp", gop_cur, w.view, 0, w.begin, w.end, w.site, site_kind,
                        fmt::format("{} B uncovered: {}", missing, emits_text()));
            }
        }
        if (!matched && w.view == V_RAM && !pending_reports.empty() &&
            std::ranges::any_of(report_copies, [&](const std::pair<u64, u64>& c) {
                return w.begin >= c.first && w.end <= c.second;
            })) {
            // A deferred report's copy (tagged by the query cache), inside the report's bytes:
            // its emit came in the report's own operation
            const auto it = std::ranges::find_if(pending_reports, [&](const PendingReport& r) {
                return w.begin >= r.begin && w.end <= r.end;
            });
            if (it != pending_reports.end()) {
                matched = true;
                const u64 bytes = w.end - w.begin;
                it->remaining -= (std::min)(it->remaining, bytes);
                if (it->remaining == 0) {
                    ++cov.reports_realised;
                    pending_reports.erase(it);
                }
            }
        }
        if (matched) {
            ++cov.writes_matched;
        } else if (!w.proven) {
            ++cov.writes_unproven;
            cov.writes_unproven_helper += site_kind == KindHelper || site_kind == KindCopy ? 1 : 0;
        } else if (alias_fill) {
            ++cov.alias_fills;
        } else {
            ++cov.ome;
            const u32 kind = site_kind;
            ++cov.ome_by[fmt::format("{}{}", GOP_VIEW[w.view], kind)];
            GopLine("ome", gop_cur, w.view, w.image, w.begin, w.end, w.site, kind, emits_text());
        }
    }
    for (size_t i = 0; i < gop_emits.size(); ++i) {
        const GopEmit& e = gop_emits[i];
        const size_t kind = (std::min<size_t>)(e.kind, FabricKinds - 1);
        ++cov.emits[kind];
        cov.emits_wrong_op += e.gop != gop_cur ? 1 : 0;
        if (e.matched) {
            ++cov.emits_matched[kind];
        } else if (untracked[i] != 0) {
            ++cov.emits_untracked;
        } else if (e.view == V_IMG && e.kind == 8 /* Coh::KindClear */) {
            // Accepted, recorded later with its pass (or never)
            ++cov.clears_waiting;
            if (pending_clears.size() >= 4096) {
                pending_clears.erase(pending_clears.begin(), pending_clears.begin() + 1024);
                cov.clears_unrealised += 1024;
            }
            pending_clears.push_back({e.handle, e.gop});
        } else if (e.view == V_RAM && e.kind == 6 /* Coh::KindReport */) {
            // Into a window, its value resolved and copied later (or never)
            ++cov.reports_waiting;
            cov.reports_superseded += std::erase_if(pending_reports, [&](const PendingReport& r) {
                return r.begin == e.begin && r.end == e.end;
            });
            if (pending_reports.size() >= 4096) {
                pending_reports.erase(pending_reports.begin(), pending_reports.begin() + 1024);
                cov.reports_evicted += 1024;
            }
            pending_reports.push_back({e.begin, e.end, e.gop, e.end - e.begin});
        } else if (e.certain || (gop_kind == 2 && e.view != V_IMG)) {
            // (a clear operation writes no buffer range: an emit for one in it is the alias
            // fill's, a materialisation that minted)
            ++cov.oxe;
            ++cov.emits_extra[kind];
            GopLine("oxe", e.gop, e.view, emit_image[i], e.begin, e.end, 0,
                    static_cast<u32>(kind), writes_text());
        } else {
            ++cov.emits_possible[kind];
        }
    }
    gop_writes.clear();
    gop_emits.clear();
    gop_staged.clear();
    report_copies.clear();
    // Reports with no copy 4096 operations on: unrealised
    cov.reports_expired += std::erase_if(pending_reports, [](const PendingReport& r) {
        return gop_cur > r.gop + 4096;
    });
}

/// A pass's load op clears `image` for the guest clear accepted in operation `gop`: its emit
/// waits in the open operation, or among the deferred ones.
void GopClearRealised(u32 image, u32 gop, u32 site) {
    if (!fabric_seen) {
        return;
    }
    const u64 handle = images[image - 1].res->handle;
    if (gop_first == 0 || gop < gop_first) {
        return; // accepted before the matching began: its emit was not kept
    }
    if (gop == gop_cur) {
        GopWrote(V_IMG, image, 0, 0, site, true);
        return;
    }
    for (auto it = pending_clears.begin(); it != pending_clears.end(); ++it) {
        if (it->handle == handle && it->gop == gop) {
            pending_clears.erase(it);
            ++cov.clears_realised;
            return;
        }
    }
    // (its emit may also still wait in the open operation: sent in `gop`, drained late)
    for (GopEmit& e : gop_emits) {
        if (e.view == V_IMG && e.handle == handle && e.gop == gop) {
            e.matched = true;
            ++cov.clears_realised;
            return;
        }
    }
    ++cov.clears_no_emit;
    ++cov.ome;
    ++cov.ome_by["i13d"];
    GopLine("ome", gop, V_IMG, image, 0, 0, site, KindClear, "deferred clear");
}

void GopImageGone(u64 handle) {
    const size_t before = pending_clears.size();
    std::erase_if(pending_clears, [handle](const PendingClear& c) { return c.handle == handle; });
    cov.clears_unrealised += before - pending_clears.size();
}

void CoverageLine() {
    if (!fabric_seen) {
        return;
    }
    const auto list = [](const std::array<u64, FabricKinds>& values) {
        std::string out;
        for (const u64 value : values) {
            out += fmt::format("{}{}", out.empty() ? "" : ",", value);
        }
        return out;
    };
    const auto list12 = [](const std::array<u64, 12>& values) {
        std::string out;
        for (const u64 value : values) {
            out += fmt::format("{}{}", out.empty() ? "" : ",", value);
        }
        return out;
    };
    const std::string mp_by = list12(cov.mp_by);
    const u64 pending_end = pages_pending.size();
    std::string by;
    for (const auto& [key, count] : cov.ome_by) {
        by += fmt::format(R"({}"{}":{})", by.empty() ? "" : ",", key, count);
    }
    Out(fmt::format(
        R"({{"t":"cov","gops":{},"w":{},"w_matched":{},"w_unproven":{},"ome":{},"ome_by":{{{}}},)"
        R"("e":[{}],"e_matched":[{}],"e_possible":[{}],"e_extra":[{}],"oxe":{},"e_untracked":{},)"
        R"("clr_waiting":{},"clr_realised":{},"clr_unrealised":{},"clr_no_emit":{},"zol":{},)"
        R"("alias_fill":{},"empty_ops":{},"omp":{},"omp_bytes":{},"w_unproven_helper":{},)"
        R"("e_wrong_op":{},"omp_bounded":{},"cpu_stores":{},"cpu_published":{},"cpu_void":{},)"
        R"("cpu_consumed_pending":{},"mp":{},"mp_by":[{}],"cpu_pending_end":{},"cpu_by":[{}],)"
        R"("cpu_pub_by":[{}],"omp_extent":{},"mp_final":{},"cpu_consumed_unproven":{},)"
        R"("cpu_cand_dropped":{},"mp_open":{},"mp_open_by":[{}],"mp_collected":{},)"
        R"("rep_waiting":{},"rep_realised":{},"rep_unrealised_end":{},"staged_taken":{},)"
        R"("gop_off_recorder":{},"sec_dropped":{},"pages_obligations_end":{},)"
        R"("rep_expired":{},"rep_evicted":{},"rep_superseded":{}}})",
        cov.gops, cov.writes, cov.writes_matched, cov.writes_unproven, cov.ome, by,
        list(cov.emits), list(cov.emits_matched), list(cov.emits_possible),
        list(cov.emits_extra), cov.oxe, cov.emits_untracked, cov.clears_waiting,
        cov.clears_realised, cov.clears_unrealised + pending_clears.size(), cov.clears_no_emit,
        cov.zero_on_load, cov.alias_fills, cov.empty_ops, cov.omp, cov.omp_bytes,
        cov.writes_unproven_helper, cov.emits_wrong_op, cov.omp_bounded, cov.cpu_stores,
        cov.cpu_published, cov.cpu_void, cov.cpu_consumed_pending, cov.mp, mp_by, pending_end,
        list12(cov.cpu_by), list12(cov.cpu_pub_by), cov.omp_extent, cov.mp_final,
        cov.cpu_consumed_unproven, cov.cpu_cand_dropped, cov.mp_open, list12(cov.mp_open_by),
        cov.mp_collected, cov.reports_waiting, cov.reports_realised, pending_reports.size(),
        cov.staged_taken, gop_off_recorder.load(std::memory_order_relaxed), cov.sec_dropped,
        [] {
            u64 n = 0;
            for (const auto& [page, p] : pages_pending) {
                n += p.obs.size();
            }
            return n;
        }(),
        cov.reports_expired, cov.reports_evicted, cov.reports_superseded));
}

void MintCell(u64 begin, Cell& cell, u32 v, bool full, u32 site, bool constant, u32 value) {
    CellState& s = cell.s;
    ++state_epoch;
    s.buf_used |= v == V_BUF;
    s.unproven_mask = (s.unproven_mask & ~(1U << v)) | (mint_unproven ? 1U << v : 0U);
    if (full) {
        u64 newest = 0;
        for (u32 w = 0; w < NV; ++w) {
            newest = (std::max)(newest, s.mint[w]);
        }
        if (constant && s.const_seq != 0 && s.const_seq == newest && s.const_value == value) {
            // The same constant again: the views that were current hold these bytes already
            std::array<bool, NV> current{};
            for (u32 x = 0; x < NV; ++x) {
                current[x] = Valid(s, x);
            }
            // (to a buffer copy or guest memory that was stale it is a copy of what the newest
            // holds: the clear alias fill, a clear's mirror. An image's clear is the guest's,
            // whichever of the two equal constants the worker runs first)
            if (current[v] || v >= V_IMG) {
                StampWrite(s, v);
            } else {
                StampMaterialised(s, v, site, BridgeConst);
                s.mint_batch[v] = event_batches;
            }
            s.mint[v] = seq;
            s.msite[v] = site;
            for (u32 x = 0; x < NV; ++x) {
                if (current[x] || x == v) {
                    s.have[x].fill(seq);
                    if (x != v) {
                        s.bridge[x] = BridgeConst;
                    }
                }
            }
            s.const_seq = seq;
            return;
        }
        // A stale state nobody used ends here
        // (guest memory is left out: the oracle sees no CPU read; the buffer copy only where
        // the GPU used it)
        for (u32 x = V_BUF; x < NV; ++x) {
            if (x == v || (x >= V_IMG && s.img[x - V_IMG] == 0) || (x == V_BUF && !s.buf_used)) {
                continue;
            }
            for (u32 w = 0; w < NV; ++w) {
                if (w != x && s.mint[w] > s.have[x][w] && s.seen[x][w] != s.mint[w]) {
                    Report(begin, cell, x, w, ClsOb, site);
                }
            }
        }
        StampWrite(s, v);
        s.mint.fill(0);
        s.msite.fill(0);
        s.mint[v] = seq;
        s.msite[v] = site;
        s.have[v].fill(seq);
        s.bridge[v] = BridgeNone;
        s.const_seq = constant ? seq : 0;
        s.const_value = value;
        return;
    }
    for (u32 w = 0; w < NV; ++w) {
        if (s.mint[w] > s.have[v][w]) {
            s.seen[v][w] = s.mint[w];
            Report(begin, cell, v, w, ClsSw, site);
        }
    }
    StampWrite(s, v);
    s.mint[v] = seq;
    s.msite[v] = site;
    s.have[v][v] = seq;
    s.const_seq = 0;
}

/// Returns whether it reported anything.
// ---- EDEN_NX2_COH_DIR: the ownership directory against the oracle (design-2Cb section 6a)

/// The colour channels a format stores (1 to 4, RGBA order): a clear's value counts in those
/// only (a one-channel image cleared to (0, 0, 0, 1) holds zero bytes).
u32 ColorChannels(u32 format) {
    using PF = VideoCore::Surface::PixelFormat;
    switch (static_cast<PF>(format)) {
    case PF::R8_UNORM:
    case PF::R8_SNORM:
    case PF::R8_SINT:
    case PF::R8_UINT:
    case PF::R16_FLOAT:
    case PF::R16_UNORM:
    case PF::R16_SNORM:
    case PF::R16_UINT:
    case PF::R16_SINT:
    case PF::R32_FLOAT:
    case PF::R32_UINT:
    case PF::R32_SINT:
        return 1;
    case PF::R8G8_UNORM:
    case PF::R8G8_SNORM:
    case PF::R8G8_SINT:
    case PF::R8G8_UINT:
    case PF::R16G16_UNORM:
    case PF::R16G16_FLOAT:
    case PF::R16G16_UINT:
    case PF::R16G16_SINT:
    case PF::R16G16_SNORM:
    case PF::R32G32_FLOAT:
    case PF::R32G32_SINT:
    case PF::R32G32_UINT:
        return 2;
    case PF::R5G6B5_UNORM:
    case PF::B5G6R5_UNORM:
    case PF::B10G11R11_FLOAT:
    case PF::R32G32B32_FLOAT:
    case PF::R16G16B16X16_FLOAT:
    case PF::E5B9G9R9_FLOAT:
        return 3;
    default:
        return 4;
    }
}

/// The captured read being replayed: the directory's pieces for it (device addresses), and
/// where the cells it meets lie in the device address space.
struct DirCtx {
    const std::vector<DepCensus::DirPiece>* pieces = nullptr;
    u32 access = 0;
    u64 run_phys = 0;
    u64 run_size = 0;
    u64 run_device = 0;
    const Res* image = nullptr; ///< a read through an image: its backing runs give the address
    bool active = false;
    bool mapped = false; ///< run_phys / run_size / run_device are set (a buffer copy's run)
    u32 handovers = 0;   ///< the capture's (CaptureRef::dir_handovers)
    /// EDEN_NX2_COH_WITNESS: the capture's candidates and row (0: none), and the access's
    /// site code (its storage binding's index)
    const std::vector<DepCensus::WitnessCandidates>* witness = nullptr;
    u32 witness_id = 0;
    u16 code = 0;
};
DirCtx dir_ctx;
u32 dir_value_lines = 0;

// ---- EDEN_NX2_COH_WITNESS: the cells a guessed access leaves unchecked (design-witness.md)

/// A cell of a guessed access past the image the base lies in, kept until the operation's
/// witness row is read: which of the row's intervals lie over it, and what a hit would mean.
struct Parked {
    u64 begin;   ///< the cell
    u64 device;  ///< its first byte the access's bound covers (device address)
    u32 site;
    u32 op;      ///< the oracle's number of the operation
    u16 binding; ///< the row binding (a graphics stage's: stage * MAX_SSBOS + binding)
    u8 mask;     ///< the slots whose interval meets the cell
    bool hull;   ///< the last slot holds a hull of several candidates
    bool write;  ///< the access is a write binding's
    bool stale;  ///< a GPU writer's bytes that neither the access's view nor guest memory held
    bool skipped = false; ///< the comparison counted this read of the cell as skipped
};
std::unordered_map<u32, std::vector<Parked>> witness_parked;
/// The cell WitnessPark was last asked about (the comparison's skip of the same read comes
/// right after it): parked as witness_parked[id][index], or not parked.
struct WitnessLast {
    u64 begin = 0;
    u32 v = 0;
    u32 id = 0;
    size_t index = 0;
    bool asked = false;
    bool parked = false;
} witness_last;

/// The comparison counted the read of cell `begin` through view `v` as skipped: tied to the
/// witness's verdict for that read (given when the row is read; none if it was not parked).
void WitnessSkipped(u64 begin, u32 v) {
    if (!CohDir::WitnessOn()) {
        return;
    }
    const WitnessLast last = witness_last;
    witness_last = {};
    if (last.asked && last.parked && last.begin == begin && last.v == v) {
        const auto it = witness_parked.find(last.id);
        if (it != witness_parked.end() && last.index < it->second.size()) {
            it->second[last.index].skipped = true;
            return;
        }
    }
    CohDir::NoteWitness(CohDir::Witness::SkippedNoVerdict);
}
size_t witness_parked_cells = 0;
constexpr size_t WitnessParkedCap = size_t{1} << 21;
u32 witness_lines = 0;
u32 witness_unobserved_lines = 0;

/// The cell `begin` of the access in dir_ctx, whose bytes [lo, hi) (offsets from the access's
/// base, `device` the first one's address) the access's bound covers, lies past the image the
/// base lies in: the oracle cannot say whether the shader touched it. Parked for the row.
void WitnessPark(u64 begin, const Cell& cell, u32 v, u32 site, bool write, u64 lo, u64 hi,
                 u64 device) {
    using CohDir::Witness;
    witness_last = {};
    if (!CohDir::WitnessOn() || hi <= lo) {
        return;
    }
    witness_last.begin = begin;
    witness_last.v = v;
    witness_last.asked = true;
    const DepCensus::WitnessCandidates* row = nullptr;
    // (the access's storage binding and stage: 5 compute, its own row; 0 to 4 a draw's row)
    const u32 stage = (dir_ctx.code >> 8) & 7;
    const u32 row_binding =
        (stage == 5 ? 0U : stage * Shader::CohWitness::BINDINGS) + (dir_ctx.code & 0xff);
    if (dir_ctx.witness_id != 0 && dir_ctx.witness != nullptr && (dir_ctx.code >> 11) == KindSsbo &&
        (dir_ctx.code & 0xff) < Shader::CohWitness::BINDINGS &&
        (stage == 5 || stage < Shader::CohWitness::GSTAGES)) {
        for (const DepCensus::WitnessCandidates& candidates : *dir_ctx.witness) {
            if (candidates.access == dir_ctx.access) {
                row = &candidates;
                break;
            }
        }
    }
    u8 mask = 0;
    DepCensus::WitnessSlots slots;
    if (row != nullptr) {
        slots = DepCensus::SlotsOf(*row);
        for (u32 i = 0; i < DepCensus::WitnessK; ++i) {
            if (slots.at[i].first < hi && lo < slots.at[i].second) {
                mask |= static_cast<u8>(1U << i);
            }
        }
    }
    if (mask == 0 || witness_parked_cells >= WitnessParkedCap) {
        // No row for the operation (a pipeline without the witness, more rows in flight than
        // are kept), an access that is no storage binding, or the cell's image was no
        // candidate when the operation was set up (born since, or not one the feed knows):
        // never taken as "no hit". Counted by reason; the first ones written down
        const bool storage = (dir_ctx.code >> 11) == KindSsbo &&
                             (stage == 5 || stage < Shader::CohWitness::GSTAGES);
        const Witness reason = dir_ctx.witness_id == 0 || witness_parked_cells >= WitnessParkedCap
                                   ? Witness::UnobservedNoRow
                               : !storage ? Witness::UnobservedNotStorage
                                          : Witness::UnobservedNoCandidate;
        CohDir::NoteWitness(Witness::Unobserved);
        CohDir::NoteWitness(reason);
        if (witness_unobserved_lines < 60) {
            ++witness_unobserved_lines;
            Out(fmt::format(
                R"({{"t":"witness","r":"unobserved","why":"{}","ph":"{:x}","da":"{:x}","lo":{},)"
                R"("hi":{},"code":{},"v":{},"wr":{},"row":{},"cands":{},"site":{},"op":{}}})",
                reason == Witness::UnobservedNoRow        ? "no_row"
                : reason == Witness::UnobservedNotStorage ? "not_storage"
                                                          : "no_candidate",
                begin, device, lo, hi, dir_ctx.code, v, write ? 1 : 0, dir_ctx.witness_id,
                row != nullptr ? static_cast<int>(row->count) : -1, site, seq));
        }
        return;
    }
    {
        // The candidate should cover the cell's bytes (an image's range against the cell under
        // that image): one that only meets them is misplaced (a direct window's candidate
        // comes from a device address the binder gave; nothing else checks that it is the
        // access's first byte)
        bool covered = false;
        for (u32 i = 0; i < DepCensus::WitnessK; ++i) {
            covered |= ((mask >> i) & 1) != 0 && slots.at[i].first <= lo && hi <= slots.at[i].second;
        }
        if (!covered) {
            CohDir::NoteWitness(Witness::ParkedPartial);
        }
    }
    const CellState& s = cell.s;
    u32 newest = 0;
    for (u32 w = 1; w < NV; ++w) {
        newest = s.mint[w] > s.mint[newest] ? w : newest;
    }
    const bool stale = newest != V_RAM && s.mint[newest] != 0 &&
                       s.have[V_RAM][newest] < s.mint[newest] && s.have[v][newest] < s.mint[newest];
    std::vector<Parked>& cells = witness_parked[dir_ctx.witness_id];
    cells.push_back({begin, device, site, static_cast<u32>(seq), static_cast<u16>(row_binding),
                     mask, slots.hull, write, stale});
    witness_last.id = dir_ctx.witness_id;
    witness_last.index = cells.size() - 1;
    witness_last.parked = true;
    ++witness_parked_cells;
    CohDir::NoteWitness(Witness::Parked);
}
std::unordered_map<u64, u64> dir_judged; ///< per cell: the newest write it was judged for
std::unordered_map<u64, u64> dir_skipped; ///< ... it was left unchecked for
std::map<std::string, u32> dir_class_lines; ///< lines written to the census file, per class

struct PayloadStats {
    u64 layouts{}, fallback{}, bytes{}, pieces{}, mixed{}, details{}, pure{};
} payload_stats;

// Alias copies carry cell-wide history, but an image read cannot observe its
// padding. Recover the destination texel mask from the readback reference, not
// the directory's copy-span calculation. Never infer occupancy from holder bits.
Payload ReadPayload(const ImageDesc& desc) {
    constexpr auto unsupported = ImageFlagBits::Converted | ImageFlagBits::TrimmedLevels |
                                 ImageFlagBits::Rescaled | ImageFlagBits::Unbacked;
    if (desc.scattered || desc.type != static_cast<u8>(ImageType::e2D) ||
        desc.layers != 1 || desc.levels != 1 || desc.depth != 1 || desc.samples != 1 ||
        !desc.width || !desc.height || !desc.guest_size || desc.guest_size > (16ULL << 20) ||
        True(static_cast<ImageFlagBits>(desc.flags) & unsupported)) return {};
    ImageInfo info{};
    info.type = ImageType::e2D;
    info.format = static_cast<VideoCore::Surface::PixelFormat>(desc.format);
    info.size = {desc.width, desc.height, 1};
    info.block = {0, desc.block_height, desc.block_depth};
    info.tile_width_spacing = desc.tile_spacing;
    info.native_tiling = desc.native_tiling != 0;
    if (CalculateGuestSizeInBytes(info) != desc.guest_size) return {};
    const u64 size = CalculateUnswizzledSizeBytes(info);
    if (!size || size >= desc.guest_size) return {};
    std::vector<u8> texels(size, 1), mask(desc.guest_size);
    SwizzleImageToSpan(info, FullDownloadCopies(info), texels, mask, info.native_tiling);
    Payload result;
    u64 covered = 0;
    for (size_t i = 0; i < mask.size();) {
        if (!mask[i]) { ++i; continue; }
        const size_t first = i;
        while (i < mask.size() && mask[i]) ++i;
        if (result.spans.size() == 65536) return {};
        result.spans.emplace_back(desc.cpu_addr + first, desc.cpu_addr + i);
        covered += i - first;
    }
    if (covered != size) return {};
    return result;
}

bool MissingHolder(bool pair, u8 bridge, u8 held, bool view_has) {
    return (pair || bridge == BridgeCopy) && !held && view_has;
}

void PayloadControl() {
    const auto test = [](u32 width, u32 height, u32 pitch) {
        const ImageDesc desc{.cpu_addr = 0x10000, .guest_size = u64{pitch} * 128,
            .width = width, .height = height, .depth = 1,
            .format = static_cast<u32>(VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM),
            .levels = 1, .layers = 1, .type = static_cast<u8>(ImageType::e2D),
            .block_height = 4, .samples = 1, .native_tiling = 1};
        const auto mask = ReadPayload(desc);
        u64 padding = 0, mismatches = 0;
        const auto missing = [&](u64, u64) { mismatches += MissingHolder(false, BridgeCopy, 0, true); };
        for (u64 k = 0; k < 4; ++k) {
            const u64 base = desc.cpu_addr + 8192 * k;
            const u64 tail = base + 64 * height;
            const u64 end = base + 8192;
            if (mask.Compare(tail, end, missing) || mismatches != k) return u64{0};
            padding += end - tail;
            if (mask.Compare(tail - 1, end, missing) != 1 || mismatches != k + 1) return u64{0};
        }
        return padding;
    };
    const u64 a = test(933, 112, 3776), b = test(500, 120, 2048);
    if (a != 4096 || b != 2048) {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_CENSUS payload self-test: failed a={} b={}", a, b);
    } else {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_CENSUS payload self-test: passed padding={}+{} "
                 "straddling_holder=8", a, b);
    }
}

/// The cell `begin` is read through view `v` by the captured read in dir_ctx. Its newest
/// guest write by the oracle against every piece the directory left for the cell's bytes,
/// once per cell and write: the writer's kind and identity, whether the read's view holds
/// the content, whether guest memory does. Only where two views are in play (the cell's
/// image and the buffer copy, by a use or by a write the cell imported), and not where the
/// oracle itself is unsure: a write whose extent it could not prove, a read of guessed size
/// past the image its base lies in (`proven` false: the oracle lists such a read as of
/// unknown extent; the directory's reach rule ends the read with that image). Those are
/// counted as left unchecked.
void DirCompare(u64 begin, const Cell& cell, u32 v, u32 site, bool proven) {
    const CellState& s = cell.s;
    if (!dir_ctx.active || v == V_RAM) {
        return;
    }
    // The cell's bytes the read covers, in device addresses
    u64 device = ~u64{0};
    u64 size = 0;
    if (dir_ctx.image != nullptr) {
        for (const Seg& seg : dir_ctx.image->segs) {
            if (begin >= seg.phys && begin < seg.phys + seg.size) {
                device = dir_ctx.image->device_addr + seg.off + (begin - seg.phys);
                size = (std::min)(cell.end, seg.phys + seg.size) - begin;
                break;
            }
        }
    } else if (dir_ctx.mapped) {
        const u64 lo = (std::max)(begin, dir_ctx.run_phys);
        const u64 hi = (std::min)(cell.end, dir_ctx.run_phys + dir_ctx.run_size);
        if (lo < hi) {
            device = dir_ctx.run_device + (lo - dir_ctx.run_phys);
            size = hi - lo;
        }
    }
    const auto meets = [&](const DepCensus::DirPiece& piece) {
        return piece.access == dir_ctx.access && piece.begin < device + size &&
               device < piece.end;
    };
    // A read through an image, for the hand-overs before it (read; judged or not comes below)
    const bool successor_read =
        dir_ctx.image != nullptr && dir_ctx.handovers != 0 && device != ~u64{0};
    static const Payload strict;
    const Payload* payload = &strict;
    if (dir_ctx.image && s.bridge[v] == BridgeCopy && device != ~u64{0}) {
        auto& cached = dir_ctx.image->payload;
        const u8 order = dir_ctx.image->order.load(std::memory_order_acquire);
        if (!cached || dir_ctx.image->payload_order != order) {
            cached.emplace(); // allocation failure also keeps whole-range judgment
            dir_ctx.image->payload_order = order;
            try {
                ImageDesc desc = dir_ctx.image->image;
                if (order) desc.native_tiling = order == 1;
                *cached = ReadPayload(desc);
            } catch (const std::bad_alloc&) {
                ++payload_stats.fallback;
            }
            if (!cached->spans.empty()) ++payload_stats.layouts;
        }
        payload = &*cached;
    }
    if (successor_read) {
        payload->Each(device, device + size, [&](u64 lo, u64 hi) {
            CohDir::NoteSuccessorRead(dir_ctx.image->handle, lo, hi, dir_ctx.handovers,
                                      CohDir::Compared::Count);
        });
    }
    // Judged: where two view kinds are in play by the oracle (the cell's image and the buffer
    // copy, by a use or by a write the cell imported), and where the directory has an entry
    // (a constant under an image alone: its writer, its holders and its settlement are
    // claims too). An image that nobody else looks at, without an entry, claims nothing.
    const bool two_views = v == V_BUF || s.buf_used || s.mint[V_BUF] != 0;
    bool has_entry = false;
    if (!two_views && device != ~u64{0} && dir_ctx.pieces != nullptr) {
        for (const DepCensus::DirPiece& piece : *dir_ctx.pieces) {
            if (piece.kind != 0 && meets(piece)) {
                has_entry = true;
                break;
            }
        }
    }
    if (!two_views && !has_entry) {
        return;
    }
    u32 newest = 0;
    for (u32 w = 1; w < NV; ++w) {
        newest = s.mint[w] > s.mint[newest] ? w : newest;
    }
    if (s.mint[newest] == 0 || ((s.unproven_mask >> newest) & 1) != 0) {
        return;
    }
    if (!proven) {
        // Left unchecked, and counted as the compared ones are: once per cell and write
        u64& skipped = dir_skipped[(begin << 5) | v];
        if (skipped != s.mint[newest]) {
            skipped = s.mint[newest];
            CohDir::NoteCompared(CohDir::Compared::Skipped);
            WitnessSkipped(begin, v);
        }
        return;
    }
    // By the oracle: guest memory holds the newest content; the read's view does
    const bool ram_has = s.have[V_RAM][newest] >= s.mint[newest];
    const bool view_has = s.have[v][newest] >= s.mint[newest];
    // Once per cell, reading view and state: judged again when the newest write changed, or
    // what the directory says of the cell's bytes did (a later read through another view, a
    // hand-over, a landing or a refresh in between is a new judgement), or what the oracle
    // says of the read's view and of guest memory did (a copy the directory did not hear of
    // changes only that)
    u64 signature = s.mint[newest] ^ (u64{ram_has} << 62) ^ (u64{view_has} << 61) ^
                    (u64{s.bridge[v]} << 56);
    if (device != ~u64{0} && dir_ctx.pieces != nullptr) {
        for (const DepCensus::DirPiece& piece : *dir_ctx.pieces) {
            if (meets(piece)) {
                const u64 word = piece.writer ^ (u64{piece.kind} << 56) ^ (u64{piece.held} << 52) ^
                                 (u64{piece.ram} << 51) ^ (u64{piece.unordered} << 49) ^
                                 (u64{piece.announced} << 47) ^
                                 (piece.begin * 0x9E3779B97F4A7C15ULL);
                signature = (signature ^ word) * 0xFF51AFD7ED558CCDULL;
            }
        }
    }
    u64& judged = dir_judged[(begin << 5) | v];
    if (judged == signature) {
        return;
    }
    judged = signature;
    using CohDir::Compared;
    using CohDir::Kind;
    const bool gpu = newest != V_RAM;
    const u32 newest_index = newest >= V_IMG ? s.img[newest - V_IMG] : 0;
    const u64 newest_image = newest_index != 0 ? images[newest_index - 1].res->handle : 0;
    // (`clear`: with the newest image's last clear command, for a constant entry's dispute)
    const auto line = [&](const char* what, u64 device, const DepCensus::DirPiece* piece,
                          bool clear) {
        // (a budget per class: one class with many lines does not crowd out the others; the
        // epoch-suppressed ones, a known carry-over, get fewer)
        u32& class_lines = dir_class_lines[what];
        if (class_lines < (std::string_view{what} == "suppressed_epoch" ? 50U : 300U)) {
            ++class_lines;
            std::string more;
            if (clear && newest_index != 0) {
                const ImgClear& clear_of = ClearOf(newest_index);
                const ImageDesc& d = images[newest_index - 1].res->image;
                more = fmt::format(
                    R"(,"pat":{},"clr":{{"seq":{},"cmd":{},"x":{},"y":{},"w":{},"h":{},"aw":{},)"
                    R"("ah":{},"lv":{},"l0":{},"l1":{},"full":{},"zero":{},)"
                    R"("val":["{:x}","{:x}","{:x}","{:x}"]}},)"
                    R"("im":{{"w":{},"h":{},"d":{},"lv":{},"ly":{},"fmt":{},"ch":{}}})",
                    piece != nullptr ? piece->pattern : 0, clear_of.seq,
                    clear_of.command ? 1 : 0, clear_of.x, clear_of.y, clear_of.width,
                    clear_of.height, clear_of.area_width, clear_of.area_height,
                    clear_of.level, clear_of.layer_begin, clear_of.layer_end,
                    clear_of.full ? 1 : 0, clear_of.zero ? 1 : 0, clear_of.value[0],
                    clear_of.value[1], clear_of.value[2], clear_of.value[3], d.width,
                    d.height, d.depth, d.levels, d.layers, d.format, ColorChannels(d.format));
            }
            Out(fmt::format(
                R"({{"t":"dir","r":"{}","ph":"{:x}","n":{},"da":"{:x}","v":{},"newest":{},)"
                R"("mint":{},"ws":{},"ram_has":{},"view_has":{},"img":"{:x}","dir":{},)"
                R"("dw":"{:x}","held":{},"dram":{},"marks":{},"br":"{}","site":{},"op":{}{}}})",
                what, begin, cell.end - begin, device, v, newest, s.mint[newest],
                s.msite[newest], ram_has ? 1 : 0, view_has ? 1 : 0, newest_image,
                piece != nullptr ? static_cast<int>(piece->kind) : -1,
                piece != nullptr ? piece->writer : 0, piece != nullptr ? piece->held : 0,
                piece != nullptr && piece->ram ? 1 : 0,
                piece != nullptr ? piece->announced | (piece->unordered ? 4 : 0) : 0,
                BRIDGE_NAMES[s.bridge[v]], site, seq, more));
        }
    };
    // By the oracle: the image `handle` is one of the cell's and holds the newest content
    // because a copy brought it there (the trace a hand-over leaves; an upload or a landing
    // does not make another image the writer)
    const auto holds_newest = [&](u64 handle) {
        for (u32 w = V_IMG; w < NV; ++w) {
            const u32 index = s.img[w - V_IMG];
            if (index != 0 && images[index - 1].res->handle == handle) {
                return s.have[w][newest] >= s.mint[newest] && s.bridge[w] == BridgeCopy;
            }
        }
        return false;
    };
    const auto judge = [&](u64 device, u64 limit, const DepCensus::DirPiece* piece) {
        Compared outcome = gpu ? Compared::AgreeGpu : Compared::Agree;
        // A constant entry's dispute: 1 the image was written after its last clear command;
        // 2 that clear is the newest write, and by the oracle it does not cover the image or
        // its value is not the entry's (zero against non-zero: other values are not compared)
        u8 const_dispute = 0;
        if (piece == nullptr) {
            if (!gpu || ram_has || !two_views) {
                return; // (nothing the directory would have to know)
            }
            outcome = Compared::Unjudged;
        } else {
            const Kind kind = static_cast<Kind>(piece->kind);
            const bool dir_gpu =
                kind == Kind::Image || kind == Kind::BufCopy || kind == Kind::Const;
            // A repair serves the pair: the buffer copy reads what a constant or an image owns,
            // or an image reads what the buffer copy owns
            const bool pair = v == V_BUF ? kind == Kind::Const || kind == Kind::Image
                                         : kind == Kind::BufCopy;
            if (kind == Kind::Unknown) {
                // A retained veto is neither a gap nor proof that RAM is current.
                outcome = Compared::Unjudged;
            } else if (kind == Kind::None && !two_views) {
                return; // (one view kind and no entry here: nothing is claimed)
            } else if (gpu) {
                if (kind == Kind::None) {
                    outcome = ram_has ? Compared::Settled : Compared::Miss;
                } else if (!dir_gpu) {
                    outcome = ram_has ? Compared::Settled : Compared::DisagreeKind;
                } else if ((kind == Kind::BufCopy) != (newest == V_BUF)) {
                    outcome = Compared::DisagreeKind;
                } else if (kind == Kind::Const && newest_index != 0 &&
                           ClearOf(newest_index).seq != s.mint[newest]) {
                    // A constant entry, but the oracle's newest write through the image is no
                    // clear command: the image was written after its clear and the entry did
                    // not hear it
                    outcome = Compared::DisagreeKind;
                    const_dispute = 1;
                } else if (kind == Kind::Const && newest_index != 0 &&
                           (!ClearOf(newest_index).full ||
                            ClearOf(newest_index).zero != (piece->pattern == 0))) {
                    // The clear is the newest write, and the two differ on what it covers
                    // (the oracle goes by the host pass's area, the record by the game's rect)
                    // or on its value: the line carries the clear's rect and the image's size
                    outcome = Compared::DisagreeKind;
                    const_dispute = 2;
                } else if (newest != V_BUF && piece->writer != 0 && newest_image != 0 &&
                           piece->writer != newest_image && !holds_newest(piece->writer)) {
                    // An image, but another one, and by the oracle that one does not hold the
                    // newest content. (After a hand-over the directory names the successor
                    // while the oracle still names the source: the same content, no dispute)
                    outcome = Compared::DisagreeWriter;
                } else if (piece->held == 1 && !view_has) {
                    // The directory takes the read's view for a holder; the oracle calls it
                    // stale: a repair would be withheld
                    outcome = Compared::DisagreeHolder;
                } else if (MissingHolder(pair, s.bridge[v], piece->held, view_has)) {
                    // A repair nobody needs; or a copy made the read's image current and the
                    // directory was not told (a hand-over that did not happen)
                    outcome = Compared::DisagreeHolder;
                } else if (piece->held == 2 && view_has) {
                    // A holder by a predicted repair only, and the oracle calls the view
                    // current: something real brought the bytes and the directory did not hear
                    outcome = Compared::DisagreeHolder;
                } else if (piece->ram != ram_has) {
                    // Guest memory holds the content by one and not by the other (by the
                    // directory only: a settlement that did not happen; by the oracle only:
                    // a landing the directory did not hear, an extra write-back later)
                    outcome = Compared::DisagreeSettled;
                } else if (pair && piece->held == 0 && (piece->announced || piece->unordered)) {
                    // The view is stale and a repair serves the pair, but the entry's mark
                    // withholds the prediction: counted by the mark (a write epoch's alone is
                    // the state the settlement before an epoch ends: no disagreement)
                    outcome = piece->unordered               ? Compared::SuppressedUnordered
                              : (piece->announced & 1) != 0 ? Compared::SuppressedStore
                                                             : Compared::SuppressedEpoch;
                }
            } else if (dir_gpu) {
                outcome = Compared::DisagreeKind; // (the oracle's newest write is guest memory's)
            }
            if (outcome >= Compared::DisagreeKind && outcome <= Compared::DisagreeSettled) {
                if (piece->announced) {
                    outcome = Compared::Announced;
                } else if (piece->unordered) {
                    outcome = Compared::Unordered;
                }
            }
        }
        CohDir::NoteCompared(outcome);
        if (outcome == Compared::AgreeGpu && piece != nullptr && newest_index != 0 &&
            static_cast<Kind>(piece->kind) == Kind::Const && dir_value_lines < 8) {
            // A constant entry agrees with a clear whose value is zero only in the channels
            // the format stores: the first ones are written down with the value (no dispute)
            const std::array<u32, 4>& value = ClearOf(newest_index).value;
            if (piece->pattern == 0 && (value[0] | value[1] | value[2] | value[3]) != 0) {
                ++dir_value_lines;
                line("info_clear_value", device, piece, true);
            }
        }
        if (successor_read) {
            payload->Each(device, limit, [&](u64 lo, u64 hi) {
                CohDir::NoteSuccessorRead(dir_ctx.image->handle, lo, hi, dir_ctx.handovers, outcome);
            });
        }
        if (outcome == Compared::Miss || outcome == Compared::Unjudged ||
            outcome == Compared::Announced || outcome == Compared::Unordered ||
            outcome == Compared::SuppressedEpoch || outcome == Compared::SuppressedStore ||
            outcome == Compared::SuppressedUnordered ||
            (outcome >= Compared::DisagreeKind && outcome <= Compared::DisagreeSettled)) {
            line(outcome == Compared::Miss                  ? "miss"
                 : outcome == Compared::Unordered           ? "unordered"
                 : outcome == Compared::SuppressedEpoch     ? "suppressed_epoch"
                 : outcome == Compared::SuppressedStore     ? "suppressed_store"
                 : outcome == Compared::SuppressedUnordered ? "suppressed_unordered"
                 : outcome == Compared::Announced           ? "announced"
                 : outcome == Compared::Unjudged            ? "unjudged"
                 : const_dispute == 2                       ? "kind_clear"
                 : outcome == Compared::DisagreeKind        ? "kind"
                 : outcome == Compared::DisagreeWriter      ? "writer"
                 : outcome == Compared::DisagreeHolder      ? "holder"
                                                            : "settled",
                 device, piece, const_dispute != 0);
        }
    };
    if (device == ~u64{0} || dir_ctx.pieces == nullptr) {
        judge(device, device + size, nullptr);
        return;
    }
    const auto compare = [&](u64 lo, u64 hi, const DepCensus::DirPiece* piece) {
        const u64 live = payload->Compare(lo, hi, [&](u64 first, u64 last) {
            judge(first, last, piece);
        });
        if (live < hi - lo) {
            payload_stats.bytes += hi - lo - live;
            ++payload_stats.pieces;
            payload_stats.mixed += live != 0;
            auto& count = live ? payload_stats.details : payload_stats.pure;
            if (count++ < 12) {
                const auto& d = dir_ctx.image->image;
                LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_CENSUS payload excluded [{:#x},{:#x}) "
                         "width={} height={} bh={} live={} padding={} op={}", lo, hi, d.width,
                         d.height, d.block_height, live, hi - lo - live, seq);
            }
        }
    };
    // Captured pieces are ordered within an access, gaps included. An uncovered
    // payload interval must still be judged, even beside an all-padding piece.
    u64 cursor = device;
    for (const DepCensus::DirPiece& piece : *dir_ctx.pieces) {
        if (!meets(piece)) continue;
        const u64 lo = (std::max)(piece.begin, device), hi = (std::min)(piece.end, device + size);
        if (cursor < lo) compare(cursor, lo, nullptr);
        compare(lo, hi, &piece);
        cursor = (std::max)(cursor, hi);
    }
    if (cursor < device + size) compare(cursor, device + size, nullptr);
}

bool ReadCell(u64 begin, Cell& cell, u32 v, u32 site, bool proven) {
    CellState& s = cell.s;
    s.buf_used |= v == V_BUF;
    DirCompare(begin, cell, v, site, proven);
    bool reported = false;
    if (fabric_seen) {
        // The newest writer wrote after another view's last emit, and the fabric's last emit
        // for it is older than that one: the fabric takes the other view for the owner
        u32 newest = 0;
        for (u32 w = 1; w < NV; ++w) {
            newest = s.mint[w] > s.mint[newest] ? w : newest;
        }
        if (s.mint[newest] != 0 && s.missing_seen != s.mint[newest] &&
            ((s.unproven_mask >> newest) & 1) == 0) {
            const auto order = [&s](u32 u) {
                return u < V_IMG ? s.emit_order[u] : images[s.img[u - V_IMG] - 1].emit_order;
            };
            const auto at = [&s](u32 u) {
                return u < V_IMG ? s.emit_at[u] : images[s.img[u - V_IMG] - 1].emit_at;
            };
            for (u32 u = 0; u < NV; ++u) {
                if (u >= V_IMG && s.img[u - V_IMG] == 0) {
                    continue; // a free image slot
                }
                if (u != newest && order(u) > order(newest) && s.mint[newest] > at(u)) {
                    // A candidate: the write's emit may still be on its way (an emit is noted
                    // before its write is recorded and reaches the worker with the next drain)
                    s.missing_seen = s.mint[newest];
                    if (s.mint_batch[newest] < event_batches) {
                        // Written before the latest batch: every emit noted before the write
                        // has arrived
                        Report(begin, cell, newest, u, ClsMe, s.msite[newest]);
                        reported = true;
                        break;
                    }
                    const auto id = [&s](u32 x) {
                        return x < V_IMG ? x : V_IMG + s.img[x - V_IMG];
                    };
                    if (me_candidates.size() < 4096) {
                        me_candidates.push_back({begin, cell.end, id(newest), id(u), order(u),
                                                 s.mint[newest], s.msite[newest], event_batches});
                    } else {
                        ++counters.cand_dropped;
                    }
                    break;
                }
            }
        }
    }
    for (u32 w = 0; w < NV; ++w) {
        if (s.mint[w] > s.have[v][w]) {
            s.seen[v][w] = s.mint[w];
            Report(begin, cell, v, w, proven ? ClsSr : ClsUx, site);
            reported = true;
        } else if (w != v && s.mint[w] != 0 && s.seen[v][w] != s.mint[w]) {
            s.seen[v][w] = s.mint[w];
            Report(begin, cell, v, w, ClsBr, site, s.bridge[v]);
            reported = true;
        }
    }
    return reported;
}

void BeginOp();
template <typename F>
void ForImageCells(u32 index, F&& func);

/// Before a draw or dispatch is applied: the candidates two of them old whose view was not
/// written since.
void XeSettle() {
    if (xe_candidates.empty()) {
        return;
    }
    size_t kept = 0;
    for (const XeCandidate& cand : xe_candidates) {
        if (draw_clock < cand.draw + 2) {
            xe_candidates[kept++] = cand;
            continue;
        }
        if (cand.view >= V_IMG) {
            const u32 index = cand.view - V_IMG;
            const Img& img = images[index - 1];
            if (img.res->gone || img.w_op > cand.op || img.m_op > cand.op) {
                continue;
            }
            bool done = false;
            BeginOp();
            ForImageCells(index, [&](u64 begin, Cell& cell, u32 slot) {
                if (!done) {
                    done = true;
                    Report(begin, cell, slot, slot, ClsXe, img.m_site, img.m_bridge);
                }
            });
            continue;
        }
        const u32 v = cand.view;
        auto it = cells.upper_bound(cand.begin);
        if (it != cells.begin() && std::prev(it)->second.end > cand.begin) {
            --it;
        }
        BeginOp();
        for (; it != cells.end() && it->first < cand.end; ++it) {
            const CellState& s = it->second.s;
            if (s.x_op[v] != cand.op || s.w_op[v] > cand.op || s.m_op[v] > cand.op) {
                continue; // not a candidate of this emit, written since, or materialised again
            }
            Report((std::max)(it->first, cand.begin), it->second, v, v, ClsXe, s.m_site[v],
                   s.m_bridge[v]);
        }
    }
    xe_candidates.resize(kept);
}

/// After a batch of events: the candidates noted before it whose view's emit has not come.
void MeSettle() {
    if (me_candidates.empty()) {
        return;
    }
    size_t kept = 0;
    for (const MeCandidate& cand : me_candidates) {
        if (cand.batch >= event_batches) {
            me_candidates[kept++] = cand;
            continue;
        }
        auto it = cells.upper_bound(cand.begin);
        if (it != cells.begin() && std::prev(it)->second.end > cand.begin) {
            --it;
        }
        for (; it != cells.end() && it->first < cand.end; ++it) {
            const CellState& s = it->second.s;
            const auto slot = [&s](u32 id) { return id < V_IMG ? id : SlotOf(s, id - V_IMG); };
            const u32 v = slot(cand.view);
            const u32 u = slot(cand.other);
            if (v == NV || u == NV || s.mint[v] != cand.mint) {
                continue; // gone, or written again since (that write has its own check)
            }
            const u64 order =
                v < V_IMG ? s.emit_order[v] : images[s.img[v - V_IMG] - 1].emit_order;
            if (order <= cand.other_order) {
                BeginOp();
                Report((std::max)(it->first, cand.begin), it->second, v, u, ClsMe, cand.site);
                break;
            }
        }
    }
    me_candidates.resize(kept);
}

/// View `k` takes the bytes view `j` holds (`have_j`: what j held when they were copied).
void SyncCell(u64 begin, Cell& cell, u32 j, u32 k, const std::array<u64, NV>& have_j, u32 site,
              u8 bridge, u32 flush) {
    CellState& s = cell.s;
    if (j == k) {
        return;
    }
    ++state_epoch;
    s.buf_used |= j == V_BUF || k == V_BUF;
    for (u32 w = 0; w < NV; ++w) {
        if (s.mint[w] <= have_j[w]) {
            continue;
        }
        // The source lacks w's newest write
        if (s.have[k][w] >= s.mint[w]) {
            // ... which the destination held: newer bytes are overwritten by older ones
            u8 cls = k == V_RAM ? ClsWb : ClsSs;
            if (k == V_RAM && flush != 0 && s.ram_flush == flush && s.ram_from == w) {
                cls = ClsFi;
            }
            Report(begin, cell, k, w, cls, site);
        } else if (w != k) {
            Report(begin, cell, j, w, ClsSs, site);
        }
    }
    StampMaterialised(s, k, site, bridge);
    s.have[k] = have_j;
    s.bridge[k] = bridge;
    if (k == V_RAM) {
        s.ram_flush = flush;
        s.ram_from = static_cast<u8>(j);
    }
}

/// The oracle's first sight of an image: its cells, with a slot for it.
u32 ImageIndex(const std::shared_ptr<Res>& res) {
    if (res->index != 0 || res->gone) {
        return res->index;
    }
    if (res->image.scattered || res->segs.empty()) {
        ++counters.scattered;
        return 0;
    }
    Img img{res};
    const ImageDesc& d = res->image;
    // Stable across runs: the shape and the low bits of the GPU address (a title's heap moves
    // from boot to boot by whole megabytes; pools keep their addresses anyway)
    u64 key = 0xcbf29ce484222325ULL;
    for (const u64 value : {d.gpu_addr & 0xfffff, u64{d.format}, u64{d.width}, u64{d.height},
                            u64{d.depth}, u64{d.levels}, u64{d.layers}}) {
        key = Fnv(key, value);
    }
    img.key = key;
    images.push_back(std::move(img));
    const u32 index = static_cast<u32>(images.size());
    res->index = index;
    image_by_rid.emplace(res->rid, index);
    Out(fmt::format(R"({{"t":"img","i":{},"id":{},"va":"{:x}","da":"{:x}","sz":{},"w":{},"h":{},)"
                    R"("d":{},"fmt":{},"lv":{},"ly":{},"ty":{},"fl":"{:x}","segs":{},"ph":"{:x}",)"
                    R"("p":{}}})",
                    index, d.id, d.gpu_addr, d.cpu_addr, d.guest_size, d.width, d.height, d.depth,
                    d.format, d.levels, d.layers, d.type, d.flags, res->segs.size(),
                    res->segs.front().phys, present_now));
    for (const Seg& seg : res->segs) {
        const u64 begin = seg.phys;
        const u64 end = seg.phys + seg.size;
        SplitAt(begin);
        SplitAt(end);
        // Gaps become cells; a buffer write still pending there is the buffer's newer one
        u64 at = begin;
        const auto fill_gap = [&](u64 gap_begin, u64 gap_end) {
            u64 from = gap_begin;
            while (from < gap_end) {
                Cell cell{gap_end, {}};
                auto bm = buf_mints.upper_bound(from);
                if (bm != buf_mints.begin() && std::prev(bm)->second.end > from) {
                    --bm;
                }
                if (bm != buf_mints.end() && bm->first < gap_end) {
                    if (bm->first > from) {
                        cell.end = bm->first; // a cell without a pending buffer write first
                    } else {
                        cell.end = (std::min)(gap_end, bm->second.end);
                        cell.s.mint[V_BUF] = bm->second.seq;
                        cell.s.msite[V_BUF] = bm->second.site;
                        cell.s.have[V_BUF][V_BUF] = bm->second.seq;
                        if (bm->second.cpu_after) {
                            cell.s.mint[V_RAM] = bm->second.seq;
                            cell.s.msite[V_RAM] = SiteId(MakeSite(KindCpu, 0, StoreOther), 0);
                            cell.s.have[V_RAM][V_RAM] = bm->second.seq;
                        }
                    }
                }
                const u64 cell_end = cell.end;
                cells.emplace(from, cell);
                if (cell.s.mint[V_BUF] != 0) {
                    DropBufMints(from, cell_end); // the cell holds it now
                }
                from = cell_end;
            }
        };
        for (auto it = cells.lower_bound(begin); it != cells.end() && it->first < end;
             it = cells.upper_bound(at - 1)) {
            if (it->first > at) {
                fill_gap(at, it->first);
            }
            at = it->second.end;
        }
        if (at < end) {
            fill_gap(at, end);
        }
        for (auto it = cells.lower_bound(begin); it != cells.end() && it->first < end; ++it) {
            CellState& s = it->second.s;
            const u32 free = SlotOf(s, 0);
            if (free == NV) {
                s.overflow = true;
                ++counters.overflow;
                continue;
            }
            ++state_epoch;
            s.img[free - V_IMG] = index;
            s.emit_order[free] = 0;
            s.emit_at[free] = 0;
            s.have[free].fill(0);
            s.seen[free].fill(0);
            s.mint[free] = 0;
            s.bridge[free] = BridgeNone;
            for (u32 x = 0; x < NV; ++x) {
                s.have[x][free] = 0;
                s.seen[x][free] = 0;
            }
        }
    }
    ++cells_epoch;
    return index;
}

void ImageGone(u32 index) {
    Img& img = images[index - 1];
    if (!img.alive) {
        return;
    }
    img.alive = false;
    img.res->gone = true;
    img.res->payload.reset();
    GopImageGone(img.res->handle);
    const u32 site = SiteId(MakeSite(KindNone, 0, 0), 0);
    for (const Seg& seg : img.res->segs) {
        ForCells(seg.phys, seg.phys + seg.size, [&](u64 begin, Cell& cell) {
            CellState& s = cell.s;
            const u32 slot = SlotOf(s, index);
            if (slot == NV) {
                return;
            }
            if (s.mint[slot] != 0) {
                bool held = false;
                for (u32 x = 0; x < NV; ++x) {
                    held |= x != slot && s.have[x][slot] >= s.mint[slot];
                }
                if (!held) {
                    Report(begin, cell, slot, slot, ClsEv, site);
                }
            }
            ++state_epoch;
            s.img[slot - V_IMG] = 0;
            s.mint_batch[slot] = 0;
            s.mint[slot] = 0;
            s.msite[slot] = 0;
            s.have[slot].fill(0);
            s.seen[slot].fill(0);
            for (u32 x = 0; x < NV; ++x) {
                s.have[x][slot] = 0;
                s.seen[x][slot] = 0;
            }
        });
        // Cells no image covers any more go; a buffer write not written back stays noted
        for (auto it = cells.lower_bound(seg.phys);
             it != cells.end() && it->first < seg.phys + seg.size;) {
            const CellState& s = it->second.s;
            if (std::ranges::any_of(s.img, [](u32 image) { return image != 0; }) || s.overflow) {
                ++it;
                continue;
            }
            if (s.mint[V_BUF] != 0 && s.have[V_RAM][V_BUF] < s.mint[V_BUF]) {
                buf_mints[it->first] = {it->second.end, s.mint[V_BUF], s.msite[V_BUF],
                                        s.mint[V_RAM] > s.mint[V_BUF], false};
            }
            it = cells.erase(it);
        }
    }
    ++cells_epoch;
}

/// A view of an access: the cache copy or guest memory, with its backing runs.
struct BufferView {
    u32 view = NV; ///< V_BUF, V_RAM, or NV: not guest memory (a staging or stream buffer)
    u64 device_addr = 0;
    u64 bound_end = 0; ///< device address of the bound end
    u64 reach_end = 0;
    std::vector<Seg> runs; ///< off: the device address
    bool any_cell = false;
};

void ResolveBuffer(const Access& a, BufferView& out, u64 limit_end) {
    out.runs.clear();
    out.view = NV;
    out.any_cell = false;
    if (a.key == 1) {
        // A direct window: host addresses of guest memory
        const u64 base = reinterpret_cast<u64>(phys_base);
        if (a.begin < base || a.begin >= base + phys_size) {
            return;
        }
        const u64 end = (std::min)((std::min)(a.end, limit_end), base + phys_size);
        out.view = V_RAM;
        out.device_addr = a.begin - base; // the backing offset stands in (no device address)
        out.bound_end = (std::min)(a.end, base + phys_size) - base;
        out.reach_end = (std::min)(a.reach_end, base + phys_size) - base;
        if (end > a.begin) {
            out.runs.push_back({a.begin - base, a.begin - base, end - a.begin});
            out.any_cell = AnyCell(a.begin - base, end - base);
        }
        return;
    }
    const std::shared_ptr<Res> res = Lookup(a.key);
    if (!res || res->type != 1 || res->gone) {
        return;
    }
    ++res->ops;
    out.view = V_BUF;
    out.device_addr = res->device_addr + a.begin;
    out.bound_end = res->device_addr + (std::min)(a.end, res->size);
    out.reach_end = res->device_addr + (std::min)(a.reach_end, res->size);
    if (res->cells_epoch != cells_epoch) {
        res->cells_epoch = cells_epoch;
        res->touches = std::ranges::any_of(res->segs, [](const Seg& seg) {
            return AnyCell(seg.phys, seg.phys + seg.size);
        });
    }
    const u64 begin = a.begin;
    const u64 end = (std::min)((std::min)(a.end, limit_end), res->size);
    if (begin >= end) {
        return;
    }
    for (const Seg& seg : res->segs) {
        const u64 lo = (std::max)(begin, seg.off);
        const u64 hi = (std::min)(end, seg.off + seg.size);
        if (lo < hi) {
            const u64 phys = seg.phys + (lo - seg.off);
            out.runs.push_back({res->device_addr + lo, phys, hi - lo});
            out.any_cell |= res->touches && AnyCell(phys, phys + (hi - lo));
        }
    }
}

u32 ResolveImage(u64 handle) {
    const std::shared_ptr<Res> res = Lookup(handle);
    if (!res || res->type != 2) {
        return 0;
    }
    return ImageIndex(res);
}

void GopWroteRuns(const BufferView& view, u32 site) {
    for (const Seg& run : view.runs) {
        GopWrote(view.view, 0, run.phys, run.phys + run.size, site, true);
    }
}

void LinksOf(const BufferView& view, u32 site, bool unproven, bool write) {
    for (const Seg& run : view.runs) {
        ForCells(run.phys, run.phys + run.size, [&](u64, Cell& cell) {
            for (const u32 image : cell.s.img) {
                if (image != 0) {
                    NoteLink(image, site, view.device_addr, view.bound_end, view.reach_end,
                             unproven, write, static_cast<u8>(view.view));
                }
            }
        });
    }
}

void NoteBufMint(u64 begin, u64 end, u32 site) {
    // Outside the cells: remembered for an image made there later
    constexpr u64 MAX_BYTES = u64{256} << 20;
    if (end - begin > MAX_BYTES) {
        return;
    }
    auto it = buf_mints.find(begin);
    if (it != buf_mints.end() && it->second.end == end) {
        it->second.seq = seq;
        it->second.site = site;
        it->second.cpu_after = false;
        it->second.unprot = false;
        return;
    }
    // Trim what it overlaps
    it = buf_mints.upper_bound(begin);
    if (it != buf_mints.begin() && std::prev(it)->second.end > begin) {
        --it;
    }
    while (it != buf_mints.end() && it->first < end) {
        const u64 old_begin = it->first;
        const BufMint old = it->second;
        it = buf_mints.erase(it);
        if (old_begin < begin) {
            buf_mints[old_begin] = {begin, old.seq, old.site, old.cpu_after, old.unprot, old.bound};
        }
        if (old.end > end) {
            it = buf_mints
                     .emplace(end,
                              BufMint{old.end, old.seq, old.site, old.cpu_after, old.unprot,
                                      old.bound})
                     .first;
        }
    }
    buf_mints[begin] = {end, seq, site, false, false, gop_bounded};
    MarkInterest(begin, end - begin);
}

void DropBufMints(u64 begin, u64 end) {
    auto it = buf_mints.upper_bound(begin);
    if (it != buf_mints.begin() && std::prev(it)->second.end > begin) {
        --it;
    }
    while (it != buf_mints.end() && it->first < end) {
        const u64 old_begin = it->first;
        const BufMint old = it->second;
        it = buf_mints.erase(it);
        if (old_begin < begin) {
            buf_mints[old_begin] = {begin, old.seq, old.site, old.cpu_after, old.unprot, old.bound};
        }
        if (old.end > end) {
            it = buf_mints
                     .emplace(end,
                              BufMint{old.end, old.seq, old.site, old.cpu_after, old.unprot,
                                      old.bound})
                     .first;
        }
    }
}

void MintBuffer(const BufferView& view, u32 site, bool full, bool constant, u32 value) {
    (view.view == V_RAM ? counters.mint_ram : counters.mint_buf) += 1;
    for (const Seg& run : view.runs) {
        const u64 begin = run.phys;
        const u64 end = run.phys + run.size;
        GopWrote(view.view, 0, begin, end, site, true);
        if (view.view == V_BUF) {
            // The parts outside the cells
            u64 at = begin;
            auto it = cells.upper_bound(begin);
            if (it != cells.begin() && std::prev(it)->second.end > begin) {
                --it;
            }
            for (; it != cells.end() && it->first < end; ++it) {
                if (it->first > at) {
                    NoteBufMint(at, it->first, site);
                }
                at = (std::max)(at, it->second.end);
            }
            if (at < end) {
                NoteBufMint(at, end, site);
            }
        }
        ForCells(begin, end, [&](u64 cell_begin, Cell& cell) {
            MintCell(cell_begin, cell, view.view, full, site, constant, value);
        });
    }
}

void ReadBuffer(const BufferView& view, u32 site, bool proven) {
    ++counters.reads;
    for (const Seg& run : view.runs) {
        if (view.view == V_RAM) {
            PagesConsumed(run.phys, run.phys + run.size, site, proven);
        }
        dir_ctx.run_phys = run.phys;
        dir_ctx.run_size = run.size;
        dir_ctx.run_device = run.off;
        dir_ctx.mapped = view.view == V_BUF;
        ForCells(run.phys, run.phys + run.size, [&](u64 cell_begin, Cell& cell) {
            ReadCell(cell_begin, cell, view.view, site, proven);
        });
    }
}

/// Whether an image of the cell holds the backing address `base` (an access based there
/// reaches the image's bytes from its first byte on).
bool BaseInside(const CellState& s, u64 base) {
    for (const u32 image : s.img) {
        if (image != 0 && std::ranges::any_of(images[image - 1].res->segs, [base](const Seg& seg) {
                return base >= seg.phys && base < seg.phys + seg.size;
            })) {
            return true;
        }
    }
    return false;
}

/// An access whose extent is not proven (a guessed size without a provable reach). Over an
/// image its base lies in, it is taken as reaching the image's bytes (a read reads them, a write
/// may write them); over other images (only its guessed bound reaches them) it is listed as
/// unknown extent: a read where it would be stale, a write always.
void UnprovenAccess(const BufferView& view, u32 site, bool write) {
    if (view.runs.empty()) {
        return;
    }
    const u64 base = view.runs.front().phys;
    for (const Seg& run : view.runs) {
        dir_ctx.run_phys = run.phys;
        dir_ctx.run_size = run.size;
        dir_ctx.run_device = run.off;
        dir_ctx.mapped = view.view == V_BUF;
        if (write) {
            GopWrote(view.view, 0, run.phys, run.phys + run.size, site, false);
        } else if (view.view == V_RAM) {
            PagesConsumed(run.phys, run.phys + run.size, site, false); // (counted only)
        }
        ForCells(run.phys, run.phys + run.size, [&](u64 cell_begin, Cell& cell) {
            if (BaseInside(cell.s, base)) {
                access_unproven = true;
                if (write) {
                    mint_unproven = true;
                    MintCell(cell_begin, cell, view.view, false, site, false, 0);
                    mint_unproven = false;
                } else {
                    ReadCell(cell_begin, cell, view.view, site, true);
                }
                access_unproven = false;
                return;
            }
            {
                // EDEN_NX2_COH_WITNESS: the oracle cannot say whether the shader touched the
                // cell; the operation's row can (the cell's state as it is now, before the
                // operation, is what a hit is judged on)
                const u64 lo = (std::max)(cell_begin, run.phys);
                const u64 hi = (std::min)(cell.end, run.phys + run.size);
                if (lo < hi && run.off + (lo - run.phys) >= view.device_addr) {
                    const u64 device = run.off + (lo - run.phys);
                    WitnessPark(cell_begin, cell, view.view, site, write,
                                device - view.device_addr, device - view.device_addr + (hi - lo),
                                device);
                }
            }
            if (!write) {
                ReadCell(cell_begin, cell, view.view, site, false);
                witness_last = {}; // (the link to the comparison's skip is this read's only)
                return;
            }
            witness_last = {};
            cell.s.buf_used |= view.view == V_BUF;
            StampWrite(cell.s, view.view); // a possible write
            for (u32 slot = V_IMG; slot < NV; ++slot) {
                if (cell.s.img[slot - V_IMG] != 0) {
                    Report(cell_begin, cell, view.view, slot, ClsUx, site);
                }
            }
        });
    }
}

template <typename F>
void ForImageCells(u32 index, F&& func) {
    for (const Seg& seg : images[index - 1].res->segs) {
        ForCells(seg.phys, seg.phys + seg.size, [&](u64 begin, Cell& cell) {
            const u32 slot = SlotOf(cell.s, index);
            if (slot != NV) {
                func(begin, cell, slot);
            }
        });
    }
}

void MintImage(u32 index, u32 site, bool full, bool constant, u32 value) {
    ++counters.mint_img;
    GopWrote(V_IMG, index, 0, 0, site, !mint_unproven);
    ForImageCells(index, [&](u64 begin, Cell& cell, u32 slot) {
        MintCell(begin, cell, slot, full, site, constant, value);
    });
}

void ReadImage(u32 index, u32 site) {
    ++counters.reads;
    Img& img = images[index - 1];
    if (img.read_epoch == state_epoch) {
        return;
    }
    bool reported = false;
    dir_ctx.image = img.res.get();
    ForImageCells(index, [&](u64 begin, Cell& cell, u32 slot) {
        reported |= ReadCell(begin, cell, slot, site, true);
    });
    dir_ctx.image = nullptr;
    img.read_epoch = reported ? 0 : state_epoch;
}

/// The image is assumed current (a helper's write whose source is not captured).
void AssumeImage(u32 index, u8 bridge) {
    ForImageCells(index, [&](u64, Cell& cell, u32 slot) {
        ++state_epoch;
        cell.s.have[slot] = cell.s.mint;
        cell.s.bridge[slot] = bridge;
    });
}

void BeginOp() {
    op_reported.clear();
    ++op_clock;
}

/// The site of access `index` of a draw or dispatch: one of its capture's (the note ordinal
/// names the descriptor), or `fixed` for the others (index, vertex, indirect data).
u32 SiteOf(const CaptureRef& capture, size_t index, u16 fixed, u8 fallback_kind) {
    const SiteTable* const table = capture.sites;
    if (fixed != 0) {
        // The pipeline's first shader names the draw
        u64 shader = 0;
        if (table != nullptr) {
            for (const u64 hash : table->shader) {
                if (hash != 0) {
                    shader = hash;
                    break;
                }
            }
        }
        return SiteId(fixed, shader);
    }
    const u16 ordinal = index < capture.ordinals.size() ? capture.ordinals[index] : u16{0};
    if (table != nullptr && ordinal != 0 && ordinal <= table->sites.size()) {
        const u16 code = table->sites[ordinal - 1];
        return SiteId(code, table->shader[(code >> 8) & 7]);
    }
    if (table != nullptr) {
        ++counters.site_miss;
    }
    return SiteId(MakeSite(table != nullptr ? fallback_kind : u8{KindHelper}, 0, 0), 0);
}

/// The accesses of a draw or dispatch: reads first, then writes. The first `captured` are the
/// capture's, then `indexed` index and `vertex` vertex buffer reads, the rest indirect data.
void Accesses(const Access* accesses, size_t count, const CaptureRef& capture, size_t captured,
              size_t indexed, size_t vertex, u32 stage) {
    BufferView view;
    for (int phase = 0; phase < 2; ++phase) {
        for (size_t i = 0; i < count; ++i) {
            const Access& a = accesses[i];
            if ((phase == 1) != a.write) {
                continue;
            }
            // EDEN_NX2_COH_DIR: the read's verdicts ride with the capture
            dir_ctx = {&capture.dir, static_cast<u32>(i), 0, 0, 0, nullptr,
                       CohDir::on && !a.write && i < captured, false, capture.dir_handovers};
            if (i < captured && i < capture.ordinals.size() && capture.sites != nullptr &&
                capture.ordinals[i] != 0 && capture.ordinals[i] <= capture.sites->sites.size()) {
                // EDEN_NX2_COH_WITNESS: the access's row and its binding in it
                dir_ctx.witness = &capture.witness;
                dir_ctx.witness_id = capture.witness_id;
                dir_ctx.code = capture.sites->sites[capture.ordinals[i] - 1];
            }
            const u16 fixed = i < captured                      ? u16{0}
                              : i < captured + indexed          ? MakeSite(KindIndex, stage, 0)
                              : i < captured + indexed + vertex ? MakeSite(KindVertex, stage, 0)
                                                                : MakeSite(KindIndirect, stage, 0);
            if (a.type == Access::Image) {
                const u32 image = ResolveImage(a.key);
                if (image == 0) {
                    continue;
                }
                const u32 site = SiteOf(capture, i, fixed, a.write ? KindImg : KindTex);
                if (a.write) {
                    MintImage(image, site, false, false, 0);
                } else {
                    ReadImage(image, site);
                }
                continue;
            }
            if (a.type != Access::Buffer) {
                continue;
            }
            // The proven part, and what lies behind it of an unproven one
            ResolveBuffer(a, view, a.unproven ? a.end : a.reach_end);
            // Outside the cells only a proven write through a buffer copy matters (it is noted
            // for an image made there later)
            // (what the shader's analysis says of a written binding: its writes' constant
            // reach, and whether it computes a bound for the others)
            const u16 note = fixed == 0 && i < capture.ordinals.size() ? capture.ordinals[i]
                                                                       : u16{0};
            const u32 const_reach = capture.sites != nullptr && note != 0 &&
                                            note <= capture.sites->written.size()
                                        ? capture.sites->written[note - 1]
                                        : 0;
            const bool bounded = capture.sites != nullptr && note != 0 &&
                                 note <= capture.sites->bound.size() &&
                                 capture.sites->bound[note - 1] != 0;
            if (!a.write && view.view == V_RAM && !view.any_cell) {
                // (a read through a window outside the cells: for the publish check)
                const u32 site = SiteId(fixed != 0 ? fixed : MakeSite(KindSsbo, stage, 0), 0);
                for (const Seg& run : view.runs) {
                    PagesConsumed(run.phys, run.phys + run.size, site, !a.unproven);
                }
            }
            if (view.view == NV ||
                (!view.any_cell && !(a.write && view.view == V_BUF && !a.unproven))) {
                if (a.write && view.view != NV) {
                    // (outside the cells the oracle keeps no state, but the write is one)
                    const u64 limit = const_reach != 0 ? view.device_addr + const_reach + 64
                                                       : ~u64{0};
                    gop_bounded = bounded ? 1 : 0;
                    for (const Seg& run : view.runs) {
                        if (run.off < limit) {
                            GopWrote(view.view, 0, run.phys,
                                     run.phys + (std::min)(run.size, limit - run.off), 0,
                                     !a.unproven);
                        }
                    }
                    gop_bounded = 0;
                }
                continue;
            }
            const u32 site = SiteOf(capture, i, fixed, KindSsbo);
            if (view.any_cell) {
                LinksOf(view, site, a.unproven, a.write);
            }
            if (a.unproven) {
                ++counters.unproven;
                (a.write ? counters.mint_buf : counters.reads) += 1;
                UnprovenAccess(view, site, a.write);
            } else if (a.write) {
                // A shader whose writes are all at constant offsets writes no further than
                // that past the pointer (with 64 bytes for the binding's aligned base): the
                // rest of the binding is read at most
                const u16 ordinal =
                    fixed == 0 && i < capture.ordinals.size() ? capture.ordinals[i] : u16{0};
                const u32 written = capture.sites != nullptr && ordinal != 0 &&
                                            ordinal <= capture.sites->written.size()
                                        ? capture.sites->written[ordinal - 1]
                                        : 0;
                if (written != 0) {
                    const u64 limit = view.device_addr + written + 64;
                    BufferView rest;
                    rest.view = view.view;
                    std::vector<Seg> kept;
                    for (const Seg& run : view.runs) {
                        if (run.off + run.size <= limit) {
                            kept.push_back(run);
                        } else if (run.off >= limit) {
                            rest.runs.push_back(run);
                        } else {
                            const u64 head = limit - run.off;
                            kept.push_back({run.off, run.phys, head});
                            rest.runs.push_back({limit, run.phys + head, run.size - head});
                        }
                    }
                    view.runs = std::move(kept);
                    ReadBuffer(rest, site, true);
                }
                gop_bounded = bounded ? 1 : 0;
                MintBuffer(view, site, false, false, 0);
                gop_bounded = 0;
            } else {
                ReadBuffer(view, site, true);
            }
        }
    }
    dir_ctx.active = false; // (only captured reads are held against the directory)
}

void PassWrites(bool captured) {
    if (captured && !draw_rasterizes) {
        return; // rasterizer discard (transform feedback only): no target is written
    }
    const bool first = !pass_written;
    pass_written = true;
    u32 position = 0;
    for (const PassAttachment& att : pass) {
        const u32 bit = 1U << (position++ & 31);
        if (att.image == 0) {
            continue;
        }
        if (!captured) {
            if (first) {
                // (for the match by guest operation: a helper pass may be a guest blit's)
                GopWrote(V_IMG, att.image, 0, 0, SiteId(MakeSite(KindHelper, 0, 0), 0), false);
                AssumeImage(att.image, BridgeHelper);
            }
            continue;
        }
        if (att.code == MakeSite(KindAttach, 0, 8)) {
            // The depth and stencil target: written by the pass's first draw that can write it
            // (depth test and depth writes on, or a stencil write). A draw that cannot does
            // not write it, and the texture cache does not mark it modified either
            // (EDEN_NX2_DS_READONLY_NOMOD).
            if (!draw_depth_write) {
                continue;
            }
            // (every such draw writes it, for the match by guest operation; the oracle's
            // state changes with the first)
            GopWrote(V_IMG, att.image, 0, 0, SiteId(att.code, 0), true);
            if (pass_depth_minted) {
                continue;
            }
            pass_depth_minted = true;
        } else {
            // A colour target: written by the pass's first draw that can write its slot
            // (the draw has that many targets, the slot's mask is not 0, the fragment
            // shader stores the output). (An attachment without a known slot: any draw.)
            const u32 slot = att.code & 0xff;
            if (slot < 8 && ((draw_color_slots >> slot) & 1) == 0) {
                continue;
            }
            GopWrote(V_IMG, att.image, 0, 0, SiteId(att.code, 0), true);
            if ((pass_colors_minted & bit) != 0) {
                continue;
            }
            pass_colors_minted |= bit;
        }
        MintImage(att.image, SiteId(att.code, 0), false, false, 0);
    }
}

bool CoversImage(u32 image, u32 level, u32 layer_begin, u32 layer_end, s32 x, s32 y, u32 width,
                 u32 height) {
    const ImageDesc& d = images[image - 1].res->image;
    return d.levels == 1 && level == 0 && layer_begin == 0 && layer_end >= d.layers && x <= 0 &&
           y <= 0 && static_cast<s64>(x) + width >= d.width &&
           static_cast<s64>(y) + height >= d.height && d.depth <= 1;
}

void TakeSnapshot(u32 view, u32 image, u64 begin, u64 end) {
    ForCells(begin, end, [&](u64 cell_begin, Cell& cell) {
        const u32 v = view == V_BUF ? V_BUF : SlotOf(cell.s, image);
        if (v == NV) {
            return;
        }
        snapshots.push_back({cell_begin, cell.end, view, image, cell.s.have[v], cell.s.img, seq});
    });
    if (snapshots.size() > 4096) {
        snapshots.erase(snapshots.begin(), snapshots.begin() + 1024); // landings that never came
    }
}

/// GPU state lost: bytes the GPU wrote through the buffer copy, not written back to guest memory
/// since, are replaced by an upload from guest memory (`how` 0), or a CPU store that is not an
/// exact write claims their range (`how` 1: the next upload replaces them; lost unless the
/// guest wrote exactly those bytes). Counted per present, the first of each written down.
void GslNote(u8 how, u64 phys, u64 bytes, u64 device_addr, u64 write_seq, u32 site, u8 store,
             bool unprot, u8 cls) {
    // Counters: "up" by a CPU copy into the mapped buffer (compared: the bytes differ), "up" by
    // a staging copy (not compared), "inv", and the "up" whose pages a read fault unprotected
    const u32 slot = how == 0 ? (unprot ? 6 : store == 0 ? 0 : 2) : 4;
    counters.gsl[slot] += 1;
    counters.gsl[slot + 1] += bytes;
    if (slot == 2) {
        counters.gsl_staging[(std::min<u32>)(cls, 3) * 2] += 1;
        counters.gsl_staging[(std::min<u32>)(cls, 3) * 2 + 1] += bytes;
    }
    // The first four of each kind per 4 KiB page of guest memory (up to 4096 pages)
    static std::unordered_map<u64, u8> lines;
    if (lines.size() >= 8192 && !lines.contains(((device_addr >> 12) << 1) | how)) {
        return;
    }
    u8& written = lines[((device_addr >> 12) << 1) | how];
    if (written >= 4) {
        return;
    }
    ++written;
    // "sk": the store's kind (inv), or the upload's path (up: 0 a CPU copy into the mapped
    // buffer, 1 a recorded copy from a staging buffer)
    Out(fmt::format(R"({{"t":"gsl","how":"{}","da":"{:x}","ph":"{:x}","n":{},"wseq":{},"seq":{},)"
                    R"("ws":{},"sk":{},"rf":{},"p":{}}})",
                    how == 0 ? "up" : "inv", device_addr, phys, bytes, write_seq, seq, site, store,
                    unprot ? 1 : 0, present_now));
}
void GslScan(u8 how, u64 begin, u64 end, u64 device_begin, u8 store) {
    auto bm = buf_mints.upper_bound(begin);
    if (bm != buf_mints.begin() && std::prev(bm)->second.end > begin) {
        --bm;
    }
    for (; bm != buf_mints.end() && bm->first < end; ++bm) {
        if (bm->second.cpu_after) {
            continue; // counted at that store
        }
        const u64 lo = (std::max)(begin, bm->first);
        const u64 hi = (std::min)(end, bm->second.end);
        GslNote(how, lo, hi - lo, device_begin + (lo - begin), bm->second.seq, bm->second.site,
                store, bm->second.unprot, bm->second.bound);
    }
    auto it = cells.upper_bound(begin);
    if (it != cells.begin() && std::prev(it)->second.end > begin) {
        --it;
    }
    for (; it != cells.end() && it->first < end; ++it) {
        const CellState& s = it->second.s;
        // (guest memory's newer write may be a read fault's, taken as a store of unproven
        // extent: the pages were unprotected, the CPU may have stored unseen)
        const bool unprot =
            s.mint[V_RAM] > s.mint[V_BUF] && ((s.unproven_mask >> V_RAM) & 1) != 0;
        if (s.mint[V_BUF] != 0 && s.mint[V_BUF] > s.have[V_RAM][V_BUF] &&
            s.have[V_BUF][V_BUF] >= s.mint[V_BUF] &&
            (s.mint[V_RAM] < s.mint[V_BUF] || (unprot && how == 0)) &&
            ((s.unproven_mask >> V_BUF) & 1) == 0) {
            const u64 lo = (std::max)(begin, it->first);
            const u64 hi = (std::min)(end, it->second.end);
            GslNote(how, lo, hi - lo, device_begin + (lo - begin), s.mint[V_BUF],
                    s.msite[V_BUF], store, unprot, 3);
        }
    }
}

/// The DMA copy's CPU mirror: whether the source's buffer copy holds bytes its guest memory
/// lacks (a GPU write not written back).
bool MirrorSourceStale(u64 device_addr, u64 size) {
    for (const Seg& seg : Translate(device_addr, size)) {
        const u64 begin = seg.phys;
        const u64 end = seg.phys + seg.size;
        auto bm = buf_mints.upper_bound(begin);
        if (bm != buf_mints.begin() && std::prev(bm)->second.end > begin) {
            --bm;
        }
        for (; bm != buf_mints.end() && bm->first < end; ++bm) {
            if (!bm->second.cpu_after) {
                return true;
            }
        }
        auto it = cells.upper_bound(begin);
        if (it != cells.begin() && std::prev(it)->second.end > begin) {
            --it;
        }
        for (; it != cells.end() && it->first < end; ++it) {
            const CellState& s = it->second.s;
            for (u32 w = 0; w < NV; ++w) {
                if (s.mint[w] > s.have[V_RAM][w] && s.have[V_BUF][w] >= s.mint[w]) {
                    return true;
                }
            }
        }
    }
    return false;
}

void Landing(const Event& event) {
    ++counters.landings;
    const u32 view = event.sub == LandImage ? V_IMG : V_BUF;
    const u64 begin = event.a;
    u64 end = event.a + event.b;
    u32 image = 0;
    if (view == V_IMG) {
        // The newest image over exactly this device range
        for (u32 index = static_cast<u32>(images.size()); index != 0; --index) {
            const Res& res = *images[index - 1].res;
            const bool source = event.aux ? res.handle == event.c
                                          : res.device_addr == event.c && res.size == event.b;
            if (source && !res.gone) {
                image = index;
                break;
            }
        }
        if (image == 0) {
            return; // an image the oracle never saw: it wrote nothing it knows of
        }
        if (event.aux && !event.b) {
            // Live completion, even for an entirely rejected snapshot. A later queued
            // version of this image is not consumed by the earlier pop.
            const auto first = std::ranges::find_if(snapshots, [&](const Snapshot& snap) {
                return snap.view == view && snap.image == image;
            });
            if (first != snapshots.end()) {
                const u64 stamp = first->seq;
                std::erase_if(snapshots, [&](const Snapshot& snap) {
                    return snap.view == view && snap.image == image && snap.seq == stamp;
                });
            }
            return;
        }
    } else {
        if (event.sub == LandMirror && mirror_ctx.live && mirror_ctx.stale) {
            // Guest memory took the source's guest memory bytes, which lacked what the source
            // copy held: it does not hold what the destination copy holds
            ++counters.mirror_stale;
            static u32 lines = 0;
            if (lines < 64) {
                ++lines;
                Out(fmt::format(R"({{"t":"ms","da":"{:x}","n":{},"src":"{:x}","p":{}}})", event.c,
                                event.b, mirror_ctx.src + (event.c - mirror_ctx.dst),
                                present_now));
            }
            return;
        }
        DropBufMints(begin, end);
    }
    const u32 site = SiteId(MakeSite(KindDownload, 0, event.sub), 0);
    BeginOp();
    const auto land = [&](u64 cell_begin, Cell& cell) {
        const u32 j = view == V_BUF ? V_BUF : SlotOf(cell.s, image);
        if (j == NV) {
            return;
        }
        // The oldest snapshot of this source over the cell: what was copied out
        const std::array<u64, NV>* have = nullptr;
        std::array<u64, NV> mapped{};
        for (const Snapshot& snap : snapshots) {
            if (snap.view != view || snap.image != image || snap.begin >= cell.end ||
                snap.end <= cell_begin) {
                continue;
            }
            // The image slots may have moved since
            mapped.fill(0);
            mapped[V_RAM] = snap.have[V_RAM];
            mapped[V_BUF] = snap.have[V_BUF];
            for (u32 i = 0; i < snap.img.size(); ++i) {
                const u32 slot = snap.img[i] != 0 ? SlotOf(cell.s, snap.img[i]) : NV;
                if (slot != NV) {
                    mapped[slot] = snap.have[V_IMG + i];
                }
            }
            have = &mapped;
            break;
        }
        if (event.sub == LandMirror) {
            have = &cell.s.have[j]; // copied on the CPU just now
        } else if (have == nullptr) {
            ++counters.landing_nosnap;
            have = &cell.s.have[j];
        }
        SyncCell(cell_begin, cell, j, V_RAM, *have, site, BridgeDownload, event.flags);
    };
    if (view == V_IMG) {
        if (event.aux) {
            ForCells(begin, end, land); // the exact backing run, not the whole resource
            return; // retire once, after all admitted pieces
        } else {
            ForImageCells(image, [&](u64 cell_begin, Cell& cell, u32) { land(cell_begin, cell); });
        }
        std::erase_if(snapshots,
                      [&](const Snapshot& snap) { return snap.view == view && snap.image == image; });
        return;
    }
    ForCells(begin, end, land);
    // Its snapshots are used up
    std::erase_if(snapshots, [&](const Snapshot& snap) {
        return snap.view == view && snap.begin >= begin && snap.end <= end;
    });
}


/// EDEN_NX2_COH_WATCH on the worker: an event over the watched device page, and the page's
/// state after it
void WatchWorker(const char* what, const Event& event) {
    if (watch_page == ~u64{0} || event.c >> 12 > watch_page ||
        (event.c + event.b - 1) >> 12 < watch_page) {
        return;
    }
    const auto it = pages_pending.find(event.a >> PAGE_BITS);
    std::string state = "none";
    if (it != pages_pending.end()) {
        state.clear();
        for (const Obligation& ob : it->second.obs) {
            state += fmt::format("{}s{} st{} k{}", state.empty() ? "" : ", ", ob.section,
                                 ob.state, ob.kind);
        }
    }
    LOG_INFO(Render_Vulkan, "coh watch worker: {} sub {} flags {:#x} aux {} dev {:#x}+{} gop {} -> {}",
             what, event.sub, event.flags, event.aux, event.c, event.b, gop_cur, state);
}

void Store(const Event& noted) {
    SCOPE_EXIT {
        WatchWorker("store", noted);
    };
    if (noted.sub == StoreMarked) {
        PageMarked(noted.a, noted.a + noted.b, noted.aux); // (no store: a note for the check)
        return;
    }
    if (noted.sub == StoreSectionEnd) {
        SectionEnded(noted.aux); // (no store either)
        return;
    }
    // (a host store: for the oracle's state a store like a trapped one)
    const bool host = noted.sub == StoreHost;
    Event event = noted;
    event.sub = host ? u8{StoreTrap} : noted.sub;
    ++counters.stores;
    const u64 begin = event.a;
    const u64 end = event.a + event.b;
    // The publish check: every store, wherever it lies (aux: a host store's section)
    if (noted.sub == StoreUnmap) {
        PageRetire(begin, end);
    } else if (noted.sub == StoreVoid) {
        PageVoid(begin, end, noted.aux);
    } else if (noted.sub != StoreRead) {
        PageStore(begin, end, noted.c, noted.sub, host, noted.aux);
    }
    // A buffer write pending there outside the cells: the CPU wrote after it
    auto bm = buf_mints.upper_bound(begin);
    if (bm != buf_mints.begin() && std::prev(bm)->second.end > begin) {
        --bm;
    }
    if (event.sub == StoreUnmap) {
        // A retire: nothing is written. What a GPU view held newer than guest memory there
        // goes with the mapping (counted).
        ++counters.retired[0];
        auto it = buf_mints.upper_bound(begin);
        if (it != buf_mints.begin() && std::prev(it)->second.end > begin) {
            --it;
        }
        for (; it != buf_mints.end() && it->first < end; ++it) {
            counters.retired[1] += (std::min)(end, it->second.end) - (std::max)(begin, it->first);
        }
        auto cell = cells.upper_bound(begin);
        if (cell != cells.begin() && std::prev(cell)->second.end > begin) {
            --cell;
        }
        for (; cell != cells.end() && cell->first < end; ++cell) {
            const CellState& s = cell->second.s;
            bool newer = false;
            for (u32 w = V_BUF; w < NV; ++w) {
                newer |= s.mint[w] > s.have[V_RAM][w];
            }
            if (newer) {
                counters.retired[1] +=
                    (std::min)(end, cell->second.end) - (std::max)(begin, cell->first);
            }
        }
        DropBufMints(begin, end);
        // The mapping is gone: what guest memory and the buffer copy held under it is no
        // state of the next mapping there (the images die by their own events)
        ForCells(begin, end, [&](u64, Cell& cell) {
            CellState& s = cell.s;
            ++state_epoch;
            for (const u32 v : {V_RAM, V_BUF}) {
                s.mint[v] = 0;
                s.msite[v] = 0;
                s.mint_batch[v] = 0;
                s.emit_order[v] = 0;
                s.emit_at[v] = 0;
                s.have[v].fill(0);
                s.seen[v].fill(0);
                for (u32 x = 0; x < NV; ++x) {
                    s.have[x][v] = 0;
                    s.seen[x][v] = 0;
                }
            }
            s.unproven_mask &= ~3U;
            s.buf_used = false;
            s.const_seq = 0;
        });
        return;
    }
    if (event.sub == StoreVoid) {
        return; // the store noted before did not happen (the publish check took it back)
    }
    // (a query report writes exactly its 4 or 16 bytes)
    const bool exact =
        event.sub == StoreInline || event.sub == StoreFlush || event.sub == StoreReport;
    if (!exact && event.sub != StoreRead) {
        GslScan(1, begin, end, event.c, event.sub); // (a read fault stores nothing)
    }
    if (event.sub == StoreRead) {
        // Not a store: the pages are untrapped from here on, so later stores there go unseen
        const u64 page_begin = begin & ~(PAGE_SIZE - 1);
        const u64 page_end = (end + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
        auto it = buf_mints.upper_bound(page_begin);
        if (it != buf_mints.begin() && std::prev(it)->second.end > page_begin) {
            --it;
        }
        for (; it != buf_mints.end() && it->first < page_end; ++it) {
            it->second.unprot = true;
        }
    } else {
        for (; bm != buf_mints.end() && bm->first < end; ++bm) {
            bm->second.cpu_after = true;
        }
    }
    if (exact) {
        DropBufMints(begin, end); // overwritten whole
    }
    if (!AnyCell(begin, end)) {
        return;
    }
    ++seq;
    BeginOp();
    const u32 site = SiteId(MakeSite(event.sub == StoreInline ? KindInline : KindCpu, 0,
                                     event.sub),
                            0);
    ++counters.mint_ram;
    // A CPU read fault's invalidation: nothing was written, but guest memory is no longer
    // trapped and may change unseen from here on. Taken as a write of unproven extent.
    mint_unproven = event.sub == StoreRead;
    ForCells(begin, end, [&](u64 cell_begin, Cell& cell) {
        MintCell(cell_begin, cell, V_RAM, exact, site, false, 0);
    });
    mint_unproven = false;
}

void Coalesce() {
    for (auto it = cells.begin(); it != cells.end();) {
        auto next = std::next(it);
        if (next != cells.end() && it->second.end == next->first && it->second.s == next->second.s) {
            it->second.end = next->second.end;
            cells.erase(next);
        } else {
            it = next;
        }
    }
}

void PresentLine(u64 present) {
    std::string line = fmt::format(
        R"({{"t":"p","p":{},"k":{{"pass":{},"draw":{},"disp":{},"copy":{},"fill":{},"clear":{},)"
        R"("hdraw":{},"hdisp":{},"mi":{},"mb":{},"mr":{},"rd":{},"st":{},"land":{},"up":{},)"
        R"("upb":{},"unp":{},"ovf":{},"scat":{},"nosnap":{},"smiss":{},"upok":{},"cells":{},)"
        R"("imgs":{},"bm":{},"ifill":{},"ms":{},"candrop":{},"ret":[{},{}],"gsl":[{},{},{},{},{},{},{},{}],"gslst":[{},{},{},{},{},{},{},{}]}},"ev":[)",
        present, counters.passes, counters.draws, counters.dispatches, counters.copies,
        counters.fills, counters.clears, counters.helper_draws, counters.helper_dispatches,
        counters.mint_img, counters.mint_buf, counters.mint_ram, counters.reads, counters.stores,
        counters.landings, counters.uploads, counters.upload_bytes, counters.unproven,
        counters.overflow, counters.scattered, counters.landing_nosnap, counters.site_miss,
        counters.up_ok, cells.size(), images.size(), buf_mints.size(), counters.init_fills,
        counters.mirror_stale, counters.cand_dropped, counters.retired[0], counters.retired[1],
        counters.gsl[0], counters.gsl[1],
        counters.gsl[2], counters.gsl[3], counters.gsl[4], counters.gsl[5], counters.gsl[6],
        counters.gsl[7], counters.gsl_staging[0], counters.gsl_staging[1],
        counters.gsl_staging[2], counters.gsl_staging[3], counters.gsl_staging[4],
        counters.gsl_staging[5], counters.gsl_staging[6], counters.gsl_staging[7]);
    static bool pass_error_logged = false;
    if (present >= 300 && passes_seen == 0 && !pass_error_logged) {
        pass_error_logged = true;
        LOG_ERROR(Render_Vulkan,
                  "EDEN_NX2_COH_CENSUS: no render pass reached the oracle in 300 presents (the "
                  "exact command capture is off: EDEN_NX2_GPU_DEP_OVERLAP=off?)");
    }
    bool first = true;
    for (const auto& [key, agg] : present_events) {
        const auto it = pairs.find(key.first);
        if (it == pairs.end()) {
            continue;
        }
        for (u8 cls = 0; cls < NumCls; ++cls) {
            if (agg.count[cls] == 0 && agg.bytes[cls] == 0) {
                continue;
            }
            line += fmt::format(
                R"({}{{"id":"{:012x}","i":{},"pt":"{}{}","c":"{}","d":"{}","o":"{}","n":{},)"
                R"("pu":{},"un":{},"by":{},"rs":{},"ws":{}{}}})",
                first ? "" : ",", it->second.id, it->second.image,
                it->second.party_image ? "i" : "s", it->second.party, CLS_NAMES[cls],
                static_cast<char>(agg.dir), static_cast<char>(agg.other), agg.count[cls],
                agg.pure[cls], agg.unproven[cls], agg.bytes[cls], agg.reader_site,
                agg.writer_site,
                cls == ClsBr || cls == ClsXe
                    ? fmt::format(R"(,"br":"{}")", BRIDGE_NAMES[agg.bridge])
                    : std::string{});
            first = false;
        }
    }
    line += "]}";
    Out(line);
    present_events.clear();
    counters = {};
    if ((present & 63) == 0) {
        Coalesce();
    }
    if (++lines_since_flush >= 30) {
        lines_since_flush = 0;
        OutFlush();
    }
}

} // Anonymous namespace

// ---- Any thread -------------------------------------------------------------------------------

void SetMemory(const u8* physical_base, u64 physical_size, const u8* (*pointer)(void*, u64),
               void* context) noexcept {
    session_reset.store(true, std::memory_order_release);
    if (!on || phys_pointer != nullptr) {
        return;
    }
    try {
        interest_pages = (physical_size >> PAGE_BITS) + 1;
        interest = std::make_unique<std::atomic<u8>[]>(interest_pages);
    } catch (...) {
        interest_pages = 0;
    }
    phys_base = physical_base;
    phys_size = physical_size;
    phys_context = context;
    phys_pointer = pointer;
    LOG_INFO(Render_Vulkan,
             "EDEN_NX2_COH_CENSUS: on, {:#x} bytes of device memory, probes per pair {}",
             physical_size, ProbeLimit());
}

void BufferBorn(u64 handle, u64 device_addr, u64 size, bool host_only) noexcept {
    if (!on || size == 0 || host_only) {
        return; // a host-only buffer holds no guest bytes
    }
    try {
        auto res = std::make_shared<Res>();
        res->type = 1;
        res->handle = handle;
        res->device_addr = device_addr;
        res->size = size;
        res->segs = Translate(device_addr, size);
        std::scoped_lock lock{registry_mutex};
        res->rid = next_rid++;
        registry[handle] = std::move(res);
        registry_epoch.fetch_add(1, std::memory_order_release);
    } catch (...) {
    }
}

void BufferDead(u64 handle) noexcept {
    if (!on) {
        return;
    }
    u64 rid = 0;
    {
        std::scoped_lock lock{registry_mutex};
        const auto it = registry.find(handle);
        if (it == registry.end() || it->second->type != 1) {
            return;
        }
        rid = it->second->rid;
    }
    Push({EvBufferDead, 0, 0, static_cast<u32>(rid), handle, 0, 0});
}

void ImageBorn(const ImageDesc& desc) noexcept {
    if (!on) {
        return;
    }
    try {
        auto res = std::make_shared<Res>();
        res->type = 2;
        res->handle = desc.handle;
        res->device_addr = desc.cpu_addr;
        res->size = desc.guest_size;
        res->image = desc;
        if (!desc.scattered) {
            res->segs = Translate(desc.cpu_addr, desc.guest_size);
            for (const Seg& seg : res->segs) {
                MarkInterest(seg.phys, seg.size);
            }
        }
        std::scoped_lock lock{registry_mutex};
        res->rid = next_rid++;
        registry[desc.handle] = std::move(res);
        registry_epoch.fetch_add(1, std::memory_order_release);
    } catch (...) {
    }
}

void ImageOrder(u64 handle, bool native_tiling) noexcept {
    if (!on) {
        return;
    }
    std::scoped_lock lock{registry_mutex};
    if (const auto it = registry.find(handle); it != registry.end()) {
        it->second->order.store(native_tiling ? 1 : 2, std::memory_order_release);
    }
}

void ImageAlias(u64 handle, u64 other) noexcept {
    if (!on || handle == other) {
        return;
    }
    try {
        std::scoped_lock lock{registry_mutex};
        auto it = registry.find(handle);
        u64 alias = other;
        if (it == registry.end() || it->second->type != 2) {
            it = registry.find(other);
            alias = handle;
            if (it == registry.end() || it->second->type != 2) {
                return;
            }
        }
        const std::shared_ptr<Res> res = it->second;
        registry[alias] = res;
        registry_epoch.fetch_add(1, std::memory_order_release);
    } catch (...) {
    }
}

void ImageDead(u64 handle) noexcept {
    if (!on) {
        return;
    }
    u64 rid = 0;
    {
        std::scoped_lock lock{registry_mutex};
        const auto it = registry.find(handle);
        if (it == registry.end() || it->second->type != 2) {
            return;
        }
        rid = it->second->rid;
    }
    Push({EvImageDead, 0, 0, static_cast<u32>(rid), handle, 0, 0});
}

void NoteCpuStore(u64 device_addr, u64 size, u8 kind) noexcept {
    if (!on) {
        return;
    }
    if (kind == StoreTrap && Coh::t_read_fault == device_addr) {
        kind = StoreRead; // OnCacheInvalidation for a CPU read fault (GPU::ReadAndInvalidate)
    }
    // A host store and its take-back carry the thread's store section (HostSectionPublish)
    u32 section = 0;
    if (kind == StoreHost) {
        if (t_section == 0) {
            t_section = next_section.fetch_add(1, std::memory_order_relaxed) + 1;
        }
        section = t_section;
    } else if (kind == StoreVoid) {
        section = t_section;
    }
    // (every store, not only under images: the publish check covers all of guest memory)
    PushRange(EvStore, kind, 0, section, device_addr, size, false);
    Order();
}

void NoteHostMarked(u64 device_addr, u64 size) noexcept {
    if (!on || t_section == 0) {
        return;
    }
    PushRange(EvStore, StoreMarked, 0, t_section, device_addr, size, false);
}

void HostSectionPublish(bool begin) noexcept {
    if (t_watch_section != 0 && t_watch_section == t_section) [[unlikely]] {
        LOG_INFO(Render_Vulkan, "coh watch: section {} {} thread {:#x}", t_section,
                 begin ? "publishes" : "ends", reinterpret_cast<u64>(pthread_self()));
        if (!begin) {
            t_watch_section = 0;
        }
    }
    t_section_publish = begin;
    if (!begin && t_section != 0) {
        // The section ended: what it did not publish or take back was collected, or is lost
        if (on) {
            Push({EvStore, StoreSectionEnd, 0, t_section, 0, 0, 0});
        }
        t_section = 0; // the thread's next host store opens another
    }
}

void NoteCpuStores(std::span<const std::pair<u64, std::size_t>> ranges, u8 kind) noexcept {
    if (!on) {
        return;
    }
    for (const auto& [addr, size] : ranges) {
        PushRange(EvStore, kind, 0, 0, addr, size, false);
    }
    Order();
}

void NoteLanding(u64 device_addr, u64 size) noexcept {
    if (!on) {
        return;
    }
    PushRange(EvLanding, LandBuffer, static_cast<u16>(t_flush_id), 0, device_addr, size, true);
    Order();
}

void NoteImageRun(u64 handle, u64 begin, u64 size) noexcept {
    if (!on || !handle) {
        return;
    }
    if (!size) {
        Push({EvLanding, LandImage, static_cast<u16>(t_flush_id), 1, 0, 0, handle});
    } else {
        for (const auto& seg : Translate(begin, size)) {
            Push({EvLanding, LandImage, static_cast<u16>(t_flush_id), 1, seg.phys, seg.size, handle});
        }
    }
    Order();
}

void NoteImageLanding(u64 device_addr, u64 size) noexcept {
    if (!on) {
        return;
    }
    // (EDEN_NX2_COH_DIR hears an image's landing from TextureCache::WriteBackImage, with the
    // image's handle)
    // One event for the image (found again by its device range), on its first backing run
    const std::vector<Seg> segs = Translate(device_addr, (std::min)(size, PAGE_SIZE));
    if (segs.empty()) {
        return;
    }
    Push({EvLanding, LandImage, static_cast<u16>(t_flush_id), 0, segs.front().phys, size,
          device_addr});
    Order();
}

void NoteMirror(u64 device_addr, u64 size, u64 source_addr) noexcept {
    if (!on) {
        return;
    }
    if (source_addr != 0) {
        Push({EvMirrorSrc, 0, 0, 0, source_addr, size, device_addr});
    }
    // (EDEN_NX2_COH_DIR: a mirror settles nothing: the copy's bytes may be stale)
    PushRange(EvLanding, LandMirror, 0, 0, device_addr, size, true);
    Order();
}

void NoteMappedUpload(u64 device_addr, u64 size, const u8* old_bytes) noexcept {
    if (!on || size == 0) {
        return;
    }
    if (old_bytes == nullptr || phys_pointer == nullptr) {
        PushRange(EvUpload, 0, 0, 0, device_addr, size, false);
        Order();
        return;
    }
    constexpr u64 STEP = 64; // divides the page size: a step lies in one page
    const u64 end = device_addr + size;
    u64 run_begin = device_addr;
    bool run_equal = false;
    for (u64 at = device_addr; at < end;) {
        const u64 stop = (std::min)(end, (at | (STEP - 1)) + 1);
        const u8* const guest = phys_pointer(phys_context, at);
        const bool equal =
            guest != nullptr && std::memcmp(guest, old_bytes + (at - device_addr), stop - at) == 0;
        if (at != device_addr && equal != run_equal) {
            PushRange(EvUpload, run_equal ? 1 : 0, 0, 0, run_begin, at - run_begin, false);
            run_begin = at;
        }
        run_equal = equal;
        at = stop;
    }
    PushRange(EvUpload, run_equal ? 1 : 0, 0, 0, run_begin, end - run_begin, false);
    Order();
}

void NoteCompared(u64 device_addr, u64 size) noexcept {
    if (!on) {
        return;
    }
    PushRange(EvUpload, 1, 0, 0, device_addr, size, false);
    Order();
}

void NoteEmit(u8 view, bool certain, u64 image_handle, u64 device_addr, u64 size,
              u8 kind) noexcept {
    if (!on) {
        return;
    }
    // flags: bit 0 certain, bit 1 an announcement, bit 2 a host store section's publish,
    // from bit 8 the fabric's kind; aux: the guest operation open on the recording thread (0:
    // sent by another thread), or with bit 2 the section
    const bool section = view == 0 && t_section_publish && t_section != 0;
    const u16 flags = static_cast<u16>((certain ? 1 : 0) | (section ? 4 : 0) | (kind << 8));
    const u32 gop = section ? t_section : OnRecorder() ? rec_gop : 0;
    if (image_handle != 0) {
        Push({EvEmit, view, flags, gop, 0, size, image_handle});
    } else {
        // (all of them: guest memory's for the publish check, the GPU views' to be matched
        // against the commands)
        PushRange(EvEmit, view, flags, gop, device_addr, size, false);
    }
    // Not ordered here: an emit is a notify and records nothing. It reaches the oracle with
    // the next drain (before the next draw or dispatch is set up), after the write it tells of.
}

void NoteGuestOp(u8 kind) noexcept {
    if (!on) {
        return;
    }
    if (!OnRecorder()) {
        // (rec_gop belongs to the recording thread: counted, not taken)
        gop_off_recorder.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    rec_clear_slots = 0;
    Push({EvGuestOp, kind, 0, ++rec_gop, 0, 0, 0});
    Order();
}

void NoteGuestBytes(u64 device_addr, u64 size, u64 src_buffer, u64 src_offset) noexcept {
    if (!on) {
        return;
    }
    Push({EvGuestBytes, 1, 0, rec_gop, src_buffer, src_offset, 0});
    PushRange(EvGuestBytes, 0, 0, rec_gop, device_addr, size, false);
    Order();
}

void NoteReportCopy(u64 device_addr, u64 size) noexcept {
    if (!on) {
        return;
    }
    PushRange(EvGuestBytes, 2, 0, OnRecorder() ? rec_gop : 0, device_addr, size, false);
}

void NoteGuestOpEmpty() noexcept {
    if (on) {
        Push({EvGuestEmpty, 0, 0, rec_gop, 0, 0, 0});
    }
}

void NoteGuestClear(u32 slots) noexcept {
    rec_clear_slots = slots;
}

u32 GuestClearOp(u32 slot) noexcept {
    return on && ((rec_clear_slots >> slot) & 1) != 0 ? rec_gop : 0;
}

void NoteAnnounce(u64 device_addr, u64 size) noexcept {
    if (!on) {
        return;
    }
    PushRange(EvEmit, 0, 2, 0, device_addr, size, true);
}

void NoteEmits(std::span<const std::pair<u64, std::size_t>> ranges) noexcept {
    if (!on) {
        return;
    }
    for (const auto& [addr, size] : ranges) {
        // (not certain: a collected store's range is its 64-byte chunks until stores are
        // exact, plan stage 2A)
        PushRange(EvEmit, 0, 0, 0, addr, size, false);
    }
}

void SetRecorder(void (*drain)(void*), void* context) noexcept {
    recorder_context = context;
    recorder_drain = drain;
}

void NoteInvalidate(u64 device_addr, u64 size, u32 which) noexcept {
    if (!on) {
        return;
    }
    if ((which & static_cast<u32>(CacheType::Retire)) != 0) {
        return; // an unmap: noted as a retire where it began (Coh::Retire)
    }
    if (which == static_cast<u32>(CacheType::NoQueryCache)) {
        // A query result written into guest memory (the legacy query cache): new bytes there
        // that the fabric minted when the report was recorded. A store of unproven extent.
        PushRange(EvStore, StoreReport, 0, 0, device_addr, size, false);
    } else if ((which & static_cast<u32>(CacheType::BufferCache)) != 0) {
        PushRange(EvStore, StoreOther, 0, 0, device_addr, size, false);
    } else {
        PushRange(EvLanding, LandMirror, 0, 0, device_addr, size, true);
    }
    Order();
}

void NoteFlush() noexcept {
    if (!on) {
        return;
    }
    t_flush_id = (flush_serial.fetch_add(1, std::memory_order_relaxed) % 0xfffe) + 1;
}

void NoteDirectConflict(u64 device_addr, u64 size, bool at_bind,
                        const std::string& images_json) noexcept {
    if (!on) {
        return;
    }
    try {
        // One line per distinct hit (range and shaders), then every 600th
        static std::mutex mutex;
        static std::unordered_map<u64, u64> hits;
        u64 key = Fnv(Fnv(0xcbf29ce484222325ULL, device_addr), (size << 1) | (at_bind ? 1 : 0));
        std::string shaders;
        for (u32 stage = 0; stage < current_op.shader.size(); ++stage) {
            if (current_op.shader[stage] != 0) {
                key = Fnv(key, current_op.shader[stage]);
                shaders += fmt::format(R"({}[{},"{:016x}"])", shaders.empty() ? "" : ",", stage,
                                       current_op.shader[stage]);
            }
        }
        u64 count;
        {
            std::scoped_lock lock{mutex};
            count = ++hits[key];
        }
        if (count != 1 && count % 600 != 0) {
            return;
        }
        Out(fmt::format(R"({{"t":"dtc","p":{},"n":{},"at":"{}","da":"{:x}","size":{},"sh":[{}],)"
                        R"("imgs":{}}})",
                        Core::g_nx2_present_count.load(std::memory_order_relaxed), count,
                        at_bind ? "bind" : "write", device_addr, size, shaders, images_json));
        if (count == 1) {
            LOG_INFO(Render_Vulkan,
                     "coh census: direct_tex_conflict {} at {:#x}+{:#x}, shaders [{}]: images {}",
                     at_bind ? "bind" : "write", device_addr, size, shaders, images_json);
        }
    } catch (...) {
    }
}

void NoteStorageReach(u64 shader, u32 stage, u32 index, bool written, u32 static_size,
                      u32 written_size, u32 access_size, u32 written_bound,
                      u32 written_bound_reject, u32 read_bound, u32 read_bound_reject) noexcept {
    if (!on) {
        return;
    }
    try {
        // Once per shader, stage and index (a shader is in many pipelines)
        static std::mutex mutex;
        static std::unordered_map<u64, bool> seen;
        {
            std::scoped_lock lock{mutex};
            if (!seen.try_emplace(Fnv(Fnv(shader, stage), index)).second) {
                return;
            }
        }
        Out(fmt::format(R"({{"t":"sinfo","sh":"{:016x}","st":{},"ix":{},"w":{},"static":{},)"
                        R"("wsize":{},"asize":{},"wb":{},"wbr":"{:x}","rb":{},"rbr":"{:x}"}})",
                        shader, stage, index, written ? 1 : 0, static_size, written_size,
                        access_size, written_bound, written_bound_reject, read_bound,
                        read_bound_reject));
    } catch (...) {
    }
}

void WriteLine(const std::string& line) noexcept {
    if (!on) {
        return;
    }
    try {
        Out(line);
        OutFlush();
    } catch (...) {
    }
}

// ---- Recording thread --------------------------------------------------------------------------

void SetCurrentOp(const CurrentOp& op) noexcept {
    current_op = op;
    t_flush_id = 0; // a flush of this thread is over
    if (on && !op.compute) {
        Push({EvDrawInfo, 0,
              static_cast<u16>((op.writes_depth ? 1 : 0) | (op.rasterizes ? 2 : 0) |
                               (op.color_slots << 8)),
              0, 0, 0, 0});
    }
}

std::optional<ProbeRequest> TakeProbe(const CurrentOp& op) noexcept {
    if (probe_waiting.load(std::memory_order_acquire) == 0) {
        return std::nullopt;
    }
    std::scoped_lock lock{probe_mutex};
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    for (auto it = probe_requests.begin(); it != probe_requests.end(); ++it) {
        const bool match = it->shader == 0 || present > it->present + 600 ||
                           std::ranges::find(op.shader, it->shader) != op.shader.end();
        if (!match) {
            continue;
        }
        const ProbeRequest request = *it;
        probe_requests.erase(it);
        probe_waiting.store(static_cast<u32>(probe_requests.size()), std::memory_order_release);
        return request;
    }
    return std::nullopt;
}

bool HasPending() noexcept {
    return has_pending.load(std::memory_order_acquire) ||
           noted_present.load(std::memory_order_relaxed) !=
               Core::g_nx2_present_count.load(std::memory_order_relaxed);
}

std::vector<Event> TakePending() noexcept {
    std::vector<Event> events;
    try {
        std::scoped_lock lock{pending_mutex};
        events.swap(pending);
        has_pending.store(false, std::memory_order_relaxed);
        const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
        if (noted_present.exchange(present, std::memory_order_relaxed) != present) {
            events.push_back({EvPresent, 0, 0, 0, present, 0, 0});
        }
    } catch (...) {
    }
    return events;
}

void WorkerStart() noexcept;

namespace {
/// The first worker entry of a new session starts the oracle over.
void SessionCheck() noexcept {
    if (session_reset.load(std::memory_order_relaxed)) [[unlikely]] {
        WorkerStart();
    }
}
} // Anonymous namespace

void WorkerEnd() noexcept {
    if (!on) {
        return;
    }
    try {
        gop_final = true; // (the candidates still waiting are judged now)
        GopSettle();
        gop_final = false;
        CoverageLine();
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_CENSUS payload layouts={} excluded_bytes={} "
                 "pieces={} padding_only={} mixed={} alloc_fallback={}", payload_stats.layouts,
                 payload_stats.bytes, payload_stats.pieces, payload_stats.pure,
                 payload_stats.mixed, payload_stats.fallback);
        Out(fmt::format(R"({{"t":"end","p":{},"me_pending":{},"xe_pending":{}}})", present_now,
                        me_candidates.size(), xe_candidates.size()));
        OutFlush();
    } catch (...) {
    }
}

void WorkerStart() noexcept {
    if (!on) {
        return;
    }
    session_reset.store(false, std::memory_order_relaxed);
    // A new emulation session in this process: the worker's picture of the last one goes (its
    // buffers and images died with it). Sites keep their ids; the registry and the pending
    // notes are the recording side's and already hold this session's first entries.
    try {
        if (!images.empty() || present_now != 0) {
            Out(R"({"t":"reset"})");
        }
        payload_stats = {};
        PayloadControl();
        cells.clear();
        ++cells_epoch;
        buf_mints.clear();
        images.clear();
        image_by_rid.clear();
        worker_cache.clear();
        worker_cache_epoch = 0;
        pairs.clear();
        present_events.clear();
        counters = {};
        pass.clear();
        pass_meta.clear();
        pass_written = false;
        pass_colors_minted = 0;
        pass_depth_minted = false;
        draw_depth_write = true;
        draw_rasterizes = true;
        draw_capture = {};
        dispatch_capture = {};
        snapshots.clear();
        op_reported.clear();
        me_candidates.clear();
        xe_candidates.clear();
        gop_writes.clear();
        gop_emits.clear();
        gop_staged.clear();
        gop_staged_key = 0;
        gop_staged_offset = 0;
        pending_clears.clear();
        pending_reports.clear();
        report_copies.clear();
        gop_off_recorder.store(0, std::memory_order_relaxed);
        publish_candidates.clear();
        pages_pending.clear();
        section_pages.clear();
        page_clock = 0;
        cov = {};
        gop_cur = 0;
        gop_first = 0;
        capture_seen = false;
        mirror_ctx = {};
        probes_requested = {};
        passes_seen = 0;
        fabric_seen = false;
        present_now = 0;
        {
            std::scoped_lock lock{registry_mutex};
            for (auto& [handle, res] : registry) {
                res->index = 0;
                res->cells_epoch = 0;
                res->touches = false;
            }
        }
    } catch (...) {
    }
}

SiteTable* NewSiteTable() {
    return new SiteTable{}; // never freed: a capture on the worker may outlive its pipeline
}

// ---- Worker thread -----------------------------------------------------------------------------

void WorkerEvents(const std::vector<Event>& events) noexcept {
    SessionCheck();
    try {
        ++event_batches;
        for (const Event& event : events) {
            if (mirror_ctx.live &&
                !(event.kind == EvLanding && event.sub == LandMirror &&
                  event.c >= mirror_ctx.dst &&
                  event.c + event.b <= mirror_ctx.dst + mirror_ctx.size)) {
                mirror_ctx.live = false;
            }
            switch (event.kind) {
            case EvStore:
                Store(event);
                break;
            case EvLanding:
                Landing(event);
                break;
            case EvMirrorSrc:
                mirror_ctx = {event.a, event.c, event.b, MirrorSourceStale(event.a, event.b),
                              true};
                break;
            case EvDrawInfo:
                draw_depth_write = (event.flags & 1) != 0;
                draw_rasterizes = (event.flags & 2) != 0;
                draw_color_slots = static_cast<u8>(event.flags >> 8);
                break;
            case EvGuestOp:
                GopSettle();
                gop_cur = event.aux;
                gop_kind = event.sub;
                break;
            case EvGuestBytes:
                if (event.sub == 2) {
                    // The query cache copies a resolved value into a window (NoteReportCopy)
                    if (report_copies.size() < 1024) {
                        report_copies.emplace_back(event.a, event.a + event.b);
                    }
                } else if (event.sub == 1) {
                    gop_staged_key = event.a; // the source of the ranges that follow
                    gop_staged_offset = event.b;
                } else if (gop_staged.size() < 256) {
                    gop_staged.push_back(
                        {event.a, event.a + event.b, gop_staged_key, gop_staged_offset});
                }
                break;
            case EvGuestEmpty:
                // The operation's draw or dispatch was recorded with a count of zero (known
                // on the CPU): what the oracle took it to write, it does not write
                if (event.aux == gop_cur) {
                    ++cov.empty_ops;
                    std::erase_if(gop_writes, [](const GopWrite& w) { return w.op_cmd; });
                }
                break;
            case EvBufferDead:
                // Its handle may name another buffer from here on (a staging buffer, which
                // the oracle does not know): the copy is gone
                if (const std::shared_ptr<Res> res = Lookup(event.a);
                    res && res->type == 1 && static_cast<u32>(res->rid) == event.aux) {
                    res->gone = true;
                }
                break;
            case EvImageDead: {
                const auto it = image_by_rid.find(event.aux);
                if (it != image_by_rid.end()) {
                    BeginOp();
                    ImageGone(it->second);
                }
                break;
            }
            case EvPresent:
                PresentLine(present_now);
                present_now = event.a;
                break;
            case EvEmit: {
                // The fabric's emit: view (Coh::View) in `sub`, an image by its device range
                // An emit that finds a materialisation into its view and no write (or possible
                // write) of the view since the emit before it: a materialisation minted ("xe")
                fabric_seen = true;
                ++emit_clock;
                BeginOp();
                // (for the check by arrival order a clear's emit is a "maybe": its command
                // can follow it)
                const bool sure = (event.flags & 1) != 0 && (event.flags >> 8) != 8;
                if (event.sub != 0 && (event.flags & 2) == 0 && gop_emits.size() < 65536) {
                    // Through a GPU view: matched with its guest operation's writes
                    gop_emits.push_back({static_cast<u8>(event.sub == 3   ? V_IMG
                                                         : event.sub == 2 ? V_BUF
                                                                          : V_RAM),
                                         (event.flags & 1) != 0, static_cast<u8>(event.flags >> 8),
                                         false, event.aux != 0 ? event.aux : gop_cur, event.c,
                                         event.a, event.a + event.b});
                }
                if (event.sub == 3) {
                    // An image the worker has not seen yet (its first operation's emit can
                    // arrive before any command names it) is seen here: the emit is kept
                    if (const std::shared_ptr<Res> res = Lookup(event.c);
                        res && res->type == 2 && !res->gone) {
                        (void)ImageIndex(res);
                    }
                    for (u32 index = static_cast<u32>(images.size()); index != 0; --index) {
                        Img& img = images[index - 1];
                        if (img.res->handle != event.c || img.res->gone) {
                            continue;
                        }
                        if (img.m_op > img.e_op && img.w_op <= img.e_op) {
                            if (!sure) {
                                if (xe_candidates.size() < 4096) {
                                    xe_candidates.push_back(
                                        {0, 0, V_IMG + index, op_clock, draw_clock});
                                } else {
                                    ++counters.cand_dropped;
                                }
                            } else {
                                bool done = false;
                                ForImageCells(index, [&](u64 begin, Cell& cell, u32 slot) {
                                    if (!done) {
                                        done = true;
                                        Report(begin, cell, slot, slot, ClsXe, img.m_site,
                                               img.m_bridge);
                                    }
                                });
                            }
                        }
                        img.emit_order = emit_clock;
                        img.emit_at = seq;
                        img.e_op = op_clock;
                        break;
                    }
                    break;
                }
                // Guest memory's publish (the publish check): an emit of guest memory, or an
                // inline write or a report into a window (kinds 1 and 6, Coh::KindInline and
                // KindReport: their own bytes, the stores the oracle noted for them). Flag 4: a
                // host store section's own, aux = the section.
                if ((event.flags & 2) == 0 &&
                    (event.sub == 0 ||
                     (event.sub == 1 && ((event.flags >> 8) == 1 || (event.flags >> 8) == 6)))) {
                    SCOPE_EXIT {
                        WatchWorker("publish", event);
                    };
                    PagePublish(event.a, event.a + event.b, (event.flags & 1) != 0,
                                static_cast<u8>(event.flags >> 8),
                                (event.flags & 4) != 0 ? event.aux : 0U);
                }
                const u32 v = event.sub == 2 ? V_BUF : V_RAM;
                if ((event.flags & 2) != 0) {
                    // An announcement (Invalidate, Unprotect): the write is known to the
                    // fabric; no emit to judge
                    ForCells(event.a, event.a + event.b, [&](u64, Cell& cell) {
                        cell.s.emit_order[v] = emit_clock;
                        cell.s.emit_at[v] = seq;
                    });
                    break;
                }
                bool candidate = false;
                ForCells(event.a, event.a + event.b, [&](u64 begin, Cell& cell) {
                    CellState& s = cell.s;
                    if (s.m_op[v] > s.e_op[v] && s.w_op[v] <= s.e_op[v]) {
                        if (sure) {
                            Report(begin, cell, v, v, ClsXe, s.m_site[v], s.m_bridge[v]);
                        } else {
                            s.x_op[v] = op_clock;
                            candidate = true;
                        }
                    }
                    s.emit_order[v] = emit_clock;
                    s.emit_at[v] = seq;
                    s.e_op[v] = op_clock;
                });
                if (candidate) {
                    if (xe_candidates.size() < 4096) {
                        xe_candidates.push_back(
                            {event.a, event.a + event.b, v, op_clock, draw_clock});
                    } else {
                        ++counters.cand_dropped;
                    }
                }
                break;
            }
            case EvUpload: {
                // The buffer copy took guest memory's bytes on the CPU
                ++counters.uploads;
                counters.upload_bytes += event.b;
                BeginOp();
                PagesConsumed(event.a, event.a + event.b, SiteId(MakeSite(KindUpload, 0, 2), 0));
                if (event.sub == 1) {
                    // Compared equal: nothing moved, each view holds what the other holds
                    DropBufMints(event.a, event.a + event.b);
                    ForCells(event.a, event.a + event.b, [&](u64, Cell& cell) {
                        CellState& s = cell.s;
                        ++state_epoch;
                        s.buf_used = true;
                        for (u32 w = 0; w < NV; ++w) {
                            const u64 both = (std::max)(s.have[V_RAM][w], s.have[V_BUF][w]);
                            s.have[V_RAM][w] = both;
                            s.have[V_BUF][w] = both;
                        }
                    });
                    break;
                }
                GslScan(0, event.a, event.a + event.b, event.c, 0);
                DropBufMints(event.a, event.a + event.b); // replaced
                const u32 up = SiteId(MakeSite(KindUpload, 0, 2), 0);
                ForCells(event.a, event.a + event.b, [&](u64 begin, Cell& cell) {
                    SyncCell(begin, cell, V_RAM, V_BUF, cell.s.have[V_RAM], up, BridgeUpload, 0);
                });
                break;
            }
            default:
                break;
            }
        }
        MeSettle();
    } catch (...) {
    }
}

void WorkerPassMeta(const std::vector<PassMeta>& meta, u32 width, u32 height) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        pass_meta = meta;
    } catch (...) {
        pass_meta.clear();
    }
    pass_area_width = width;
    pass_area_height = height;
}

namespace {
/// EDEN_NX2_COH_DIR: attachment `i` of the pass that begins was cleared by its load op (for
/// the comparison of a constant entry: zero in the channels the image's format stores; the
/// oracle's own constant stays the all-zero value). Out of line and noexcept, and given only
/// the attachment's index: WorkerPass keeps the shape its profile has.
[[gnu::noinline]] void NoteLoadClear(size_t i) noexcept {
    // (the attachment the pass just added; whether the clear covers the image is worked out
    // again here, as the pass does. The pass hands over nothing of its own but the index:
    // the address of its attachment, or one more use of a value of its own, changes how it
    // is compiled before it is profiled)
    if (pass.empty()) {
        return;
    }
    const PassAttachment& att = pass.back();
    const bool full = (att.coh & COH_CLEAR_FULL) != 0 &&
                      CoversImage(att.image, att.level, att.layer_begin, att.layer_end, 0, 0,
                                  pass_area_width, pass_area_height);
    const std::array<u32, 4> value =
        i < pass_meta.size() && (att.coh & COH_DEPTH) == 0 ? pass_meta[i].value
                                                           : std::array<u32, 4>{};
    u32 own = 0;
    for (u32 c = 0; c < ColorChannels(images[att.image - 1].res->image.format); ++c) {
        own |= value[c];
    }
    image_clears[att.image] = ImgClear{seq,
                                   0,
                                   0,
                                   pass_area_width,
                                   pass_area_height,
                                   pass_area_width,
                                   pass_area_height,
                                   att.level,
                                   att.layer_begin,
                                   att.layer_end,
                                   false,
                                   full,
                                   (att.coh & COH_DEPTH) == 0 && own == 0,
                                   value};
}
} // Anonymous namespace

void WorkerPass(const Access* attachments, size_t count) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        ++counters.passes;
        ++passes_seen;
        pass.clear();
        pass_written = false;
        pass_colors_minted = 0;
        pass_depth_minted = false;
        ++seq;
        BeginOp();
        for (size_t i = 0; i < count; ++i) {
            const Access& a = attachments[i];
            if (a.type != Access::Image) {
                continue;
            }
            PassAttachment att;
            att.image = ResolveImage(a.key);
            att.code = i < pass_meta.size() && pass_meta[i].code != 0
                           ? pass_meta[i].code
                           : MakeSite(KindAttach, 0, 0xff);
            att.coh = i < pass_meta.size() ? pass_meta[i].coh : u8{0};
            const u32 clear_gop = i < pass_meta.size() ? pass_meta[i].op : 0U;
            att.level = static_cast<u32>(a.begin);
            att.layer_begin = a.layer_begin;
            att.layer_end = a.layer_end;
            pass.push_back(att);
            if (att.image == 0 || (att.coh & COH_CLEARED) == 0) {
                continue;
            }
            // Its load op clears the render area
            ++counters.clears;
            const u32 clear_site = SiteId(MakeSite(KindClear, 0, att.code & 0xff), 0);
            if (clear_gop == 0 && fabric_seen) {
                // Not the guest's: the cache zeroes a new image through its first load op
                // (the image's initialisation, as a clear command of its own would be)
                ++cov.zero_on_load;
                AssumeImage(att.image, BridgeInit);
                continue;
            }
            const bool full = (att.coh & COH_CLEAR_FULL) != 0 &&
                              CoversImage(att.image, att.level, att.layer_begin, att.layer_end, 0,
                                          0, pass_area_width, pass_area_height);
            GopClearRealised(att.image, clear_gop, clear_site);
            gop_suppress = true;
            // EDEN_NX2_COH_DIR (out of line, and before the mint: in this block the pass
            // keeps the shape its profile has; the record does not depend on the mint)
            NoteLoadClear(i);
            MintImage(att.image, clear_site, full, full && (att.coh & COH_CLEAR_ZERO) != 0, 0);
            gop_suppress = false;
        }
        pass_meta.clear();
    } catch (...) {
    }
}

void WorkerPassEnd() noexcept {
    if (!on) {
        return;
    }
    pass.clear();
    pass_written = false;
    pass_colors_minted = 0;
    pass_depth_minted = false;
}

void WorkerDrawCapture(const DepCensus::Capture* capture) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        draw_capture.Take(capture);
    } catch (...) {
        draw_capture.set = false;
    }
}

void WorkerDraw(const Access* accesses, size_t count, size_t captured, size_t indexed,
                size_t vertex) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        ++seq;
        XeSettle();
        ++draw_clock;
        BeginOp();
        if (!std::exchange(draw_capture.set, false)) {
            ++counters.helper_draws;
            PassWrites(false);
            return;
        }
        ++counters.draws;
        capture_seen = true;
        gop_op_cmd = true;
        // The reads see the state before this pass's first write
        Accesses(accesses, count, draw_capture, captured, indexed, vertex, 0);
        PassWrites(true);
        gop_op_cmd = false;
    } catch (...) {
    }
}

void WorkerDispatchCapture(const DepCensus::Capture* capture) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        dispatch_capture.Take(capture);
    } catch (...) {
        dispatch_capture.set = false;
    }
}

void WorkerDispatch(const Access* accesses, size_t count) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        ++seq;
        XeSettle();
        ++draw_clock;
        BeginOp();
        if (!std::exchange(dispatch_capture.set, false)) {
            ++counters.helper_dispatches;
            return;
        }
        ++counters.dispatches;
        capture_seen = true;
        gop_op_cmd = true;
        Accesses(accesses, count, dispatch_capture, (std::min)(count, dispatch_capture.accesses),
                 0, 0, 5);
        gop_op_cmd = false;
    } catch (...) {
    }
}

/// The copy is one the recording thread named as the open operation's write out of a staging
/// buffer (NoteGuestBytes): its source buffer and offset, and its whole destination inside the
/// noted bytes. The note is taken (an upload before it or after it is no such write).
bool TakeStaged(const Access& src, const BufferView& dst_view) {
    if (dst_view.runs.empty()) {
        return false;
    }
    const auto it = std::ranges::find_if(gop_staged, [&](const Staged& staged) {
        return staged.src_key == src.key && staged.src_offset == src.begin &&
               std::ranges::all_of(dst_view.runs, [&](const Seg& run) {
                   return std::ranges::any_of(gop_staged, [&](const Staged& other) {
                       return other.src_key == staged.src_key &&
                              other.src_offset == staged.src_offset && run.phys >= other.begin &&
                              run.phys + run.size <= other.end;
                   });
               });
    });
    if (it == gop_staged.end()) {
        return false;
    }
    const u64 key = it->src_key;
    const u64 offset = it->src_offset;
    std::erase_if(gop_staged, [&](const Staged& staged) {
        return staged.src_key == key && staged.src_offset == offset;
    });
    ++cov.staged_taken;
    return true;
}

void WorkerCopy(const Access* pair, u8 kind) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    const Access& src = pair[0];
    const Access& dst = pair[1];
    try {
        ++counters.copies;
        ++seq;
        BeginOp();
        const u32 site = SiteId(MakeSite(kind, 0, 0), 0);
        const u32 src_image = src.type == Access::Image ? ResolveImage(src.key) : 0;
        const u32 dst_image = dst.type == Access::Image ? ResolveImage(dst.key) : 0;
        if (src_image != 0 && src_image == dst_image && src.key != dst.key) {
            // Between an image's own two host images (ImageAlias): the resolution scale's blit,
            // no guest operation
            return;
        }
        BufferView src_view;
        BufferView dst_view;
        if (src.type == Access::Buffer) {
            ResolveBuffer(src, src_view, src.end);
        }
        if (dst.type == Access::Buffer) {
            ResolveBuffer(dst, dst_view, dst.end);
        }
        const bool src_guest = src_image != 0 || src_view.view != NV;
        const bool dst_guest = dst_image != 0 || dst_view.view != NV;
        if (!src_guest && !dst_guest) {
            return;
        }
        if (src_view.view == V_RAM) {
            // A copy out of a window reads guest memory (the publish check). Into an image the
            // hook knows no format: the read runs to the window's end, an unproven extent.
            for (const Seg& run : src_view.runs) {
                PagesConsumed(run.phys, run.phys + run.size, site, dst.type != Access::Image);
            }
        }
        if (dst.type == Access::Buffer && src.type == Access::Buffer) {
            if (!src_guest) {
                // From a staging buffer: an upload of guest memory, or new bytes for a window
                if (dst_view.view == V_RAM) {
                    if (dst_view.any_cell) {
                        MintBuffer(dst_view, SiteId(MakeSite(KindInline, 0, 0), 0), true, false, 0);
                    } else {
                        GopWroteRuns(dst_view, SiteId(MakeSite(KindInline, 0, 0), 0));
                    }
                    return;
                }
                // ... or the guest's own bytes, when the recording thread said so (the
                // indirect dimensions copy out of a snapshot: that buffer and offset, the whole
                // destination inside the noted bytes; taken once)
                if (TakeStaged(src, dst_view)) {
                    const u32 snapshot = SiteId(MakeSite(KindInline, 0, 1), 0);
                    if (dst_view.any_cell) {
                        LinksOf(dst_view, snapshot, false, true);
                    }
                    MintBuffer(dst_view, snapshot, true, false, 0);
                    return;
                }
                ++counters.uploads;
                const u32 up = SiteId(MakeSite(KindUpload, 0, 0), 0);
                for (const Seg& run : dst_view.runs) {
                    counters.upload_bytes += run.size;
                    PagesConsumed(run.phys, run.phys + run.size, up);
                    GslScan(0, run.phys, run.phys + run.size, run.off, 1);
                    DropBufMints(run.phys, run.phys + run.size); // replaced
                    ForCells(run.phys, run.phys + run.size, [&](u64 begin, Cell& cell) {
                        SyncCell(begin, cell, V_RAM, V_BUF, cell.s.have[V_RAM], up, BridgeUpload, 0);
                    });
                }
                return;
            }
            if (!dst_guest) {
                // Into a staging buffer: a download (landed later), or a read of guest memory
                if (src_view.view == V_BUF) {
                    for (const Seg& run : src_view.runs) {
                        TakeSnapshot(V_BUF, 0, run.phys, run.phys + run.size);
                    }
                } else if (src_view.any_cell) {
                    ReadBuffer(src_view, site, true);
                }
                return;
            }
            // Both guest memory views. The same bytes: the destination takes the source's state
            // (or the same device range through two buffer copies, whose backing can differ
            // when the range was mapped anew in between: the copy moves to its successor)
            const bool same = (!src_view.runs.empty() && !dst_view.runs.empty() &&
                               src_view.runs.front().phys == dst_view.runs.front().phys) ||
                              (src_view.view == V_BUF && dst_view.view == V_BUF &&
                               src_view.device_addr == dst_view.device_addr);
            if (same) {
                if (src_view.view == dst_view.view) {
                    return; // a buffer moving to its successor
                }
                for (const Seg& run : dst_view.runs) {
                    if (dst_view.view == V_RAM) {
                        DropBufMints(run.phys, run.phys + run.size);
                    }
                    ForCells(run.phys, run.phys + run.size, [&](u64 begin, Cell& cell) {
                        SyncCell(begin, cell, src_view.view, dst_view.view,
                                 cell.s.have[src_view.view], site, BridgeCopy, 0);
                    });
                }
                return;
            }
            // A guest copy between two ranges
            if (static u32 lines = 0; fabric_seen && lines < 40) {
                // (diagnostic: what the oracle takes for a guest copy into a buffer range)
                ++lines;
                Out(fmt::format(R"({{"t":"bcopy","op":{},"ok":{},"sv":{},"sda":"{:x}","sph":"{:x}",)"
                                R"("dv":{},"dda":"{:x}","dph":"{:x}","n":{},"sg":{},"p":{}}})",
                                gop_cur, gop_kind, src_view.view, src_view.device_addr,
                                src_view.runs.empty() ? 0 : src_view.runs.front().phys,
                                dst_view.view, dst_view.device_addr,
                                dst_view.runs.empty() ? 0 : dst_view.runs.front().phys,
                                dst_view.runs.empty() ? 0 : dst_view.runs.front().size,
                                src_guest ? 1 : 0, present_now));
            }
            if (src_view.any_cell) {
                LinksOf(src_view, site, false, false);
                ReadBuffer(src_view, site, true);
            }
            if (dst_view.any_cell) {
                LinksOf(dst_view, site, false, true);
            }
            if (dst_view.any_cell || dst_view.view == V_BUF) {
                MintBuffer(dst_view, site, true, false, 0);
            } else {
                GopWroteRuns(dst_view, site);
            }
            return;
        }
        if (dst.type == Access::Image) {
            if (dst_image == 0) {
                // An untracked image: only the source's read counts
                if (src.type == Access::Buffer && src_view.any_cell) {
                    ReadBuffer(src_view, site, true);
                } else if (src_image != 0) {
                    ReadImage(src_image, site);
                }
                return;
            }
            if (src.type == Access::Buffer && !src_guest) {
                // Staging to image: an upload of guest memory
                ++counters.uploads;
                counters.upload_bytes += images[dst_image - 1].res->size;
                const u32 up = SiteId(MakeSite(KindUpload, 0, 1), 0);
                for (const Seg& seg : images[dst_image - 1].res->segs) {
                    PagesConsumed(seg.phys, seg.phys + seg.size, up);
                }
                ForImageCells(dst_image, [&](u64 begin, Cell& cell, u32 slot) {
                    SyncCell(begin, cell, V_RAM, slot, cell.s.have[V_RAM], up, BridgeUpload, 0);
                });
                return;
            }
            if (src.type == Access::Buffer) {
                // A guest buffer into the image: its own bytes (an upload from the copy), or a
                // guest copy
                const Res& image = *images[dst_image - 1].res;
                bool inside = !src_view.runs.empty();
                for (const Seg& run : src_view.runs) {
                    inside &= std::ranges::any_of(image.segs, [&](const Seg& seg) {
                        return run.phys >= seg.phys && run.phys < seg.phys + seg.size;
                    });
                }
                if (inside) {
                    ForImageCells(dst_image, [&](u64 begin, Cell& cell, u32 slot) {
                        SyncCell(begin, cell, src_view.view, slot, cell.s.have[src_view.view], site,
                                 BridgeCopy, 0);
                    });
                    return;
                }
                if (src_view.any_cell) {
                    LinksOf(src_view, site, false, false);
                    ReadBuffer(src_view, site, true);
                }
                if (static u32 lines = 0; fabric_seen && lines < 24) {
                    // (diagnostic: what the oracle takes for a guest copy into an image)
                    ++lines;
                    std::string runs;
                    for (const Seg& run : src_view.runs) {
                        runs += fmt::format(R"({}["{:x}",{}])", runs.empty() ? "" : ",", run.phys,
                                            run.size);
                    }
                    std::string segs;
                    for (const Seg& seg : image.segs) {
                        segs += fmt::format(R"({}["{:x}",{}])", segs.empty() ? "" : ",", seg.phys,
                                            seg.size);
                    }
                    Out(fmt::format(R"({{"t":"gcopy","i":{},"op":{},"sv":{},"sda":"{:x}",)"
                                    R"("runs":[{}],"segs":[{}],"p":{}}})",
                                    dst_image, gop_cur, src_view.view, src_view.device_addr, runs,
                                    segs, present_now));
                }
                MintImage(dst_image, site, false, false, 0);
                return;
            }
            if (src_image == 0) {
                // From an image the oracle does not track (a helper's intermediate)
                GopWrote(V_IMG, dst_image, 0, 0, site, false);
                AssumeImage(dst_image, BridgeHelper);
                return;
            }
            // Image to image: over the same bytes the destination takes the source's state
            const Res& a = *images[src_image - 1].res;
            const Res& b = *images[dst_image - 1].res;
            const bool overlap = std::ranges::any_of(a.segs, [&](const Seg& x) {
                return std::ranges::any_of(b.segs, [&](const Seg& y) {
                    return x.phys < y.phys + y.size && y.phys < x.phys + x.size;
                });
            });
            // (not a copy within one image: its cells have one slot for both ends, which
            // SyncCell skips; it is a read and a write of that image, below)
            if (src_image != dst_image && overlap) {
                ForImageCells(dst_image, [&](u64 begin, Cell& cell, u32 slot) {
                    const u32 from = SlotOf(cell.s, src_image);
                    if (from != NV) {
                        SyncCell(begin, cell, from, slot, cell.s.have[from], site, BridgeCopy, 0);
                    }
                });
                return;
            }
            ReadImage(src_image, site);
            MintImage(dst_image, site, false, false, 0);
            return;
        }
        // Image to buffer. The hook knows no format, so the destination's range runs from the
        // offset to the buffer's (or window's) end: an upper bound of what is written
        const auto mint_dst = [&] {
            // (a window's access has WHOLE rebased to its end already: every one is bounded)
            gop_bounded = 2;
            if (dst_view.any_cell || dst_view.view == V_BUF) {
                MintBuffer(dst_view, site, true, false, 0);
            } else {
                GopWroteRuns(dst_view, site); // (outside the cells: a window slice the guest reads)
            }
            gop_bounded = 0;
        };
        if (src_image == 0) {
            mint_dst();
            return;
        }
        if (!dst_guest) {
            for (const Seg& seg : images[src_image - 1].res->segs) {
                TakeSnapshot(V_IMG, src_image, seg.phys, seg.phys + seg.size);
            }
            return;
        }
        const Res& image = *images[src_image - 1].res;
        bool inside = !dst_view.runs.empty();
        for (const Seg& run : dst_view.runs) {
            inside &= std::ranges::any_of(image.segs, [&](const Seg& seg) {
                return run.phys >= seg.phys && run.phys < seg.phys + seg.size;
            });
        }
        if (inside) {
            // The image's bytes into the copy or window over them
            for (const Seg& run : dst_view.runs) {
                if (dst_view.view == V_RAM) {
                    DropBufMints(run.phys, run.phys + run.size);
                }
                ForCells(run.phys, run.phys + run.size, [&](u64 begin, Cell& cell) {
                    const u32 from = SlotOf(cell.s, src_image);
                    if (from != NV) {
                        SyncCell(begin, cell, from, dst_view.view, cell.s.have[from], site,
                                 BridgeCopy, 0);
                    }
                });
            }
            return;
        }
        ReadImage(src_image, site);
        if (dst_view.any_cell) {
            LinksOf(dst_view, site, false, true);
        }
        mint_dst();
    } catch (...) {
    }
}

void WorkerFill(const Access* fill, u32 data) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    const Access& dst = *fill;
    try {
        ++counters.fills;
        ++seq;
        BeginOp();
        BufferView view;
        ResolveBuffer(dst, view, dst.end);
        if (view.view == NV || !(view.any_cell || view.view == V_BUF)) {
            if (view.view != NV) {
                GopWroteRuns(view, SiteId(MakeSite(KindFill, 0, 0), 0)); // (outside the cells)
            }
            return;
        }
        if (view.view == V_BUF) {
            // The buffer cache clears a new buffer whole before anything uses it: no guest write
            const std::shared_ptr<Res> res = Lookup(dst.key);
            if (res && res->ops == 1 && dst.begin == 0 && dst.end >= res->size && data == 0) {
                ++counters.init_fills;
                return;
            }
        }
        const u32 site = SiteId(MakeSite(KindFill, 0, 0), 0);
        if (view.any_cell) {
            LinksOf(view, site, false, true);
        }
        MintBuffer(view, site, true, true, data);
    } catch (...) {
    }
}

void WorkerClearImage(const Access* clear, bool zero) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    const Access& dst = *clear;
    try {
        ++counters.clears;
        ++seq;
        BeginOp();
        const u32 image = ResolveImage(dst.key);
        if (image == 0) {
            return;
        }
        // The texture cache's own initialisation of an image it does not upload
        (void)zero;
        AssumeImage(image, BridgeInit);
    } catch (...) {
    }
}

void WorkerWitnessRow(u32 id, const u32* words, size_t count) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        using CohDir::Witness;
        namespace Row = Shader::CohWitness;
        CohDir::NoteWitness(Witness::Rows);
        // (a draw's row has the bindings of five stages, a dispatch's its own)
        const u32 header = count >= Row::GWORDS ? Row::GBINDINGS : Row::BINDINGS;
        // The routed accesses' envelopes of the binding whose block starts at `base` (loads,
        // then stores and atomics): is there one, and does one meet [lo, hi)?
        const auto enveloped = [&](u32 base) {
            return words[base + Row::ROUTED_READ + 1] != 0 ||
                   words[base + Row::ROUTED_WRITE + 1] != 0;
        };
        const auto meets = [&](u32 base, u64 lo, u64 hi) {
            for (const u32 first : {Row::ROUTED_READ, Row::ROUTED_WRITE}) {
                const u32 end = words[base + first + 1];
                const u32 start = ~words[base + first];
                if (end != 0 && start < hi && lo < end) {
                    return true;
                }
            }
            return false;
        };
        if (count >= Row::WORDS) {
            bool any = false;
            for (u32 binding = 0; binding < header && !any; ++binding) {
                any = enveloped(Row::RowBase(header, binding));
            }
            if (any) {
                CohDir::NoteWitness(Witness::RoutedRows);
            }
        }
        // The control interval of each binding that has one (the image its base lies in):
        // did the operation's marks reach the row?
        if (count >= Row::WORDS) {
            for (u32 binding = 0; binding < header; ++binding) {
                const u32 base = Row::RowBase(header, binding);
                if (words[base + Row::SLOTS + Row::K] <= words[base + Row::K]) {
                    continue; // (no control)
                }
                const u32 marks = words[base + 2 * Row::SLOTS] | words[base + 2 * Row::SLOTS + 1];
                // (a routed access marks no interval: its envelope over the control counts)
                const bool routed = meets(base, words[base + Row::K],
                                          words[base + Row::SLOTS + Row::K]);
                const u32 hits = (marks & (1U << Row::K)) | (routed ? 1U : 0U);
                const bool used = (marks & Row::USED) != 0 || enveloped(base);
                CohDir::NoteWitness(hits != 0 ? Witness::ControlHit
                                    : used    ? Witness::ControlMissed
                                              : Witness::ControlIdle);
                if (hits == 0 && used && witness_lines < 200) {
                    ++witness_lines;
                    Out(fmt::format(
                        R"({{"t":"witness","r":"control_missed","binding":{},"lo":{},"hi":{},)"
                        R"("read":{},"written":{},"row":{}}})",
                        binding, words[base + Row::K], words[base + Row::SLOTS + Row::K],
                        words[base + 2 * Row::SLOTS], words[base + 2 * Row::SLOTS + 1], id));
                }
            }
        }
        const auto it = witness_parked.find(id);
        if (it == witness_parked.end()) {
            return; // (no cell of the operation was parked)
        }
        for (const Parked& cell : it->second) {
            const u32 base = Row::RowBase(header, cell.binding);
            Witness outcome = Witness::Unobserved;
            u32 read = 0;
            u32 written = 0;
            if (base + Row::STRIDE <= count) {
                read = words[base + 2 * Row::SLOTS] & cell.mask;
                written = words[base + 2 * Row::SLOTS + 1] & cell.mask;
                // (a hit in the hull's slot names none of its candidates)
                const u32 exact = cell.hull ? ~(1U << (Row::K - 1)) : ~0U;
                outcome = (written & exact) != 0 ? Witness::WriteUnder
                          : (read & exact) != 0  ? (cell.stale ? Witness::ReadUnder
                                                                : Witness::ReadOk)
                          : (read | written) != 0 ? Witness::Overflow
                                                  : Witness::Clear;
                if (outcome == Witness::Clear) {
                    // No marked interval. A routed access marks none: its binding's envelope
                    // over one of the cell's candidates leaves the cell unresolved
                    for (u32 i = 0; i < Row::K; ++i) {
                        if (((cell.mask >> i) & 1) != 0 &&
                            meets(base, words[base + i], words[base + Row::SLOTS + i])) {
                            outcome = Witness::RoutedMaybe;
                        }
                    }
                }
                if (outcome == Witness::Clear &&
                    ((words[base + 2 * Row::SLOTS] | words[base + 2 * Row::SLOTS + 1]) &
                     Row::USED) == 0 &&
                    !enveloped(base)) {
                    CohDir::NoteWitness(Witness::ClearIdle); // (the binding was not accessed)
                }
            }
            CohDir::NoteWitness(outcome);
            if (cell.skipped) {
                CohDir::NoteWitness(outcome == Witness::Clear ? Witness::SkippedClear
                                    : outcome == Witness::ReadOk || outcome == Witness::ReadUnder ||
                                              outcome == Witness::WriteUnder
                                        ? Witness::SkippedHit
                                        : Witness::SkippedNoVerdict);
            }
            if ((outcome == Witness::ReadUnder || outcome == Witness::WriteUnder ||
                 outcome == Witness::Overflow || outcome == Witness::RoutedMaybe) &&
                witness_lines < 200) {
                ++witness_lines;
                Out(fmt::format(
                    R"({{"t":"witness","r":"{}","ph":"{:x}","da":"{:x}","binding":{},"mask":{},)"
                    R"("read":{},"written":{},"stale":{},"wr":{},"site":{},"op":{},"row":{}}})",
                    outcome == Witness::ReadUnder     ? "read_under"
                    : outcome == Witness::WriteUnder  ? "write_under"
                    : outcome == Witness::RoutedMaybe ? "routed_maybe"
                                                      : "overflow",
                    cell.begin, cell.device, cell.binding, cell.mask, read, written,
                    cell.stale ? 1 : 0, cell.write ? 1 : 0, cell.site, cell.op, id));
            }
        }
        witness_parked_cells -= (std::min)(witness_parked_cells, it->second.size());
        witness_parked.erase(it);
    } catch (...) {
    }
}

void WorkerClearAttachment(u32 index, s32 x, s32 y, u32 width, u32 height, u32 base_layer,
                           u32 layers, bool zero, const std::array<u32, 4>& value,
                           bool certain) noexcept {
    SessionCheck();
    if (!on) {
        return;
    }
    try {
        ++counters.clears;
        ++seq;
        BeginOp();
        for (const PassAttachment& att : pass) {
            const bool depth = (att.coh & COH_DEPTH) != 0;
            if (att.image == 0 || (index == ~0U ? !depth : depth || (att.code & 0xff) != index)) {
                continue;
            }
            const bool full = CoversImage(att.image, att.level, att.layer_begin + base_layer,
                                          att.layer_begin + base_layer + layers, x, y, width,
                                          height);
            MintImage(att.image, SiteId(MakeSite(KindClear, 0, att.code & 0xff), 0), full,
                      full && zero, 0);
            // (for the comparison of a constant entry, as a load op's clear: zero in the
            // channels the image's format stores; a predicated one is no known constant)
            u32 own = 0;
            for (u32 c = 0; c < ColorChannels(images[att.image - 1].res->image.format); ++c) {
                own |= value[c];
            }
            image_clears[att.image] = ImgClear{seq,
                                           x,
                                           y,
                                           width,
                                           height,
                                           pass_area_width,
                                           pass_area_height,
                                           att.level,
                                           att.layer_begin + base_layer,
                                           att.layer_begin + base_layer + layers,
                                           true,
                                           full,
                                           !depth && certain && own == 0,
                                           value};
        }
    } catch (...) {
    }
}

} // namespace VideoCommon::CohCensus
