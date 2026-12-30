// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"

// EDEN_NX2_COH_CENSUS=<file> (diagnostic, off when unset; coherence plan Stage 0, 2026-12-14): the
// coherence oracle. It follows which view of guest memory holds the newest bytes of every range
// an image covers, and writes what it sees to <file> as JSON lines.
//
// The views: guest memory (CPU stores and direct windows, which are the same bytes), the buffer
// cache's copies, and each host image. The oracle keeps, per range of guest memory under an
// image, the last guest write through each view and how much of the other views' writes each
// view holds. It shares no code with the caches' own invalidation and fan-out. Its inputs:
// - the executed command stream on the scheduler's worker thread, as EDEN_NX2_DEP_VERIFY
//   captures it (nx2_dep_edges.cpp: render passes with their attachments, draws and dispatches
//   with every descriptor's exact range, copies, fills, clears, blits), mapped from VkBuffer and
//   VkImage back to guest memory. The variable turns that capture on;
// - guest CPU stores, noted before the caches filter them (RasterizerVulkan);
// - resource deaths. (Since the book decides it hears of no write-back landing any more: a landing never emits.)
// The last three reach the worker in recording order (Scheduler::CohDrain), so one stream
// orders everything.
//
// A guest write through one view ("mint") leaves the other views stale on that range. A copy
// between two views of the same bytes (upload, download, alias copy, mirrored fill) carries
// the source's state to the destination and mints nothing. The oracle reports, per pair of an
// image and the other party (a shader binding, a copy, the CPU):
//   sr  a read through a view that lacks a newer write of the other one (stale-read candidate)
//   sw  a partial write through such a view
//   br  a read after a cross-view write that an existing bridge made coherent
//   ob  a stale state ended by a full overwrite before any use
//   ux  an access of unproven extent over bytes it would read stale
//   ss  a copy whose source was stale
//   wb  a write-back over newer bytes; fi: the same within one CPU-read flush (order inversion)
//   ev  the last holder of a write was deleted
//   me  with EDEN_NX2_COH: a write the fabric did not emit (the oracle's newest writer of a
//       range wrote after another view's last emit, and the fabric's last emit for it is older
//       than that one)
//       (an announced CPU store counts: the fabric's Invalidate and Unprotect signals)
//   xe  with EDEN_NX2_COH: an extra emit. It reached the oracle after a materialisation into
//       its view (named by "br": upload, download, copy, or const for an equal constant given
//       to a stale view) with no write or possible write of the view since the view's emit
//       before: a materialisation minted, or the emit's range is wider than what was written
// Events between two images over the same bytes have direction "x" (the texture cache's alias
// handling), apart from the image/buffer ones ("i": the image side acted, "b": the buffer
// side).
// A storage binding of guessed size without a provable reach has no known extent. Over an
// image its base lies in it is taken to reach the image's bytes (sr, sw as above); over other
// images, which only its guessed bound reaches, it is listed as ux. Each count comes with
// "pu": how many of them found the acting view holding no write newer than the one it lacks
// (its bytes then differ from the other view's only if it is stale; the rest are contested:
// it also holds newer writes, its own or CPU stores it took over, e.g. reused memory under an
// image that is still registered), and "un": how many rest on a guess (the access's extent is
// unproven with its base in the image, or the newer write is of unproven extent or a CPU read
// fault's invalidation, which is taken as a store because guest memory is untrapped after it).
//
// Matching by guest operation (EDEN_NX2_COH; "gop" lines and the "cov" line at the end). The
// recording thread numbers its guest operations (draw, dispatch, clear: NoteGuestOp). Every
// emit through a GPU view (image, buffer copy, direct window) carries the number of the
// operation open when it was sent; every guest write the oracle sees in the command stream
// between two operation notes belongs to the first. When the next note comes all of both are
// there, whatever order they arrived in:
//   ome  a write of proven extent with no emit of its operation for that view (image by
//        handle, ranges by overlap)
//   omp  a write of a buffer or window range that its operation's emits cover only in part
//        (more than 64 bytes of it uncovered: a written binding's end is known to 64 bytes).
//        Not for a binding whose shader computes the bound of its writes: the oracle knows
//        only the binding's range, an upper bound there (counted: omp_bounded)
//   oxe  an emit sent as certain with no write of its operation
//   mp   a missing publish: guest memory was consumed (uploaded into a buffer copy or an
//        image, or read through a direct window) where a CPU store was pending, and it was
//        still pending 8 guest operations later without having been clear in between. The
//        fabric's announcement of a store (Invalidate, Unprotect) makes it pending, it does
//        not cover it. A host store (StoreHost) is covered by its own exact publish, or by a
//        publish of unproven extent over it (the gather, a batch, an epoch's close); any
//        other noted store by any publish over it. A store that did not happen (a failed
//        exclusive store, a refused reservation, a mark without a store) is taken back
//        (StoreVoid). A store fault's note takes its whole page, whose other bytes the guest
//        can store unheard once it is open; for a page that stayed closed it is no store
//        (NoteStillClosed). A page closed meanwhile is judged when its close, and the publish
//        before it, has come through the notes (NoteEpoch). Only under images: the oracle
//        keeps no state for other memory (a query report's or a batch's dropped publish there
//        is not seen).
// An emit that is not certain and finds no write is counted as possible; a write of unproven
// extent without an emit as unproven (a helper pass, or a binding of guessed size: the limit
// of the check, a dropped emit of that kind is not told apart from a write the fabric rightly
// leaves out). In a clear operation an emit over a constant buffer fill is extra (the clear
// alias fill is a materialisation). A clear's emit is sent when the guest's clear is
// accepted; a deferred one is recorded later as its pass's load op, which names the accepting
// operation (PassMeta::op): the emit waits for it (never recorded: "unrealised", when the
// image dies or a later clear replaces it). A load-op clear without an operation is the
// cache's own zeroing of a new image (not a guest write: "zol").
// "cov": the denominators (operations, writes and emits by kind with how many matched).
//
// GPU state lost ("gsl" lines; "gsl" in the present line: count and bytes of "up" by a compared
// CPU copy, "up" by a staging copy, "inv", and "up" over pages a CPU read fault unprotected
// since the GPU write, where the CPU may have stored unseen):
// bytes the GPU wrote through a buffer cache copy that were not written back to guest memory
// and are then replaced by an upload from guest memory ("up": lost for certain, as far as the
// oracle sees), or claimed by a CPU store that is not an exact write ("inv": the next upload
// replaces them; lost unless the guest stored exactly those bytes). An upload on the CPU is
// compared with the bytes it replaces first: equal bytes are not counted. An upload through a
// staging buffer is not compared, and a written binding counts as written over its whole
// range unless the shader's writes have a constant bound: "up" is then not proven lost.
// "ret" in the present line: device unmaps (a retire: nothing is written) and the bytes under
// them that a GPU view held newer than guest memory (dropped with the mapping).
// "ms" lines: a DMA copy's CPU mirror whose source copy held bytes its guest memory lacked
// (the destination's guest memory is then not taken as current).
//
// Known gaps (the oracle does not see these writes of guest memory):
// - MemoryManager::WriteBlockUnsafe callers that tell no cache, and query results written into
//   guest memory (QueryCacheBase: a memcpy under a DeviceWriteScope);
// - a DMA clear's or direct DMA clear's guest memory fill when no InvalidateRegion follows;
// - CPU stores into pages that are not trapped (after a CPU read fault's invalidation: taken as
//   one store of unproven extent at that moment);
// - a buffer's first whole zero fill is taken as the cache's own initialisation (counted:
//   "ifill"), which could hide a guest fill of a buffer the cache cleared on the CPU;
// - a landing is tied to its CPU-read flush by a per-thread id that only the recording thread
//   resets (landings outside FlushRegion happen there);
// - the content probe runs before its reader's own preparation ("at":"pre"): what the reader's
//   uploads and repairs do afterwards is not in it;
// - a query report is noted as a store into guest memory when it is recorded, whatever its
//   route (its value may go into a direct window on the GPU timeline, or land later);
// - between two sessions in one process the device memory walk of the last one stays set
//   until the next renderer binds its own (nothing translates in between); the per-process
//   line budgets and the "sinfo" lines are not started over;
// - the colour clear hook classifies the clear value (all zero or not) also when only the
//   dependency census is on.
// A pair's id is made of the image's shape and the low 20 bits of its GPU address and of the
// other party (a site's kind, stage, index and shader): the same in every run of a title. Two
// images of one shape whose addresses differ by whole megabytes share it; "i" and "pt" tell
// them apart within a file.
// An "img" line gives the image's GPU address ("va"), device address ("da") and the offset of
// its first byte in the DRAM backing ("ph"): two device addresses can map the same backing.
// Lines: "hdr", "img" (an image, once), "site" (a binding site, once), "sinfo" (a shader's
// storage buffer descriptor: what its analysis knows of its reach), "link" (an image and a
// buffer-side site over the same bytes, once), "p" (per present: counters and the pairs with
// events), "probe" (content comparison at a reader), "dtc" (direct_tex_conflict hits by pair),
// "gsl" and "ms" (below).
// tools/nx2/coh_census.py summarises a file.
//
// EDEN_NX2_COH_PROBE=<n> (default 3; 0 off): the first n events of a pair with a stale or
// unknown class request a content probe. The recording thread then waits for the GPU at the
// next use of that reader, reads the image, the buffer copy and guest memory and compares them
// in the image's layout (two images of one shape: their host bytes). It drains the GPU:
// functional runs only.
// EDEN_NX2_COH_PROBE_DA=<hex device address>: only pairs whose image starts in that 4 KiB page
// are probed (a title's device addresses repeat from boot to boot; its GPU addresses may not).
namespace VideoCommon::DepCensus {
struct Access;
struct Capture;
} // namespace VideoCommon::DepCensus

namespace VideoCommon::CohCensus {

#ifdef NX2_COH_DIAG
#define COH_SINK [[gnu::noinline]]
#define COH_END ;
#define COH_RESULT ;
inline const bool on = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_CENSUS");
    const bool set = value != nullptr && value[0] != '\0';
    if (set) {
        // The oracle reads the exact census capture, which EDEN_NX2_DEP_VERIFY runs (read at
        // its first use, long after this)
        setenv("EDEN_NX2_DEP_VERIFY", "1", 1);
    }
    return set;
}();

#else
inline constexpr bool on = false;
#define COH_SINK inline
#define COH_END {}
#define COH_RESULT { return {}; }
#endif

/// What a site is: the binding kinds of a draw or dispatch, or the kind of another operation.
enum SiteKind : u8 {
    KindNone = 0,
    KindUbo = 1,
    KindSsbo = 2,
    KindTexBuf = 3,
    KindImgBuf = 4,
    KindTex = 5,
    KindImg = 6,
    KindVertex = 7,
    KindIndex = 8,
    KindIndirect = 9,
    KindAttach = 10,
    KindCopy = 11,
    KindFill = 12,
    KindClear = 13,
    KindUpload = 14,
    KindDownload = 15,
    KindCpu = 16,
    KindHelper = 17,
    KindInline = 18,
    KindBlit = 19,
};

/// A site code: kind, shader stage (5: compute) and index.
[[nodiscard]] constexpr u16 MakeSite(u8 kind, u32 stage, u32 index) noexcept {
    return static_cast<u16>((kind << 11) | ((stage & 7) << 8) | (index & 0xff));
}
/// A pass attachment for the oracle: its site (KindAttach, index: the colour slot, 8 depth)
/// and what its load op does (COH_*).
struct PassMeta {
    u16 code{};
    u8 coh{};
    /// Its load op clears it: the guest operation that accepted the clear (NoteGuestOp's
    /// number), 0 when the clear is not the guest's (the cache zeroes a new image on load)
    u32 op{};
    /// A colour attachment's clear value as the pass takes it (raw words, RGBA)
    std::array<u32, 4> value{};
};

/// A pipeline's descriptors in the order its Configure notes them, and its shaders. Tables
/// are never freed (a capture on the worker may outlive its pipeline).
struct SiteTable {
    std::array<u64, 6> shader{};
    std::vector<u16> sites;
    /// Per site: a written storage buffer's bytes past its pointer that the shader's writes
    /// reach, when all are at constant offsets (StorageBufferDescriptor::written_size), else 0
    std::vector<u32> written;
    /// Per site: the shader has a program for the bound of its writes at computed offsets
    /// (StorageBufferDescriptor::written_bound): the binding's range is then an upper bound
    /// of what it writes
    std::vector<u8> bound;
};

/// A storage buffer descriptor's reach as the shader's analysis knows it ("sinfo" line, once
/// per shader, stage and index): bytes reached at constant offsets by any access
/// (static_size), by writes (written_size) and by every access when all are at constant
/// offsets (access_size); the lengths of the bound programs for computed offsets (written,
/// read) and why one is missing (WRITE_BOUND_REJECT_*; shader_info.h).
COH_SINK void NoteStorageReach(u64 shader, u32 stage, u32 index, bool written, u32 static_size,
                      u32 written_size, u32 access_size, u32 written_bound,
                      u32 written_bound_reject, u32 read_bound, u32 read_bound_reject) noexcept COH_END

/// Appends one stage's sites in note order: uniform, storage, texture and image buffers,
/// textures, images (BufferCache::BindHostStageBuffers, then the image descriptors).
template <typename Info>
void AppendStageSites(SiteTable& table, const Info& info, u32 stage) {
    u32 storage_index = 0;
    for (const auto& desc : info.storage_buffers_descriptors) {
        NoteStorageReach(table.shader[stage], stage, storage_index, desc.is_written,
                         desc.static_size, desc.written_size, desc.access_size,
                         static_cast<u32>(desc.written_bound.size()), desc.written_bound_reject,
                         static_cast<u32>(desc.read_bound.size()), desc.read_bound_reject);
        storage_index += desc.count;
    }
    const auto add = [&](const auto& descriptors, u8 kind, bool own_index) {
        u32 running = 0;
        for (const auto& desc : descriptors) {
            for (u32 i = 0; i < desc.count; ++i) {
                u32 index = running++;
                if constexpr (requires { desc.index; }) {
                    if (own_index) {
                        index = desc.index + i;
                    }
                }
                table.sites.push_back(MakeSite(kind, stage, index));
                u32 written = 0;
                u8 bound = 0;
                if constexpr (requires { desc.written_size; }) {
                    written = desc.is_written ? desc.written_size : 0;
                    bound = desc.is_written && !desc.written_bound.empty() ? 1 : 0;
                }
                table.written.push_back(written);
                table.bound.push_back(bound);
            }
        }
    };
    add(info.constant_buffer_descriptors, KindUbo, true);
    add(info.storage_buffers_descriptors, KindSsbo, false);
    add(info.texture_buffer_descriptors, KindTexBuf, false);
    add(info.image_buffer_descriptors, KindImgBuf, false);
    add(info.texture_descriptors, KindTex, false);
    add(info.image_descriptors, KindImg, false);
}

struct ImageDesc {
    u64 handle{};
    u64 gpu_addr{};
    u64 cpu_addr{};
    u64 guest_size{};
    u32 width{};
    u32 height{};
    u32 depth{};
    u32 format{};
    u32 levels{};
    u32 layers{};
    u32 flags{};
    u32 id{};
    u8 type{};
    bool scattered{};
    u32 block_height{}, block_depth{}, tile_spacing{}, samples{}, native_tiling{};
};
/// Where CPU stores come from (NoteCpuStore).
enum StoreKind : u8 {
    StoreTrap = 0,     ///< a guest CPU store fault, applied at once
    StoreBookOpen = 1, ///< a store fault after the book handed the page to memory, not a completed store
    StoreInline = 2,   ///< an inline write of the GPU's (exact bytes)
    StoreFlush = 3,    ///< the accumulated guest writes of FlushCaching (exact ranges)
    StoreCached = 4,   ///< gathered dirty memory (OnCachedWrite)
    StoreRead = 5,     ///< a read that also invalidates
    StoreUnmap = 6,    ///< unmapped memory
    StoreOther = 7,
    StoreReport = 8, ///< a query report into guest memory (noted when it is recorded)
    StoreVoid = 9,   ///< a host store noted before that did not happen (nothing is written)
    /// A host store into cached memory, noted when the caches are told (before its bytes):
    /// its exact range. For the oracle's state a store like StoreTrap; for the publish check
    /// one of possibly several in flight on its bytes, each covered by its own publish
    StoreHost = 10,
    /// Not a store: the host stores of the thread's store section on the range were marked
    /// (Coh::StoreMarked), so the section's end publishes them. One not marked was collected
    /// and is published by the gather. For the publish check, also the kind of a page pending
    /// only by collected stores.
    StoreMarked = 11,
    /// Not a store: the thread's store section ended (HostSectionPublish), aux = the section
    StoreSectionEnd = 12,
    /// Not a store: the page of the thread's last StoreTrap note is still closed, so the store
    /// that faulted does not run natively (NoteStillClosed), aux = that note
    StoreClosed = 13,
};

// ---- Any thread -------------------------------------------------------------------------------

/// The device memory: its host base and a page walk (`pointer(context, device address)`, null
/// where unmapped). Set once by the rasterizer.
COH_SINK void SetMemory(const u8* physical_base, u64 physical_size, const u8* (*pointer)(void*, u64),
               void* context) noexcept COH_END

/// A buffer cache buffer over [device_addr, device_addr + size) exists from now on.
COH_SINK void BufferBorn(u64 handle, u64 device_addr, u64 size,
                                  bool host_only) noexcept COH_END
COH_SINK void BufferDead(u64 handle) noexcept COH_END
/// The buffer cache compared its copy with guest memory over the range and found them equal
/// (nothing moved: each then holds what the other holds).
COH_SINK void NoteCompared(u64 device_addr, u64 size) noexcept COH_END
/// A registered image. Unregistered: Dead.
COH_SINK void ImageBorn(const ImageDesc& desc) noexcept COH_END
COH_SINK void ImageDead(u64 handle) noexcept COH_END
/// The host image `handle` is about to be destroyed: the driver may give the handle to another
/// image, which commands can name before it is registered (JoinImages copies into it first), or
/// that never is. Until then it names the dead image, so a write into one is still seen.
COH_SINK void ImageFreed(u64 handle) noexcept COH_END
/// An image's second host image (the scaled-up one of a rescaled image): operations on either
/// handle are the same image's. Whichever of the two is registered names it. The scale blits
/// between the two are no guest operation (WorkerCopy drops a copy of an image onto itself).
COH_SINK void ImageAlias(u64 handle, u64 other) noexcept COH_END

/// The guest CPU (or an inline write) stored into [device_addr, device_addr + size).
COH_SINK void NoteCpuStore(u64 device_addr, u64 size, u8 kind) noexcept COH_END
COH_SINK void NoteCpuStores(std::span<const std::pair<u64, std::size_t>> ranges,
                                     u8 kind) noexcept COH_END
/// A download of the buffer cache copy was written into guest memory at
/// [device_addr, device_addr + size).
COH_SINK void NoteLanding(u64 device_addr, u64 size) noexcept COH_END
/// ... of the image over exactly that range.
COH_SINK void NoteImageRun(u64 handle, u64 begin, u64 size) noexcept COH_END
COH_SINK void NoteImageLanding(u64 device_addr, u64 size) noexcept COH_END
/// Guest memory there was given the bytes the buffer cache copy holds (the CPU mirror of a DMA
/// copy or clear).
/// `source_addr`: the DMA copy's source, whose guest memory bytes were copied (0: a fill). When
/// the source's copy holds bytes its guest memory lacks, the mirror is stale ("ms" lines).
COH_SINK void NoteMirror(u64 device_addr, u64 size, u64 source_addr = 0) noexcept COH_END
/// RasterizerInterface::InvalidateRegion: a guest write the caches in `which` (CacheType bits)
/// are told of. Without the buffer cache's bit the buffer copy holds the bytes already.
COH_SINK void NoteInvalidate(u64 device_addr, u64 size, u32 which) noexcept COH_END
/// A CPU-read flush (RasterizerVulkan::FlushRegion) begins on this thread: the landings that
/// follow belong to it, until the thread sets up its next draw or dispatch (SetCurrentOp).
COH_SINK void NoteFlush() noexcept COH_END
/// The buffer cache is about to copy guest memory over [device_addr, device_addr + size) of
/// its mapped copy on the CPU (no command shows it). `old_bytes`: what the copy holds there
/// now. Compared with guest memory in 64-byte steps: equal runs move nothing (as NoteCompared),
/// the others are an upload. Null: all of it is an upload.
COH_SINK void NoteMappedUpload(u64 device_addr, u64 size,
                                        const u8* old_bytes) noexcept COH_END
/// The fabric (nx2_coh.h) emitted a guest write through a view (Coh::View) over
/// [device_addr, device_addr + size), or through the image `image_handle`. The oracle checks
/// every write it sees against these ("me": a write no emit announced). `kind`: Coh::Kind.
/// On the recording thread the emit belongs to the guest operation open there (NoteGuestOp).
COH_SINK void NoteEmit(u8 view, bool certain, u64 image_handle, u64 device_addr,
                                u64 size, u8 kind) noexcept COH_END
/// Recording thread: a guest operation begins (`kind`: 0 a draw, 1 a dispatch, 2 a clear, 3 an
/// operation of another kind: a DMA copy or clear, a 2D blit, a draw-texture, an inline
/// write, the indirect dimensions copy). The commands recorded and the emits sent from here
/// to the next one are matched against each other when it comes ("gop" lines, below).
/// Recorded at once, in order with the commands (the buffer copies batched before it first).
COH_SINK void NoteGuestOp(u8 kind) noexcept COH_END
/// Recording thread: the open guest operation writes these guest bytes by a copy out of a
/// staging buffer (the indirect dimensions copy: its source is a snapshot the GPU filled).
/// To the oracle such a copy is otherwise an upload of guest memory. The copy is named by its
/// source: `src_buffer` (the VkBuffer's handle as a number) at `src_offset`.
/// Any thread (Coh::StoreSectionEnd): the emits that follow until `false` are the publishes of
/// the thread's store section, whose host stores NoteCpuStore noted (a host store is covered
/// only by its own section's publish); `false` also ends the section.
COH_SINK void HostSectionPublish(bool begin) noexcept COH_END
/// Any thread (Coh::StoreMarked): the host store just noted on the range is marked, its store
/// section's end publishes it (StoreMarked).
COH_SINK void NoteHostMarked(u64 device_addr, u64 size) noexcept COH_END
/// A store fault's thread: the caches gave the page up (its StoreTrap note took all of it, as
/// the guest could store anywhere in it from then on), but it is still write protected. The store
/// is emulated and noted by itself (StoreHost). The note then stands for no store until the page
/// opens (NoteWritable).
COH_SINK void NoteStillClosed(u64 device_page) noexcept COH_END
/// Hv::Vm::StoreEntry: the guest can write the 4 KiB page of the backing at `phys` from now on.
/// Not from Coh::EdgeOpen: an opening the fabric was not told of has to be seen too. Kept only for
/// a page that had a StoreTrap note (else a whole process's mapping would queue up).
COH_SINK void NoteWritable(u64 phys) noexcept COH_END
/// The write epochs of `count` device pages from `first` open for a guest write (before their
/// state says so) or are closed (after the close's publish): the state in the order of the
/// publishes, which Coh::EpochStateAt is ahead of.
COH_SINK void NoteEpoch(u64 first, u64 count, bool open) noexcept COH_END
COH_SINK void NoteGuestBytes(u64 device_addr, u64 size, u64 src_buffer,
                                      u64 src_offset) noexcept COH_END
/// Recording thread: the open guest operation's draw or dispatch was recorded with a count
/// of zero that the CPU knows: it writes nothing, whatever its command names.
COH_SINK void NoteGuestOpEmpty() noexcept COH_END
/// Recording thread (the query cache's SyncValues): a resolved report value is copied into
/// direct guest memory by the next recorded copy over this range (a deferred report's write).
COH_SINK void NoteReportCopy(u64 device_addr, u64 size) noexcept COH_END
/// Recording thread: the open guest operation is a clear that the guest accepted for these
/// targets (bit n: colour slot n, bit 8: depth and stencil).
COH_SINK void NoteGuestClear(u32 slots) noexcept COH_END
/// Scheduler::DeferColorClear / DeferDepthStencilClear: the number of the guest clear that
/// defers `slot` (8: depth and stencil) now, 0 when the clear is not the guest's.
[[nodiscard]] COH_SINK u32 GuestClearOp(u32 slot) noexcept COH_RESULT
/// ... a batch of guest-memory writes.
COH_SINK void NoteEmits(std::span<const std::pair<u64, std::size_t>> ranges) noexcept COH_END
/// The fabric announced a CPU store before it is in guest memory, or opened a write epoch (an
/// Invalidate or an Unprotect: no sequence number). For the oracle the write is announced
/// (no missing emit); it is not an emit that an extra-emit check could hold against it.
COH_SINK void NoteAnnounce(u64 device_addr, u64 size) noexcept COH_END
/// How the recording thread records pending events (Scheduler::CohDrain). Notes made on that
/// thread are then recorded at once, in order with the commands around them.
COH_SINK void SetRecorder(void (*drain)(void*), void* context) noexcept COH_END

/// A direct_tex_conflict hit: a written storage binding asked about (`at_bind`: the buffer
/// cache's direct_image_conflict question, with its written or bound size) or a direct write
/// (TextureCache::DirectWriteMemory) over [device_addr, device_addr + size), and the
/// GPU-modified images there as JSON (`images`). The draw or dispatch being set up names the
/// shaders; the census's link lines name the binding's stage and index.
COH_SINK void NoteDirectConflict(u64 device_addr, u64 size, bool at_bind,
                                          const std::string& images) noexcept COH_END

/// Writes one line to the file (any thread).
COH_SINK void WriteLine(const std::string& line) noexcept COH_END

// ---- Recording thread --------------------------------------------------------------------------

/// What the recording thread notes of the draw or dispatch being set up.
struct CurrentOp {
    std::array<u64, 6> shader{};
    bool compute{};
    /// A draw: it can write its depth and stencil target (depth test and writes on, or a
    /// stencil write). The oracle counts that target as written only then.
    bool writes_depth{true};
    /// A draw: it rasterizes (no rasterizer discard). One that does not writes no target.
    bool rasterizes{true};
    /// A draw: the colour targets it can write (bit n: slot n)
    u8 color_slots{};
};
/// A content probe the oracle asks for (TakeProbe).
struct ProbeRequest {
    u64 pair{};
    u64 gpu_addr{};
    u64 guest_size{};
    /// The other image of an image pair (two images of one shape are compared directly), else 0
    u64 other_gpu_addr{};
    /// The pair's buffer-side binding: its base relative to the image's first byte and its
    /// bound size (0: none known). A small one is written out as bytes.
    s64 link_offset{};
    u64 link_bound{};
    u32 image{};
    u32 site{};
    u64 shader{};
    u32 cls{};
    u64 present{};
    /// The texture cache's ids of the two images (the other: ~0 when none)
    u32 image_id{};
    u32 other_image_id{~u32{0}};
};

/// The draw or dispatch about to be configured (its shaders).
COH_SINK void SetCurrentOp(const CurrentOp& op) noexcept COH_END
/// A probe waiting for this reader (a shader of `op`, or any operation when the request names
/// none). Cheap when none waits.
[[nodiscard]] COH_SINK std::optional<ProbeRequest> TakeProbe(const CurrentOp& op) noexcept COH_RESULT
/// The pending events (stores, landings, deaths, presents), in order; empty when none. The
/// scheduler records them as one command (WorkerEvents).
struct Event {
    u8 kind{};
    u8 sub{};
    u16 flags{};
    u32 aux{};
    u64 a{};
    u64 b{};
    u64 c{};
};
[[nodiscard]] COH_SINK bool HasPending() noexcept COH_RESULT
[[nodiscard]] COH_SINK std::vector<Event> TakePending() noexcept COH_RESULT
/// A new session in this process (SetMemory was called again): the oracle starts over at the
/// worker's next entry, a "reset" line marks it in the file.
COH_SINK void WorkerStart() noexcept COH_END
/// The renderer shuts down (on the worker): the candidates still unsettled are written down
/// ("end" line) and the file is flushed.
COH_SINK void WorkerEnd() noexcept COH_END
/// A new table for a pipeline (never freed).
[[nodiscard]] COH_SINK SiteTable* NewSiteTable() COH_RESULT

// ---- Worker thread (nx2_dep_edges.cpp, in recording order) ------------------------------------

// The hooks call these unconditionally (they test the switch first) and pass plain pointers and
// counts: no branch and no call that can throw is added to a hooked function.
COH_SINK void WorkerEvents(const std::vector<Event>& events) noexcept COH_END
/// The next pass's attachments, in order (their sites and load ops), and its render area.
COH_SINK void WorkerPassMeta(const std::vector<PassMeta>& meta, u32 width, u32 height) noexcept COH_END
/// A render pass begins with these attachments (none: unknown).
COH_SINK void WorkerPass(const DepCensus::Access* attachments, size_t count) noexcept COH_END
COH_SINK void WorkerPassEnd() noexcept COH_END
/// The capture of the draw about to be reported (null: a draw without one, a helper's).
COH_SINK void WorkerDrawCapture(const DepCensus::Capture* capture) noexcept COH_END
/// A draw of the open pass: `count` accesses, the first `captured` its capture's, then
/// `indexed` of the index buffer, `vertex` of vertex buffers, the rest indirect and predicate
/// data.
COH_SINK void WorkerDraw(const DepCensus::Access* accesses, size_t count,
                                  size_t captured, size_t indexed, size_t vertex) noexcept COH_END
/// The capture of the dispatch about to be reported (none set: a helper's dispatch).
COH_SINK void WorkerDispatchCapture(const DepCensus::Capture* capture) noexcept COH_END
/// A dispatch: its capture's accesses, then the indirect arguments.
COH_SINK void WorkerDispatch(const DepCensus::Access* accesses, size_t count) noexcept COH_END
/// One region of a copy, blit or resolve: pair[0] the source, pair[1] the destination (`kind`:
/// KindCopy or KindBlit).
COH_SINK void WorkerCopy(const DepCensus::Access* pair, u8 kind) noexcept COH_END
COH_SINK void WorkerFill(const DepCensus::Access* dst, u32 data) noexcept COH_END
/// vkCmdClearColorImage / vkCmdClearDepthStencilImage (`zero`: an all-zero value).
COH_SINK void WorkerClearImage(const DepCensus::Access* dst, bool zero) noexcept COH_END
/// vkCmdClearAttachments of the open pass: attachment `index` (colour index, or ~0 depth) with
/// a rect of `width` x `height` at (x, y), `zero`: an all-zero colour that is certain to be
/// written. `value`: a colour's raw words (RGBA); `certain`: not predicated.
COH_SINK void WorkerClearAttachment(u32 index, s32 x, s32 y, u32 width, u32 height,
                                             u32 base_layer, u32 layers, bool zero,
                                             const std::array<u32, 4>& value,
                                             bool certain) noexcept COH_END

/// PassMeta::coh bits.
#undef COH_SINK
#undef COH_END
#undef COH_RESULT

inline constexpr u8 COH_CLEARED = 1;    ///< its load op clears it
inline constexpr u8 COH_CLEAR_ZERO = 2; ///< ... with an all-zero colour
inline constexpr u8 COH_CLEAR_FULL = 4; ///< the render area covers the framebuffer's extent
inline constexpr u8 COH_DEPTH = 8;      ///< the depth/stencil attachment

} // namespace VideoCommon::CohCensus
