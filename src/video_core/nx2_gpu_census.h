// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <source_location>
#include <span>
#include <utility>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/spin_recursive_mutex.h"
#include "video_core/nx2_perf_counters.h"

// EDEN_NX2_GPU_CENSUS=1 with the perf trigger (step G, counters only): which emulator site opens
// each compute encoder KosmicKrisp makes for copies and other compute work, and why adjacent
// guest dispatches keep their barrier. The scheduler names a site for the work it records next
// (Scheduler::CensusSite: the caller of RequestOutsideRenderPassOperationContext, its BreakReason
// and the thread's UploadSite/BreakSite scope; a dispatch's pre-barrier class); a command in the
// chunk hands the id to the driver on the worker thread, whose MESA_KK_CENSUS=1 counters (KK
// patch 0164) are read per present into `gc_*` keys of the `nx2perf frame` line. Every 300 frames
// of the window an `nx2perf gpu_census` line lists the top sites by name.
//
// Downloads (gc_dl_* keys): the GPU-written buffer ranges copied back to guest memory at fences
// (BufferCache::CommitAsyncFlushesHigh records the copies, the fencing thread's PopAsyncBuffers
// writes them into guest memory under buffer_cache.mutex), and the GPU write marks that queued
// them, by site, in the `dl:` part of the `nx2perf gpu_census` line; its `rb:` part lists the
// top readback ranges, its `dlcpu:` part the top 8 stage:shader of the marks made through the
// CPU-read rule (cpu_read_ranges) by count, each with marks and KiB per frame and the device page
// it marks most (`page=<addr> page_n=<marks/frame>`). Also MaxContinuousRange's cache, fence
// signals and query reports.
//
// Render pass ends (gc_pe_<reason>_<big|small>, ..._same): every real end by BreakReason and
// render target size class (KK's MESA_KK_STATS split: big at 1280x720 pixels or more), and
// whether the next pass began on the same framebuffer and area; the `pe:` part of the summary
// lists the top end sites. Query copies (gc_q_*): the guest ranges the query cache copies values
// into (QueryCacheRuntime::SyncValues), and later uses of them in the same command buffer (binds
// as storage, uniform, vertex or index buffer, conditional render begins, fence-time downloads).
// Alias copies (gc_alias_*, `alias:` part): image-to-image copies of the texture cache by
// source and destination image and mip level, with how each side was last requested (`use=`
// src>dst pairs) and the copies of the same pair the other way (`rev=`). The `cpe:` part lists commands per copy encoder
// opened, by site. Render target clips (gc_rtclip_*, `rtclip:` part): color and depth render
// target lookups with a narrower image or mip level at the same GPU address, by register width,
// surface clip and the narrower level's size.
namespace VideoCommon::GpuCensus {

/// EDEN_NX2_GPU_CENSUS=1 with EDEN_NX2_PERF_TRIGGER.
bool On();

/// Why a direct guest dispatch keeps its pre-barrier (Scheduler::PrepareGuestDispatch).
enum class Barrier : u8 {
    None,      ///< No barrier: free of conflicts with the unbarriered dispatches, relaxed
    Indirect,  ///< Indirect dispatch: always barriered
    OtherWork, ///< Other GPU work since the previous dispatch (or none ran)
    Unknown,   ///< Its accesses are not all known
    Full,      ///< The window of unbarriered dispatches is full
    Free,      ///< No conflict, kept (no longer produced: conflict-free dispatches relax)
    Exact,     ///< A buffer range overlap with every size exact or proven
    Unproven,  ///< ... only through a guessed (native) size without a provable reach
    Image,     ///< Only a whole-image conflict
    Guess,     ///< Only buffer overlaps that the provable reach removes
    Count,
};

/// The site id (1..255, 0: none or table full) of work recorded now at `location` for
/// `reason`, with the recording thread's Nx2Perf::upload_site / break_site.
u8 Intern(Nx2Perf::BreakReason reason, Barrier barrier, std::source_location location);

/// Resolves the driver's census entry points (once the Vulkan driver is loaded).
void BindDriver();

/// Worker thread, in recording order: the driver's site for the commands recorded after it.
void SetDriverSite(u8 site);

/// A guest dispatch's pre-barrier decision, emulator side (gc_hz_<class>).
void NotePreBarrier(Barrier barrier);

/// Census counters of the emulator's own work, per frame as gc_<name>.
enum class Key : u8 {
    CommitCalls,   ///< dl_commit_calls: BufferCache::CommitAsyncFlushesHigh calls
    CommitNs,      ///< dl_commit_ns: ... their time
    PopCalls,      ///< dl_pop_calls: BufferCache::PopAsyncBuffers calls
    PopNs,         ///< dl_pop_ns: ... their time
    QueuedCopies,  ///< dl_queued_copies: download copies recorded (CommitAsyncFlushesHigh)
    QueuedBytes,   ///< dl_queued_bytes: ... their bytes
    QueuedPages,   ///< dl_queued_pages: ... the 4 KiB pages they touch
    CopiedBytes,   ///< dl_copied_bytes: downloaded bytes written into guest memory (PopAsyncBuffers)
    CopiedPages,   ///< dl_copied_pages: ... the 4 KiB pages they touch
    ChangedPages,  ///< dl_changed_pages: ... whose downloaded bytes differ from guest memory before
                   ///< (with EDEN_NX2_GPU_CENSUS_DL_COMPARE=1 only, else 0)
    FenceHolds,    ///< dl_fence_holds: the fencing thread's buffer_cache.mutex holds for the copies
    FenceHoldNs,   ///< dl_fence_hold_ns: ... their time
    MarkedBytes,   ///< dl_marked_bytes: bytes GPU write marks added to the next fence's downloads
    McrCalls,      ///< mcr_calls: MemoryManager::MaxContinuousRange calls
    McrAnswerHits, ///< mcr_answer_hits: ... answered from the answer cache
    McrRunHits,    ///< mcr_run_hits: ... from a kept run (walking on past its end at most)
    McrWalks,      ///< mcr_walks: ... by a full page walk
    FenceSignals,  ///< fence_signals: FenceManager::SignalFence calls (GPU thread)
    FenceSignalNs, ///< fence_signal_ns: ... their time
    QueryReports,  ///< query_reports: RasterizerVulkan::Query calls (GPU thread)
    QueryReportNs, ///< query_report_ns: ... their time
    QueryDests,       ///< q_dests: guest ranges query values were copied into (SyncValues)
    QueryDestBytes,   ///< q_dest_bytes: ... their bytes
    QueryDestsUnused, ///< q_dests_unused: ... no later use in the command buffer
    QueryDestsDlOnly, ///< q_dests_dl_only: ... only fence-time downloads
    QueryDestsCond,   ///< q_dests_cond: ... a conditional render begin, no bind
    QueryDestsBind,   ///< q_dests_bind: ... bound as a buffer by a later draw or dispatch
    QueryUseStorage,  ///< q_use_storage: later storage buffer bindings over one (QueryUse order)
    QueryUseUniform,  ///< q_use_uniform: ... uniform buffer bindings
    QueryUseVertex,   ///< q_use_vertex: ... vertex buffer bindings
    QueryUseIndex,    ///< q_use_index: ... index buffer bindings
    QueryUseCond,     ///< q_use_cond: ... conditional render begins reading one
    QueryUseDownload, ///< q_use_download: ... fence-time download copies
    AliasCopies,      ///< alias_copies: texture cache image copies (regions, CopyImage)
    AliasBytes,       ///< alias_bytes: ... their bytes
    QmdDrains,        ///< qmd_drains: launch descriptor (QMD) front reads that waited for a writer
    QmdDrainNs,       ///< qmd_drain_ns: ... their waits
    QmdDrainBytes,    ///< qmd_drain_bytes: ... the writers' range bytes
    QmdDrainBounded,  ///< qmd_drain_bounded: ... writers whose ranges are bounded (known sizes)
    QmdDrainGuessed,  ///< qmd_drain_guessed: ... with a guessed range (a storage reach not proven)
    QmdDrainWildcard, ///< qmd_drain_wildcard: ... wildcards (no ranges)
    FivCalls,         ///< fiv_calls: TextureCache::FillImageViews calls
    FivViews,         ///< fiv_views: ... their views
    FivSame,          ///< fiv_same: ... whose list (TIC index, view) is the previous call's (same kind)
    McrWalkNew,       ///< mcr_walk_new: walks (mcr_walks) with no answer or run kept for the address
    McrWalkAnswerStale, ///< mcr_walk_answer_stale: ... the same query's answer remapped under it
    McrWalkRunStale,  ///< mcr_walk_run_stale: ... a run over the address dropped (remapped)
    McrRunExtends,    ///< mcr_run_extends: run hits (mcr_run_hits) that walked on past the run's end
    McrRunsForgotten, ///< mcr_runs_forgotten: how often all kept runs of a thread were forgotten for want of room
    RtclipCases,         ///< rtclip_cases: render target lookups over a narrower image (NoteRtClip)
    RtclipClipEqExisting, ///< rtclip_clip_eq_existing: ... whose surface clip width is its width
    RtclipRegIsPadOfClip, ///< rtclip_reg_is_pad_of_clip: ... whose register width is the clip's
                          ///< width padded to the block-linear block width
    // Step 7a, acquire parks (Puller's Ampere acquire, draw prep's front).
    ParkCount,        ///< park_count: acquires that parked their channel
    ParkGated,        ///< park_gated: ... gated on a fence-path reduction they passed (passed_end)
    ParkGeq,          ///< park_geq: ... GEQ acquires
    ParkGeqProven,    ///< park_geq_proven: ... with a queued max reduction (op 2) to the word
                      ///< whose payload is at least the value (the back has not run it yet)
    ParkBackIdleNs,   ///< park_back_idle_ns: the back's idle time between park and resume
    ParkDrainSame,    ///< park_drain_same: proven parks whose next front drain within 64 packets
                      ///< targets the producer (a ring position at or past its end)
    ParkDrainOther,   ///< park_drain_other: ... targets an older position only
    ParkDrainNone,    ///< park_drain_none: ... no front drain within 64 packets
    // Step 7c, texture uploads of images of 4 MiB or more (RefreshContents).
    Up4mCount,        ///< up4m_count: uploads
    Up4mBytes,        ///< up4m_bytes: ... the guest bytes they uploaded
    Up4mCreation,     ///< up4m_creation: ... at the image's creation (JoinImages)
    Up4mLater,        ///< up4m_later: ... later (CPU-modified since)
    Up4mJoined,       ///< up4m_joined: creation uploads' joined overlaps (sum)
    Up4mNoJoin,       ///< up4m_no_join: creation uploads with no joined overlap
    Up4mFirstFullClear, ///< up4m_first_full_clear: creation uploads whose image's first use was
                        ///< a full, aspect-complete clear (PrepareImage with invalidate)
    Up4mFirstOther,   ///< up4m_first_other: ... any other first use
    Up4mPair,         ///< up4m_pair: creation uploads of an image at an address where another
                      ///< image of 4 MiB or more was created in the same frame
    // Step 7e, graphics binding identity (GraphicsPipeline::ConfigureImpl).
    BindConfigures,   ///< bind_configures: configures
    BindResources,    ///< bind_resources: ... resources visited (views, samplers, uniform and
                      ///< storage buffers; sum)
    BindChanged,      ///< bind_changed: ... identities changed against the pipeline's previous
                      ///< draw (sum)
    BindLe2Changed,   ///< bind_le2_changed: configures with at most 2 changed identities
    BindFirst,        ///< bind_first: configures with no previous draw of the pipeline
    BindRefreshes,    ///< bind_refreshes: content refreshes (buffer and image uploads) during
                      ///< configures (sum)
    BindRefreshDraws, ///< bind_refresh_draws: configures with at least one
    BindPayloadReused, ///< bind_payload_reused: configures whose descriptor payload equals the
                       ///< pipeline's previous draw's
    // Step 8c, GPU writes over Preflushable pages without AsyncBufferDownloads (QueueDownload,
    // which queues the whole written range; with download pages (reactive flushing) only the
    // reader pages).
    DlpQueuedBytes,   ///< dlp_queued_bytes: their bytes in Preflushable pages
    DlpQueuedPages,   ///< dlp_queued_pages: ... the 4 KiB pages they touch
    DlpOldOnlyBytes,  ///< dlp_old_only_bytes: their bytes neither Preflushable nor CPU-read
                      ///< (gap pages: queued only by the whole-range rule)
    DlpOldOnlyPages,  ///< dlp_old_only_pages: ... the 4 KiB pages they touch
    // Step 9, graphics binding identity by resource kind (GraphicsPipeline::CensusBindings): per
    // kind, its resources per configure (sum) and those whose identity differs from the same
    // kind's at the same position of the pipeline's previous draw (all, if the kind's count
    // differs). Kind order: texture view, sampler, uniform, storage, vertex and index buffer.
    BindViewResources,    ///< bind_view_resources
    BindViewChanged,      ///< bind_view_changed
    BindSamplerResources, ///< bind_sampler_resources
    BindSamplerChanged,   ///< bind_sampler_changed
    BindUniformResources, ///< bind_uniform_resources: enabled uniform buffers
    BindUniformChanged,   ///< bind_uniform_changed
    BindStorageResources, ///< bind_storage_resources: enabled storage buffers
    BindStorageChanged,   ///< bind_storage_changed
    BindVertexResources,  ///< bind_vertex_resources: bound vertex buffers (slot, address, size)
    BindVertexChanged,    ///< bind_vertex_changed
    BindIndexResources,   ///< bind_index_resources: the index buffer of indexed draws
    BindIndexChanged,     ///< bind_index_changed
    // MemoryManager::MaxContinuousRange walks (mcr_walks) that answer tables of other shapes,
    // run beside the real one, would have answered
    McrShMixWalkHits,  ///< mcr_sh_mix_walk_hits: 128 x 1, mixed index
    McrShBigWalkHits,  ///< mcr_sh_big_walk_hits: 2048 x 2, old index
    McrShOnWalkHits,   ///< mcr_sh_on_walk_hits: 2048 x 2, mixed index (the real table)
    McrShNearWalkHits, ///< mcr_sh_near_walk_hits: 16384 x 4, mixed index (asked before at all)
    // The dlpages tripwire (GapPagesSet, NoteUnsafeRead), with and without download pages.
    DlpGapSetPages,   ///< dlp_gap_set_pages: pages that became gap pages
    DlpGapClearPages, ///< dlp_gap_clear_pages: gap pages a flush, transfer, CPU store or
                      ///< eviction cleared
    DlpUnsafeReadGapPages,      ///< dlp_unsafe_read_gap_pages: gap pages host reads that do not
                                ///< flush first read (sum of the sites below)
    DlpUnsafeReadGapPagesBlock, ///< dlp_unsafe_read_gap_pages_block: MemoryManager::ReadBlockUnsafe
    DlpUnsafeReadGapPagesSpan,  ///< dlp_unsafe_read_gap_pages_span: unsafe GpuGuestMemory reads
                                ///< in place (GetSpan)
    DlpUnsafeReadGapPagesPtr,   ///< dlp_unsafe_read_gap_pages_ptr: MemoryManager::GetPointer,
                                ///< Read<T>
    DlpUnsafeReadGapPagesMemo,  ///< dlp_unsafe_read_gap_pages_memo: MemoryManager::MemoRead
                                ///< (descriptor and pointer words)
    DlpUnsafeReadGapPagesDma,   ///< dlp_unsafe_read_gap_pages_dma: BufferCache::DMACopy's guest
                                ///< mirror of the source
    DlpUnsafeReadGapPagesUbo,   ///< dlp_unsafe_read_gap_pages_ubo: misaligned uniform buffers
                                ///< streamed from guest memory (BindHostGraphicsUniformBuffer)
    DlpPartialWriteGapPages,    ///< dlp_partial_write_gap_pages: gap pages a CPU-side write
                                ///< (BufferCache::WriteMemory) covers only partly: it marks the
                                ///< page CPU-modified while its other GPU bytes are not landed
    DlpPromotedPages, ///< dlp_promoted_pages: gap pages a partial write noted as CPU-read
                      ///< (BufferCache::PromotePartialWrite)
    DlpOwedGapBytes, ///< dlp_owed_gap_bytes: download-pages writes left unqueued over a
                     ///< range an older fence still owed (BufferCache::GuardOwedGap)
    Count,
};

/// A later use of a query copy destination (NoteQueryUse), in Key::QueryUseStorage order.
enum class QueryUse : u8 { Storage, Uniform, Vertex, Index, Cond, Download, Count };

/// Recording thread: query values copied into [addr, addr + size) in the command buffer of
/// `tick` (its uses are counted until a later tick is seen).
void NoteQueryDest(u64 addr, u64 size, u64 tick);

/// Whether query copy destinations of the command buffer of `tick` are live (cheap).
[[nodiscard]] bool QueryDestsLive(u64 tick);

/// A use of [addr, addr + size) recorded in the command buffer of `tick`.
void NoteQueryUse(QueryUse use, u64 addr, u64 size, u64 tick);

/// A render pass of the size class `big` really ended for `reason` at census site `site`
/// (Intern).
void NotePassEnd(Nx2Perf::BreakReason reason, bool big, u8 site);

/// The pass after such an end began on the same framebuffer and area.
void NotePassSame(Nx2Perf::BreakReason reason, bool big, u8 site);

/// How the texture cache last requested an image (ImageBase::census_use), as the `use=` of the
/// `alias:` part prints it: none, color render target, depth render target, TIC view (sampled
/// or storage image), 2D blit or DMA copy source, ... destination.
enum class ImageUse : u8 { None, Color, Depth, Texture, CopySrc, CopyDst, Count };

/// A texture cache image copy region (TextureCacheRuntime::CopyImage).
struct AliasCopy {
    u64 src;   ///< Source image (VkImage)
    u64 dst;   ///< Destination image
    u32 src_width, src_height, src_format, src_level; ///< format: VideoCore::Surface::PixelFormat
    u32 dst_width, dst_height, dst_format, dst_level;
    u32 width, height; ///< The region's extent
    u64 bytes;
    u8 src_use, dst_use; ///< ImageUse: each side's last request (the destination's: the one
                         ///< whose prepare syncs it)
};
void NoteAliasCopy(const AliasCopy& copy);

/// A color or depth render target lookup with a narrower image, or mip level, at its GPU address
/// (the widest such one): the gc_rtclip_* keys and the `rtclip:` part of the summary.
struct RtClip {
    u32 reg_width, reg_height;   ///< The render target registers' size (the image's shape)
    u32 clip_width, clip_height; ///< surface_clip (the render area)
    u32 existing_width, existing_height, existing_level; ///< The narrower image's level
    u32 existing_format; ///< VideoCore::Surface::PixelFormat
    bool depth;
    bool reg_is_pad; ///< reg_width is clip_width padded to the block-linear block width
};
void NoteRtClip(const RtClip& clip);

/// How a drained-to writer's ranges are known (NoteQmdDrain).
enum class DrainBound : u8 { Bounded, Guessed, Wildcard, Count };

/// A launch descriptor front read waited `ns` for a queued writer: what queued it (`origin`, a
/// static name), its ranges' bytes and how they are known (the `qmd:` part of the summary).
void NoteQmdDrain(const char* origin, DrainBound bound, u64 bytes, u64 ns);

void Add(Key key, u64 value);

/// Adds a call to `calls` and the nanoseconds of its lifetime to `ns` (with On() only).
struct Scope {
    Scope(Key calls_, Key ns_) : calls{calls_}, ns{ns_}, on{On()} {
        if (on) [[unlikely]] {
            start = std::chrono::steady_clock::now();
        }
    }
    ~Scope() {
        if (on) [[unlikely]] {
            Add(calls, 1);
            Add(ns, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - start)
                                         .count()));
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Key calls;
    Key ns;
    bool on;
    std::chrono::steady_clock::time_point start{};
};

/// Other threads' waits for buffer_cache.mutex that began while the fencing thread held it for
/// the copies (gc_dl_fence_waits, gc_dl_fence_wait_ns): the mutex's tagged waits. Step 7b: the
/// nanoseconds also by waiting thread (Common::SpinRecursiveMutex::t_wait_class):
/// gc_dl_fence_wait_ns_{other,back,front,vcpu}.
Common::SpinRecursiveMutex::WaitStats& FenceWaitStats();

/// A GPU write mark at `location` over [addr, addr + size) added `bytes` (not queued yet) to the
/// ranges downloaded at the next fence; `stage`: BufferCache::nx2_mark_stage, `cpu_read`: only
/// as pages the guest CPU read (cpu_read_ranges), else as every GPU write there
/// (AsyncBufferDownloads, Preflushable); `cs_hash`: the compute shader of a compute mark.
void NoteDownloadMark(std::source_location location, u32 stage, bool cpu_read, u64 addr,
                      u64 size, u64 bytes, u64 cs_hash);

/// A legacy compute writer's mark (BufferCache::BindHostComputeStorageBuffers, single-range
/// bindings; multi-range ones mark per segment and are not counted): `written` of the
/// binding's `binding_size` bytes, the extent's source (SizeSource: exact size word, shader
/// bound, 8 MiB or native guess), by shader and storage slot (`dlw:` in the summary).
void NoteWriterMark(u64 cs_hash, u32 slot, u8 source, u64 written, u64 binding_size);

/// The download copies a commit recorded ([device address, size) each): the readback ranges,
/// attributed to the mark since the previous commit that overlaps each most.
void NoteDownloadCopies(std::span<const std::pair<u64, u64>> copies);

/// The dlpages tripwire. Gap pages: pages of a GPU write over a Preflushable page
/// (BufferCache::QueueDownload, without AsyncBufferDownloads) that are neither Preflushable nor
/// CPU-read, which download pages leave GPU-modified instead of landing them at the
/// fence. Kept with and without download pages (without, they still land; a read of one counts
/// as it would with them) in a lock-free bitmap over the device address space, only with On().
/// GapPagesSet: the pages [addr, addr + size) touches become gap pages.
void GapPagesSet(u64 addr, u64 size);

/// The pages a flush, ownership transfer, CPU store or eviction of [addr, addr + size) landed
/// are no gap pages any more: every page it touches, or with `whole_pages` only those it covers.
void GapPagesClear(u64 addr, u64 size, bool whole_pages);

/// A CPU-side write of [addr, addr + size) (BufferCache::WriteMemory): the gap pages it covers
/// partly count in gc_dlp_partial_write_gap_pages, those it covers are cleared.
void GapPagesWrite(u64 addr, u64 size, const void* caller);

/// A host read that does not flush first, by entry point (the keys' order).
enum class GapRead : u8 { Block, Span, Pointer, Memo, Dma, Ubo, Count };

/// The tripwire probes are on: On(), read once (for hot paths: no call).
extern const bool gap_probe_on;

/// Such a read of device [addr, addr + size) from `caller` (the entry point's return address):
/// its gap pages count in gc_dlp_unsafe_read_gap_pages and the site's key, and by caller in the
/// `dlpr:` part of the summary (each new caller logged once with its symbol).
void NoteUnsafeRead(GapRead site, u64 addr, u64 size, const void* caller);

/// Present thread: appends the gc_* counters since the previous call to `line` (null: only
/// takes the baseline); every 300 calls with a line prints the `nx2perf gpu_census` line.
void Frame(fmt::memory_buffer* line, u64 present);

} // namespace VideoCommon::GpuCensus
