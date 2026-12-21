// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <span>
#include <string_view>
#include <utility>

#ifdef __APPLE__
#include <pthread.h>
#include <sys/sysctl.h>
#endif

#include "common/common_types.h"
#include "common/fiber_tls.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/nx2_sched_class.h"
#include "common/scratch_buffer.h"
#include "common/spin_recursive_mutex.h"
#ifdef NX2_COH_DIAG
#include "video_core/nx2_l5_diag.h"
#endif

// Per-frame renderer counters for the EDEN_NX2_PERF_TRIGGER measurement window. They only count
// while that variable is set (one predictable branch otherwise); the guest present path reads
// them and prints `nx2perf frame` lines inside the window. Draws always count, for the
// EDEN_NX2_STATS_PRESENTS summaries.
namespace VideoCommon::Nx2Perf {

/// Why the renderer asked to leave (or switch) the current render pass.
enum class BreakReason : u32 {
    Upload,           ///< Buffer/image uploads and buffer-to-buffer transfers
    Clear,            ///< Clears (attachment clears to another target, buffer fills)
    Query,            ///< Query reset/resolve/copies, conditional rendering resolve
    IndexCompute,     ///< Uint8Pass / QuadIndexedPass index conversion
    GuestCompute,     ///< Guest compute dispatches
    Texture,          ///< Texture copies, blits, decodes, feedback-loop and layout barriers
    Readback,         ///< GPU-to-CPU downloads
    AttachmentChange, ///< Render pass switch to other attachments
    Wfi,              ///< Guest wait-for-idle
    Submit,           ///< Command buffer submit
    HelperBlit,       ///< BlitImageHelper passes and their direct render passes
    Other,            ///< Presentation, transform feedback, indirect-draw barriers, setup
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(BreakReason::Count)> break_reason_names{
    "upload",  "clear",    "query",             "index_compute", "guest_compute", "texture",
    "readback", "attachment_change", "wfi",     "submit",        "helper_blit",   "other",
};

enum class Counter : u32 {
    RpBegin,        ///< Render passes begun (scheduler and direct helper passes)
    RpEnd,          ///< Render passes ended; equals the sum of all break ends
    Uploads,        ///< Upload operations (buffer upload batches, image uploads)
    UploadBytes,
    Clears,         ///< Guest clears
    ClearsDeferred, ///< Clear requests folded into the next render pass's load op
    QueryReset,
    QueryResolve,
    U8DrawLut,      ///< Draws bound to an 8-bit quad index LUT (never on Apple)
    U8DrawGuest,    ///< Non-quad draws with a guest 8-bit index buffer
    Uint8Pass,      ///< 8-bit to 16-bit index conversion passes
    QuadPass,       ///< Indexed quad to triangle conversion passes
    Draws,
    UploadReorder,  ///< Buffer uploads recorded in the upload command buffer, no break
    UploadInpass,   ///< Buffer uploads recorded in the main command buffer, with a break
    RpSameAsPrev,   ///< Render passes begun on the framebuffer and area of the one just ended
    PipelineBuilds, ///< Graphics and compute pipelines created
    DrawsSkipped,   ///< Draws the renderer dropped (no pipeline, rejected)
    UnbuiltDrawsSkipped, ///< Of those: native, pipeline still compiling (skip setting)
    U8CpuWiden,     ///< Guest 8-bit index draws widened on the CPU into the upload ring
    ProvokingLastDraws, ///< Last-vertex draws with flat fragment inputs Metal can't provoke
    FlatCpuRotate,      ///< Of those, indexed triangle draws rotated on the CPU to first-vertex
    FlatPointsFirst,    ///< Of those, point draws switched to first-vertex (same vertex)
    // Break sites: render passes ended inside a BreakSite scope, by the innermost scope.
    SiteTexFeedback,     ///< TextureCacheRuntime::BarrierFeedbackLoop
    SiteTexFragBarrier,  ///< Guest fragment_barrier method
    SiteTexLayout,       ///< TransitionImageLayout (unbacked/MSAA/sparse images)
    SiteTexAliasCopy,    ///< TextureCache::CopyImage (alias sync, join of aliased images)
    SiteTexJoinCopy,     ///< Overlap copies when joining images
    SiteTexBlit,         ///< Guest 2D engine blits (runtime BlitImage)
    SiteTexBlitScale,    ///< Rescale blits
    SiteTexDecode,       ///< ASTC decode, BC encode, 3D unswizzle compute passes
    SiteRbIndirectCapture, ///< Native indirect parameter snapshot copies
    SiteRbIndirectRead,    ///< Native indirect parameter CPU reads that must wait
    SiteRbBufferMapped,    ///< Coherent mapped buffer readback
    SiteRbAsyncFlush,      ///< Buffer cache async download batches
    SiteRbBufferDownload,  ///< Synchronous buffer downloads
    SiteRbImageDownload,   ///< Image downloads
    SiteRbScreen,          ///< Screenshots and applet captures
    // Render passes begun on the framebuffer and area of the one just ended, by the end reason.
    SamePrevTexture,
    SamePrevReadback,
    SamePrevQuery,
    SamePrevUpload,
    SamePrevClear,
    SamePrevOther,
    RpSmall,        ///< Render passes begun with a render area of at most 256x256
    QueryBegin,     ///< Occlusion (samples) queries begun
    QueryEnd,       ///< Occlusion (samples) queries ended
    CondEval,       ///< Query-based render_enable evaluations on the CPU
    CondHost,       ///< render_enable handled by host conditional rendering
    CondDropped,    ///< Draws dropped by a false render_enable
    FeedbackSkipped,   ///< Depth feedback-loop barriers needless: no depth/stencil write in the pass
    FragBarrierSkipped, ///< Guest fragment barriers needless: nothing drawn in the pass yet
    RpWithQuery,    ///< Render passes ended that had an occlusion query begun inside them
    MultiRangeSparseCreate,   ///< Sparse buffers created and bound for multi-range bindings
    MultiRangeSparseBind,     ///< Multi-range storage bindings bound through a sparse buffer
    MultiRangeGather,         ///< Multi-range storage bindings copied into a gather buffer
    MultiRangeWrittenFallback, ///< Written multi-range storage bindings bound as one buffer
    Submits,        ///< vkQueueSubmit calls (on the Vulkan worker thread)
    SubmitUs,       ///< Microseconds spent in them
    Flushes,        ///< Scheduler::Flush calls (submit without waiting)
    Finishes,       ///< Scheduler::Finish calls (submit, then wait for the GPU)
    FinishUs,       ///< Microseconds spent in Scheduler::Finish
    SemWaits,       ///< MasterSemaphore::Wait calls that blocked on the GPU (any thread)
    SemWaitUs,      ///< Microseconds blocked in them
    FencesReal,     ///< Fences backed by a host GPU tick (SignalFence)
    FencesStubbed,  ///< Fences released without the host GPU: skipped (callback inline) or stubbed
    FenceWaitUs,    ///< Microseconds the fencing thread blocked on a fence's GPU tick
    SyncptSlotWaits, ///< nx2:syncpt slot requests not yet reached when made
    SyncptSlotWaitUs, ///< Microseconds from such a request to the completion that signals it
    // Buffer readbacks by site (ReadbackSite) and how the producing GPU work was met: already
    // finished (no wait, no submit), in a submitted command buffer (wait for its tick), or in the
    // current one (barrier, submit and wait).
    RbIndirectFree, RbIndirectWait, RbIndirectFlush,
    RbDmaFree, RbDmaWait, RbDmaFlush,
    RbInvalidateFree, RbInvalidateWait, RbInvalidateFlush,
    RbOtherFree, RbOtherWait, RbOtherFlush,
    RbWaitUs,       ///< Microseconds in readback waits for a submitted tick
    RbFlushUs,      ///< Microseconds in readback submits and waits for the current tick
    RbWaitLag,      ///< Sum over the waits of the current tick minus the producer's tick
    RbPrefetchPages, ///< 4 KiB pages added to a readback by the prefetch window (finished work)
    RbPrefetchSkipped, ///< Window pages left out: their GPU work had not finished
    RbMaskedChunks, ///< 64-byte chunks a readback left alone: CPU writes collected, not applied
    RbMaskBusy,     ///< Readback pages written without the page lock (EDEN_NX2_HV_OWNERSHIP_CHECK only)
    RecordWindowSubmits, ///< Submits between noting a draw's/copy's buffer accesses and recording it
    EarlySubmits,   ///< Submits (no wait) right after recording a GPU write a CPU readback waited for
    EarlySubmitHits, ///< GPU writes marked over such a range (each requests one; requests coalesce)
    EarlySubmitDeferred, ///< Requests left to the next submit: a Z-pass sample epoch was open
    DimsForwarded,  ///< Compute macros proven to forward the indirect dimensions: run on the GPU snapshot
    DimsMaterialized, ///< Compute macros that may use them otherwise: read back on the CPU first
    // Hypervisor read faults on GPU-cached pages (reactive flushing) tried as ownership transfers.
    HvReadXfer,          ///< Transferred: the page is readable, no flush through the GPU thread
    HvReadXferBackoff,   ///< Not tried: a transfer of the page failed lately
    HvReadXferBusy,      ///< Refused: the page's CPU write lock was held
    HvReadXferAlias,     ///< Refused: not one device alias (or no guest backing)
    HvReadXferCache,     ///< Refused by the caches: unfinished or pending GPU work, locks, writers
    HvReadXferStillCached, ///< Transferred, but another cache keeps the page protected
    // Read transfers the caches refused, by reason (as the hv_store_ref_* below). A refused
    // page is not tried again for a while: its read exits in that time count under the
    // refusal's reason too.
    HvReadRefLock,         ///< The buffer or texture cache lock was held
    HvReadRefTexQuery,     ///< GPU-modified images or unsynced query results
    HvReadRefMark,         ///< A GPU-modified mark's work has not completed
    HvReadRefUsed,         ///< Recorded or in-flight GPU work uses the range
    HvReadRefPending,      ///< A pending transfer writes the range
    HvReadRefExclusion,    ///< Backing writers or collected CPU chunks unknown
    HvReadRefCompare,      ///< GPU bytes unreadable on the compare
    HvReadRefUnregistered, ///< No buffer of the cache holds the page
    HvReadSlow,            ///< Read faults served by the flush through the GPU thread
    HvReadSlowUs,          ///< us spent in that flush
    HvReadSlowDupPage,     ///< Of those, of a page another vCPU was flushing at the same time
    // Busy read refusals (hv_read_xfer_busy) that waited for the page's CPU write lock instead of
    // taking the flush.
    HvReadBusyWait,        ///< Waits for the page lock
    HvReadBusyWaitUs,      ///< us spent in them
    HvReadBusyTimeout,     ///< Of those, the lock stayed held for the whole wait
    HvReadBusyReadable,    ///< Of those, the page was readable after it (another core transferred it)
    HvReadBusyRetryXfer,   ///< Of those, the transfer tried again made the page readable
    HvReadBusyRetryRefused, ///< Of those, the transfer tried again was refused
    HvReadBusyBackoff,     ///< Of those, not tried again: the page was in backoff after the wait
    // Hypervisor store faults on GPU-cached pages (precise stores), by how the ownership transfer
    // went. A refused page is not tried again for a while: its exits in that time count under
    // the refusal's reason too (and under hv_store_backoff).
    HvStoreXfer,          ///< Transferred and retried natively
    HvStoreXferStillCached, ///< Transferred, but another cache keeps the page protected
    HvStoreBackoff,       ///< Precise stores not tried: a transfer of the page failed lately
    HvStoreRefBusy,       ///< Refused: the page's CPU write lock was held
    HvStoreRefAlias,      ///< Refused: not one device alias (or no guest backing)
    HvStoreRefLock,       ///< Refused: the buffer or texture cache lock was held
    HvStoreRefTexQuery,   ///< Refused: GPU-modified images or unsynced query results
    HvStoreRefUnregistered, ///< Refused: no buffer of the cache holds the page
    HvStoreRefMark,       ///< Refused: a GPU-modified mark's work has not completed
    HvStoreRefUsed,       ///< Refused: recorded or in-flight GPU work uses the range
    HvStoreRefUsedBig,    ///< Of those, in a buffer of 16 MiB or more
    HvStoreRefUsedRangeFree, ///< Of those, every use of the page's own range has completed
    HvStoreRefPending,    ///< Refused: a pending transfer writes the range
    HvStoreRefExclusion,  ///< Refused: backing writers or collected CPU chunks unknown
    HvStoreRefCompare,    ///< Refused: GPU bytes unreadable on the compare
    HvStoreRefOther,      ///< Refused for another reason (ownership off, ...)
    HvStoreLockRetryOk,   ///< Transferred (HvStoreXfer) after the cache locks were retried
    HvStoreLockSpinNs,    ///< ns spent retrying the cache locks (refused or not)
    CopyBarriersEmitted, ///< Pre/post/transfer barriers recorded around barriered buffer copies
    CopyBarriersElided,  ///< Of the two per barriered buffer copy, those batching left out
    // Barriered copies in an open batch that needed a transfer barrier, by kind (a copy can count
    // in several): overwriting, read by, or reading bytes an earlier copy of the batch wrote/read
    CopyConflictsWaw,
    CopyConflictsWar,
    CopyConflictsRaw,
    CopyConflictsCoarse, ///< Batch ranges not exact (large region, full cell or table)
    CopyConflictsFalse,  ///< No barrier: only a 256-byte cell, not a byte, is shared
    CopyDeadOverwrite,   ///< WAW conflicts rewriting every earlier-written byte they overlap
    CopyCmds,            ///< vkCmdCopyBuffer calls recording batched copies (one per src/dst pair)
    CopyRegions,         ///< Regions in them, after contiguous ones were merged
    CopyRegionsMerged,   ///< Batched copy regions merged into a contiguous neighbour
    // Guest Z-pass pixel count (occlusion) counter. An epoch runs from the first draw or clear
    // with the counter enabled to the next guest counter reset.
    OcclEpochs,           ///< Epochs started
    OcclReports,          ///< Guest ZPassPixelCount64 reports (semaphore/report writes)
    OcclReportsNoHost,    ///< Of those, reports with no host query behind them
    OcclHostReads,        ///< Blocking vkGetQueryPoolResults reads of report values
    OcclResets,           ///< Guest counter resets
    OcclResetsSubmit,     ///< Counter resets the renderer did at each submit (none since the carry)
    OcclResetBeforeObserve, ///< Epochs ended by a guest reset without any report
    OcclReadWaits,        ///< MME DMA reads over reports whose values their fences have not
                          ///< written yet: waited for those fences (QUERY_READ_WAIT=0: counted)
    OcclReadWaitUs,       ///< Time those reads waited: the sum of the three below
    OcclReadUnfenced,     ///< MME DMA reads over reports recorded since the last fence (they
                          ///< wait only for the older reports to the slot)
    OcclWaitGpuUs,        ///< ... until the host GPU reached the fence's tick
    OcclWaitPubUs,        ///< ... then until the fencing thread released the fence
    OcclWaitWakeUs,       ///< ... then until the reading thread resumed
    OcclReadTimeouts,     ///< Waits timed out (1 s), and reads not waited for after one
    // Occlusion carry (vk_query_cache.cpp SamplesStreamer::CloseCounter)
    OcclSubmitOpenEpoch,  ///< Submits / epoch ends with samples since the guest's reset
    OcclCarries,          ///< ... that paused a running query instead of resetting it
    OcclCarryBanks,       ///< Banks those running queries held (sum; / occl_carries = mean)
    OcclCarryBound,       ///< Running queries past the bound synced and carried (never dropped)
    OcclCarryBoundPending, ///< Past the bound with a report pending: its sync carries it
    OcclBanksNew,         ///< Sample query banks created (the pool plateaus: 0 per frame)
    OcclResolveWraps,     ///< Resolves whose banks' order of reservation differs from id order
    // EDEN_NX2_OCCL_CHECK (diagnostic): reports against the sum of every slot since the reset
    OcclCheckReports,     ///< Reports checked
    OcclCheckMismatch,    ///< ... whose value differed
    OcclCheckZero,        ///< ... whose value was 0 with a nonzero sum (a predicate on it drops)
    OcclCheckSkipped,     ///< Reports not checked (epoch over 4096 slots, no final value, ...)
    OcclCheckStress,      ///< Extra submits inside open Z-pass epochs
    OcclCheckCopies,      ///< In-stream report values whose GPU copy was read back and compared
    OcclCheckCopyMismatch, ///< ... whose copied bytes differed from the fence value
    HleOcclCalls,         ///< Occlusion-test macro calls run as render_enable IfEqual/IfNotEqual
                          ///< writes (MacroEngine::TryOcclusionTestHle)
    HleOcclFallback,      ///< Calls of that macro (or at its usual start) interpreted/compiled:
                          ///< the reasons below
    HleOcclFbReplay,      ///< ... shadow RAM in Replay
    HleOcclFbOverride,    ///< ... render_enable overridden
    HleOcclFbOther,       ///< ... mode parameter >= 2, other parameter counts, code not found
    HleOcclTrack,         ///< HLE calls with the shadow RAM in Track (stored there as native)
    HleOcclTrackFilter,   ///< ... in TrackWithFilter
    ShadowReplaySets,     ///< shadow_ram_control writes of Replay
    ShadowReplayOcclAddr, ///< Writes of 0x154/0x155 (MME memory address) replayed from shadow RAM
    ShadowReplayRenderEnable, ///< Writes of render_enable.mode replayed from shadow RAM
    CondCpuFallback,      ///< Query render_enable compares the CPU made over report values
                          ///< still to land (it waited for them; the host GPU couldn't compare)
    CondCpuWaitUs,        ///< Time those compares waited (and flushed)
    CondCpuFenced,        ///< ... of them over a report not in a fence yet: one made for it
    CondResolveBreaks,    ///< Render passes a GPU predicate resolve (compute) ended
    // Hoist dry run (counters only, with the perf trigger): of the GPU predicates (cond_host),
    // those the capture-hoist rule would let resolve in the upload command buffer, refused on a
    // source written in this command buffer, or on a CPU write to sync.
    CondHoistable, CondHoistRefusedTick, CondHoistRefusedCpu,
    // ... the first consumer of each: a direct non-mesh draw with one instance, an instanced or
    // mesh one, an indirect one, a clear, a texture draw; hoistable predicates of plain draws.
    CondUseDraw, CondUseInstanced, CondUseMesh, CondUseIndirect, CondUseClear, CondUseTexture,
    CondHoistDraw,
    // Report operands ClassifyReportOperand left to the CPU, by exit: a write not at the slot,
    // without a host query, shorter than the u64, its fence not made, a second write; a query of
    // another stream; a query whose value is not in stream.
    CondUnkSlot, CondUnkNoQuery, CondUnkShort, CondUnkUnfenced, CondUnkMulti, CondUnkStream,
    CondUnkNotInStream,
    // Hoisted GPU predicates: resolved in the upload command buffer; refused for want of
    // a free slot; distinct command buffers (ticks) with a tick refusal (episodes); plain draws
    // that took a hoisted predicate as their instance count; hoisted predicates begun as such
    // (draws and clears that couldn't); verify: hoisted against in-place results, mismatches.
    CondHoisted, CondHoistRingFull, CondHoistRefusedEpisodes, CondArgsDraws, CondFlagUses,
    CondHoistVerifyChecks, CondHoistVerifyMismatch,
    // Buffer upload copies recorded in the main command buffer (with a break), by UploadSite.
    InpassUboGfx, InpassUboCompute, InpassSsboRo, InpassSsboRw, InpassTexBuf, InpassVertex,
    InpassIndex, InpassInline, InpassIndirect, InpassIndirectCopy, InpassDma, InpassMultiRange,
    InpassOverlapJoin, InpassCachedWrite, InpassOther,
    // The same for the ones recorded in the upload command buffer (no break).
    ReorderUboGfx, ReorderUboCompute, ReorderSsboRo, ReorderSsboRw, ReorderTexBuf, ReorderVertex,
    ReorderIndex, ReorderInline, ReorderIndirect, ReorderIndirectCopy, ReorderDma, ReorderMultiRange,
    ReorderOverlapJoin, ReorderCachedWrite, ReorderOther,
    // Buffer upload copies by bytes copied: <=256, <=1K, <=4K, <=16K, <=64K, more.
    UpLe256, UpLe1K, UpLe4K, UpLe16K, UpLe64K, UpGt64K,
    UploadTex,      ///< Image uploads (also counted in Uploads)
    UploadTexBytes,
    UploadDirect,   ///< Buffer uploads the CPU wrote straight into the mapped cache buffer
    UploadDirectBytes,
    ClearDirect,    ///< New buffers cleared by the CPU instead of a GPU fill
    UploadShadow,   ///< Read-only bindings bound as a guest snapshot in the upload ring
    UploadShadowBytes,
    ShadowReuse,    ///< Of those, the same snapshot of this command buffer bound again
    DirectRejectInUse,           ///< A recorded or in-flight GPU command uses the range
    DirectRejectPendingTransfer, ///< A recorded transfer still writes the range
    DirectRejectNotMapped,       ///< The cache buffer is not host-mapped and coherent
    ShadowRejectTooBig,      ///< Dirty in-use read-only binding above the shadow cap
    ShadowRejectGpuModified, ///< Dirty in-use binding with GPU-written bytes
    ShadowRejectWritten,     ///< Dirty in-use binding the shader writes
    ShadowRejectGpuPending,  ///< Dirty in-use binding with a queued GPU data write (query values)
    ShadowRejectPartialDirty, ///< In-use binding with CPU-clean pages (cached bytes may be newer)
    MeshDraws,          ///< Task/mesh draws recorded (vkCmdDrawMeshTasksEXT)
    MeshSkippedNoExt,   ///< Task/mesh draws skipped: no VK_EXT_mesh_shader (or EDEN_NX2_NO_MESH)
    MeshSkippedIndirect, ///< Indirect task/mesh draws skipped
    MeshRejectedPrograms, ///< Programs bound in task/mesh mode rejected, and task/mesh pipelines that failed to translate
    MeshFirstNonzero,   ///< Recorded task/mesh draws with a nonzero first vertex/index (dropped)
    MeshInstancesGt1,   ///< Recorded task/mesh draws with more than one instance (drawn once)
    ComputePostBarriers, ///< Barriers after guest dispatches, before the next other GPU work
    WfiBarriers,         ///< Guest wait-for-idles recorded as a memory barrier
    // Native 3D macro calls (GPU thread; added every 256 calls, so per frame they come in steps).
    MacroJitCalls,      ///< Calls run by the AArch64 macro JIT
    MacroJitWrites,     ///< Method writes they made
    MacroJitSkipped,    ///< Of those, dropped as changing nothing (as in a memo replay)
    MacroJitCompiles,   ///< Macro memory compiles
    MacroJitCompileUs,  ///< Microseconds spent compiling
    MacroJitVerified,   ///< EDEN_NX2_MACRO_JIT_VERIFY: calls also interpreted and compared
    MacroJitMismatches, ///< Of those, calls where the JIT and the interpreter differed
    MacroMemoHits,      ///< Without the JIT (no executable memory): calls replayed from the memo
    MacroMemoMisses,    ///< ... calls interpreted
    // Texture bindings (one per descriptor array element) whose TIC has a nonzero field.
    TicMinLodClampNonzero, ///< min_lod_clamp (texture streaming: finer levels not resident)
    TicLodBiasNonzero,     ///< mip_lod_bias
    FirstWgSplits,         ///< Direct dispatches run as workgroup 0, barrier, then the rest
    // Draw preparation (graphics Configure), only with EDEN_NX2_DRAWPREP_STATS=1: see DrawPrepStats.
    DpConfigures,      ///< Graphics pipeline configures
    DpDescReuse,       ///< Of those, descriptor payload equal to the pipeline's previous one
    DpUboBinds,        ///< Graphics uniform buffer bindings prepared
    DpUboFast,         ///< Of those, copied from guest memory into the upload ring
    DpUboFastBytes,
    DpUboFastSameAddr, ///< Of the copies, same address and size as the previous copy of the stage/slot
    DpUboFastSame,     ///< Of those, also byte-identical to it
    DpUboFastSameTick, ///< Of those, the previous copy is in the current command buffer
    DpUboFastCpuClean, ///< Of the copies, the range is CPU-clean in the memory tracker
    DpUboShadow,       ///< Bound as a shadow snapshot
    DpUboClassic,      ///< Bound from the cached buffer
    DpTexViews,        ///< Texture handles visited (FillImageViews elements, each pass)
    TexPtrHandleNull,  ///< Texture handles bound null: a storage pointer word (light tables)
    // Light tables (handle tables: arrays of handle program results)
    LtDraws,           ///< Graphics configures binding at least one handle table
    LtWalks,           ///< Handle tables read (EvaluateTextureHandles calls)
    LtElements,        ///< Their elements
    LtWalkNs,          ///< Time reading them, ns (with EDEN_NX2_DRAWPREP_STATS only)
    LtRealViews,       ///< Elements bound to an image view other than the null one
    LtNulled,          ///< Depth-compare elements nulled: the view's format can't compare
    LtViewRepeats,     ///< FillImageViews elements repeating the one before (view reused)
    LtRejected,        ///< FillImageViews elements rejected early (bound null: not prepared)
    LtRejectMismatch,  ///< Elements the descriptor writer nulled against the early reject (gate 0)
    LtRejectedAliasSkips, ///< Of the rejected, visits to an image with a newer alias (no copy)
    GcAliasSyncs, ///< Older aliases brought up to date before the collector deleted their source
    DpTexTicNew,       ///< Of those, TIC changed since its last read (or first read)
    DpTexViewSame,     ///< Of the elements, same view as the pipeline's previous configure
    DpTexPrepare,      ///< PrepareImageView calls from VisitImageView
    DpTexPrepareDup,   ///< Of those, image already prepared in this FillImageViews pass
    DpTexPrepareWork,  ///< Of those, the image is CPU-modified, sparse or aliased
    DpSamplers,        ///< GetSamplerId calls
    DpSamplerNew,      ///< Of those, TSC changed since its last read (or first read)
    DpFlushCalls,      ///< MemoryManager::FlushCaching calls
    DpFlushNonEmpty,   ///< Of those, with accumulated ranges to invalidate
    DpFlushRanges,     ///< Ranges invalidated
    DpFlushBytes,
    DpUboReuse,        ///< Uniform buffer copies skipped: the slot's ring slice holds the same bytes
    DpVerify,          ///< EDEN_NX2_UBOREUSE_VERIFY: reuses checked against a fresh read
    DpVerifyMismatch,  ///< Of those, differing (must stay 0)
    // Draw texture prepares (FillImageViews, graphics and compute; perf trigger, no stats needed).
    DpTexFast,           ///< Images neither CPU-modified, sparse nor aliased: LRU touch only
    DpTexDupSkip,        ///< Repeats of a non-trivial image in one pass, skipped as unchanged
    DpTexVerify,         ///< EDEN_NX2_TEXPREP_VERIFY: fast/skipped prepares and TIC/TSC reads checked
    DpTexVerifyMismatch, ///< Of those, the full prepare did work or the bytes differed (must stay 0)
    // Guest dispatch hazards (vk_scheduler.h PrepareGuestDispatch): why each direct dispatch keeps
    // or could drop its pre-barrier, and whether a copy batch could take copies past dispatches.
    // Only hz_bar_relaxed, hz_hoisted and hz_capture_mismatch count without EDEN_NX2_HAZARD_STATS=1.
    HzDispatches,      ///< Guest dispatches recorded (direct and indirect)
    HzIndirect,        ///< Of those, indirect: always barriered, end every window
    HzAccesses,        ///< Buffer and image accesses captured for direct dispatches
    HzUnknown,         ///< Direct dispatches whose accesses are not all known (multi-range, count)
    HzCaptureMismatch, ///< Configures whose noted accesses didn't match their descriptors (must stay 0)
    HzBarOtherWork,    ///< Pre-barrier: other GPU work since the previous dispatch (or none ran)
    HzBarAfterCopy,    ///< Of those, the last such work was a copy batch
    HzBarUnknown,      ///< Pre-barrier: this dispatch's accesses are not all known
    HzBarFull,         ///< Pre-barrier: the window of unbarriered dispatches is full
    HzBarRaw,          ///< Pre-barrier: reads a buffer range an unbarriered dispatch wrote
    HzBarWar,          ///< Pre-barrier: writes a buffer range an unbarriered dispatch read
    HzBarWaw,          ///< Pre-barrier: writes a buffer range an unbarriered dispatch wrote
    HzBarImage,        ///< Pre-barrier: an image one of them writes (whole images)
    HzBarFree,         ///< No conflict with the dispatches since the last pre-barrier
    HzBarRelaxed,      ///< Of those, pre-barriers left out
    HzBatchCloseDispatch, ///< Copy batches closed while a dispatch was configured
    // A copy batch begun after the previous one closed: could its first copy join that one?
    HzHoistNoSlot,     ///< No: other GPU work since it closed (or a render pass, a pending clear)
    HzHoistConflictDispatch, ///< No: a dispatch since then accesses its source or destination
    HzHoistConflictBatch,    ///< No: it conflicts with the copies of that batch
    HzHoistOk,         ///< Yes
    HzHoistOkPastDispatch, ///< Of those, past at least one dispatch
    HzHoisted,         ///< Copies joined to an earlier batch instead
    HzHoistedPastDispatch, ///< Of those, past at least one dispatch
    // vkCmdPipelineBarrier(2) commands recorded (vk::CommandBuffer::PipelineBarrier), by content
    // (image barriers, else buffer barriers, else global memory barriers, else execution only)
    // and by destination stage (a barrier can count in several).
    Barriers,
    BarriersImage,
    BarriersBuffer,
    BarriersMemory,
    BarriersExec,
    BarriersDstHost,     ///< Destination includes the host stage (end-of-submit host barrier)
    BarriersDstAll,      ///< Destination is ALL_COMMANDS
    BarriersDstTransfer, ///< Destination includes the transfer stage
    BarriersDstCompute,  ///< Destination includes the compute shader stage
    BarriersDstGraphics, ///< Destination includes a graphics stage (draw indirect to fragment)
    // Direct guest memory (direct storage buffers, on with the hypervisor;
    // Vulkan::DirectMemory).
    DirectBindings,        ///< Storage bindings bound as a window slice
    DirectBindingsWritten, ///< Of those, written ones
    DirectFallbackUnavailable,   ///< Legacy binding: no external memory host support or backing
    DirectFallbackUnmapped,      ///< Legacy binding: a page without memory
    DirectFallbackNonContiguous, ///< Legacy binding: not one host range
    DirectFallbackOutsideBacking, ///< Legacy binding: host range outside the DRAM backing
    DirectFallbackTooLarge,      ///< Legacy binding: over maxBufferSize
    DirectFallbackImport,        ///< Legacy binding: the window import failed
    DirectFallbackCap,           ///< Legacy binding: live window cap, nothing to retire
    DirectFallbackUnleasable,    ///< Legacy binding: a page another process owns (no lease)
    DirectFallbackMultiRange,    ///< Legacy binding: a multi-range (sparse/gather) binding
    DirectFallbackDemoted,       ///< Legacy binding: over demoted (class S) pages
    DirectFallbackRoOnly,        ///< Legacy binding: written, with EDEN_NX2_DIRECT_RO_ONLY=1
    DirectFallbackAlias,         ///< Direct bindings sent legacy: a legacy alias in the draw
    DirectHandoffPending,        ///< Demotes / alias fallbacks over pages with pending direct writes
    DirectUniformBindings,       ///< Uniform buffers bound as a window slice (D2)
    DirectWindowCreate,    ///< Windows imported
    DirectWindowCreateKib, ///< Their KiB
    DirectWindowDestroy,   ///< Windows destroyed (retired least recently used ones)
    DirectWindowsLive,     ///< Gauge: live windows (added once a frame)
    DirectWiredMib,        ///< Gauge: MiB of live windows (resident pages are wired)
    DirectPendingRanges,   ///< Gauge: ranges of recorded GPU writes not known run
    DirectPendingWaits,    ///< GPU-thread reads of guest memory that waited for GPU writes
    DirectPendingFlushes,  ///< Of those, the writes were still being recorded: submitted first
    DirectPendingWaitUs,   ///< Microseconds those waits took
    DirectFrontReads,      ///< Split front thread reads near pending GPU writes (not waited)
    DirectPendingWaitsPusher, ///< Of the pending waits, DMA pusher command reads
    DirectPendingWaitUsPusher, ///< Their microseconds
    DirectPointerWaits,    ///< Of the pending waits, storage buffer pointer words
    DirectClampHost,       ///< Native bindings cut where their host pages stop being consecutive
    DirectClampDemoted,    ///< Native bindings cut before the class S pages they would reach
    DirectConvertPages,    ///< Pages that became direct
    DirectConvertFlushes,  ///< Of the ranges, ones whose cached GPU writes were downloaded first
    DirectLegacyWrites,    ///< Legacy GPU writes marked over direct pages (must stay 0)
    DirectLegacySyncs,     ///< Cache buffer syncs that re-read direct pages from guest memory
    DirectLegacySyncKib,   ///< Their KiB
    DirectInline,          ///< Inline writes into direct pages recorded as window copies
    DirectDmaCopies,       ///< DMA copies into direct pages recorded as window copies
    DirectDmaClears,       ///< DMA clears of direct pages recorded as window fills
    DirectTexInvalidate,   ///< Images re-uploaded after a written direct binding over them
    DirectTexConflict,     ///< GPU-modified images under a written direct binding (kept)
    DirectLeaseRevokes,    ///< Acknowledged revocations (every vCPU flushed its TLB)
    DirectLeaseRevokeUs,   ///< Microseconds those acknowledgements took
    DirectProtects,        ///< Owned ranges protected or tightened (demand ownership)
    DirectUnprotects,      ///< Owned ranges unprotected or loosened at completion
    DirectClassGKib,       ///< KiB of class G (GPU-written) direct accesses noted
    DirectClassRKib,       ///< KiB of class R (GPU-read) direct accesses noted
    DirectGFaults,         ///< Guest faults into GPU-written direct pages
    DirectGWaitUs,         ///< Microseconds they waited for the GPU
    DirectRWriteFaults,    ///< Guest writes into GPU-read direct pages (demote to class S)
    DirectRWriteWaitUs,    ///< Microseconds they waited for the GPU
    DirectDemotes,         ///< Ranges demoted to class S
    DirectOwnedWriteWaits, ///< GPU-thread CPU writes into owned pages that waited
    // Deferred storage buffer pointers (D2 stage 1).
    PointerDeferred,       ///< Storage bindings made from a pending pointer word, bound direct
    PointerWaitOff,        ///< Pointer word waits: deferral off
    PointerWaitIndirect,   ///< Pointer word waits: a pointer read through a table
    PointerWaitNoBases,    ///< Pointer word waits: the shader has no host bases (push constants)
    PointerWaitOther,      ///< Pointer word waits: other (alias checks)
    PointerWaitLegacy,     ///< Deferred bindings that can't go direct: waited, made again
    PointerWaitLate,       ///< Deferred bindings sent legacy after all: waited, made again
    PointerWaitMoved,      ///< Pointer words that moved under a deferred binding: waited since
    // D3 stage 0 (EDEN_NX2_D3_STATS=1): what a GPU-VA table and a residency budget would face.
    D3ChunksFrame,         ///< Gauge: 2 MiB backing chunks direct bindings touched this frame
    D3DirectUnionMib,      ///< Gauge: MiB of chunks direct bindings touched since boot
    D3ReachUnionMib,       ///< Gauge: MiB of chunks any storage binding's range touched since boot
    D3LiveUnionMib,        ///< Gauge: MiB of the union of live windows (direct_wired_mib sums them)
    D3DeviceRemaps,        ///< Device (SMMU) mapping changes
    D3GpuRemaps,           ///< GPU VA mapping changes (the channel's)
    D3DemotedNative,       ///< Of the class S fallbacks, native ones (size a guess)
    D3DemotedKib,          ///< KiB of the class S fallback bindings
    D3Resolves,            ///< Storage bindings resolved for direct (TryDirectStorage)
    D3ResolveNs,           ///< Nanoseconds in TryDirectStorage + BindDirectStorage
    PointerChanges,        ///< Checked pointer/size words that changed after the binding
    PointerMisses,         ///< Of those, ones outside the bound window (CRITICAL)
    UboSnapshots,          ///< Compute uniform buffers whose pending bytes the GPU copied in
    UboSnapshotFallback,   ///< Uniform buffers over pending writes without a window: waited
    UboPendingGraphics,    ///< Graphics uniform buffers over pending writes (they wait)
    // D2: vertex and index buffers over direct pages bound as window slices.
    DirectVertexBindings,  ///< Vertex buffers bound as a window slice
    DirectIndexBindings,   ///< Index buffers bound as a window slice
    DirectViFallbackDemoted, ///< Legacy vertex/index binding: over class S pages
    DirectViFallbackPartial, ///< Legacy vertex/index binding: not every page direct
    DirectViFallbackWindow,  ///< Legacy vertex/index binding: no window (Resolve failed)
    DirectViFallbackOffset,  ///< Legacy vertex/index binding: slice offset or size over 32 bits
    // D2: query/report results and semaphore releases into direct pages on the GPU timeline.
    DirectReleases,        ///< Payload releases into direct pages recorded as window copies
    DirectQueryCopies,     ///< Query values copied on the GPU into windows (no cache buffer)
    DirectQueryFallback,   ///< Query values over direct pages without a window (CRITICAL)
    DirectHostWrites,      ///< Fencing-thread report/semaphore writes into direct pages, reserved
    DirectHostWritesUnguarded, ///< ... GPU work owned the bytes: written anyway (CRITICAL)
    // SDR: why pages become class S, and whether the
    // ownership that sent them there was real.
    DemoteRFault,          ///< Ranges demoted: guest write fault into class R
    DemoteRHost,           ///< ... kernel/HLE write into class R
    DemoteLegacyGpu,       ///< ... legacy GPU write over direct pages (texel, DMA, feedback)
    DemoteLegacyWritten,   ///< ... written legacy storage binding over direct pages
    DemoteLegacySync,      ///< ... cache buffer sync of direct pages (uniform, vertex, ...)
    RFaultReadPending,     ///< Class R write faults (guest or kernel/HLE) with a read in flight
    RFaultReadDone,        ///< ... with every read done (the releaser had not run yet)
    RFaultInReach,         ///< Of the pending ones, an exact-reach read (the bytes are read)
    RFaultGuessOnly,       ///< ... only reads with a guessed size (native: the GPU may not read it)
    RFaultGuessWaitUs,     ///< Microseconds the guessed-only ones waited
    RFaultGuessDemotes,    ///< Guessed-only ones that demoted (S1 keeps that for them)
    ClassRGuessKib,        ///< KiB of the class R leases with a guessed size (of class_r_kib)
    // SDR runtime-weighted gate: read-only storage bindings sent legacy over class S pages
    // (direct_fallback_demoted), by Shader::ReadBoundClass of their shader's reach (in that
    // order: static, bound, loop, wide, data, float, fallback, other), and their KiB.
    SGateHitsStatic,
    SGateHitsBound,
    SGateHitsLoop,
    SGateHitsWide,
    SGateHitsData,
    SGateHitsFloat,
    SGateHitsFallback,
    SGateHitsOther,
    SGateKibStatic,
    SGateKibBound,
    SGateKibLoop,
    SGateKibWide,
    SGateKibData,
    SGateKibFloat,
    SGateKibFallback,
    SGateKibOther,
    SGateWritten,          ///< Written storage bindings sent legacy over class S pages
    // SDR N1: lease churn, the class S cascade, sticky R leases.
    HvLeasePtes,           ///< Guest PTEs MarkLeased changed
    HvKicksMap,            ///< vCPU kick rounds (KickRunning): guest Map
    HvKicksUnmap,          ///< ... guest Unmap
    HvKicksProtect,        ///< ... guest protection change
    HvKicksCached,         ///< ... cache write/read protection (MarkCached)
    HvKicksTrace,          ///< ... read census traces
    HvKicksAck,            ///< vCPU kicks while acknowledging a lease revocation
    HvTlbFlushEntries,     ///< Guest entries through the TLB (or I-cache) flushing stub
    // The api path: guest TLB revocation through hv_vcpu_invalidate_tlb (Hv::Vm).
    HvTlbiCalls,           ///< hv_vcpu_invalidate_tlb calls that succeeded
    HvTlbiPages,           ///< ... pages they covered (a full invalidation counts 0)
    HvTlbiFallbacks,       ///< Revocations that took the kick path (no vCPU, error)
    HvTlbiKicksAvoided,    ///< Kick rounds (and lease bumps) the API calls replaced
    HvTlbiFlushAvoided,    ///< Guest entries that skipped the full flush a replaced bump forces
    HvTlbiPageEntries,     ///< Guest entries through the one-page flushing stub (own stale entry)
    HvTlbiNs,              ///< ns in hv_vcpu_invalidate_tlb
    HvKickNs,              ///< ns in hv_vcpus_exit (kick rounds and acknowledgement kicks)
    HvTlbiBbm,             ///< Map pages remapped to another page with break-before-make
    HvTlbiCross,           ///< Full invalidations for another thread's owed range (g_kick_cross)
    HvTlbiVerifyProbes,    ///< EDEN_NX2_HV_TLBI_VERIFY: revoked pages probed after the call
    HvTlbiVerifyHits,      ///< ... the probe still had the revoked access (stale entry)
    HvTlbiVerifyStale,     ///< ... and still had it 200 us later (confirmed)
    HvTlbiVerifySkipped,   ///< ... revocations not probed (guest thread, inconclusive run)
    HvTlbiVerifyControl,   ///< ... control probes, before the invalidation
    HvTlbiVerifyControlHits, ///< ... control probes that had the access (the checker sees)
    HvTlbiVerifySelfStale,   ///< ... per thread, a stale own entry the self-test made was seen
    HvTlbiVerifySelfCleared, ///< ... and the API call cleared it
    HvGuestNs,             ///< EDEN_NX2_HYPERVISOR_STATS: ns inside hv_vcpu_run, all vCPUs
    HvExitNs,              ///< ... ns from a run's exit to the next run in the same RunThread
    SDirtyKib,             ///< KiB of class S pages a legacy sync uploaded (CPU-written), per sync
    WouldPromoteKib,       ///< KiB of class S pages a legacy sync found clean (summed per sync)
    LeasedUnionKib,        ///< Gauge: KiB of owned ranges with a protection installed
    StickyEvictKib,        ///< KiB of settled sticky R leases lifted over the cap
    LeaseRevalidations,    ///< Drains of reported lease losses (RevalidateLeases)
    LeaseRevalidationOverflows, ///< ... over the report limit: everything revalidated
    LeaseLostGuestMap,     ///< Lease-loss reports: guest Map of another page (runs)
    LeaseLostGuestUnmap,   ///< ... guest Unmap of leased pages (runs)
    LeaseLostDevice,       ///< ... device (SMMU) map or unmap
    LeaseLostProtect,      ///< Guest protection changes over leased PTEs (leases kept, counted)
    LeaseForgotKib,        ///< KiB of settled sticky leases forgotten by revalidation
    LeaseRearmedKib,       ///< KiB of in-flight leases installed again by revalidation
    LeaseOrphanedKib,      ///< KiB of in-flight ranges whose device range was remapped (orphans)
    LeaseOrphanLostKib,    ///< KiB of orphans whose guest mapping changed too (not re-armable)
    // Direct memory provenance: each must read 0.
    LeaseMissUnattachedKib, ///< KiB of arming lease requests MarkLeased could not install: no
                            ///< owner, or its page table is not the hypervisor's
    LeaseMissUnmappedKib,  ///< ... no CPU backing, or no valid guest PTE at the owner's VA
    LeaseMissAliasedKib,   ///< ... other guest VAs map the backing page (admitting requests,
                           ///< also over bits set already; lowering never misses for it)
    AuditViolations,       ///< EDEN_NX2_DIRECT_AUDIT: mapped direct pages no lease protects
    DirectRetiredPages,    ///< Direct pages made plain again (Nx2Direct::Pages::Retire): device
                           ///< maps to an owner no lease protects, and the two below
    DirectStaleUnleasable, ///< Ranges HostRange found unleasable with direct bits set (healed)
    DirectConvertRaced,    ///< Conversions (EnsureDirect) a device remap made unleasable meanwhile
    LeaseMissPaKib,        ///< KiB of arming lease requests not installed: the device page or the
                           ///< guest PTE maps another backing page than the one resolved
    DirectRefusedLease,    ///< Direct uses refused: their lease missed (NoteGpuAccess false;
                           ///< also EDEN_NX2_DIRECT_TEST=nolease), the range demoted
    LeaseRearmMissedKib,   ///< KiB revalidation could not install again (made orphans)
    DirectBindNone,        ///< Direct storage bindings bound as none: no admission of their
                           ///< pass (BindDirectStorage; a tripwire, reads 0)
    OwnFastVoided,         ///< Known-armed admissions an access memo void sent to the locked path
    WriterRouteRemapRaced, ///< Shadow writer binds a device remap raced twice: legacy written path
    WriterRouteRemapRetries, ///< ... binds that took their second attempt (a remap, remapcheck)
    MappingGenerationWaitTimeouts, ///< Shadow writer generation reads still odd after 2 ms
                                   ///< (bind: legacy writer path; flush: published anyway)
    WriterWritebackWalks,  ///< Write-backs whose mapping generation moved: host range walked
    WriterWritebackOutsideWindow, ///< FlushWriteBacks outside a record window (tripwire: 0)
    DirectBindRerouted,    ///< Compute storage admissions refused (AdmitComputeStorage): legacy
    DirectReroutePasses,   ///< Compute updates run again for them (BindHostComputeBuffers)
    DirectRerouteDemoted,  ///< Compute slots re-routed because a uniform sync demoted them
    DirectLeaseRaced,      ///< Storage lease refusals a device remap since the resolve raced:
                           ///< nothing demoted, resolved and leased again
    DirectAdmissionStale,  ///< Direct storage binds without an admission of their pass (tripwire,
                           ///< reads 0): resolved and leased again at the bind
    // Commit 4: backing lifetime (DirectMemory::BackingChanged, KMemoryManager holds).
    AliasDemotedKib,       ///< KiB of direct device pages demoted: their backing got a guest alias
    RetireWaits,           ///< New mappings that waited for in-flight GPU work over their backing
    RetireWaitUs,          ///< ... microseconds waited
    RetireForgotKib,       ///< KiB of settled owned pages a mapping change forgot
    RetireOrphanedKib,     ///< KiB of in-flight owned pages a mapping change made orphans
    RetireHeldKib,         ///< KiB of unmapped pages held for in-flight GPU work (DeferClose)
    RetireReleasedKib,     ///< ... released once it completed (equals held at session end)
    MapRefUnderflows,      ///< Guest mapping counts that underflowed (pinned at 255; reads 0)
    RetireVoidCalls,       ///< Backing changes that took owned_mutex (an owned granule)
    RetireVoidSkips,       ///< ... of them with no owned page in the range (no void)
    RetireUnheldKib,       ///< KiB of in-flight unmapped pages outside the heap: not held
    LegacyWriteCutKib,     ///< KiB of written legacy bindings not demoted: outside their written bytes
    StickyGKib,            ///< KiB of completed GPU-written ranges kept armed as sticky R
    RedemoteRefreshSkippedGpu, ///< Re-demoted direct-written pages not refreshed: GPU writes in the cache
    // D3.2: GPU writes into cache copies (data guest memory gets only by a download), by site;
    // step 7 (deleting the download half) needs them all 0 from boot.
    LegacyGpuWriteStorage,     ///< Written storage bindings bound as cache copies
    LegacyGpuWriteMultiRange,  ///< ... multi-range storage segments
    LegacyGpuWriteTexel,       ///< Written texel/image buffers (graphics and compute)
    LegacyGpuWriteTfb,         ///< Transform feedback buffers
    LegacyGpuWriteObtain,      ///< ObtainBuffer users marking writes (image/buffer DMA, others)
    LegacyGpuWriteDma,         ///< DMA buffer copies carrying cache-only GPU data
    LegacyGpuWriteQuery,       ///< Query values copied into cache buffers
    LegacyGpuWriteBytes,       ///< Bytes of all of them
    GuestWrites,               ///< Canonical GPU-timeline guest writes (WriteGuest/CommitGuestWrite)
    GuestWriteBytes,           ///< ... their bytes
    DirectImageToGuest,        ///< Image-to-buffer DMAs into guest memory (D3.2)
    DirectImageToGuestBlocked, ///< ... cache copy instead: GPU-modified images over the bytes
    DirectConvertBlockedTexDownload, ///< Conversions to direct refused: a texture readback is queued
    DirectFallbackTexDownload, ///< ... of them in TryDirectStorage (bindings sent legacy)
    // D3.3 S0: CPU-hot pages and lease origins
    HotEventsRFault,           ///< Guest write faults into a range with a pending GPU read
    HotEventsHost,             ///< Kernel/HLE writes into a range with a pending GPU read
    HotNew,                    ///< Granules that became hot
    HotExpired,                ///< ... went cold again
    HotEvicted,                ///< ... pushed out by the 256 cap
    HotBulkSkipped,            ///< Events over more than 1 MiB (bulk writes, not rings)
    HotTableFull,              ///< Events cut short: all 256 granules hot this frame
    HotGranules,               ///< Gauge: hot 64 KiB granules
    HotPages,                  ///< Gauge: hot pages
    LeaseRKibStorage, LeaseRKibUniform, LeaseRKibGeometry, LeaseRKibUniformPatch,
    LeaseRKibObtainRead, LeaseRKibGuestWrite, LeaseRKibDmaSource,
    LeaseRKibDmaDest, LeaseRKibQuery, LeaseRKibSnapshot,
    LeaseGKibStorage, LeaseGKibUniform, LeaseGKibGeometry, LeaseGKibUniformPatch,
    LeaseGKibObtainRead, LeaseGKibGuestWrite, LeaseGKibDmaSource,
    LeaseGKibDmaDest, LeaseGKibQuery, LeaseGKibSnapshot,
    // D3.3 S1: shadow routes (bindings sent to a shadow by CPU-hot pages)
    ShadowRouteStorage, ShadowRouteGeometry, ShadowRouteObtain, ShadowRouteUniformPatch,
    ShadowRouteDmaSource, ShadowRouteAlias, ShadowSyncs, ShadowSyncKib,
    // D3.3 S5: writer routes
    WriterRouteDirect,         ///< Written storage bindings bound direct (cold pages)
    WriterRouteWriteback,      ///< ... over CPU-hot direct pages: shadow + write-back
    WriterRouteHotLegacy,      ///< ... over CPU-hot class S pages: legacy (until S2)
    WriterWritebacks,          ///< Write-backs recorded after a draw/dispatch
    WriterWritebackBytes,      ///< ... bytes
    WriterWritebackPassBreaks, ///< ... of graphics draws (a forced render pass break)
    WriterWritebackForced,     ///< ... into pages demoted meanwhile (window copy anyway)
    WriterWritebackRemapped,   ///< ... recorded into the bind's window, but its device range
                               ///< maps another backing now: no pending write noted (logged)
    WriterWritebackCancelled,  ///< ... of draws/dispatches never recorded (no shader ran)
    WriterWritebackReplacements, ///< Forced write-backs also copied into a replacement copy
    SGateWrittenNative,        ///< Writers over class S with a guessed (native) size
    SGateWrittenExact,         ///< ... with an exact size
    SGateWrittenRangeKib,      ///< ... KiB of their ranges
    SGateWrittenBytesKib,      ///< ... KiB they can write (written_size, else the range)
    // D3.2 handoff sizing (perf runs only): writers over class S, their provable reach
    SwGraphics, SwCompute,
    SwWriteBounded, SwWriteUnknown,                 ///< write reach (written_size / compute bound)
    SwReadBounded, SwReadNoSite, SwReadPointer, SwReadUnbounded, ///< read reach (read_bound)
    SwReadClassStatic, SwReadClassBound, SwReadClassLoop, SwReadClassWide, SwReadClassData,
    SwReadClassFloat, SwReadClassFallback, SwReadClassOther, ///< ... read-unknown ones by class
    SwProvable,                ///< both bounded: reach = max(write, read)
    SwReachLe4K, SwReachLe64K, SwReachLe1M, SwReachLe16M, SwReachOver16M, ///< ... its size
    SwReachSKib, SwReachDirectKib, SwReachPlainKib, ///< ... its pages by class
    SwReachHot,                ///< ... touching CPU-hot pages
    SwProvableSmall,           ///< ... ≤ 1 MiB and not hot (a handoff candidate)
    // Census (D3.3 demote sources): the first demote source of each 2 MiB granule, by source,
    // and those after the first 600 frames (Nx2Direct::DemoteSource order)
    FirstDemoteRoSync, FirstDemoteWriterSync, FirstDemoteLegacyWrite, FirstDemoteAlias,
    FirstDemoteMarkWritten, FirstDemoteRFault, FirstDemoteHostR, FirstDemoteLease, FirstDemoteR1,
    FirstDemoteLateRoSync, FirstDemoteLateWriterSync, FirstDemoteLateLegacyWrite,
    FirstDemoteLateAlias, FirstDemoteLateMarkWritten, FirstDemoteLateRFault, FirstDemoteLateHostR,
    FirstDemoteLateLease, FirstDemoteLateR1,
    // ... legacy read-only syncs over direct pages (the demoting ones), by reader (UploadSite)
    RoSyncUboGfx, RoSyncUboCompute, RoSyncSsboRo, RoSyncSsboRw, RoSyncTexBuf, RoSyncVertex,
    RoSyncIndex, RoSyncInline, RoSyncIndirect, RoSyncIndirectCopy, RoSyncDma, RoSyncMultiRange,
    RoSyncOverlapJoin, RoSyncCachedWrite, RoSyncOther,
    RoSyncKibUboGfx, RoSyncKibUboCompute, RoSyncKibSsboRo, RoSyncKibSsboRw, RoSyncKibTexBuf,
    RoSyncKibVertex, RoSyncKibIndex, RoSyncKibInline, RoSyncKibIndirect, RoSyncKibIndirectCopy,
    RoSyncKibDma, RoSyncKibMultiRange, RoSyncKibOverlapJoin, RoSyncKibCachedWrite, RoSyncKibOther,
    RoSyncLe4K, RoSyncLe64K, RoSyncLe256K, RoSyncOver256K, ///< ... by synced range size
    // Step A: read-only syncs over direct pages kept direct as per-use shadow copies (no demote),
    // their KiB, and the ones still demoting: sync over the cap, or the frame budget spent
    RoShadowSyncs, RoShadowKib, RoShadowOverCap, RoShadowOverBudget,
    // ... demoting as a recorded direct write is pending in the clipped range, the range was
    // shadow-copied this frame already, the frame's count budget is spent, or the reader can't
    // wait (not the recorder, or a site 3 read); and syncs skipped as the copy is current, or
    // not compared as the frame's compare budget is spent
    RoShadowPendingDemote, RoShadowRepeatDemote, RoShadowOverCount, RoShadowReaderDemote,
    RoShadowUnchangedSkip, RoShadowCmpOverBudget,
    // ... writers over class S with a provable reach: other bindings of the draw over its pages,
    // on the proven reach or only on the guessed range
    AliasReachRoStorage, AliasReachWStorage, AliasReachTexel, AliasReachUniform,
    AliasGuessRoStorage, AliasGuessWStorage, AliasGuessTexel, AliasGuessUniform,
    AliasNone,                 ///< ... none at all
    // D3.4: ownership bookkeeping
    OwnFast,                   ///< NoteGpuAccess calls without the ownership lock (known armed)
    OwnSlowNew,                ///< ... with it: a range not known (new or out of the memo)
    OwnSlowDisarm,             ///< ... a lowering in its granules/blocks since it was known
    OwnSlowHost,               ///< ... a kernel/HLE reservation over its pages
    OwnSlowPages,              ///< Pages the locked path looked at
    ReleaseQueue,              ///< Gauge: written ranges waiting for completion rules
    // GPU thread split queue (gpu_split.h): the front waiting for the back
    SplitDrains,               ///< Drains (Drain, DrainTo) that waited
    SplitDrainNs,              ///< Their nanoseconds
    SplitLagWaits,             ///< Entries that waited for the lag cap
    SplitSpaceNs,              ///< Nanoseconds the front waited for the lag cap or ring space
    // Draw prep (draw_prep.h)
    PrepPackets,               ///< Packets sent
    PrepBytes,                 ///< Their ring bytes
    PrepStoreRecords,          ///< Of them, guest memory stores kept for forwarding
    PrepPredictedHazards,      ///< Front reads over a queued writer (a drain with a back thread)
    PrepWildcardPackets,       ///< Packets that may write anything
    PrepNativeBackcalls,       ///< Synchronous calls for native indirect draws and dimensions
    PrepApplyNs,               ///< Nanoseconds the back spent applying packets
    PrepCaptureNs,             ///< Nanoseconds the front spent making them
    PrepBackcalls,             ///< Synchronous calls (all)
    PrepWildcardHazards,       ///< Of the hazards, only over a wildcard packet
    PrepForwardedReads,        ///< Front reads over queued stores only (forwarded)
    PrepFrontReads,            ///< Front reads checked
    PrepHazardGpfifo,          ///< Hazards by front read: GPFIFO entries
    PrepHazardSem,             ///< ... semaphores
    PrepHazardMme,             ///< ... MME DMA reads
    PrepHazardQmd,             ///< ... QMDs and launch descriptors
    PrepHazardCbuf,            ///< ... storage pointers the write prediction reads
    PrepHazardMem,             ///< ... other guest memory reads (macro parameter refreshes)
    PrepVerifyChecks,          ///< Verify: packets compared
    PrepMismatchRegs,          ///< ... register words that differed (3D and compute)
    PrepMismatchDraw,          ///< ... draw manager, indirect, texture or engine state
    PrepMismatchCbuf,          ///< ... constant buffer bind tuples
    PrepMismatchLaunch,        ///< ... compute launch state
    PrepMismatchForward,       ///< ... forwarded store bytes unlike guest memory
    PrepMissedHazard,          ///< ... back writes outside the packet's predicted writes
    PrepReleaseForwards,       ///< Front reads a queued release with a known value answers (no drain)
    PrepPendingFlushes,        ///< Front reads that sent the queued constant buffer stores early
    PrepStaleWildcards,        ///< Draws made wildcards by a stage's unknown stale bindings
    PrepFrontBusyNs,           ///< Worker: front time in command lists minus its waits
    PrepBackBusyNs,            ///< Worker: back time running entries (per batch)
    PrepFrontWaitNs,           ///< Worker: front waits (drains, calls, ring space, GPU writes)
    PrepBackIdleNs,            ///< Worker: back time between batches
    PrepDrainGpfifo,           ///< Worker: front drains by reason: GPFIFO entry reads
    PrepDrainSem,              ///< ... semaphore reads
    PrepDrainMme,              ///< ... MME DMA reads
    PrepDrainQmd,              ///< ... QMDs and launch descriptors
    PrepDrainBackcall,         ///< ... synchronous calls
    PrepDrainOther,            ///< ... anything else (storage pointers, ledger room)
    PrepFrontGpuWaits,         ///< Worker: front reads that waited for pending direct GPU writes
    PrepFrontGpuWaitUs,        ///< ... microseconds
    PrepBackcallWaitNs,        ///< Worker: front wait for synchronous calls (all)
    PrepNativeWaitNs,          ///< ... for the native indirect ones (urgent reads included)
    PrepUrgentCalls,           ///< Worker: calls the back ran between two packets, unqueued
    PrepUrgentWaitNs,          ///< ... front wait for them
    PrepFrontFlushSkips,       ///< Worker: buffer flush queries answered on the front (no GPU write)
    PrepBackRejects,           ///< Worker: dispatches whose shader the back rejected
    PrepUrgentNativeRead,      ///< Urgent calls by type: native indirect parameter reads
    PrepUrgentReleaseFences,   ///< ... fence releases (semaphore acquires)
    PrepUrgentQueryWait,       ///< ... report write waits (MME DMA reads over queries)
    PrepUrgentFlush,           ///< ... buffer cache flushes
    PrepUrgentMustFlush,       ///< ... buffer cache flush queries
    PrepUrgentSemRelease,      ///< ... pending semaphore release lookups
    PrepBackcallNativeCan,     ///< Synchronous calls by type: native indirect preflights
    PrepBackcallNativeCapture, ///< ... native indirect captures (dimensions copies too)
    PrepBackcallFlush,         ///< ... cache flushes and flush queries the back must order
    PrepBackcallOther,         ///< ... anything else
    PrepQueryFenceMade,        ///< Report waits that made the fence for an unfenced report
    PrepNativeCanHits,         ///< Native indirect preflights answered on the front (cached)
    PrepNativeCanMismatch,     ///< Inline/verify: a cached preflight unlike the back's answer
    PrepNativeTokens,          ///< Native indirect captures sent as packets (front tokens)
    PrepNativeTokenDrains,     ///< Token reads that drained to their capture packet
    PrepNativeFrontReads,      ///< Token reads answered on the front (GPU done, staging read)
    PrepNativeTokenNull,       ///< Captures the back could not make (the front predicted one)
    PrepFrontDirtySkips,       ///< Buffer flush queries the back's GPU-modified pages answered
    PrepFrontDirtyUnder,       ///< Verify: front flush answers clean where the back flushes (bug)
    PrepFrontDirtyOver,        ///< Verify: front flush answers dirty where the back has nothing
    PrepFencesAsync,           ///< Acquire fence releases sent as packets (not waited for)
    PrepNativeBindingMisses,   ///< Front preflights a storage binding not yet seen sent back
    // Worker: buffer flush queries (MustFlushRegion) the cheap front test (FrontClean) left.
    PrepMfQueries,             ///< ... all of them (before the precise test: each was an urgent call)
    PrepMfSummaryHit,          ///< ... why: the GPU-modified page summary hit a page of the range
    PrepMfOutside,             ///< ... the range reaches past the summary's pages (unknown)
    PrepMfDirectNotQuiet,      ///< ... direct pages, DirectMemory::WritesQuiet false, because:
    PrepMfDirectSpan,          ///< ... the pend tree can't say (across granules, outside it)
    PrepMfDirectStamp,         ///< ... a stamp over its granule/block above free_through
    PrepMfDirectGpu,           ///< ... the last direct write tick is past the known GPU tick
    PrepMfDirectWindow,        ///< ... a record window is open
    PrepMfDirectLate,          ///< ... a late span may hold the last tick
    PrepMfBufferDirty,         ///< Precise (buffer cache lock): a GPU-modified range over the bytes
    PrepMfBufferDirtyDirect,   ///< ... of those, on direct pages
    PrepMfSummaryCoarse,       ///< Precise: the summary's page hit, no range over the bytes
    PrepMfLockMiss,            ///< Precise: the buffer cache lock stayed taken (asked the back)
    PrepMfDirectPending,       ///< Precise: a pending direct write over the bytes (dirty)
    PrepMfDirectClean,         ///< Precise: no pending direct write over the bytes
    PrepMfDirectUnsure,        ///< Precise: a tick only the back can place (asked the back)
    PrepMfFrontDirty,          ///< Answered on the front: dirty
    PrepMfFrontClean,          ///< Answered on the front: clean
    PrepMfBackDirty,           ///< Asked the back (urgent call): dirty
    PrepMfBackClean,           ///< ... clean
    PrepMfByNativeParams,      ///< Queries by caller: native indirect parameters (TryNativeGpu...)
    PrepMfByMacroParams,       ///< ... macro parameters continued in an entry of their own
    PrepMfByStreamParams,      ///< ... parameters read word by word (synchronize_parameters)
    PrepMfByEntry,             ///< ... command list entries on GPU-written pages
    PrepMfByMme,               ///< ... MME DMA reads
    PrepMfByQmd,               ///< ... QMDs (compute launches)
    PrepMfBySem,               ///< ... semaphore words
    PrepMfByCond,              ///< ... render condition reads
    PrepMfByOther,             ///< ... any other
    PrepMfAllAsBuffer,         ///< Queries with the texture bit, GPU accuracy not high: buffer only
    PrepFlushPreciseSkips,     ///< Worker: buffer flushes the precise front test skipped
    PrepFrontPreciseOver,      ///< Verify: the precise front answer dirty where the back has nothing
    // Worker: front wait time by type (sampled as the waits' counts).
    PrepDrainGpfifoNs,         ///< Drains: GPFIFO entry reads
    PrepDrainSemNs,            ///< ... semaphore reads
    PrepDrainMmeNs,            ///< ... MME DMA reads
    PrepDrainQmdNs,            ///< ... QMDs and launch descriptors
    PrepDrainBackcallNs,       ///< ... synchronous calls
    PrepDrainOtherNs,          ///< ... anything else
    PrepDrainWildcardNs,       ///< Drains to a wildcard packet (any read type)
    PrepUrgentNativeReadNs,    ///< Urgent calls: native indirect parameter reads
    PrepUrgentReleaseFencesNs, ///< ... fence releases
    PrepUrgentQueryWaitNs,     ///< ... report write waits
    PrepUrgentFlushNs,         ///< ... buffer cache flushes
    PrepUrgentMustFlushNs,     ///< ... buffer cache flush queries
    PrepUrgentSemReleaseNs,    ///< ... pending semaphore release lookups
    PrepBackcallNativeCanNs,   ///< Synchronous calls: native indirect preflights
    PrepBackcallNativeCaptureNs, ///< ... native indirect captures
    PrepBackcallFlushNs,       ///< ... cache flushes and flush queries
    PrepBackcallOtherNs,       ///< ... anything else
    PrepBackcallCondRender,    ///< Synchronous calls by type: AccelerateConditionalRendering
    PrepBackcallDirectUse,     ///< ... TakeDirectUseSinceFence (fence manager)
    PrepBackcallTfb,           ///< ... HasDrawTransformFeedback
    PrepBackcallSurfaceCopy,   ///< ... AccelerateSurfaceCopy (2D blits, compute copies)
    PrepBackcallInvalidate,    ///< ... cache invalidation and ownership queries
    PrepBackcallOwner,         ///< ... ownership descriptions (diagnostics)
    PrepBackcallCondRenderNs,  ///< ... their wait times
    PrepBackcallDirectUseNs,
    PrepBackcallTfbNs,
    PrepBackcallSurfaceCopyNs,
    PrepBackcallInvalidateNs,
    PrepBackcallOwnerNs,
    // Wildcard packets by cause.
    PrepWildUnknownGfx,        ///< Draws whose program set has no signature yet
    PrepWildSigGfx,            ///< Draws whose signature writes outside storage buffers
    PrepWildTfb,               ///< Draws with transform feedback
    PrepWildCompute,           ///< Dispatches: no signature, or writes outside storage buffers
    PrepWildDma,               ///< Block-linear DMA copies
    PrepWildBlit,              ///< 2D blits
    PrepWildUpload,            ///< Block-linear inline uploads
    PrepStaleResolved,         ///< Stages whose unknown bindings a published signature resolved
    PrepShaderRemovals,        ///< Shader cache removals (their programs' signatures turn unknown)
    // Back: packet time by kind (sampled one of 64, scaled) and the sampled packets (scaled).
    PrepBackNsDraw,
    PrepBackNsDrawIndirect,
    PrepBackNsDrawTexture,
    PrepBackNsClear,
    PrepBackNsDispatch,
    PrepBackNsSync,
    PrepBackNsOther,
    PrepBackNDraw,
    PrepBackNDrawIndirect,
    PrepBackNDrawTexture,
    PrepBackNClear,
    PrepBackNDispatch,
    PrepBackNSync,
    PrepBackNOther,
    PrepBurnBackN,             ///< EDEN_NX2_BURN_BACK_NS: draw packets the back burned time on
    PrepBurnFrontN,            ///< EDEN_NX2_BURN_FRONT_NS: draw packets the front burned time on
    BurnGuestN,                ///< EDEN_NX2_BURN_GUEST_NS: guest presents burned time on
    // Back: packet time by guest channel (bind id 0..6, 7: 7 and above or none; sampled as the
    // by-kind time) and the sampled packets (scaled).
    PrepBackChNs0,
    PrepBackChNs1,
    PrepBackChNs2,
    PrepBackChNs3,
    PrepBackChNs4,
    PrepBackChNs5,
    PrepBackChNs6,
    PrepBackChNs7,
    PrepBackChN0,
    PrepBackChN1,
    PrepBackChN2,
    PrepBackChN3,
    PrepBackChN4,
    PrepBackChN5,
    PrepBackChN6,
    PrepBackChN7,
    PrepNativeCopies,          ///< Native dimension copies sent as packets (not waited for)
    PrepNativeCopyFailed,      ///< ... the back could neither copy nor write them (stale words)
    PrepFlushForwardedSkips,   ///< Worker flush queries and flushes over bytes queued inline
                               ///< stores cover (the reader overlays them; they clear the range)
    PrepSemHzOther,            ///< Semaphore read hazards (drains) by the queued writer: other
    PrepSemHzGpu,              ///< ... a draw or dispatch
    PrepSemHzQuery,            ///< ... a query that is no payload release (report, counter)
    PrepSemHzPayload,          ///< ... a payload release's 16 bytes, not its released word
    PrepSemHzFence,            ///< ... a fence callback's write (SetFenceFootprint)
    PrepSemHzReduction,        ///< ... a read-modify-write release (Reduction)
    PrepSemHzDma,              ///< ... a DMA, blit or block linear upload
    PrepSemHzNative,           ///< ... a native dimensions copy
    PrepSemHzInline,           ///< ... an inline store too big to forward
    PrepSemHzCbuf,             ///< ... a constant buffer store too big to forward
    PrepSemHzReductionFenced,  ///< ... a fence-path reduction (never: semaphore reads pass them)
    PrepVerifyFailed,          ///< 1 in every frame line once a draw prep failure latched (level)
    PrepWorkerOracle,          ///< Worker: front answers checked against the back (one of 4096)
    PrepWorkerUnder,           ///< ... the back disagreed: the front's answer was unsafe (bug)
    PrepCompletionWaits,       ///< Front reads that waited for a fence callback's write
    PrepDeviceBounded,         ///< Ranges over more device pieces than kept: bounding range
    PrepStaleOverflow,         ///< Stages with too many stale storage ranges: made unknown
    PrepSemReleaseFront,       ///< Pending semaphore release lookups made on the front
    PrepUnorderedDma,          ///< DMA accelerator requests on the front (should stay 0)
    PrepBackExceptions,        ///< Packets the back dropped on an exception (not a shader's)
    PrepPageTableFront,        ///< Worker: page table changes made on the front
    PrepPageTableDrains,       ///< ... over pages in use: after a drain of the back
    PrepMfDirtyKept,           ///< Front GPU-modified answers kept (dirty, no removal since)
    PrepDeviceKept,            ///< Multi-piece GPU-to-device translations kept (no walk)
    PrepDevicePieces,          ///< ... made from contiguous runs (MaxContinuousRange pieces)
    PrepDeviceWalks,           ///< ... made by a page walk (GetSubmappedRange)
    PrepSigPublishedDropped,   ///< Signatures published by draws the back dropped (cond. render)
    PrepSigMissDropped,        ///< Unknown draws: the back dropped the set's draws, no pipeline
    PrepSigMissNoPipeline,     ///< ... the back's draws of the set found no pipeline
    PrepSigMissOther,          ///< ... no reason noted (not run by the back yet in this generation)
    PrepReducePredicted,       ///< Reductions released as predicted values (no semaphore drain)
    PrepReduceMispredict,      ///< ... the back made another value (a failure, latched)
    PrepReduceUnpredWildcard,  ///< Reductions not predicted: a wildcard is the newest record
    PrepReduceUnpredWriter,    ///< ... a writer or a non-inline (or partial) store is the newest
    PrepReduceUnpredAwaiting,  ///< ... a fence callback write over the word is queued or waits
    PrepReduceUnpredNoBase,    ///< ... no live inline store over the word
    PrepReduceUnpredSplit,     ///< ... the word is not one device range
    PrepReduceUnpredRelease,   ///< ... a release (its value may land at its fence) is the newest
    PrepReduceUnpredNotDirect, ///< ... the word is not direct (the back reduces at the fence)
    PrepReduceKilled,          ///< 1 once a mispredict turned predictions off (level)
    PrepSigDroppedLookupMiss,  ///< Dropped draws whose set got no signature (not published)
    PrepReduceUnpredNdUnmapped,    ///< prep_reduce_unpred_not_direct by case: word unmapped
    PrepReduceUnpredNdNotPromoted, ///< ... its page not direct (never promoted)
    PrepReduceUnpredNdDemoted,     ///< ... its page demoted
    PrepReduceFenced,          ///< Reductions the front bound to the fence path (word not direct)
    PrepReduceFencedFlip,      ///< ... whose word the back found direct (kept to the fence path)
    PrepSemSkipFenced,         ///< Parking semaphore reads that passed a fence-path reduction
                               ///< (no drain), once per read
    PrepSigDroppedMissInfos,   ///< Dropped draws, no exact built pipeline: a program not in the cache
    PrepSigDroppedMissNoPipeline, ///< ... no pipeline for the full key
    PrepSigDroppedMissUnbuilt, ///< ... the key's pipeline not built (its infos used)
    PrepSigDroppedMissOther,   ///< ... the key's build failed
    PrepSigDroppedTranslateQueued, ///< ... no pipeline: a translation queued (once per key)
    PrepSigDroppedTranslated,  ///< ... published from such a translation
    PrepDrainBacklogWords,     ///< Worker drains: ring words written and not consumed (sum)
    PrepDrainTargetWords,      ///< ... ring words up to the drain's position (sum)
    PrepDrainBackAsleep,       ///< ... drains that found the back asleep (back_waiting)
    SemAcquireParks,           ///< Ampere semaphore acquires that parked their channel
    SemAcquireParkNs,          ///< ... nanoseconds from park to resume (sum)
    SemAcquireResumeWake,      ///< ... resumed by the waiter latch (a write met it and woke)
    SemAcquireResumePoll,      ///< ... resumed by a read (or a pending release) that met it,
                               ///< no gate passed (SemAcquireResumeGate: one passed)
    PrepSemParkGated,          ///< Parked acquire checks skipped: the back had not passed the
                               ///< fence-path reduction their last read did not drain to
    PrepSigDroppedProgramMade, ///< Dropped draws: a program not in the cache, its info made
    PrepSigDroppedNotReady,    ///< ... reads met pending direct GPU writes, or a translation's
                               ///< environments would need a flush (retried)
    PrepSigDroppedTranslateFailed, ///< ... queued translations that failed (null result; with
                                   ///< detach and pool failures retried up to 3 times)
    PrepSigDroppedProgramBusy, ///< ... a program's bytes would need a flush (not made, retried)
    PrepSigDroppedEnvMismatch, ///< ... a translation whose environment reads this draw's differ
    PrepSemProvisionalDrains,  ///< Parking acquire reads that matched after passing a fence-path
                               ///< reduction: drained to it and read again
    PrepParkFlushSkipped,      ///< Parks gated on a fence-path reduction whose command list end
                               ///< did not call FlushCommands (EndCommandEpoch instead)
    PrepParkFlushPaid,         ///< ... still parked after the gate opened: the submit made then
    SemAcquireParkMaxNs,       ///< The longest park resumed in the frame (max, not a sum)
    SemAcquireParksOver1ms,    ///< Parks resumed after more than 1 ms
    SemAcquireResumeGate,      ///< Parks resumed by a read after the back passed their gate
    PrepGateWakes,             ///< Back: wakes of the GPU thread at a parked acquire's gate
    PrepT3NoWorker,            ///< Dropped-draw translations not queued: no translation worker
    PrepT3NotNative,           ///< ... programs not native or not lowered
    PrepT3NoReuse,             ///< ... shader reuse off (no recorded reads to check)
    PrepT3InFlight,            ///< ... another one in flight
    PrepT3FailCap,             ///< ... the key failed 3 times
    PrepT3DetachFailed,        ///< ... failures: environments that did not detach
    PrepT3PoolTooLarge,        ///< ... failures: a texture pool past Detach's limit
    PrepT3VariantCap,          ///< ... environment variants of the key at their cap
    PrepNostorePublished,      ///< Dropped draws published from store-free proofs (no pipeline)
    PrepNostoreUnprovenStore,  ///< Programs scanned (once each) without proof: a memory store
    PrepNostoreUnprovenCflow,  ///< ... control flow (indirect, absolute, a target outside)
    PrepNostoreUnprovenDecode, ///< ... a word that does not decode
    PrepNostoreContradict,     ///< Store-free programs whose pipeline infos write memory (bug)
    PrepNostoreMissStore,      ///< Dropped draws without a pipeline, not store-free: a store
    PrepNostoreMissCflow,      ///< ... control flow
    PrepNostoreMissOther,      ///< ... a word that does not decode, or not scanned
    PrepSigMissStale,          ///< Unknown draws: a signature whose programs were written,
                               ///< remapped, or have a queued write over them
    PrepSigDepWildPending,     ///< Signatures used while a wildcard writer was queued
    PrepRemovalEntries,        ///< Shader cache entries marked for removal (code written)
    PrepRemovalSameCode,       ///< ... registered again at the address with the same hash
    PrepSigDepCopyPending,     ///< Signatures not used: a copy without a bound was queued
    PrepParkEpochOnly,         ///< Gated parks whose command list end closed the command epoch
                               ///< without a submit (EndCommandEpoch): a submit is owed
    PrepParkOwedPaidIdle,      ///< ... owed submits made when the back went idle
    PrepParkOwedPaidOther,     ///< ... made elsewhere: a CPU readback's early submit request at
                               ///< the epoch end, or a gate that opened while the acquire waits
    PrepParkOwedDeferred,      ///< Owed submits not made at back idle: a ZPass epoch is open
    PrepParkOwedPaidZpass,     ///< Owed submits made before the first ZPass draw/clear after
    /// Direct writes made (DirectWritePointer passed every gate) though the usage bitmap marked a
    /// range used: its uses had all run (IsRangeBusy false). Once per upload.
    DirectAcceptRangeFree,
    // DirectRejectInUse split by the command buffer the latest unrun use of the range is recorded
    // in (Scheduler::RecordedTick):
    DirectRejectCurOwed,   ///< The current one, while a park epoch's submit is owed (SubmitOwed)
    DirectRejectCur,       ///< ... the current one, no submit owed
    DirectRejectInflight,  ///< A submitted one the GPU has not finished
    UseRangeHull,          ///< Buffer use lists full of unrun uses collapsed into one hull
    // GPU split waits (gpu_split.cpp)
    SplitBackWakes,        ///< Back: wakes of the sleeping front
    SplitSleepsLag,        ///< Front sleeps (ulock waits) for the lag cap
    SplitSleepsSpace,      ///< ... for ring space
    SplitSleepsDrain,      ///< ... in drains
    SplitWakeTimeouts,     ///< Front sleeps that ran out (1 ms safety net)
    SplitWakeTargetMetAfterTimeout, ///< ... and found the target met, no wake claimed: a lost
                                    ///< wake, or the back between its store and its wake
    // Multi-range storage resolution (VirtualRangeCache)
    RangeFastpath,         ///< Bindings MaxContinuousRange proved one device range (no lookup)
    VrcHit,                ///< VirtualRangeCache lookups of the same address and size
    VrcHitPrefix,          ///< ... of a smaller size than an entry kept (its segments cut)
    VrcMissSize,           ///< ... of a known address with another size (walked)
    VrcMissNew,            ///< ... of an address not kept (walked)
    VrcInvalidated,        ///< Entries dropped (unmaps, overflow, the size limit)
    VrcPagesWalked,        ///< 4 KiB pages the walks of the misses covered
    VrcWalksGfx,           ///< Misses for graphics bindings
    VrcWalksCompute,       ///< ... for compute bindings
    // Native array draws (Maxwell3D::TryNativeArrayDraw)
    NativeArrayDraws,            ///< DrawArrays macros drawn from a capture of their parameters
    NativeArrayRejectReplay,     ///< ... left to the macro: shadow RAM replay
    NativeArrayRejectXfb,        ///< ... transform feedback on
    NativeArrayRejectDrawState,  ///< ... an index count written (its END draws indexed)
    NativeArrayRejectTopology,   ///< ... a topology other than points, lines, strips, triangles
    NativeArrayRejectMapping,    ///< ... parameters unmapped or across a page
    NativeArrayRejectCapture,    ///< ... no capture
    NativeArrayMaterialized,     ///< Their vertex first and count retired by a waiting read
    NativeArrayMismatch,         ///< verify: command count or first (words 0, 2) differ
    NativeArrayZeroCounts,       ///< pre/direct/verify: the flushed count is 0
    NativeArrayMismatchMesh,     ///< verify: the mesh group count (word 4) differs from the count
    NativeArrayMismatchOnes,     ///< verify: word 1, 5 or 6 is not 1
    NativeArrayMismatchOther,    ///< verify: the base instance (word 3) or the pad (word 7) differs
    NativeArrayVerified,         ///< verify: commands compared (their copy done)
    NativeArrayVerifyDropped,    ///< verify: commands never compared (too many pending)
    // GPU back thread trims (always on)
    BackTrimKickBatches,  ///< bit 1: kick rounds made as one hv_vcpus_exit of the running vCPUs
    BackTrimPublishSkips, ///< bit 2: PrepPublishGraphics calls skipped (inputs of a kept one)
    // Array capture groups (EDEN_NX2_ARRAY_CAPTURE_GROUP)
    ArrayGroupPrefetch, ///< array snapshots copied ahead in a capture's pass break
    ArrayGroupHits,     ///< array captures that took one (no pass break)
    ArrayGroupMisses,   ///< array captures that broke the pass (CaptureNative's copy)
    ArrayGroupWasted,   ///< snapshots copied ahead and dropped unused
    ArrayGroupReobtain, ///< misses whose obtains spanned a submit: direct sources obtained again
    ArrayGroupMismatch, ///< verify: hits whose words 0, 2, 4 differ from an ungrouped copy's
    ArrayGroupVerified, ///< verify: hits compared (both copies done)
    ArrayGroupVerifyDropped, ///< verify: hit checks evicted uncompared (MAX_CHECKS pending)
    /// The first pass-window serial bump that ended a group window, by BreakReason (in its
    /// order), then by a draw that may write memory (Scheduler::BumpPassWindow).
    ArrayGroupEndUpload,
    ArrayGroupEndClear,
    ArrayGroupEndQuery,
    ArrayGroupEndIndexCompute,
    ArrayGroupEndGuestCompute,
    ArrayGroupEndTexture,
    ArrayGroupEndReadback,
    ArrayGroupEndAttachmentChange,
    ArrayGroupEndWfi,
    ArrayGroupEndSubmit,
    ArrayGroupEndHelperBlit,
    ArrayGroupEndOther,
    ArrayGroupEndDrawWrite,
    // EDEN_NX2_SKIP_ALIAS_COPIES (diagnostic: the image may be wrong)
    SkipAliasCopies,    ///< alias copies (TextureCache::SynchronizeAliases) not recorded
    SkipAliasCopyBytes, ///< ... their bytes (blocks of the source format)
    ArrayGroupReobtainCap, ///< grouped captures whose re-obtains hit the cap: one ungrouped capture
    // GPU front thread trims (always on)
    FrontTrimMfSummaryDirty,   ///< bit 1: native-parameter flush queries the page summary answered
    FrontTrimMfSummaryChecked, ///< ... of them, sampled: the precise answer read too (decided)
    FrontTrimMfSummaryPrecise, ///< ... and it was dirty as well (the back has data there)
    FrontTrimOverlayRanged,    ///< bit 2: front read overlays that walked only Check's hit range
    BackTrimPublishEarlySkips, ///< Back trim bit 4: graphics publishes returned early
    NativeCaptureDiscontig,    ///< native captures refused: mapped, not device-contiguous
    FrontTrimOverlayMismatch,  ///< bit 2, verify: ranged overlays unlike the full walk
    BackTrimEarlyMismatch,     ///< back bit 4, verify: sampled early skips whose signature differs
    FrontTrimQmdSkip,          ///< bit 4: launch descriptor reads that took the grid natively
    FrontTrimQmdInline,  ///< ... their dispatches the copy's inline fallback made direct
    FrontTrimQmdFailed,  ///< ... not dispatched: the copy failed (latched unless injected)
    FrontTrimQmdCheck,   ///< EDEN_NX2_FRONT_TRIMS_CHECK: ... compared with a drained read
    FrontTrimQmdMismatch, ///< ... unlike it (bytes other than the grid, or the grid's source)
    FrontTrimQmdCheckFailed, ///< ... a failed copy's (handled: not dispatched), not a mismatch
    FaultDimsCopyInjected,   ///< EDEN_NX2_FAULT_DIMS_COPY: worker dims copies made to fail
    RtClipWidthHits,         ///< RT clip width: render target lookups taken at the clip
                             ///< width (an existing image or level of that shape)
    RtClipWidthSkipOther,    ///< ... narrower clip, not taken: linear, 3D, MSAA or scaled
    RtClipWidthSkipOffset,   ///< ... the surface clip's x or y is not 0
    RtClipWidthSkipHeight,   ///< ... the clip height is not the register height
    RtClipWidthSkipPad,      ///< ... the register width is not the clip width's block padding
    RtClipWidthSkipNone,     ///< ... no image or level of the clip shape at the address
    RtClipWidthSkipFb,       ///< ... taken, then given back: it would shrink the render area
    RtClipWidthSkipLayout,   ///< ... found, not taken: block size, tile spacing or samples differ
    RtClipWidthFeedbackOverlap,  ///< ... draws sampling a level and layer a clip-width target
                                 ///< would take or has (given back before the lookup)
    RtClipWidthFeedbackDisjoint, ///< ... draws sampling only other levels or layers of its image
    RtClipWidthSkipFeedback, ///< ... not taken: an overlap draw gave this target back for good
    RtClipWidthSyncTToP,     ///< ... alias syncs copying a clip-width target into another image
    FullClearDeniedAspect,   ///< Full-geometry clears of a bound
                             ///< target not invalidating it (a channel or aspect not cleared)
    HvReadBlockOver2ms,      ///< Guest CPU core reads (ThreadManager::ReadMemory) blocked over
                             ///< 2 ms
    HvReadBlockMaxUs,        ///< ... the longest in the frame (max, not a sum)
    RtClipWidthOverlapAfter, ///< RT clip width: clip-width targets still over a sampled
                             ///< level and layer after the lookup (the gate: must stay 0)
    RtClipWidthBlocked,      ///< ... targets given back for good (the list's size; a level)
    GuestPtrMemoHits,        ///< Guest pointer memo: handle word and TIC/TSC reads served
                             ///< from a remembered host page pointer
    GuestPtrMemoMissPage,    ///< ... served after a lookup: another page than remembered
    GuestPtrMemoMissGen,     ///< ... served after a lookup: same page, a newer mapping generation
    GuestPtrMemoFallbackPending,  ///< ... read as before: the page tables changed during both
                                  ///< waits for pending direct GPU writes
    GuestPtrMemoFallbackShim,     ///< ... read as before: the syncpoint shim's page
    GuestPtrMemoFallbackStraddle, ///< ... read as before: the read crosses a 4 KiB page
    GuestPtrMemoFallbackUnbacked, ///< ... read as before: no host pointer (unmapped, sparse,
                                  ///< unbacked) or device page tables being rewritten
    GuestPtrMemoChecks,      ///< EDEN_NX2_GUEST_PTR_MEMO=verify: memo reads compared with a read
                             ///< as before
    GuestPtrMemoMismatch,    ///< ... unlike it (the first 16 logged)
    IdlePollHits,            ///< idle polls that saw the interrupt
    IdlePollTimeouts,        ///< ... that ran out (the core then blocked)
    IdlePollNs,              ///< ... ns spent polling
    IdlePollDenied,          ///< ... polls the budget denied a slot
    IdlePollBudgetExit,      ///< ... that ended because the budget shrank (the core then blocked)
    IdlePollWaits,           ///< ... wait steps (YIELD, ISB or WFE) between the flag checks
    IdleGapLt5,              ///< ... idle gaps (Idle entry to the interrupt noticed, polled or
                             ///< not, with the switch not 0): under 5 us
    IdleGap5To10,            ///< ... 5 to 10 us
    IdleGap10To20,           ///< ... 10 to 20 us
    IdleGap20To50,           ///< ... 20 to 50 us
    IdleGap50To100,          ///< ... 50 to 100 us
    IdleGap100To250,         ///< ... 100 to 250 us
    IdleGapGe250,            ///< ... 250 us or more
    ProcCpuUs,               ///< Process CPU time (user + system, proc_pid_rusage) in us, set
                             ///< at each present of the perf window (the frame line's delta)
    ProcEnergyNj,            ///< ... process energy (ri_energy_nj) in nJ
    XferRefImage,            ///< Fast-path ownership transfers refused (TryTransferGpuOwnership,
                             ///< XferRefusal::TexQuery): a GPU-modified image in the range
    XferRefQuery,            ///< ... no such image, but unsynced query results
    XferRefQueryFinal,       ///< ... of these: every unsynced query's final value on the CPU
    XferRefQueryHost,        ///< ... of these: some still needing the host
    QrwOrdered,              ///< Ordered reads (GPU thread) of read faults whose last transfer
                             ///< was refused for unsynced query results only
    QrwOrderedPopNs,         ///< ... ns from the push until the GPU thread popped them, summed
    QrwOrderedBackNs,        ///< ... ns from that pop until the back started them, summed
    QrwOrderedFlushNs,       ///< ... ns of their FlushRegion, summed
    QrwOrderedHostSync,      ///< ... of these: the query cache asked for a host sync
    QrwOrderedIdle,          ///< ... of these: the pipeline idle at the push (every queued
                             ///< command signalled, the split's back drained)
    QrwOrderedIdleNs,        ///< ... their ns from the push until the guest core had the result
    QrwOrderedBusy,          ///< ... of these: work queued ahead at the push
    QrwOrderedBusyNs,        ///< ... their ns from the push until the guest core had the result
    HwGpuPopWaits,           ///< EDEN_NX2_WAKE_STAMPS: blocking host waits (the condition unmet
                             ///< when reached), ten counters per site. The GPU thread's queue pop
                             ///< (PopWait, nothing pending)
    HwGpuPopLt5,             ///< ... its blocked time (wait start to running again): under 5 us
    HwGpuPop5To10,           ///< ... 5 to 10 us
    HwGpuPop10To20,          ///< ... 10 to 20 us
    HwGpuPop20To50,          ///< ... 20 to 50 us
    HwGpuPop50To100,         ///< ... 50 to 100 us
    HwGpuPop100To250,        ///< ... 100 to 250 us
    HwGpuPopGe250,           ///< ... 250 us or more
    HwGpuPopNotified,        ///< ... of these: woken after a notify (stamped just before it)
    HwGpuPopNotifyNs,        ///< ... their notify-to-running ns, summed
    HwGpuParkWaits,          ///< ... the same for the GPU thread's semaphore park (WaitForWake)
    HwGpuParkLt5,
    HwGpuPark5To10,
    HwGpuPark10To20,
    HwGpuPark20To50,
    HwGpuPark50To100,
    HwGpuPark100To250,
    HwGpuParkGe250,
    HwGpuParkNotified,
    HwGpuParkNotifyNs,
    HwBackSleepWaits,        ///< ... the same for the split back thread's sleep (BackLoop)
    HwBackSleepLt5,
    HwBackSleep5To10,
    HwBackSleep10To20,
    HwBackSleep20To50,
    HwBackSleep50To100,
    HwBackSleep100To250,
    HwBackSleepGe250,
    HwBackSleepNotified,
    HwBackSleepNotifyNs,
    HwFrontSpaceWaits,       ///< ... the same for the GPU thread's ring sleep (WaitForConsumed)
    HwFrontSpaceLt5,
    HwFrontSpace5To10,
    HwFrontSpace10To20,
    HwFrontSpace20To50,
    HwFrontSpace50To100,
    HwFrontSpace100To250,
    HwFrontSpaceGe250,
    HwFrontSpaceNotified,
    HwFrontSpaceNotifyNs,
    HwPushSyncWaits,         ///< ... the same for the guest core's pushed command (PushCommand)
    HwPushSyncLt5,
    HwPushSync5To10,
    HwPushSync10To20,
    HwPushSync20To50,
    HwPushSync50To100,
    HwPushSync100To250,
    HwPushSyncGe250,
    HwPushSyncNotified,
    HwPushSyncNotifyNs,
    HwVkWorkerWaits,         ///< ... the same for the Vulkan worker's wait for a chunk
    HwVkWorkerLt5,
    HwVkWorker5To10,
    HwVkWorker10To20,
    HwVkWorker20To50,
    HwVkWorker50To100,
    HwVkWorker100To250,
    HwVkWorkerGe250,
    HwVkWorkerNotified,
    HwVkWorkerNotifyNs,
    HwFenceWaitWaits,        ///< ... the same for the fencing thread's wait for a fence
    HwFenceWaitLt5,
    HwFenceWait5To10,
    HwFenceWait10To20,
    HwFenceWait20To50,
    HwFenceWait50To100,
    HwFenceWait100To250,
    HwFenceWaitGe250,
    HwFenceWaitNotified,
    HwFenceWaitNotifyNs,
    GpuHotWaitHits,          ///< EDEN_NX2_GPU_HOT_WAIT: GPU thread polls that saw their wake
    GpuHotWaitTimeouts,      ///< ... that ran out (the thread then blocked)
    GpuHotWaitNs,            ///< ... ns spent polling
    BackHotWaitHits,         ///< EDEN_NX2_BACK_HOT_WAIT: GPU back thread polls that saw their wake
    BackHotWaitTimeouts,     ///< ... that ran out (the thread then slept)
    BackHotWaitNs,           ///< ... ns spent polling
    VkWorkerSleeps,          ///< Vulkan worker waits for a chunk that found none queued (it slept)
    VkWorkerNotifies,        ///< ... DispatchWork's notifies of a sleeping worker
    VkWorkerHotHits,         ///< Vulkan worker hot wait: polls that saw a chunk pushed
                             ///< (poll outcomes; wakes avoided: vkworker_notifies across phases)
    VkWorkerHotTimeouts,     ///< ... that ran out (the worker then went to its sleep)
    VkWorkerHotNs,           ///< ... ns spent polling
    PollEndTier0,            ///< EDEN_NX2_WAKE_STAMPS (CountCpuTier): idle poll ends on a CPU of
                             ///< perf level 0 (hw.perflevel0, the fastest)
    PollEndTier1,            ///< ... level 1
    PollEndTier2,            ///< ... level 2 or lower, or unknown
    BackTier0,               ///< ... the GPU back thread, once per present while it runs
    BackTier1,
    BackTier2,
    GpuTier0,                ///< ... the GPU (front) thread, once per present while it runs
    GpuTier1,
    GpuTier2,
    FrontDescChecks,         ///< Native indirect preflight on the front (FrontStorageSafe):
                             ///< storage descriptor reads (16 bytes each, two 8-byte reads)
    FrontDescCheckNs,        ///< ... ns of their front reads (the indirect table word's too;
                             ///< perf mode only)
    FrontDescLedgerRecords,  ///< ... ledger records those reads' checks scanned
    FrontDescOverlays,       ///< ... queued-store overlays those reads applied
    SsboMemoHits,            ///< Storage descriptor reads through a host page memo
                             ///< (switch removed): always 0
    SsboMemoMiss,            ///< ... always 0
    SsboMemoChecks,          ///< ... always 0
    SsboMemoMismatch,        ///< ... always 0
    ReportPackets,           ///< Query reports recorded (QueryCacheBase::CounterReport calls)
    ReportNs,                ///< ... ns spent in them (counter ticks)
    AckWaits,                ///< Lease revocation acknowledgements that waited for a vCPU (one
                             ///< per vCPU waited for)
    AckWaitNs,               ///< ... ns spent in those waits
    // TryTransferGpuOwnership calls whose first try of both cache locks failed, by outcome: the
    // transfer made, refused for unsynced query results, for GPU-modified images, the locks not
    // got (retry timed out, a CachedWriteLock waiter, or no retry), refused by the buffer cache.
    XferRetryOk,
    XferRetryQuery,
    XferRetryImage,
    XferRetryTimeout,
    XferRetryOther,
    XferRetryNsOk,           ///< ... the ns they spent retrying the locks, by the same outcomes
    XferRetryNsQuery,
    XferRetryNsImage,
    XferRetryNsTimeout,
    XferRetryNsOther,
    NoattPasses,             ///< Render passes begun on a framebuffer without attachments
    NoattRestarts,           ///< ... draws that needed a larger render area than their pass had
                             ///< (restarted with the framebuffer's full area)
    NoattOutside,            ///< ... draws recorded whose bound reaches past their
                             ///< pass's render area (Scheduler::CheckNoattDraw)
    FrontDescIndexHits,      ///< Front descriptor index: the front_desc_checks' ledger checks
                             ///< that took their records from the index
    FrontDescIndexFallbacks, ///< ... that scanned all records though it was used (a read over
                             ///< more lists than it looks at)
    FrontDescNewestRecords,  ///< The front_desc_checks' ledger records beside Check's
                             ///< (front_desc_ledger_records): NewestWriterEnd's,
    FrontDescOverlayRecords, ///< ... Overlay's
    FrontDescFallbackRecords, ///< ... of Check's, NewestWriterEnd's and Overlay's, the ones a
                              ///< scan took though the index was used
    FrontDescWideRecords,     ///< ... the ones the index took from its wildcard/wide list
    // EDEN_NX2_ARRAY_CAPTURE_HOIST: grouped array capture misses inside an active render pass
    CaptureHoisted,             ///< copies recorded in the upload command buffer (no pass break)
    CaptureHoistRefusedTick,    ///< ... broke the pass: a source's last GPU write may be in the
                                ///< current command buffer
    CaptureHoistRefusedCpu,     ///< ... broke the pass: a source had a CPU write to sync
    CaptureHoistVerifyChecks,   ///< verify: hoisted snapshots compared with an in-place copy
    CaptureHoistVerifyMismatch, ///< ... whose words 0, 2, 4 differ (the first 16 logged)
    // Pipeline driver compiles a draw waited for (promoted, PipelineBuildJob)
    DemandBuildWaits,           ///< such builds finished
    DemandBuildQueueNs,         ///< ... ns from the first promotion to the build start (0 when
                                ///< it started before)
    DemandBuildRunNs,           ///< ... ns of the builds themselves
    DemandBuildBusy,            ///< promotions queued with every pipeline worker busy (no
                                ///< worker waiting for work)
    // Render passes an upload ended (BreakReason::Upload), by the code that asked: the buffer
    // upload's UploadSite, then image uploads
    UploadBreakSiteUboGfx, UploadBreakSiteUboCompute, UploadBreakSiteSsboRo, UploadBreakSiteSsboRw,
    UploadBreakSiteTexBuf, UploadBreakSiteVertex, UploadBreakSiteIndex, UploadBreakSiteInline,
    UploadBreakSiteIndirect, UploadBreakSiteIndirectCopy, UploadBreakSiteDma,
    UploadBreakSiteMultiRange, UploadBreakSiteOverlapJoin, UploadBreakSiteCachedWrite,
    UploadBreakSiteOther, UploadBreakSiteTexture,
    // ... by bytes copied (unknown: a barrier or copy that noted none, UploadBreakNote)
    UploadBreakSizeLe256, UploadBreakSizeLe4K, UploadBreakSizeLe64K, UploadBreakSizeGt64K,
    UploadBreakSizeUnknown,
    // ... by why no shadow snapshot took it (UploadBreakWhy order)
    UploadBreakWhyTooLarge, UploadBreakWhyGpuWritten, UploadBreakWhyNotReadOnly,
    UploadBreakWhyPartialDirty, UploadBreakWhyShadowOff, UploadBreakWhyNoShadow,
    UploadBreakWhyOther, UploadBreakWhyUnnoted,
    // ... by why it was not reordered into the upload command buffer (UploadReorderFail order)
    UploadBreakReorderBusy, UploadBreakReorderPending, UploadBreakReorderOff,
    UploadBreakReorderNotStream, UploadBreakReorderNotTried,
    // svcSleepThread with a positive timeout (steady clock ns from the call)
    GuestSleeps,               ///< such sleeps
    GuestSleepRequestedNs,     ///< ... their requested ns
    GuestSleepActualNs,        ///< ... ns until the thread ran again
    GuestSleepOvershootNs,     ///< ... sum of max(0, actual - requested)
    GuestSleepOverLt50Us,      ///< ... overshoot under 50 us
    GuestSleepOverLt200Us,     ///< ... under 200 us
    GuestSleepOverLt1Ms,       ///< ... under 1 ms
    GuestSleepOverGe1Ms,       ///< ... 1 ms or more
    GuestSleepWoken,           ///< ... of them made runnable by a wait end (SetState)
    GuestSleepRunnableNs,      ///< ... ns until it was runnable again
    GuestSleepWakeOvershootNs, ///< ... sum of max(0, runnable - requested)
    GuestSleepReqLe20Us,       ///< ... requested 20 us or less
    GuestSleepReqLe50Us,       ///< ... up to 50 us
    GuestSleepReqLe100Us,      ///< ... up to 100 us
    GuestSleepReqLe1Ms,        ///< ... up to 1 ms
    GuestSleepReqGt1Ms,        ///< ... more than 1 ms
    DescIdCacheHits,           ///< TIC/TSC ID arrays: unchanged TIC/TSC entries whose
                               ///< sampler/image view ID was read from the table's ID array
                               ///< (verify: compared with the map's)
    DescIdCacheMisses,         ///< ... changed or first-read entries: ID resolved and stored
    DescIdCacheMismatch,       ///< ... verify: array ID unlike the map's (the first 16 logged)
    SsboBindMemoHits,          ///< EDEN_NX2_SSBO_BIND_MEMO: storage binding resolves whose
                               ///< binding and direct decision were the slot's previous ones
                               ///< (verify: compared with TryDirectStorage's)
    SsboBindMemoMisses,        ///< ... the others (through TryDirectStorage)
    SsboBindMemoMismatch,      ///< ... verify: a reused decode or decision unlike the fresh one
                               ///< (the first 16 logged)
    SsboBindMemoDecodeHits,    ///< ... binds whose binding was decoded from the same words before
                               ///< (verify: compared)
    SsboBindMemoTouch,         ///< ... hits that marked their window used (DirectMemory::Resolve)
    SsboBindMemoBackoff,       ///< ... resolves of a slot in backoff (no hit in 64 of its own
                               ///< misses: no memo for its next 64..1024 resolves), through
                               ///< TryDirectStorage (verify: would-be, memo used and compared)
    SsboBindMemoBackoffLost,   ///< ... verify: hits in a would-be backoff (lost with 1)
    // EDEN_NX2_DRAWPREP_STATS: storage binding resolves (TryDirectStorage, null bindings left
    // out), graphics and compute, bound direct or demoted (legacy): resolves; of those, pointer
    // word, size word and write flag equal to the stage and slot's previous resolve; of those,
    // also its memory manager, GPU and device mapping generations and direct_state_gen unchanged.
    SsboBindGfxDirectResolved, SsboBindGfxDirectSame, SsboBindGfxDirectValid,
    SsboBindGfxDemotedResolved, SsboBindGfxDemotedSame, SsboBindGfxDemotedValid,
    SsboBindCsDirectResolved, SsboBindCsDirectSame, SsboBindCsDirectValid,
    SsboBindCsDemotedResolved, SsboBindCsDemotedSame, SsboBindCsDemotedValid,
    // EDEN_NX2_DRAWPREP_STATS: Ampere semaphore acquires that parked their channel...
    SemParks,
    // ... resumed, by what released them (SemRelease order)
    SemParkReleasePayload, SemParkReleaseFenceReport, SemParkReleaseReduction,
    SemParkReleaseQmd, SemParkReleaseReadGate, SemParkReleaseRead,
    SemParkAlreadyKnown,  ///< ... parked while a live draw prep ledger record over the word (a
                          ///< store's or release's value) or a queued max reduction met them
    SemResumeBackIdleNs,  ///< Back idle ns within 50 us after a resume (overlapping windows merged)
    // EDEN_NX2_DRAWPREP_STATS: host waits for the GPU timeline on the GPU back thread that
    // blocked (MasterSemaphore::Wait, WaitGpuTick, sparse bind fences), by the outermost
    // HostWaitClassScope (HostWaitClass order): waits, then their us.
    BackWaitBufferN,      ///< ... legacy buffer downloads (BufferCache::DownloadBuffer(s)Memory)
    BackWaitBufferUs,
    BackWaitQueryN,       ///< ... query readbacks (WaitQueryWrites, query cache FlushRegion syncs)
    BackWaitQueryUs,
    BackWaitOrderedReadN, ///< ... ordered guest reads and flushes deferred to the back (gpu_thread)
    BackWaitOrderedReadUs,
    BackWaitOtherN,       ///< ... any other (Finish of DMA/inline copies, fences, indirect reads)
    BackWaitOtherUs,
    // EDEN_NX2_DRAWPREP_STATS: RasterizerVulkan::DispatchCompute (any thread; the back's with the
    // split), each ns charged to the innermost CsPhaseScope open then (CsPhase order). Compare
    // with prep_back_ns_dispatch (the back's sampled packet time, also in ns).
    CsDispatches,     ///< DispatchCompute calls timed
    CsTotalNs,        ///< ... their whole time (= the sum of the cs_*_ns parts below)
    CsBindNs,         ///< ... buffer and image binding: state, resolves, FillImageViews, host binds
                      ///< (not those of storage buffers direct or over class S: cs_bind_direct_ns,
                      ///< cs_bind_demoted_ns)
    CsMarkWrittenNs,  ///< ... write tracking: MarkWrittenBuffer, direct written ranges, redemotes
    CsSyncNs,         ///< ... buffer syncs and shadow copies, image refreshes (uploads), write-backs
    CsDescNs,         ///< ... descriptor queue, image descriptor pushes, descriptor buffer writes
    CsBarrierNs,      ///< ... pre-dispatch hazards and barriers, render pass exits, upload barriers
    CsFlushNs,        ///< ... FlushWork and FlushCaching at its start (guest-write invalidations)
    CsRestNs,         ///< ... the rest (pipeline lookup, locks, indirect setup, recording)
    CsBindDirectNs,   ///< ... binding of storage buffers that resolve direct (their resolve and
                      ///< host bind; cs_bind_ns keeps the other binding work)
    CsBindDemotedNs,  ///< ... binding of storage buffers over class S pages (resolve, host bind)
    CsMarkWrittenCalls, ///< Write marks in timed dispatches (MarkWrittenBuffer, direct writes)
    CsMarkWrittenBytes, ///< ... their bytes
    // EDEN_NX2_DRAWPREP_STATS: storage binding resolves over class S (demoted) pages, by the frames
    // since the newest guest write with GPU reads in flight on their 64 KiB granules
    // (Nx2Direct::Pages::ConflictAge).
    SsboDemotedAge0,     ///< ... this frame
    SsboDemotedAge1,     ///< ... 1 frame ago
    SsboDemotedAge2to7,
    SsboDemotedAge8to63,
    SsboDemotedAge64Plus,
    SsboDemotedAgeNever, ///< ... none recorded (demoted by a legacy sync or write, an alias rule)
    // EDEN_NX2_DRAWPREP_STATS: guest-write invalidation ranges (RasterizerVulkan::InnerInvalidation,
    // FlushCaching's joined device ranges), by what their pages hold before the invalidation.
    GwRanges,          ///< Ranges
    GwNoInterest,      ///< ... no cached buffer, image or direct page
    GwBufferOnly,      ///< ... cached buffers only
    GwImageOnly,       ///< ... cached images only
    GwDirectOnly,      ///< ... direct pages only
    GwMulti,           ///< ... more than one of those
    GwNs,              ///< InnerInvalidation's ns (the classification left out)
    GwNoInterestNs,    ///< ... texture and buffer cache WriteMemory ns of the no-interest ranges
    // EDEN_NX2_DRAWPREP_STATS: storage binding resolves over class S pages (TryDirectStorage's
    // demoted branch, as ssbo_demoted_age_*), split graphics / compute and read-only / written
    // (Gfx/Cs, Rd/Wr order).
    SsboDemotedGfxRd, ///< Resolves
    SsboDemotedGfxWr,
    SsboDemotedCsRd,
    SsboDemotedCsWr,
    SsboDemotedHoldsGfxRd, ///< ... whose demoting rule (that of the range's first class S page,
    SsboDemotedHoldsGfxWr, ///< Pages::FirstDemoteRule) holds again now: a direct write pending
    SsboDemotedHoldsCsRd,  ///< (ro_pending), GPU-written cache bytes (writer_sync, legacy_write,
    SsboDemotedHoldsCsWr,  ///< alias, mark_written), CPU-dirty with GPU uses in flight (r_fault,
                           ///< host_r)
    SsboDemotedLapsedGfxRd, ///< ... whose rule could be checked and no longer holds (the rest:
    SsboDemotedLapsedGfxWr, ///< unknown and the other ro_* rules, not checkable at a resolve)
    SsboDemotedLapsedCsRd,
    SsboDemotedLapsedCsWr,
    SsboDemotedCpuDirtyGfxRd, ///< ... CPU-written since their last sync (the buffer cache's
    SsboDemotedCpuDirtyGfxWr, ///< tracker: CPU-modified)
    SsboDemotedCpuDirtyCsRd,
    SsboDemotedCpuDirtyCsWr,
    // ... by the rule that demoted the range's first class S page (Nx2Direct::Pages::DemoteRule
    // order).
    SsboDemotedRuleUnknown,
    SsboDemotedRuleRoReader,
    SsboDemotedRuleRoCap,
    SsboDemotedRuleRoPending,
    SsboDemotedRuleRoRepeat,
    SsboDemotedRuleRoCount,
    SsboDemotedRuleRoBudget,
    SsboDemotedRuleRoOther,
    SsboDemotedRuleWriterSync,
    SsboDemotedRuleLegacyWrite,
    SsboDemotedRuleAlias,
    SsboDemotedRuleMarkWritten,
    SsboDemotedRuleRFault,
    SsboDemotedRuleHostR,
    SsboDemotedRuleLease,
    // EDEN_NX2_DRAWPREP_STATS: compute storage write marks (BindHostComputeBuffers: direct,
    // legacy and writeback) by where their extent came from (Binding::SizeSource order): the
    // descriptor's size word, the shader (constant-offset reach or the dispatch's write bound),
    // the 8 MiB guess (no size word), a native pointer's guess (to its mapping's end, 64 MiB).
    CsWrittenExactBytes,
    CsWrittenShaderBytes,
    CsWrittenGuess8MBytes,
    CsWrittenGuess64MBytes,
    // ... guest read faults into class G pages (DirectMemory::WaitOwnership) by the source of the
    // newest compute direct write mark over their 64 KiB granule (None: no compute mark there).
    GReadFaultMarkExact,
    GReadFaultMarkShader,
    GReadFaultMarkGuess8M,
    GReadFaultMarkGuess64M,
    GReadFaultMarkNone,
    GReadFaultMarkExactUs, ///< ... their us waiting (same order)
    GReadFaultMarkShaderUs,
    GReadFaultMarkGuess8MUs,
    GReadFaultMarkGuess64MUs,
    GReadFaultMarkNoneUs,
    // EDEN_NX2_DRAWPREP_STATS: storage binding resolves (Update{,Compute}StorageBuffers), one in
    // 64 timed (n: timed resolves, ns: their time; ns / n per resolve), graphics then compute,
    // by path: over class S (TryDirectStorage's demoted branch, then the legacy resolve:
    // FindBuffer, multi-range), direct from the SSBO_BIND_MEMO memo, direct by the full
    // TryDirectStorage, legacy for another reason (CPU-hot, unmapped, ...). The DRAWPREP_STATS
    // bookkeeping of the demoted branch (ssbo_demoted_*) is left out.
    SsboResolveGfxDemotedN,
    SsboResolveGfxDemotedNs,
    SsboResolveGfxDirectMemoN,
    SsboResolveGfxDirectMemoNs,
    SsboResolveGfxDirectFullN,
    SsboResolveGfxDirectFullNs,
    SsboResolveGfxOtherN,
    SsboResolveGfxOtherNs,
    SsboResolveCsDemotedN,
    SsboResolveCsDemotedNs,
    SsboResolveCsDirectMemoN,
    SsboResolveCsDirectMemoNs,
    SsboResolveCsDirectFullN,
    SsboResolveCsDirectFullNs,
    SsboResolveCsOtherN,
    SsboResolveCsOtherNs,
    // ... of the timed demoted ones, the host bind that follows (BindHost{Graphics,Compute}
    // StorageBuffers: shadow, sync and upload, usage, write mark, host bind), graphics, compute.
    SsboResolveGfxDemotedBindN,
    SsboResolveGfxDemotedBindNs,
    SsboResolveCsDemotedBindN,
    SsboResolveCsDemotedBindNs,
    // EDEN_NX2_DRAWPREP_STATS: write marks in timed dispatches (cs_mark_written_calls) whose bytes
    // were all marked GPU-written in the current tick already (legacy: BufferCache::gpu_marks;
    // direct: DirectMemory's pending write stamps), and their bytes.
    CsMarkRepeatCalls,
    CsMarkRepeatBytes,
    // Dropped-draw signatures (PipelineCache::FindPrepStageInfos): Refresh calls on the copy of
    // the graphics key that found a consumed dirty flag set (VertexInput, ViewportSwizzles,
    // Blending); the flags are restored so the next real draw still refreshes that state.
    PrepRefreshTookDirty,
    // Framebuffer::CreateFramebuffer: framebuffers whose attachments have different layer counts
    // (with the most layers, the default, the driver writes the extra layers of a smaller one
    // past its image; EDEN_NX2_FB_MIN_LAYERS takes the fewest).
    FbLayerMismatch,
    // Tegra::Texture::TextureHeaderIndex at bind time (TextureCache::FillImageViews,
    // VisitImageView): Switch 2 view handles past the pool read as a header byte offset.
    TexHeaderOffsetRemaps,
    // EDEN_NX2_DRAWPREP_STATS: query value and timestamp copies (QueryCacheRuntime::SyncValues)
    // that lost destination bytes to a later one of the same SyncValues (dropped in whole or
    // part: one vkCmdCopyBuffer must not have overlapping destinations), and the destination
    // buffers that needed the byte splitter for that (a partial overlap, not only copies to the
    // same address and size).
    QcopyDstOverlap,
    QcopyDstPartial,
    // ... transfer barriers SyncValues recorded before copies to words an earlier copy since
    // the last barrier wrote (KosmicKrisp batches copies across calls unordered).
    QcopyCrossBarrier,
    // EDEN_NX2_DRAWPREP_STATS: async download pops (BufferCache::PopAsyncBuffers) with
    // downloads, the device pages they wrote through WriteBackDownload,
    // and the 64-byte chunks those left alone for collected CPU writes not applied yet.
    PopLands,
    PopPages,
    PopMaskedChunks,
    // EDEN_NX2_DRAWPREP_STATS: read-only native table-pointer storage bindings (an indirect
    // offset; EDEN_NX2_TABLE_PTR_REACH_MIB) whose mapping run is longer than 64 MiB, compute and
    // graphics, per bind (decoded or reused); and the longest such run in MiB since the start (a
    // level, not per frame).
    TablePtrOver64MCs,
    TablePtrOver64MGfx,
    TablePtrRunMaxMib,
    // EDEN_NX2_DRAWPREP_STATS: render enable condition reads (Maxwell3D's Conditional, IfEqual,
    // IfNotEqual ReadBlock of the compare, which flushes every cache over it), and their ns.
    CondReadN,
    CondReadNs,
    // EDEN_NX2_DRAWPREP_STATS: shadow binding attempts (BufferCache::TryShadowBinding) per bind
    // site (UploadSite of the caller: index, vertex, graphics uniform, compute uniform, graphics
    // storage, compute storage), and of those the ones a clean range would skip: not busy (left
    // to SynchronizeBuffer) with no CPU-modified and no untracked page (CpuCoverage, evaluated
    // only for this count), so the sync would change nothing.
    ShadowTryIndex,
    ShadowTryVertex,
    ShadowTryUboGfx,
    ShadowTryUboCs,
    ShadowTrySsboGfx,
    ShadowTrySsboCs,
    ShadowCleanIndex,
    ShadowCleanVertex,
    ShadowCleanUboGfx,
    ShadowCleanUboCs,
    ShadowCleanSsboGfx,
    ShadowCleanSsboCs,
    // EDEN_NX2_DRAWPREP_STATS: compute storage binds over class S (demoted) pages that take the
    // legacy host bind (BindHostComputeBuffers), by binding size.
    CsDemotedBindLe256K,
    CsDemotedBindLe4M,
    CsDemotedBindLe16M,
    CsDemotedBindLe64M,
    CsDemotedBindGt64M,
    // EDEN_NX2_DRAWPREP_STATS: KiB of Switch 2 sparse blocks that got memory for a write whose
    // bytes were all zero (Nx2BackSparseWrite; a block nobody wrote reads zero already), since the
    // start (a level, not per frame: most land at boot).
    SparseZeroBackedKib,
    // EDEN_NX2_SYNC_FAST=verify: fast verdicts the old path contradicted: a word skipped as
    // clean whose clear pass changed state (WordManager::ForEachModifiedRange), a range found
    // clean before the busy test whose SynchronizeBuffer still found something to upload or
    // demote (TryShadowBinding), a CPU write whose published GPU-modified page bits were clear
    // over GPU-modified ranges (BufferCache::WriteMemory).
    SyncFastVerifyWord,
    SyncFastVerifySync,
    SyncFastVerifyPages,
    // Cached stores (Tegra::MemoryManager::WriteBlockCached) that took the single-page path (one
    // translation and a copy).
    StoreFastHits,
    // RasterizerVulkan::InnerInvalidation: guest-write ranges the
    // buffer cache got with an end left exact (GPU-modified buffer data in that end's 32-byte
    // block's page), and ranges its 32-byte blocks joined into a neighbour (one WriteMemory less).
    InvalExactAdds,
    InvalBlockJoins,
    // EDEN_NX2_SYNC_FAST=verify: the fast verdicts checked (sync_fast_verify_* out of these): clean
    // words whose clear pass ran, clean ranges whose SynchronizeBuffer ran, CPU writes under clear
    // published page bits.
    SyncFastCheckWord,
    SyncFastCheckSync,
    SyncFastCheckPages,
    // EDEN_NX2_DRAWPREP_STATS: pre-wait spins (Kernel::Nx2WaitSpin) before mutex waits
    // (ArbitrateLock's KConditionVariable::WaitForAddress): the tag
    // changed, the call returned success without sleeping.
    LockSpinHit,
    LockSpinTimeout,     ///< ... the window ran out (the thread then waited as before)
    LockSpinInterrupted, ///< ... the core was interrupted (the thread then waited as before)
    LockSpinCreditSkip,  ///< ... not tried: the thread's spins rarely paid off lately (credit 0)
    LockSpinStale,       ///< ... the change was in stale CPU backing: the coherent read still
                         ///< satisfied the wait (the thread then waited as before)
    // EDEN_NX2_DRAWPREP_STATS: scheduler lock acquires that found it held
    // (KAlignedSpinLock::Lock).
    SchedLockContended,
    SchedLockSleeps, ///< ... of these: they slept in the host kernel after the spin
    SchedLockWaitNs, ///< ... ns from the first try until they held it, summed
    // EDEN_NX2_DRAWPREP_STATS: trivial texture prepares (FillImageViews) that are an image's
    // first use in the frame by any path (insertion, LRU touch, draw: all stamp); and the
    // collector's relinks of lazily stamped images (ForEachItemBelowLazy).
    LruFirstTouches,
    LruLazyRelinks,
    // EDEN_NX2_DRAWPREP_STATS: lazy collector walks (ForEachItemBelowLazy) that ended at a
    // recent list tick, and walks that ended on their 512-item budget with items left;
    // collector visits that kept the image (decoding, costly load outside
    // aggressive mode, a download outside high-priority mode), which use up the walk's 10/20/40.
    LruWalkStopFresh,
    LruWalkStopBudget,
    GcVisitKept,
    // Always on the line (after the EDEN_NX2_DRAWPREP_STATS block): nvdrv GPU VA allocations the
    // FlatAllocator placed itself (AllocSpace / MapBufferEx without FIXED; NVN mostly picks fixed
    // addresses). Decides whether the nvdrv half of the allocator fixes matters for a title.
    GpuVaAllocs,
    // Always on the line: sparse backings on host threads (nx2:gpu BackSparseWrite) that found
    // the guest page table lock taken (and then waited, bounded); those that gave up past the
    // bound, leaving the block unbacked and the write's part on it dropped; writes dropped because
    // another thread's backing of a block they need did not end within the bound (or gave up);
    // collector images kept because their download's sparse write was dropped (retried later).
    SparseLockContended,
    SparseLockDrops,
    SparseWaitDrops,
    GcSparseKept,
    // Rare fault paths (fix_census_counters, the `nx2census_fix` line).
    DirtyCollectSplit, ///< CPU writes collected for the GPU that crossed a 2 KiB transform page
    CpuWriteRemarked,  ///< CPU stores marked again: a cache tracked their page between mark and store
    BufferScrubOther,  ///< Bindings of a deleted buffer cleared on channels other than the bound one
    DescRingGuardWaits, ///< Descriptor payload frames reused before the worker ran them (waited)
    SwBlitFallback,     ///< 2D engine blits the rasterizer didn't take (software blitter)
    SwBlitRefused,      ///< 2D blits refused for a format that can't be decoded (Fermi2D, blitter)
    // Early query read: read faults whose transfer was refused only for query results
    // (no GPU-modified image) and that went on without the ordered read (ArmHypervisor).
    HvReadQeEarly,       ///< Served without the ordered read
    HvReadQeWait,        ///< ... after waiting for the page's report fences due soon
    HvReadQeWaitUs,      ///< us spent in those waits
    HvReadQeWaitTimeout, ///< Waits that ran out (the ordered read follows)
    HvReadQeFar,         ///< Nothing due soon on the page: no wait
    HvReadQeLanded,      ///< The page's fences were all released since they were looked up
    HvReadQeUnfenced,    ///< A report of the page may not be fenced yet (ordered read)
    HvReadQeUnknown,     ///< No pending report write found for the page (ordered read)
    HvReadQeRefused,     ///< The transfer past the queries was refused (ordered read)
    HvReadQeFinal,       ///< A final value not written yet on the page (ordered read)
    HvReadQeTickUnknown, ///< A fence made but not queued yet in the walk (ordered read)
    HvReadQeStillCached, ///< Transferred, but another cache keeps the page protected
    // Read buffer wait: ordered reads of read faults hand the tick a buffer download would
    // wait for back instead of waiting on the GPU back thread; the vCPU waits and faults again.
    HvReadBw,            ///< Ordered reads that may be deferred
    HvReadBwDeferred,    ///< ... deferred (the download would have waited): vCPU waits
    HvReadBwUs,          ///< us spent in those waits
    HvReadBwSubmit,      ///< ... of which the tick was not submitted yet (submit requested)
    HvReadBwTimeout,     ///< Waits that ran out (the retry's ordered read waits for the rest)
    HvReadQeGapMaxUs,    ///< Longest fault-to-resume time of an early read, from its first
                         ///< transfer try (max, not a sum). Not hv_read_block_max_us: that
                         ///< one times only the ordered reads (ThreadManager::ReadMemory)
    HsRedFenced, ///< EDEN_NX2_HANDOFF_STATS: fenced reductions sent (word not direct at the front)
    HsRedPredicted, ///< ... with a value predicted from the front value chain
    HsRedUnseeded, ///< ... without (the chain has no value for the word yet)
    HsRedChecked, ///< back: predicted ones checked where they write
    HsRedMismatch, ///< ... that made another value than predicted
    HsRedBaseDiff, ///< ... that read another old value than the chain had (another writer)
    HsChainWords, ///< words the chain started tracking
    HsChainSeeds, ///< chain values taken from a reduction the back made
    HsChainWrRelease, ///< payload releases over a chain word (the chain takes the payload)
    HsChainWrOther, ///< other front-known writes over a chain word (the chain drops it)
    HsChainWrWild, ///< wildcard packets whose bound covers a chain word (chain kept)
    HsChainWrDirect, ///< direct-path reductions over a chain word (the chain drops it)
    HsChainMismatchDrops, ///< chain values dropped after a mismatch
    HsParks, ///< parked acquires
    HsParksGated, ///< ... gated on a fence-path reduction in the ring
    HsParksChain, ///< ... on a word with a chain value
    HsParksPass, ///< ... whose chain value meets the acquire (would pass)
    HsParksPassGated, ///< ... gated ones of those
    HsParkNs, ///< parked ns of all parks
    HsParkNsGated, ///< ... of the gated ones
    HsParkNsPass, ///< ... of the ones that would pass
    HsParkNsPassGated, ///< ... of the gated ones that would pass
    // EDEN_NX2_HANDOFF_STATS: contended cache-lock waits (WaitStats::holder_hook)
    // of the GPU back thread, then of the GPU thread: ns, then waits, by Holder.
    HsLwBackNsOther,
    HsLwBackNsFence,
    HsLwBackNsBack,
    HsLwBackNsFront,
    HsLwBackNsVcpu,
    HsLwBackNsXferGpu,
    HsLwBackNsXferNogpu,
    HsLwBackNsRead,
    HsLwBackNOther,
    HsLwBackNFence,
    HsLwBackNBack,
    HsLwBackNFront,
    HsLwBackNVcpu,
    HsLwBackNXferGpu,
    HsLwBackNXferNogpu,
    HsLwBackNRead,
    HsLwFrontNsOther,
    HsLwFrontNsFence,
    HsLwFrontNsBack,
    HsLwFrontNsFront,
    HsLwFrontNsVcpu,
    HsLwFrontNsXferGpu,
    HsLwFrontNsXferNogpu,
    HsLwFrontNsRead,
    HsLwFrontNOther,
    HsLwFrontNFence,
    HsLwFrontNBack,
    HsLwFrontNFront,
    HsLwFrontNVcpu,
    HsLwFrontNXferGpu,
    HsLwFrontNXferNogpu,
    HsLwFrontNRead,
    // EDEN_NX2_HANDOFF_STATS: vCPU ownership transfer holds of both cache locks (count, ns) and
    // the ones that transferred, by kind.
    HsHoldXferGpu,
    HsHoldXferGpuNs,
    HsHoldXferNoGpu,
    HsHoldXferNoGpuNs,
    HsHoldRead,
    HsHoldReadNs,
    HsXferOkGpu,
    HsXferOkNoGpu,
    HsXferOkRead,
    // EDEN_NX2_HANDOFF_STATS: the front's stalls (parked channels only, idle without work), ns,
    // then the back's ring entries by front state (run, park, idle) and packet kind: ns, count.
    HsFrontParkNs,
    HsFrontIdleNs,
    HsBackRunNsDraw,
    HsBackRunNsDrawind,
    HsBackRunNsDrawtex,
    HsBackRunNsClear,
    HsBackRunNsDispatch,
    HsBackRunNsSync,
    HsBackRunNsOther,
    HsBackRunNsRing,
    HsBackRunNDraw,
    HsBackRunNDrawind,
    HsBackRunNDrawtex,
    HsBackRunNClear,
    HsBackRunNDispatch,
    HsBackRunNSync,
    HsBackRunNOther,
    HsBackRunNRing,
    HsBackParkNsDraw,
    HsBackParkNsDrawind,
    HsBackParkNsDrawtex,
    HsBackParkNsClear,
    HsBackParkNsDispatch,
    HsBackParkNsSync,
    HsBackParkNsOther,
    HsBackParkNsRing,
    HsBackParkNDraw,
    HsBackParkNDrawind,
    HsBackParkNDrawtex,
    HsBackParkNClear,
    HsBackParkNDispatch,
    HsBackParkNSync,
    HsBackParkNOther,
    HsBackParkNRing,
    HsBackIdleNsDraw,
    HsBackIdleNsDrawind,
    HsBackIdleNsDrawtex,
    HsBackIdleNsClear,
    HsBackIdleNsDispatch,
    HsBackIdleNsSync,
    HsBackIdleNsOther,
    HsBackIdleNsRing,
    HsBackIdleNDraw,
    HsBackIdleNDrawind,
    HsBackIdleNDrawtex,
    HsBackIdleNClear,
    HsBackIdleNDispatch,
    HsBackIdleNSync,
    HsBackIdleNOther,
    HsBackIdleNRing,
    // Eager publish (GpuSplit): publishes and kicks that found the GPU back thread polling for
    // work (BackPolling): a `wake` bump without the wake syscall.
    SplitWakeSyscallsSkipped,
    // Invalidation skip (RasterizerVulkan::DropNoOpInvalidations; always with the perf trigger,
    // the flush/inner ns only with EDEN_NX2_INVAL_SKIP set): guest-write ranges FlushCaching
    // decided one by one (device pieces of the accumulated ranges), those dropped as no-ops and
    // their bytes, the kept ranges' bytes, and why each kept range was kept (the first page
    // condition that failed, in this order; off: kept off by a WriteMemory diagnostic or with
    // draw prep off).
    InvalSkipRanges,
    InvalSkipDropped,
    InvalSkipDroppedBytes,
    InvalSkipKeptBytes,
    InvalSkipKeptOff,
    InvalSkipKeptDirect,
    InvalSkipKeptGpuMod,
    InvalSkipKeptImage,
    InvalSkipKeptQuery,
    InvalSkipKeptReport,
    InvalSkipKeptShader,
    InvalSkipKeptTracker,
    InvalSkipKeptTrap,
    // ... dropped ranges re-checked through the old path (verify: all; else one in 4096), the
    // checks a cache saw change, and 1 in every frame line once a failure latched (level).
    InvalSkipChecks,
    InvalSkipFailTexture,
    InvalSkipFailBuffer,
    InvalSkipFailQuery,
    InvalSkipFailShader,
    InvalSkipFailed,
    // ... FlushCaching calls with ranges, those that dropped them all (no InnerInvalidation), and
    // the ns of their invalidation (from the ranges' translation on) and of InnerInvalidation:
    // one flush in 16 timed, times 16.
    InvalSkipFlushes,
    InvalSkipAllDropped,
    InvalSkipFlushNs,
    InvalSkipInnerNs,
    // ... tracker pages a thread other than the GPU back cleared (CPU-modified or cached-CPU
    // state; build 2's lock-free tracker read needs this to stay 0).
    InvalSkipTrackerClearsOther,
    // EDEN_NX2_CS_PUBLISH_SKIP: PrepPublishCompute calls skipped (the inputs of the key's last
    // publish that changed nothing), and in verify those whose rebuilt signature or Publish
    // outcome differed
    CsPublishSkips,
    CsPublishSkipMismatch,
    // ComputeWrittenSize's write bound memo (switch removed): always 0
    CsWrittenMemoHits,
    CsWrittenMemoMisses,
    CsWrittenMemoMismatch,
    // Range-keyed compute direct decision memo (switch removed): always 0
    CsRangeMemoHits,
    CsRangeMemoMisses,
    // copycensus: per-frame guest<->GPU copy census (counters only). Texture refreshes that upload
    // (RefreshContents of a CPU-modified image) and their ns; CPU layout work on guest texels:
    // pitch-linear plain copies, block-linear deswizzles (UnswizzleImage/UnswizzleImageRows) and
    // their ns, CPU format conversion (ConvertImage) input bytes and ns; guest bytes handed to GPU
    // decode (accelerated ASTC) and GPU unswizzle (async BCn 3D); presentation raw-image deswizzle.
    CcTexRefresh,
    CcTexRefreshNs,
    CcTexLinearBytes,
    CcTexDeswizzleBytes,
    CcTexLayoutNs,
    CcTexConvertBytes,
    CcTexConvertNs,
    CcTexGpuDecodeBytes,
    CcTexGpuUnswizzleBytes,
    CcPresentRawBytes,
    // ... image downloads (Image::DownloadMemory) and their bytes; CPU swizzles back into guest
    // memory (SwizzleImage) and their ns.
    CcTexDownload,
    CcTexDownloadBytes,
    CcTexSwizzleBytes,
    CcTexSwizzleNs,
    // ... buffer cache uploads (UploadMemory, inline index and inline-memory copies): ns of
    // UploadMemory, and their bytes by UploadSite (sum = upload_bytes - upload_tex_bytes).
    CcUploadNs,
    CcUpBytesUboGfx, CcUpBytesUboCompute, CcUpBytesSsboRo, CcUpBytesSsboRw, CcUpBytesTexBuf,
    CcUpBytesVertex, CcUpBytesIndex, CcUpBytesInline, CcUpBytesIndirect, CcUpBytesIndirectCopy,
    CcUpBytesDma, CcUpBytesMultiRange, CcUpBytesOverlapJoin, CcUpBytesCachedWrite, CcUpBytesOther,
    // ... uniform buffers copied into the upload ring: graphics stream copies and bytes, graphics
    // ring slices reused (bytes not copied), compute stream bytes, pending-write snapshot bytes;
    // u8 indices widened on the CPU (input bytes).
    CcUboStream,
    CcUboStreamBytes,
    CcUboReuseBytes,
    CcUboCsStreamBytes,
    CcUboSnapshotBytes,
    CcU8WidenBytes,
    // ... storage bindings at the host bind (graphics + compute): direct window slices and legacy
    // cache-buffer bindings, count and bound bytes (binding span, not traffic), legacy written.
    CcSsboDirect,
    CcSsboDirectBytes,
    CcSsboLegacy,
    CcSsboLegacyBytes,
    CcSsboLegacyWr,
    CcSsboLegacyWrBytes,
    // ... synchronous buffer downloads (DownloadBuffersMemory / DownloadBufferMemory): calls with
    // bytes, bytes, ns (with their GPU waits); DMA engine buffer copies and bytes; buffer overlap
    // join bytes (old cache buffer copied into the new one).
    CcBufDlSync,
    CcBufDlSyncBytes,
    CcBufDlSyncNs,
    CcDmaCopy,
    CcDmaCopyBytes,
    CcJoinBytes,
    // legacycost: the legacy storage route's back costs.
    // vCPU kick rounds after a cache re-protect (Hv::Vm::MarkCached taking guest access away;
    // one per call, its kick made at once or deferred) and the pages that lost access in them;
    // rounds by those pages: 1, 2-4, 5-16, 17+.
    LcRounds,
    LcRoundPages,
    LcRoundP1,
    LcRoundP2to4,
    LcRoundP5to16,
    LcRoundP17,
    // ... rounds by the innermost UploadSite; of the storage ones (SsboRo/SsboRw), those of a
    // compute storage bind.
    LcRoundUboGfx, LcRoundUboCompute, LcRoundSsboRo, LcRoundSsboRw, LcRoundTexBuf,
    LcRoundVertex, LcRoundIndex, LcRoundInline, LcRoundIndirect, LcRoundIndirectCopy,
    LcRoundDma, LcRoundMultiRange, LcRoundOverlapJoin, LcRoundCachedWrite, LcRoundOther,
    LcRoundSsboCs,
    // ... SynchronizeBuffer calls, and those with 1, 2, 3-4, 5+ rounds; back packets (GpuSplit
    // entries) with 1, 2, 3-4, 5+ rounds, and with 2+ syncs that had rounds.
    LcSyncs,
    LcSyncR1,
    LcSyncR2,
    LcSyncR3to4,
    LcSyncR5,
    LcPktR1,
    LcPktR2,
    LcPktR3to4,
    LcPktR5,
    LcPktKsync2,
    // ... pages a CPU clear pass tracks again (WordManager::ForEachModifiedRange: re-protects),
    // CPU-modified ones and untracked-only ones.
    LcRearmDirty,
    LcRearmClean,
    // KickDeferScope (EDEN_NX2_HV_TLBI_BATCH=1): rounds whose kick or invalidation waited for
    // the end of the sync's page pass, the kicks made there, and kicks another thread made for
    // pages it took as clean while one was owed (Core::NoteTrackedAgain).
    LcKickDeferred,
    LcKickBatched,
    LcKickCross,
    // Lease protection changes by mode transition (pages of DirectMemory::LeaseRuns that reached
    // MarkLeased: requested, a page may already have had that entry).
    LcLease01,
    LcLease02,
    LcLease12,
    LcLease21,
    LcLease10,
    LcLease20,
    // Guest faults into owned pages (DirectMemory::WaitOwnership), reads and writes;
    // lazy leases: written pages left armed at their write's completion (no protection
    // change), and faults that lowered such a page (a read to 1, a write to 0).
    LcFaultRead,
    LcFaultWrite,
    LcLazyKeep,
    LcLazyLiftRead,
    LcLazyLiftWrite,
    // EDEN_NX2_LC_STATS: legacy graphics storage resolves (UpdateStorageBuffers, not direct) and
    // host binds, count and ns; of the binds, the sync part (shadow try, shadow writer, sync)
    // with nothing uploaded / with an upload, count and ns; read-only binds with nothing
    // uploaded whose slot had the same range and buffer at its previous bind.
    LcGfxLegResolveN,
    LcGfxLegResolveNs,
    LcGfxLegBindN,
    LcGfxLegBindNs,
    LcGfxLegSyncCleanN,
    LcGfxLegSyncCleanNs,
    LcGfxLegSyncDirtyN,
    LcGfxLegSyncDirtyNs,
    LcGfxLegRoCleanSame,
    // Acquire forwarding (always printed): the fenced reductions' value chain
    // (red_*: predicted, checked by the back, unseeded, the back made another value or read
    // another base, flipped to the direct path; killed: forwarding turned off; slot_full: no
    // chain slot left; unchecked: a prediction the back could not check; reordered: failed
    // checks a later queued write over the word explains; write_hazards: a write over a word
    // queued before a forwarded reduction over it wrote, a kill), chain drops by a
    // writer, a wildcard or a direct-path reduction over the word, the decisions at gated parks
    // (forwards: the chain met the acquire; EDEN_NX2_ACQ_FORWARD=verify counts, does not act;
    // readers / queued: a forward held off, once per gate, by a guest read the GPU thread served
    // within EDEN_NX2_ACQ_FORWARD_HOLDOFF presents / by queued GPU thread commands), the
    // front's ring lead at the forwards that acted (sum, frame maximum), its reads and their
    // drains or completion waits by kind while a forwarded gate is not passed, the resume loop's
    // returns to queued commands after a forward, and the resumes forwarding made.
    AcqFwdRedPredicted,
    AcqFwdRedChecked,
    AcqFwdRedUnseeded,
    AcqFwdMispredict,
    AcqFwdBaseDiff,
    AcqFwdFlip,
    AcqFwdKilled,
    AcqFwdSlotFull,
    AcqFwdUnchecked,
    AcqFwdReordered,
    AcqFwdWriteHazards,
    AcqFwdDropsWriter,
    AcqFwdDropsWild,
    AcqFwdDropsDirect,
    AcqFwdForwards,
    AcqFwdNotForwardedInvalid,
    AcqFwdNotForwardedNoMatch,
    AcqFwdNotForwardedKilled,
    AcqFwdNotForwardedReaders,
    AcqFwdNotForwardedQueued,
    AcqFwdLeadWords,
    AcqFwdLeadWordsMax,
    AcqFwdWindowReadsGpfifo,
    AcqFwdWindowReadsSem,
    AcqFwdWindowReadsMme,
    AcqFwdWindowReadsQmd,
    AcqFwdWindowReadsCbuf,
    AcqFwdWindowReadsMem,
    AcqFwdWindowDrainsGpfifo,
    AcqFwdWindowDrainsSem,
    AcqFwdWindowDrainsMme,
    AcqFwdWindowDrainsQmd,
    AcqFwdWindowDrainsCbuf,
    AcqFwdWindowDrainsMem,
    AcqFwdYields,
    SemAcquireResumeForward,
    // P1 wake: the tick waits by site (WakeSite, WakeSiteCounters each): waits
    // that slept, sleep rounds, event-to-resume lag samples (count, ns sum, WakeLag
    // buckets). Guest/retire/front/read: submission (NextTick) to the waiter running again;
    // release: GPU completion (as the pump or the EDEN_NX2_WAKE_STAMPS observer saw it) to the
    // releaser's pass (its waits: passes with due work; rounds: its sleeps). Then: guest faults on a done tick (a timely release avoids them), waits
    // that returned for a read with RecordedTick above the GPU tick (must stay 0), the pump's
    // completions, NextTick's and Refresh's address wakes.
    WkGuestWaits, WkGuestRounds, WkGuestLagN, WkGuestLagNs, WkGuestLag0, WkGuestLag1, WkGuestLag2,
    WkGuestLag3, WkGuestLag4, WkGuestLag5, WkGuestLag6, WkGuestLag7, WkRetireWaits, WkRetireRounds,
    WkRetireLagN, WkRetireLagNs, WkRetireLag0, WkRetireLag1, WkRetireLag2, WkRetireLag3,
    WkRetireLag4, WkRetireLag5, WkRetireLag6, WkRetireLag7, WkFrontWaits, WkFrontRounds,
    WkFrontLagN, WkFrontLagNs, WkFrontLag0, WkFrontLag1, WkFrontLag2, WkFrontLag3, WkFrontLag4,
    WkFrontLag5, WkFrontLag6, WkFrontLag7, WkReadWaits, WkReadRounds, WkReadLagN, WkReadLagNs,
    WkReadLag0, WkReadLag1, WkReadLag2, WkReadLag3, WkReadLag4, WkReadLag5, WkReadLag6, WkReadLag7,
    WkReleaseWaits, WkReleaseRounds, WkReleaseLagN, WkReleaseLagNs, WkReleaseLag0, WkReleaseLag1,
    WkReleaseLag2, WkReleaseLag3, WkReleaseLag4, WkReleaseLag5, WkReleaseLag6, WkReleaseLag7,
    WkFaultDone, WkReadEarly, WkPumpWakes, WkSubmitWakes, WkGpuWakes,
    // EDEN_NX2_RP_KEEP_* (Scheduler::TryPassSlotCopy): sync uploads recorded in the active pass's
    // slot, refused because the pass's draws used the range / a vertex buffer bound in this
    // command buffer covers it / the upload site is not one whose every use is noted; capture
    // copies recorded in the slot, refused because the pass window moved since the begin; slot
    // attempts that found its chunk dispatched (by ops since the begin: up to EDEN_NX2_RP_KEEP_HOLD, more) or that
    // conflicted with a copy already in it; passes whose slot recorded copies; FlushWork
    // dispatches held for an open slot; deferred clears kept over a guest dispatch, and kept
    // realized because the dispatch may access its attachments.
    RpkUpSlot, RpkUpUsed, RpkUpVertex, RpkUpSite, RpkCapSlot, RpkCapWindow, RpkSlotGoneLe64,
    RpkSlotGoneGt64, RpkSlotConflict, RpkSlotPasses, RpkHolds, RpkClearKept, RpkClearImage,
    // EDEN_NX2_UBO_TAGS (store-driven uniform stream, nx2_ubo_tags.h). Back: small uniform
    // binds that took their slot's ring slice without comparing guest memory (the front tagged
    // no change), binds that compared and found it equal, EDEN_NX2_UBO_TAGS_VERIFY checks of the
    // skips and their mismatches (must stay 0), validations that could not clear the tag (a
    // misaligned slot streamed over GPU-modified memory). Front: packets that tagged every slot
    // for a writer without ranges / for a DMA launch / at a command list's start / after a mapping change, stores and
    // other writers that tagged a slot, slots tagged at a draw because an asynchronous writer
    // (a fence callback, a query report) is over them.
    UbsSkip, UbsCompareEqual, UbsVerify, UbsVerifyMm, UbsNoClean, UbsFrontWild, UbsFrontDma,
    UbsFrontLists, UbsFrontRemap, UbsFrontWrites, UbsFrontAsync,
    // cond_unk_notinstream by cause (QueryCacheBase::ClassifyReportOperand): the query is gone
    // or another one's, was invalidated, has no host query behind it (no draw counted: its
    // value is on the CPU only), spans several host query slots, follows such a one in its
    // sync, adds a carried count, has phantom samples, or was not synced yet. The compare then
    // waits for the report's fence. That wait is also what keeps the host GPU from staying a
    // frame behind: a compare made without it (tried for the no-host case, whose value is known)
    // lets every compare of a frame meet pending reports and go to the host GPU, which then
    // gets the draws the CPU would have dropped (OoT's heavy view: 420 a frame; frames over
    // 16.67 ms doubled under load).
    CondNisGone, CondNisInvalidated, CondNisNoHost, CondNisSlots, CondNisAccumulated, CondNisAmend,
    CondNisPhantom, CondNisUnsynced,
    // EDEN_NX2_FEEDBACK_VERIFY: cached depth feedback-loop answers checked, and of those the
    // ones that dropped a needed barrier or asked for a needless one.
    FeedbackVerify, FeedbackVerifyMissed, FeedbackVerifyNeedless,
    PipeTransitionMiss,  ///< Graphics pipeline lookups a current pipeline's transitions missed
    PipeTransitionEvict, ///< Transitions dropped by the 16-per-pipeline cap (AddTransition)
    ScratchMaps,         ///< ScratchBuffers mapped (>= 8 MiB; copied from Common at the census)
    ScratchMaps64m,      ///< ... of those over 64 MiB
    // EDEN_NX2_COH (nx2_coh.h, the coherence fabric): guest writes emitted (mints), stale
    // marks pushed, repairs by recipe (constant fill, upload from a host buffer, conversion
    // to guest layout, the slow path through guest memory) and their bytes, bytes left
    // suspect (an unprovable reach past the budget), repairs that found equal bytes, uses of
    // a stale view the sampler caught, and the latch.
    CohMints, CohMarks, CohRepairsFill, CohRepairsUp, CohRepairsConv, CohRepairsSlow,
    CohRepairBytes, CohSuspectBytes, CohSpurious, CohStaleAccept, CohFailed,
    // ... written storage bindings whose base lies in a GPU-modified image (a link, once per
    // binding and draw), emits reached inside a materialisation (not minted), and CPU read
    // faults' unprotects (not minted).
    CohLinks, CohMaterialised, CohUnprotects,
    // ... the CPU's signals: stores announced before they are in guest memory (no tick),
    // publishes when pages go back under protection (they tick: also in coh_mints), and
    // device unmaps (a retire, no tick).
    CohInvalidates, CohReprotects, CohRetires,
    // ... written storage bindings by reach class: of guessed size with the base in an image's
    // page (possible: they mint), and of guessed size elsewhere (suspect: they never mint).
    CohPossibleBinds, CohSuspectBinds,
    // ... guest operations (a draw, clear or dispatch) that minted: their GPU-side emits share
    // one sequence number.
    CohOps,
    // ... binds reserved in an operation that ended without a commit (nothing minted), and
    // guessed binds that could not be resolved: outside any operation, past the list.
    // (coh_suspect_binds: resolved, no image holds the base.)
    CohDroppedBinds, CohSuspectOutsideOp, CohSuspectOverflow,
    // ... host stores that are not collected (plan, amendment 4): device aliases noted for
    // the store's page-lock section, published at its end, not published because the store
    // did not happen, and noted past the list of 8. marked = publishes + unstored.
    CohStoreMarked, CohStorePublishes, CohStoreUnstored, CohStoreOverflow,
    // ... write epochs: pages whose cached count reached 0 inside a hand-over funnel (a guest
    // write: the close mints) and outside one (suspect: no mint), suspect epochs closed,
    // closes queued behind a revocation this thread owed, pages the hypervisor made writable
    // while caches count them (a store fault's deferred unprotect; the fault handler's forced
    // one).
    CohEdgeOpens, CohEdgeSuspect, CohSuspectCloses, CohCloseDeferred,
    CohHvWritableTracked, CohHvForced,
    // ... signals dropped by EDEN_NX2_COH_FAULT, and failed checks of the boot self-test.
    CohFaults, CohSelftestFail,
    // ... block writes: a fragment whose range could not be kept apart (no memory: merged
    // into the last one's hull), and block writes on draw prep's front; closes under a range
    // that is being unmapped (no mint); closes while another thread owed a revocation.
    CohBlockOverflow, CohBlockFront, CohRetireCloses, CohCloseCross,
    // ... EDEN_NX2_EXACT_STORES: store fragments recorded (one per alias), chunks the gather
    // inlined from fragments, chunks it inlined whole (no fragment), with verify the bytes it
    // left to the GPU (the chunk path would have overwritten them) and failed byte checks.
    CohExactFragments, CohExactChunks, CohExactFallback, CohExactSpared, CohExactCheckFail,
    // ... chunks a gather found a marker for (only failed stores: nothing to inline), collects of
    // sections that stored nothing (a marker each),
    // collects past 8 aliases (no fragment), and fragments a gather left (no GPU bytes there).
    CohExactAgain, CohExactUnstored, CohExactOverflow, CohExactOrphans,
    // (2C-c: pending bytes only a repair holds, in the chunks a landing or a transfer looked at)
    CohExactRepairPeeked,
    // ... landings and ownership transfers: chunks written around a fragment, and with verify
    // the GPU bytes they brought to guest memory that the chunk path dropped (GPU bytes differing
    // from guest memory outside the CPU's fragment), landing and transfer.
    CohExactLandChunks, CohExactSavedLand, CohExactXferChunks, CohExactSavedXfer,
    // ... the gather's wait for the page's store lock: waits (the lock was taken), their ns,
    // and by length: under 10 us, 10-100 us, 100 us-1 ms, 1 ms or more.
    CohExactLockWaits, CohExactLockNs, CohExactLockLt10us, CohExactLockLt100us,
    CohExactLockLt1ms, CohExactLockGe1ms,
    // ... with verify the GPU bytes the exact gather kept that differed from guest memory (the
    // chunk path's real loss: read from the buffer's host-coherent mapping when idle), chunks a
    // table had no room for (inlined whole), and page locks the debug ownership check left untaken.
    CohExactSavedGather, CohExactFull, CohExactLockBusy,
    // ... verify: bytes checked after a merge (gather, landing, transfer) and the failed ones
    // there (coh_exact_check_fail counts all three)
    CohExactCheckedGather, CohExactCheckedLand, CohExactCheckedXfer, CohExactFailGather,
    CohExactFailLand, CohExactFailXfer,
    // EDEN_NX2_DIRECT_LAZY_DONE: GPU write release entries not queued (QueueWriteRelease)
    DirectLazyDoneSkips,
    // EDEN_NX2_COH_R1 (Stage 2B R1): constant clears recorded, fills at the first consumer and
    // their bytes, records dropped (an image update since), clears not
    // recorded (unsupported format/value/layout; over direct pages), bytes cut by newer CPU and
    // GPU writes, bytes a guessed size only overlaps (suspect: not repaired), unaligned remnant
    // bytes filled by a staging copy, record edge bytes off whole pages (not recorded), pages
    // demoted for the direct path, pages owing a repair cleared
    CohR1Records, CohR1Fills, CohR1FillBytes, CohR1DropWritten, CohR1Unsupported,
    // 2C-c point 2: clears whose record was reserved before their acceptance; record bytes a CPU
    // publication took between the reservation and the installation (rejected); takes under
    // their candidates' page stripes: the stripes locked, the locks waited for, and (with the
    // counters on) the time the lock set took
    CohR1Reserves, CohR1StoresOver, CohR1TakeLocked, CohR1TakeStripes, CohR1TakeWaits,
    CohR1TakeLockNs,
    CohR1Direct, CohR1CpuCut, CohR1GpuCut, CohR1Suspect, CohR1RemnantBytes, CohR1EdgeBytes,
    CohR1Demoted, CohR1CohCleared, CohR1BypassReads, CohR1UnmapCut,
    // R1 consumer syncs: no page owed, filtered by the record extents, tracker queried
    CohR1SyncZero, CohR1SyncFiltered, CohR1SyncQueried,
    // Times the sync pre-filter took the records' extents again (the epoch moved)
    CohR1ExtentRefresh,
    // BufferCache::DownloadMemory calls that met a page owing a recorded constant (it is filled
    // first, then landed), and those that left pages owed (no buffer copy over them)
    CohR1DownloadOwed, CohR1DownloadUnfilled,
    // The operation transaction (plan amendment 6, ruling 3; counted in every mode): binds
    // reserved in an operation; record bytes a commit cut that no inherit had filled (a direct
    // bind, a bind without a buffer copy); and, with the fabric on only, binds reserved or
    // operations committed by another thread than the one that began the operation
    CohReservations, CohR1CutUninherited, CohOpForeign,
    // ... and binds past an operation's 64 reservations: cut where they are made, not minted;
    // guessed binds whose reach went by R1's records alone (a write of its own, which holds
    // the buffer cache's lock only, or a query made without the texture cache's lock)
    CohReserveOverflow, CohReachRecordsOnly,
    // EDEN_NX2_COH_DIR=shadow, the ownership directory (plan amendment 6, stage 2C-b; nothing
    // of it is applied): writes appended to the log; entries seeded by a constant, at an
    // image's creation, at a binding's preflight, at a write's first demand; ownership moved by
    // a commit; join copies that handed an entry over, and that dropped it (a conversion);
    // links not made: unknown history (below the log's floor or voided), unordered (one
    // operation wrote both views, or a "may" on top), the entry cap; GPU-owned bytes given up
    // unsettled, by reason (CPU store, image deleted, unmap, join not copied, refresh over own
    // unsettled bytes); direct reads and writes of pages an entry would take out of direct use;
    // predicted repairs (constant fill, image -> buffer copy, buffer copy -> image); and with
    // the census: accesses whose GPU last writer has no entry (a miss), entries whose writer the
    // oracle contradicts, injected faults that fired
    CohDirLog, CohDirSeedConst, CohDirSeedImage, CohDirSeedBinding, CohDirSeedDemand,
    CohDirMoves, CohDirHandover, CohDirHandoverDrop,
    CohDirUnknown, CohDirTie, CohDirCap,
    CohDirAbCpu, CohDirAbDelete, CohDirAbUnmap, CohDirAbJoin, CohDirAbRefresh,
    CohDirDirectRead, CohDirDirectWrite,
    CohDirPredFill, CohDirPredR3, CohDirPredR2,
    CohDirMiss, CohDirDisagree, CohDirFaultFired, CohDirFeedDropped,
    // 2C-c point 3, the hold (nx2_coh_hold.h): holds set; certified when their reference was
    // taken, by the setting thread's own revocation debt, and pending certificates dropped;
    // how holds ended; precise stores served on held pages; the two mandatory exits taken
    // (held or not); deferred fault unprotections refused for a held page
    CohHoldSet, CohHoldCertSync, CohHoldCertDebt, CohHoldCertDropped,
    CohHoldSettled, CohHoldSuperseded, CohHoldRetired, CohHoldInterval,
    CohHoldAbandonFallback, CohHoldAbandonForced,
    CohHoldStores, CohHoldExitFallback, CohHoldExitForced, CohHoldRefused,
    CohHoldRefs, CohHoldOverflow, CohGatePass,
    CohBindArm, CohBindGuess, CohBindGranules, CohBindCommit,
    // Page-table cache marking (Memory::RasterizerMarkRegionCached) that lost its compare-exchange
    // to a concurrent entry change, by direction and by what the entry holds now: unmapped, mapped
    // to another pointer, or the same pointer with other attributes
    PtCasLostCacheUnmapped, PtCasLostCacheRepointed, PtCasLostCacheOther,
    PtCasLostUncacheUnmapped, PtCasLostUncacheRepointed, PtCasLostUncacheOther,
    // A device page's cache count 1 -> 0 while another device page backed by the same physical
    // page still counts it cached (DeviceMemoryManager, keyed by physical page: over-reports)
    CacheAliasUncache,
    // perf-v031 P1, EDEN_NX2_LIST_RESTART_PROOF (RasterizerVulkan::PrepareDraw): indexed list
    // draws with guest restart on that the proof looked at (lr_draws = lr_clean + lr_marker + the
    // lr_unprov_*), drawn with restart off (no index-type maximum in their indices), holding one,
    // and kept exact unproven by reason (short: the host index binding, cut at the index limit,
    // ends before the draw's last index); bytes scanned and the proof's time (gates and scan);
    // eligible draws an `alt` exact block left alone (not in lr_draws)
    LrDraws, LrClean, LrMarker,
    LrUnprovIndirect, LrUnprovInline, LrUnprovGpuModified, LrUnprovDirectPending, LrUnprovR1,
    LrUnprovNoSpan, LrUnprovShort,
    LrScanBytes, LrScanNs, LrExact,
    // perf-v031 P2, EDEN_NX2_QUAD_CPU (BufferCache::BindHostIndexBuffer): indexed quad draws
    // expanded on the CPU into the upload ring, the guest bytes read for it (copy census) and the
    // time; quad draws left to QuadIndexedPass by reason (short: under 4 indices or a range the
    // mapping cuts; direct pending: a direct GPU write may still change the bytes, whose read
    // would wait for it); observed only: indexed quad draws with a nonzero guest base index
    QuadCpu, CcQuadExpandBytes, QuadCpuNs,
    QuadFbIndirect, QuadFbInline, QuadFbGpuModified, QuadFbR1, QuadFbFirstNonzero, QuadFbShort,
    QuadFbDirectPending,
    QuadBaseIndexNonzero,
    // perf-v031 P1b: where the bound device range came from or how it was read: no device
    // address or a page without one (both lr_unprov_no_span), a start that is not index-aligned
    // (lr_unprov_no_span), GPU-VA view split over several device ranges (informational: proven
    // over the bound bytes), host backing split (read page by page: pieces, proven clean)
    LrNospanUnmapped, LrNospanMisaligned, LrNospanGpuSplit, LrNospanHostSplit, LrSplitPieces,
    LrSplitClean,
    Count,
};

/// What released a parked Ampere semaphore acquire (sem_park_release_*): the write that latched
/// its waiter (Tegra::Nx2SemaphoreWaiters::OnWrite) or, unlatched, the read that met it.
enum class SemRelease : u8 {
    Payload,     ///< A payload release written at its packet (QueryCacheBase::Query)
    FenceReport, ///< A report or payload release written by its fence (WriteReport)
    Reduction,   ///< A draw prep fence-path reduction (PrepChannel::Reduction)
    Qmd,         ///< A QMD release add or max at its fence (KeplerCompute)
    ReadGate,    ///< Unlatched: a read after the back passed the park's gate
    Read,        ///< Unlatched: another read (a CPU or unlatched write, a pending release)
    Count,
};
// TryShadowBinding's shadow_try_* / shadow_clean_* (site index offsets).
static_assert(static_cast<u32>(Counter::ShadowCleanIndex) -
                  static_cast<u32>(Counter::ShadowTryIndex) ==
              6);
static_assert(static_cast<u32>(Counter::ShadowTrySsboCs) -
                  static_cast<u32>(Counter::ShadowTryIndex) ==
              5);
static_assert(static_cast<u32>(Counter::SemParkReleaseRead) -
                  static_cast<u32>(Counter::SemParkReleasePayload) + 1 ==
              static_cast<u32>(SemRelease::Count));

inline constexpr std::array<const char*, static_cast<size_t>(Counter::Count)> counter_names{
    "rp_begin",     "rp_end",        "uploads",  "upload_bytes", "clears",
    "clears_deferred", "query_reset", "query_resolve", "u8_draw_lut", "u8_draw_guest",
    "uint8pass",    "quadpass",      "draws",    "upload_reorder", "upload_inpass",
    "rp_same_as_prev", "pipeline_builds", "draws_skipped", "unbuilt_draws_skipped", "u8_cpu_widen",
    "provoking_last_draws", "flat_cpu_rotate", "flat_points_first",
    "site_tex_feedback", "site_tex_fragbar", "site_tex_layout", "site_tex_alias_copy",
    "site_tex_join_copy", "site_tex_blit", "site_tex_blit_scale", "site_tex_decode",
    "site_rb_indirect_capture", "site_rb_indirect_read", "site_rb_buffer_mapped",
    "site_rb_async_flush", "site_rb_buffer_download", "site_rb_image_download", "site_rb_screen",
    "same_prev_texture", "same_prev_readback", "same_prev_query", "same_prev_upload",
    "same_prev_clear", "same_prev_other", "rp_small", "query_begin", "query_end",
    "cond_eval", "cond_host", "cond_dropped", "feedback_skipped", "fragbar_skipped",
    "rp_with_query", "multirange_sparse_create", "multirange_sparse_bind", "multirange_gather",
    "multirange_written_fallback", "submits", "submit_us", "flushes", "finishes", "finish_us",
    "sem_waits", "sem_wait_us",
    "fences_real", "fences_stubbed", "fence_wait_us", "syncpt_slot_waits", "syncpt_slot_wait_us",
    "rb_indirect_free", "rb_indirect_wait", "rb_indirect_flush",
    "rb_dma_free", "rb_dma_wait", "rb_dma_flush",
    "rb_invalidate_free", "rb_invalidate_wait", "rb_invalidate_flush",
    "rb_other_free", "rb_other_wait", "rb_other_flush",
    "rb_wait_us", "rb_flush_us", "rb_wait_lag", "rb_prefetch_pages", "rb_prefetch_skipped",
    "rb_masked_chunks", "rb_mask_busy",
    "record_window_submits", "early_submits", "early_submit_hits", "early_submit_deferred",
    "dims_forwarded", "dims_materialized",
    "hv_read_xfer", "hv_read_xfer_backoff", "hv_read_xfer_busy", "hv_read_xfer_alias",
    "hv_read_xfer_cache", "hv_read_xfer_still_cached",
    "hv_read_ref_lock", "hv_read_ref_tex_query", "hv_read_ref_mark", "hv_read_ref_used",
    "hv_read_ref_pending", "hv_read_ref_exclusion", "hv_read_ref_compare",
    "hv_read_ref_unregistered", "hv_read_slow", "hv_read_slow_us", "hv_read_slow_dup_page",
    "hv_read_busy_wait", "hv_read_busy_wait_us", "hv_read_busy_timeout", "hv_read_busy_readable",
    "hv_read_busy_retry_xfer", "hv_read_busy_retry_refused", "hv_read_busy_backoff",
    "hv_store_xfer", "hv_store_xfer_still_cached", "hv_store_backoff", "hv_store_ref_busy",
    "hv_store_ref_alias", "hv_store_ref_lock", "hv_store_ref_tex_query",
    "hv_store_ref_unregistered", "hv_store_ref_mark", "hv_store_ref_used", "hv_store_ref_used_big",
    "hv_store_ref_used_range_free", "hv_store_ref_pending", "hv_store_ref_exclusion",
    "hv_store_ref_compare", "hv_store_ref_other", "hv_store_lock_retry_ok",
    "hv_store_lock_spin_ns",
    "copy_barriers_emitted", "copy_barriers_elided",
    "copy_conflicts_waw", "copy_conflicts_war", "copy_conflicts_raw", "copy_conflicts_coarse",
    "copy_conflicts_false", "copy_dead_overwrite", "copy_cmds", "copy_regions",
    "copy_regions_merged",
    "occl_epochs_started", "occl_reports", "occl_reports_nohost", "occl_host_reads",
    "occl_resets", "occl_resets_submit", "occl_reset_before_observe", "occl_read_waits",
    "occl_read_wait_us", "occl_read_unfenced", "occl_wait_gpu_us", "occl_wait_pub_us",
    "occl_wait_wake_us", "occl_read_timeouts", "occl_submit_open_epoch", "occl_carries",
    "occl_carry_banks", "occl_carry_bound", "occl_carry_bound_pending", "occl_banks_new",
    "occl_resolve_wraps", "occl_check_reports", "occl_check_mismatch", "occl_check_zero",
    "occl_check_skipped",
    "occl_check_stress", "occl_check_copies", "occl_check_copy_mismatch", "hle_occl_calls", "hle_occl_fallback",
    "hle_occl_fb_replay", "hle_occl_fb_override", "hle_occl_fb_other", "hle_occl_track",
    "hle_occl_trackfilter", "shadow_replay_sets", "shadow_replay_occl_addr",
    "shadow_replay_render_enable",
    "cond_cpu_fallback", "cond_cpu_wait_us", "cond_cpu_fenced", "cond_resolve_breaks",
    "cond_hoistable", "cond_hoist_refused_tick", "cond_hoist_refused_cpu", "cond_use_draw",
    "cond_use_instanced", "cond_use_mesh", "cond_use_indirect", "cond_use_clear",
    "cond_use_texture", "cond_hoist_draw", "cond_unk_slot", "cond_unk_noquery", "cond_unk_short",
    "cond_unk_unfenced", "cond_unk_multi", "cond_unk_stream", "cond_unk_notinstream",
    "cond_hoisted", "cond_hoist_ring_full", "cond_hoist_refused_episodes", "cond_args_draws",
    "cond_flag_uses", "cond_hoist_verify_checks", "cond_hoist_verify_mismatch",
    "inpass_ubo_gfx", "inpass_ubo_compute", "inpass_ssbo_ro", "inpass_ssbo_rw", "inpass_texbuf",
    "inpass_vertex", "inpass_index", "inpass_inline", "inpass_indirect", "inpass_indirect_copy",
    "inpass_dma", "inpass_multirange", "inpass_overlap_join", "inpass_cached_write", "inpass_other",
    "reorder_ubo_gfx", "reorder_ubo_compute", "reorder_ssbo_ro", "reorder_ssbo_rw", "reorder_texbuf",
    "reorder_vertex", "reorder_index", "reorder_inline", "reorder_indirect", "reorder_indirect_copy",
    "reorder_dma", "reorder_multirange", "reorder_overlap_join", "reorder_cached_write",
    "reorder_other",
    "up_le256", "up_le1k", "up_le4k", "up_le16k", "up_le64k", "up_gt64k",
    "upload_tex", "upload_tex_bytes", "upload_direct", "upload_direct_bytes", "clear_direct",
    "upload_shadow", "upload_shadow_bytes", "shadow_reuse",
    "direct_reject_in_use", "direct_reject_pending_transfer", "direct_reject_not_mapped",
    "shadow_reject_too_big", "shadow_reject_gpu_modified", "shadow_reject_written",
    "shadow_reject_gpu_pending", "shadow_reject_partial_dirty",
    "mesh_draws", "mesh_skipped_no_ext", "mesh_skipped_indirect", "mesh_rejected_programs",
    "mesh_first_nonzero", "mesh_instances_gt1",
    "compute_post_barriers", "wfi_barriers",
    "macro_jit_calls", "macro_jit_writes", "macro_jit_skipped", "macro_jit_compiles",
    "macro_jit_compile_us", "macro_jit_verified", "macro_jit_mismatches", "macro_memo_hits",
    "macro_memo_misses", "tic_min_lod_clamp_nonzero", "tic_lod_bias_nonzero",
    "first_wg_splits",
    "dp_configures", "dp_desc_reuse", "dp_ubo_binds", "dp_ubo_fast", "dp_ubo_fast_bytes",
    "dp_ubo_fast_same_addr", "dp_ubo_fast_same", "dp_ubo_fast_same_tick", "dp_ubo_fast_cpu_clean",
    "dp_ubo_shadow", "dp_ubo_classic", "dp_tex_views", "tex_ptr_handle_null",
    "lt_draws", "lt_walks", "lt_elements", "lt_walk_ns", "lt_real_views", "lt_nulled", "lt_view_repeats",
    "lt_rejected", "lt_reject_mismatch", "lt_rejected_alias_skips", "gc_alias_syncs",
    "dp_tex_tic_new", "dp_tex_view_same",
    "dp_tex_prepare", "dp_tex_prepare_dup", "dp_tex_prepare_work", "dp_samplers", "dp_sampler_new",
    "dp_flush_calls", "dp_flush_nonempty", "dp_flush_ranges", "dp_flush_bytes",
    "dp_ubo_reuse", "dp_verify", "dp_verify_mismatch",
    "dp_tex_fast", "dp_tex_dup_skip", "dp_tex_verify", "dp_tex_verify_mismatch",
    "hz_dispatches", "hz_indirect", "hz_accesses", "hz_unknown", "hz_capture_mismatch",
    "hz_bar_other_work",
    "hz_bar_after_copy", "hz_bar_unknown", "hz_bar_full", "hz_bar_raw", "hz_bar_war",
    "hz_bar_waw", "hz_bar_image", "hz_bar_free", "hz_bar_relaxed", "hz_batch_close_dispatch",
    "hz_hoist_no_slot", "hz_hoist_conflict_dispatch", "hz_hoist_conflict_batch", "hz_hoist_ok",
    "hz_hoist_ok_past_dispatch", "hz_hoisted", "hz_hoisted_past_dispatch",
    "barriers", "barriers_image", "barriers_buffer", "barriers_memory", "barriers_exec",
    "barriers_dst_host", "barriers_dst_all", "barriers_dst_transfer", "barriers_dst_compute",
    "barriers_dst_graphics",
    "direct_bindings", "direct_bindings_written", "direct_fallback_unavailable",
    "direct_fallback_unmapped", "direct_fallback_noncontiguous", "direct_fallback_outside_backing",
    "direct_fallback_too_large", "direct_fallback_import", "direct_fallback_cap",
    "direct_fallback_unleasable",
    "direct_fallback_multirange", "direct_fallback_demoted", "direct_fallback_ro_only", "direct_fallback_alias", "direct_handoff_pending", "direct_uniform_bindings",
    "window_create", "window_create_kib", "window_destroy",
    "direct_windows_live", "direct_wired_mib", "direct_pending_ranges", "pending_waits",
    "pending_flushes", "pending_wait_us", "direct_front_reads", "pending_waits_pusher",
    "pending_wait_us_pusher", "pointer_waits", "direct_clamp_host", "direct_clamp_demoted", "direct_convert_pages",
    "direct_convert_flushes", "direct_legacy_writes", "direct_legacy_syncs",
    "direct_legacy_sync_kib", "direct_inline", "direct_dma_copies", "direct_dma_clears",
    "direct_tex_invalidate", "direct_tex_conflict", "revokes", "revoke_us", "protects",
    "unprotects", "class_g_kib", "class_r_kib", "g_faults", "g_wait_us", "r_write_faults",
    "r_write_wait_us", "demotes", "owned_write_waits",
    "ptr_deferred", "ptr_wait_off", "ptr_wait_indirect", "ptr_wait_nobases", "ptr_wait_other",
    "ptr_wait_legacy", "ptr_wait_late", "ptr_wait_moved",
    "d3_chunks_frame", "d3_direct_union_mib", "d3_reach_union_mib", "d3_live_union_mib",
    "d3_device_remaps", "d3_gpu_remaps", "d3_demoted_native", "d3_demoted_kib", "d3_resolves",
    "d3_resolve_ns", "ptr_changes", "ptr_misses", "ubo_snapshots",
    "ubo_snapshot_fallback", "ubo_pending_gfx",
    "direct_vertex_bindings", "direct_index_bindings", "direct_vi_fallback_demoted",
    "direct_vi_fallback_partial", "direct_vi_fallback_window", "direct_vi_fallback_offset",
    "direct_releases", "direct_query_copies", "direct_query_fallback", "direct_host_writes",
    "direct_host_writes_unguarded",
    "demote_r_fault", "demote_r_host", "demote_legacy_gpu", "demote_legacy_written",
    "demote_legacy_sync", "r_fault_read_pending", "r_fault_read_done", "r_fault_in_reach",
    "r_fault_guess_only", "r_fault_guess_wait_us", "r_fault_guess_demotes", "class_r_guess_kib",
    "s_gate_static", "s_gate_bound", "s_gate_loop", "s_gate_wide", "s_gate_data", "s_gate_float", "s_gate_fallback", "s_gate_other",
    "s_gate_kib_static", "s_gate_kib_bound", "s_gate_kib_loop", "s_gate_kib_wide", "s_gate_kib_data", "s_gate_kib_float", "s_gate_kib_fallback", "s_gate_kib_other",
    "s_gate_written",
    "hv_lease_ptes", "hv_kicks_map", "hv_kicks_unmap", "hv_kicks_protect", "hv_kicks_cached",
    "hv_kicks_trace", "hv_kicks_ack", "hv_tlb_flush_entries",
    "hv_tlbi_calls", "hv_tlbi_pages", "hv_tlbi_fallbacks", "hv_tlbi_kicks_avoided",
    "hv_tlbi_flush_avoided", "hv_tlbi_page_entries", "hv_tlbi_ns", "hv_kick_ns", "hv_tlbi_bbm",
    "hv_tlbi_cross", "hv_tlbi_verify_probes", "hv_tlbi_verify_hits", "hv_tlbi_verify_stale",
    "hv_tlbi_verify_skipped", "hv_tlbi_verify_control", "hv_tlbi_verify_control_hits",
    "hv_tlbi_verify_self_stale", "hv_tlbi_verify_self_cleared", "hv_guest_ns", "hv_exit_ns",
    "s_dirty_kib",
    "would_promote_kib", "leased_union_kib", "sticky_evict_kib",
    "lease_revalidations", "lease_revalidation_overflows",
    "lease_lost_guest_map", "lease_lost_guest_unmap", "lease_lost_device", "lease_lost_protect",
    "lease_forgot_kib", "lease_rearmed_kib", "lease_orphaned_kib", "lease_orphan_lost_kib",
    "lease_miss_unattached_kib", "lease_miss_unmapped_kib", "lease_miss_aliased_kib",
    "audit_violations", "direct_retired_pages", "direct_stale_unleasable", "direct_convert_raced",
    "lease_miss_pa_kib", "direct_refused_lease", "lease_rearm_missed_kib", "direct_bind_none",
    "own_fast_voided", "writer_route_remap_raced", "writer_route_remap_retries",
    "mapping_generation_wait_timeouts",
    "writer_writeback_walks", "writer_writeback_outside_window",
    "direct_bind_rerouted", "direct_reroute_passes", "direct_reroute_demoted",
    "direct_lease_raced", "direct_admission_stale", "alias_demoted_kib", "retire_waits",
    "retire_wait_us", "retire_forgot_kib", "retire_orphaned_kib", "retire_held_kib",
    "retire_released_kib", "map_ref_underflows", "retire_void_calls", "retire_void_skips",
    "retire_unheld_kib",
    "legacy_write_cut_kib", "sticky_g_kib",
    "redemote_refresh_skipped_gpu",
    "legacy_gpu_write_storage", "legacy_gpu_write_multi_range", "legacy_gpu_write_texel",
    "legacy_gpu_write_tfb", "legacy_gpu_write_obtain", "legacy_gpu_write_dma",
    "legacy_gpu_write_query", "legacy_gpu_write_bytes", "guest_writes", "guest_write_bytes",
    "direct_image_to_guest", "direct_image_to_guest_blocked",
    "direct_convert_blocked_tex_download", "direct_fallback_tex_download",
    "hot_events_rfault", "hot_events_host", "hot_new", "hot_expired", "hot_evicted",
    "hot_bulk_skipped", "hot_table_full",
    "hot_granules", "hot_pages",
    "lease_r_kib_storage", "lease_r_kib_uniform", "lease_r_kib_geometry",
    "lease_r_kib_uniform_patch", "lease_r_kib_obtain_read", "lease_r_kib_guest_write",
    "lease_r_kib_dma_source", "lease_r_kib_dma_dest", "lease_r_kib_query",
    "lease_r_kib_snapshot",
    "lease_g_kib_storage", "lease_g_kib_uniform", "lease_g_kib_geometry",
    "lease_g_kib_uniform_patch", "lease_g_kib_obtain_read", "lease_g_kib_guest_write",
    "lease_g_kib_dma_source", "lease_g_kib_dma_dest", "lease_g_kib_query",
    "lease_g_kib_snapshot",
    "shadow_route_storage", "shadow_route_geometry", "shadow_route_obtain",
    "shadow_route_uniform_patch", "shadow_route_dma_source", "shadow_route_alias",
    "shadow_syncs", "shadow_sync_kib",
    "writer_route_direct", "writer_route_writeback", "writer_route_hot_legacy",
      "writer_writebacks",
    "writer_writeback_bytes", "writer_writeback_pass_breaks", "writer_writeback_forced",
    "writer_writeback_remapped", "writer_writeback_cancelled", "writer_writeback_replacements",
    "s_gate_written_native", "s_gate_written_exact", "s_gate_written_range_kib",
    "s_gate_written_bytes_kib",
    "sw_graphics", "sw_compute", "sw_write_bounded", "sw_write_unknown", "sw_read_bounded",
    "sw_read_no_site", "sw_read_pointer", "sw_read_unbounded", "sw_read_class_static",
    "sw_read_class_bound", "sw_read_class_loop", "sw_read_class_wide", "sw_read_class_data",
    "sw_read_class_float", "sw_read_class_fallback", "sw_read_class_other", "sw_provable",
    "sw_reach_le_4k", "sw_reach_le_64k", "sw_reach_le_1m", "sw_reach_le_16m",
    "sw_reach_over_16m", "sw_reach_s_kib", "sw_reach_direct_kib", "sw_reach_plain_kib",
    "sw_reach_hot", "sw_provable_small",
    "first_demote_ro_sync", "first_demote_writer_sync", "first_demote_legacy_write",
    "first_demote_alias", "first_demote_mark_written", "first_demote_r_fault",
    "first_demote_host_r", "first_demote_lease", "first_demote_r1", "first_demote_late_ro_sync",
    "first_demote_late_writer_sync", "first_demote_late_legacy_write", "first_demote_late_alias",
    "first_demote_late_mark_written", "first_demote_late_r_fault", "first_demote_late_host_r",
    "first_demote_late_lease", "first_demote_late_r1",
    "ro_sync_ubo_gfx", "ro_sync_ubo_compute", "ro_sync_ssbo_ro", "ro_sync_ssbo_rw",
    "ro_sync_tex_buf", "ro_sync_vertex", "ro_sync_index", "ro_sync_inline", "ro_sync_indirect",
    "ro_sync_indirect_copy", "ro_sync_dma", "ro_sync_multi_range", "ro_sync_overlap_join",
    "ro_sync_cached_write", "ro_sync_other",
    "ro_sync_kib_ubo_gfx", "ro_sync_kib_ubo_compute", "ro_sync_kib_ssbo_ro", "ro_sync_kib_ssbo_rw",
    "ro_sync_kib_tex_buf", "ro_sync_kib_vertex", "ro_sync_kib_index", "ro_sync_kib_inline",
    "ro_sync_kib_indirect", "ro_sync_kib_indirect_copy", "ro_sync_kib_dma",
    "ro_sync_kib_multi_range", "ro_sync_kib_overlap_join", "ro_sync_kib_cached_write",
    "ro_sync_kib_other",
    "ro_sync_le_4k", "ro_sync_le_64k", "ro_sync_le_256k", "ro_sync_over_256k",
    "ro_shadow_syncs", "ro_shadow_kib", "ro_shadow_over_cap", "ro_shadow_over_budget",
    "ro_shadow_pending_demote", "ro_shadow_repeat_demote", "ro_shadow_over_count",
    "ro_shadow_reader_demote", "ro_shadow_unchanged_skip", "ro_shadow_cmp_over_budget",
    "alias_reach_ro_storage", "alias_reach_w_storage", "alias_reach_texel", "alias_reach_uniform",
    "alias_guess_ro_storage", "alias_guess_w_storage", "alias_guess_texel", "alias_guess_uniform",
    "alias_none",
    "own_fast", "own_slow_new", "own_slow_disarm", "own_slow_host", "own_slow_pages",
    "release_queue",
    "split_drains", "split_drain_ns", "split_lag_waits", "split_space_ns",
    "prep_packets", "prep_bytes", "prep_store_records", "prep_predicted_hazards",
    "prep_wildcard_packets", "prep_native_backcalls", "prep_apply_ns", "prep_capture_ns",
    "prep_backcalls", "prep_wildcard_hazards", "prep_forwarded_reads", "prep_front_reads",
    "prep_hazard_gpfifo", "prep_hazard_sem", "prep_hazard_mme", "prep_hazard_qmd",
    "prep_hazard_cbuf", "prep_hazard_mem", "prep_verify_checks", "prep_mismatch_regs",
    "prep_mismatch_draw", "prep_mismatch_cbuf", "prep_mismatch_launch", "prep_mismatch_forward",
    "prep_missed_hazard",
    "prep_release_forwards", "prep_pending_flushes", "prep_stale_wildcards",
    "prep_front_busy_ns", "prep_back_busy_ns", "prep_front_wait_ns", "prep_back_idle_ns",
    "prep_drain_gpfifo", "prep_drain_sem", "prep_drain_mme", "prep_drain_qmd",
    "prep_drain_backcall", "prep_drain_other", "prep_front_gpu_waits", "prep_front_gpu_wait_us",
    "prep_backcall_wait_ns", "prep_native_wait_ns", "prep_urgent_calls", "prep_urgent_wait_ns",
    "prep_front_flush_skips", "prep_back_rejects",
    "prep_urgent_native_read", "prep_urgent_release_fences", "prep_urgent_query_wait",
    "prep_urgent_flush", "prep_urgent_must_flush", "prep_urgent_sem_release",
    "prep_backcall_native_can", "prep_backcall_native_capture", "prep_backcall_flush",
    "prep_backcall_other", "prep_query_fence_made", "prep_native_can_hits",
    "prep_native_can_mismatch", "prep_native_tokens", "prep_native_token_drains",
    "prep_native_front_reads", "prep_native_token_null", "prep_front_dirty_skips",
    "prep_front_dirty_under", "prep_front_dirty_over", "prep_fences_async",
    "prep_native_binding_misses",
    "prep_mf_queries", "prep_mf_summary_hit", "prep_mf_outside", "prep_mf_direct_not_quiet",
    "prep_mf_direct_span", "prep_mf_direct_stamp", "prep_mf_direct_gpu", "prep_mf_direct_window",
    "prep_mf_direct_late", "prep_mf_buffer_dirty", "prep_mf_buffer_dirty_direct",
    "prep_mf_summary_coarse", "prep_mf_lock_miss", "prep_mf_direct_pending", "prep_mf_direct_clean",
    "prep_mf_direct_unsure", "prep_mf_front_dirty", "prep_mf_front_clean", "prep_mf_back_dirty",
    "prep_mf_back_clean", "prep_mf_by_native_params", "prep_mf_by_macro_params",
    "prep_mf_by_stream_params", "prep_mf_by_entry", "prep_mf_by_mme", "prep_mf_by_qmd",
    "prep_mf_by_sem", "prep_mf_by_cond", "prep_mf_by_other", "prep_mf_all_as_buffer",
    "prep_flush_precise_skips", "prep_front_precise_over",
    "prep_drain_gpfifo_ns", "prep_drain_sem_ns", "prep_drain_mme_ns", "prep_drain_qmd_ns",
    "prep_drain_backcall_ns", "prep_drain_other_ns", "prep_drain_wildcard_ns",
    "prep_urgent_native_read_ns", "prep_urgent_release_fences_ns", "prep_urgent_query_wait_ns",
    "prep_urgent_flush_ns", "prep_urgent_must_flush_ns", "prep_urgent_sem_release_ns",
    "prep_backcall_native_can_ns", "prep_backcall_native_capture_ns", "prep_backcall_flush_ns",
    "prep_backcall_other_ns", "prep_backcall_cond_render", "prep_backcall_direct_use",
    "prep_backcall_tfb", "prep_backcall_surface_copy", "prep_backcall_invalidate",
    "prep_backcall_owner", "prep_backcall_cond_render_ns", "prep_backcall_direct_use_ns",
    "prep_backcall_tfb_ns", "prep_backcall_surface_copy_ns", "prep_backcall_invalidate_ns",
    "prep_backcall_owner_ns",
    "prep_wild_unknown_gfx", "prep_wild_sig_gfx", "prep_wild_tfb", "prep_wild_compute",
    "prep_wild_dma", "prep_wild_blit", "prep_wild_upload", "prep_stale_resolved",
    "prep_shader_removals",
    "prep_back_ns_draw", "prep_back_ns_draw_indirect", "prep_back_ns_draw_texture",
    "prep_back_ns_clear", "prep_back_ns_dispatch", "prep_back_ns_sync", "prep_back_ns_other",
    "prep_back_n_draw", "prep_back_n_draw_indirect", "prep_back_n_draw_texture",
    "prep_back_n_clear", "prep_back_n_dispatch", "prep_back_n_sync", "prep_back_n_other",
    "prep_burn_back_n", "prep_burn_front_n", "burn_guest_n",
    "prep_back_ch_ns_0", "prep_back_ch_ns_1", "prep_back_ch_ns_2", "prep_back_ch_ns_3",
    "prep_back_ch_ns_4", "prep_back_ch_ns_5", "prep_back_ch_ns_6", "prep_back_ch_ns_7",
    "prep_back_ch_n_0", "prep_back_ch_n_1", "prep_back_ch_n_2", "prep_back_ch_n_3",
    "prep_back_ch_n_4", "prep_back_ch_n_5", "prep_back_ch_n_6", "prep_back_ch_n_7",
    "prep_native_copies", "prep_native_copy_failed", "prep_flush_forwarded_skips",
    "prep_sem_hz_other", "prep_sem_hz_gpu", "prep_sem_hz_query", "prep_sem_hz_payload",
    "prep_sem_hz_fence", "prep_sem_hz_reduction", "prep_sem_hz_dma", "prep_sem_hz_native",
    "prep_sem_hz_inline", "prep_sem_hz_cbuf", "prep_sem_hz_reduction_fenced",
    "prep_verify_failed", "prep_worker_oracle", "prep_worker_under", "prep_completion_waits",
    "prep_device_bounded", "prep_stale_overflow", "prep_sem_release_front", "prep_unordered_dma",
    "prep_back_exceptions", "prep_page_table_front", "prep_page_table_drains",
    "prep_mf_dirty_kept", "prep_device_kept", "prep_device_pieces", "prep_device_walks",
    "prep_sig_published_dropped", "prep_sig_miss_dropped", "prep_sig_miss_no_pipeline",
    "prep_sig_miss_other", "prep_reduce_predicted", "prep_reduce_mispredict",
    "prep_reduce_unpred_wildcard", "prep_reduce_unpred_writer", "prep_reduce_unpred_awaiting",
    "prep_reduce_unpred_no_base", "prep_reduce_unpred_split", "prep_reduce_unpred_release",
    "prep_reduce_unpred_not_direct", "prep_reduce_killed", "prep_sig_dropped_lookup_miss",
    "prep_reduce_unpred_nd_unmapped", "prep_reduce_unpred_nd_not_promoted",
    "prep_reduce_unpred_nd_demoted", "prep_reduce_fenced", "prep_reduce_fenced_flip",
    "prep_sem_skip_fenced", "prep_sig_dropped_miss_infos", "prep_sig_dropped_miss_no_pipeline",
    "prep_sig_dropped_miss_unbuilt", "prep_sig_dropped_miss_other",
    "prep_sig_dropped_translate_queued", "prep_sig_dropped_translated",
    "prep_drain_backlog_words", "prep_drain_target_words", "prep_drain_back_asleep",
    "sem_acquire_parks", "sem_acquire_park_ns", "sem_acquire_resume_wake",
    "sem_acquire_resume_poll", "prep_sem_park_gated", "prep_sig_dropped_program_made",
    "prep_sig_dropped_not_ready", "prep_sig_dropped_translate_failed",
    "prep_sig_dropped_program_busy", "prep_sig_dropped_env_mismatch",
    "prep_sem_provisional_drains", "prep_park_flush_skipped", "prep_park_flush_paid",
    "sem_acquire_park_max_ns", "sem_acquire_parks_over_1ms", "sem_acquire_resume_gate",
    "prep_gate_wakes", "prep_t3_no_worker", "prep_t3_not_native", "prep_t3_no_reuse",
    "prep_t3_in_flight", "prep_t3_fail_cap", "prep_t3_detach_failed", "prep_t3_pool_too_large",
    "prep_t3_variant_cap", "prep_nostore_published", "prep_nostore_unproven_store",
    "prep_nostore_unproven_cflow", "prep_nostore_unproven_decode", "prep_nostore_contradict",
    "prep_nostore_miss_store", "prep_nostore_miss_cflow", "prep_nostore_miss_other",
    "prep_sig_miss_stale", "prep_sig_dep_wild_pending", "prep_removal_entries",
    "prep_removal_same_code", "prep_sig_dep_copy_pending", "prep_park_epoch_only",
    "prep_park_owed_paid_idle", "prep_park_owed_paid_other", "prep_park_owed_deferred",
    "prep_park_owed_paid_zpass", "direct_accept_range_free", "direct_reject_cur_owed",
    "direct_reject_cur", "direct_reject_inflight", "use_range_hull",
    "split_back_wakes", "split_sleeps_lag", "split_sleeps_space", "split_sleeps_drain",
    "split_wake_timeouts", "split_wake_target_met_after_timeout",
    "range_fastpath", "vrc_hit", "vrc_hit_prefix", "vrc_miss_size", "vrc_miss_new",
    "vrc_invalidated", "vrc_pages_walked", "vrc_walks_gfx", "vrc_walks_compute",
    "native_array_draws", "native_array_reject_replay", "native_array_reject_xfb",
    "native_array_reject_draw_state", "native_array_reject_topology",
    "native_array_reject_mapping", "native_array_reject_capture", "native_array_materialized",
    "native_array_mismatch", "native_array_zero_counts",
    "native_array_mismatch_mesh", "native_array_mismatch_ones", "native_array_mismatch_other",
    "native_array_verified", "native_array_verify_dropped",
    "back_trim_kick_batches", "back_trim_publish_skips",
    "array_group_prefetch", "array_group_hits", "array_group_misses", "array_group_wasted",
    "array_group_reobtain", "array_group_mismatch", "array_group_verified",
    "array_group_verify_dropped",
    "array_group_end_upload", "array_group_end_clear", "array_group_end_query",
    "array_group_end_index_compute", "array_group_end_guest_compute", "array_group_end_texture",
    "array_group_end_readback", "array_group_end_attachment_change", "array_group_end_wfi",
    "array_group_end_submit", "array_group_end_helper_blit", "array_group_end_other",
    "array_group_end_draw_write",
    "skip_alias_copies", "skip_alias_copy_bytes",
    "array_group_reobtain_cap",
    "front_trim_mf_summary_dirty", "front_trim_mf_summary_checked",
    "front_trim_mf_summary_precise_dirty", "front_trim_overlay_ranged",
    "back_trim_publish_early_skips",
    "native_capture_discontig", "front_trim_overlay_mismatch",
    "back_trim_early_mismatch", "front_trim_qmd_skip",
    "front_trim_qmd_inline", "front_trim_qmd_failed", "front_trim_qmd_check",
    "front_trim_qmd_mismatch", "front_trim_qmd_check_failed", "fault_dims_copy_injected",
    "rt_clip_width_hits", "rt_clip_width_skip_other", "rt_clip_width_skip_offset",
    "rt_clip_width_skip_height", "rt_clip_width_skip_pad", "rt_clip_width_skip_none",
    "rt_clip_width_skip_fb", "rt_clip_width_skip_layout", "rt_clip_width_feedback_overlap",
    "rt_clip_width_feedback_disjoint", "rt_clip_width_skip_feedback",
    "rt_clip_width_sync_t_to_p", "full_clear_denied_aspect", "hv_read_block_over_2ms",
    "hv_read_block_max_us", "rt_clip_width_overlap_after", "rt_clip_width_blocked",
    "guest_ptr_memo_hits", "guest_ptr_memo_miss_page", "guest_ptr_memo_miss_gen",
    "guest_ptr_memo_fb_pending", "guest_ptr_memo_fb_shim", "guest_ptr_memo_fb_straddle",
    "guest_ptr_memo_fb_unbacked", "guest_ptr_memo_checks", "guest_ptr_memo_mismatch",
    "idle_poll_hits", "idle_poll_timeouts", "idle_poll_ns", "idle_poll_denied",
    "idle_poll_budget_exit", "idle_poll_waits", "idle_gap_lt5", "idle_gap_5_10", "idle_gap_10_20", "idle_gap_20_50",
    "idle_gap_50_100", "idle_gap_100_250", "idle_gap_ge250",
    "proc_cpu_us", "proc_energy_nj", "xfer_ref_image", "xfer_ref_query", "xfer_ref_query_final",
    "xfer_ref_query_host", "qrw_ordered", "qrw_ordered_pop_ns", "qrw_ordered_back_ns",
    "qrw_ordered_flush_ns", "qrw_ordered_host_sync", "qrw_ordered_idle", "qrw_ordered_idle_ns",
    "qrw_ordered_busy", "qrw_ordered_busy_ns",
    "hw_gpu_pop_waits", "hw_gpu_pop_lt5", "hw_gpu_pop_5_10", "hw_gpu_pop_10_20", "hw_gpu_pop_20_50",
    "hw_gpu_pop_50_100", "hw_gpu_pop_100_250", "hw_gpu_pop_ge250", "hw_gpu_pop_notified", "hw_gpu_pop_notify_ns",
    "hw_gpu_park_waits", "hw_gpu_park_lt5", "hw_gpu_park_5_10", "hw_gpu_park_10_20", "hw_gpu_park_20_50",
    "hw_gpu_park_50_100", "hw_gpu_park_100_250", "hw_gpu_park_ge250", "hw_gpu_park_notified", "hw_gpu_park_notify_ns",
    "hw_back_sleep_waits", "hw_back_sleep_lt5", "hw_back_sleep_5_10", "hw_back_sleep_10_20", "hw_back_sleep_20_50",
    "hw_back_sleep_50_100", "hw_back_sleep_100_250", "hw_back_sleep_ge250", "hw_back_sleep_notified", "hw_back_sleep_notify_ns",
    "hw_front_space_waits", "hw_front_space_lt5", "hw_front_space_5_10", "hw_front_space_10_20", "hw_front_space_20_50",
    "hw_front_space_50_100", "hw_front_space_100_250", "hw_front_space_ge250", "hw_front_space_notified", "hw_front_space_notify_ns",
    "hw_push_sync_waits", "hw_push_sync_lt5", "hw_push_sync_5_10", "hw_push_sync_10_20", "hw_push_sync_20_50",
    "hw_push_sync_50_100", "hw_push_sync_100_250", "hw_push_sync_ge250", "hw_push_sync_notified", "hw_push_sync_notify_ns",
    "hw_vk_worker_waits", "hw_vk_worker_lt5", "hw_vk_worker_5_10", "hw_vk_worker_10_20", "hw_vk_worker_20_50",
    "hw_vk_worker_50_100", "hw_vk_worker_100_250", "hw_vk_worker_ge250", "hw_vk_worker_notified", "hw_vk_worker_notify_ns",
    "hw_fence_wait_waits", "hw_fence_wait_lt5", "hw_fence_wait_5_10", "hw_fence_wait_10_20", "hw_fence_wait_20_50",
    "hw_fence_wait_50_100", "hw_fence_wait_100_250", "hw_fence_wait_ge250", "hw_fence_wait_notified", "hw_fence_wait_notify_ns",
    "gpu_hot_wait_hits", "gpu_hot_wait_timeouts", "gpu_hot_wait_ns", "back_hot_wait_hits",
    "back_hot_wait_timeouts", "back_hot_wait_ns", "vkworker_sleeps", "vkworker_notifies",
    "vkworker_hot_hits", "vkworker_hot_timeouts", "vkworker_hot_ns",
    "poll_end_tier0",
    "poll_end_tier1", "poll_end_tier2", "back_tier0", "back_tier1", "back_tier2", "gpu_tier0",
    "gpu_tier1", "gpu_tier2", "front_desc_checks", "front_desc_check_ns",
    "front_desc_ledger_records", "front_desc_overlays", "ssbo_memo_hits", "ssbo_memo_miss",
    "ssbo_memo_checks", "ssbo_memo_mismatch",
    "report_packets", "report_ns",
    "ack_waits", "ack_wait_ns",
    "xfer_retry_ok", "xfer_retry_query", "xfer_retry_image",
    "xfer_retry_timeout", "xfer_retry_other", "xfer_retry_ns_ok", "xfer_retry_ns_query",
    "xfer_retry_ns_image", "xfer_retry_ns_timeout", "xfer_retry_ns_other",
    "noatt_passes", "noatt_restarts", "noatt_outside",
    "front_desc_index_hits", "front_desc_index_fallbacks",
    "front_desc_newest_records", "front_desc_overlay_records", "front_desc_fallback_records",
    "front_desc_wide_records",
    "capture_hoisted", "capture_hoist_refused_tick", "capture_hoist_refused_cpu",
    "capture_hoist_verify_checks", "capture_hoist_verify_mismatch",
    "demand_build_waits", "demand_build_queue_ns", "demand_build_run_ns", "demand_build_busy",
    "upload_break_site_ubo_gfx", "upload_break_site_ubo_compute", "upload_break_site_ssbo_ro",
    "upload_break_site_ssbo_rw", "upload_break_site_texbuf", "upload_break_site_vertex",
    "upload_break_site_index", "upload_break_site_inline", "upload_break_site_indirect",
    "upload_break_site_indirect_copy", "upload_break_site_dma", "upload_break_site_multirange",
    "upload_break_site_overlap_join", "upload_break_site_cached_write", "upload_break_site_other",
    "upload_break_site_texture",
    "upload_break_size_le256", "upload_break_size_le4k", "upload_break_size_le64k",
    "upload_break_size_gt64k", "upload_break_size_unknown",
    "upload_break_why_too_large", "upload_break_why_gpu_written", "upload_break_why_not_read_only",
    "upload_break_why_partial_dirty", "upload_break_why_shadow_off", "upload_break_why_no_shadow",
    "upload_break_why_other", "upload_break_why_unnoted",
    "upload_break_reorder_busy", "upload_break_reorder_pending", "upload_break_reorder_off",
    "upload_break_reorder_not_stream", "upload_break_reorder_not_tried",
    "guest_sleeps", "guest_sleep_requested_ns", "guest_sleep_actual_ns", "guest_sleep_overshoot_ns",
    "guest_sleep_over_lt50us", "guest_sleep_over_lt200us", "guest_sleep_over_lt1ms",
    "guest_sleep_over_ge1ms", "guest_sleep_woken", "guest_sleep_runnable_ns",
    "guest_sleep_wake_overshoot_ns",
    "guest_sleep_req_le20us", "guest_sleep_req_le50us", "guest_sleep_req_le100us",
    "guest_sleep_req_le1ms", "guest_sleep_req_gt1ms",
    "desc_id_cache_hits", "desc_id_cache_misses", "desc_id_cache_mismatch",
    "ssbo_bind_memo_hits", "ssbo_bind_memo_misses", "ssbo_bind_memo_mismatch",
    "ssbo_bind_memo_decode_hits", "ssbo_bind_memo_touch", "ssbo_bind_memo_backoff",
    "ssbo_bind_memo_backoff_lost",
    "ssbo_bind_gfx_direct_resolved", "ssbo_bind_gfx_direct_same", "ssbo_bind_gfx_direct_valid",
    "ssbo_bind_gfx_demoted_resolved", "ssbo_bind_gfx_demoted_same", "ssbo_bind_gfx_demoted_valid",
    "ssbo_bind_cs_direct_resolved", "ssbo_bind_cs_direct_same", "ssbo_bind_cs_direct_valid",
    "ssbo_bind_cs_demoted_resolved", "ssbo_bind_cs_demoted_same", "ssbo_bind_cs_demoted_valid",
    "sem_parks",
    "sem_park_release_payload", "sem_park_release_fence_report", "sem_park_release_reduction",
    "sem_park_release_qmd", "sem_park_release_read_gate", "sem_park_release_read",
    "sem_park_already_known", "sem_resume_back_idle_ns",
    "back_wait_buffer_n", "back_wait_buffer_us", "back_wait_query_n", "back_wait_query_us",
    "back_wait_ordered_read_n", "back_wait_ordered_read_us", "back_wait_other_n",
    "back_wait_other_us",
    "cs_dispatches", "cs_total_ns", "cs_bind_ns", "cs_mark_written_ns", "cs_sync_ns",
    "cs_desc_ns", "cs_barrier_ns", "cs_flush_ns", "cs_rest_ns", "cs_bind_direct_ns",
    "cs_bind_demoted_ns", "cs_mark_written_calls", "cs_mark_written_bytes",
    "ssbo_demoted_age_0", "ssbo_demoted_age_1", "ssbo_demoted_age_2_7",
    "ssbo_demoted_age_8_63", "ssbo_demoted_age_64_plus", "ssbo_demoted_age_never",
    "gw_ranges", "gw_no_interest", "gw_buffer_only", "gw_image_only", "gw_direct_only",
    "gw_multi", "gw_ns", "gw_no_interest_ns",
    "ssbo_demoted_gfx_rd", "ssbo_demoted_gfx_wr", "ssbo_demoted_cs_rd", "ssbo_demoted_cs_wr",
    "ssbo_demoted_rule_still_holds_gfx_rd", "ssbo_demoted_rule_still_holds_gfx_wr",
    "ssbo_demoted_rule_still_holds_cs_rd", "ssbo_demoted_rule_still_holds_cs_wr",
    "ssbo_demoted_rule_lapsed_gfx_rd", "ssbo_demoted_rule_lapsed_gfx_wr",
    "ssbo_demoted_rule_lapsed_cs_rd", "ssbo_demoted_rule_lapsed_cs_wr",
    "ssbo_demoted_cpu_dirty_gfx_rd", "ssbo_demoted_cpu_dirty_gfx_wr",
    "ssbo_demoted_cpu_dirty_cs_rd", "ssbo_demoted_cpu_dirty_cs_wr",
    "ssbo_demoted_rule_unknown", "ssbo_demoted_rule_ro_reader", "ssbo_demoted_rule_ro_cap",
    "ssbo_demoted_rule_ro_pending", "ssbo_demoted_rule_ro_repeat", "ssbo_demoted_rule_ro_count",
    "ssbo_demoted_rule_ro_budget", "ssbo_demoted_rule_ro_other", "ssbo_demoted_rule_writer_sync",
    "ssbo_demoted_rule_legacy_write", "ssbo_demoted_rule_alias", "ssbo_demoted_rule_mark_written",
    "ssbo_demoted_rule_r_fault", "ssbo_demoted_rule_host_r", "ssbo_demoted_rule_lease",
    "cs_written_exact_bytes", "cs_written_shader_bytes", "cs_written_guess_8m_bytes",
    "cs_written_guess_64m_bytes",
    "g_read_fault_mark_exact", "g_read_fault_mark_shader", "g_read_fault_mark_guess_8m",
    "g_read_fault_mark_guess_64m", "g_read_fault_mark_none",
    "g_read_fault_mark_exact_us", "g_read_fault_mark_shader_us", "g_read_fault_mark_guess_8m_us",
    "g_read_fault_mark_guess_64m_us", "g_read_fault_mark_none_us",
    "ssbo_resolve_gfx_demoted_n", "ssbo_resolve_gfx_demoted_ns", "ssbo_resolve_gfx_direct_memo_n",
    "ssbo_resolve_gfx_direct_memo_ns", "ssbo_resolve_gfx_direct_full_n",
    "ssbo_resolve_gfx_direct_full_ns", "ssbo_resolve_gfx_other_n", "ssbo_resolve_gfx_other_ns",
    "ssbo_resolve_cs_demoted_n", "ssbo_resolve_cs_demoted_ns", "ssbo_resolve_cs_direct_memo_n",
    "ssbo_resolve_cs_direct_memo_ns", "ssbo_resolve_cs_direct_full_n",
    "ssbo_resolve_cs_direct_full_ns", "ssbo_resolve_cs_other_n", "ssbo_resolve_cs_other_ns",
    "ssbo_resolve_gfx_demoted_bind_n", "ssbo_resolve_gfx_demoted_bind_ns",
    "ssbo_resolve_cs_demoted_bind_n", "ssbo_resolve_cs_demoted_bind_ns",
    "cs_mark_repeat_calls", "cs_mark_repeat_bytes",
    "prep_refresh_took_dirty", "fb_layer_mismatch", "tex_header_offset_remaps",
    "qcopy_dst_overlap", "qcopy_dst_partial", "qcopy_cross_barrier",
    "pop_lands", "pop_pages", "pop_masked_chunks",
    "table_ptr_over64m_cs", "table_ptr_over64m_gfx", "table_ptr_run_max_mib",
    "cond_read_n", "cond_read_ns",
    "shadow_try_index", "shadow_try_vertex", "shadow_try_ubo_gfx", "shadow_try_ubo_cs",
    "shadow_try_ssbo_gfx", "shadow_try_ssbo_cs",
    "shadow_clean_index", "shadow_clean_vertex", "shadow_clean_ubo_gfx", "shadow_clean_ubo_cs",
    "shadow_clean_ssbo_gfx", "shadow_clean_ssbo_cs",
    "cs_demoted_bind_le256k", "cs_demoted_bind_le4m", "cs_demoted_bind_le16m",
    "cs_demoted_bind_le64m", "cs_demoted_bind_gt64m",
    "sparse_zero_backed_kib",
    "sync_fast_verify_word", "sync_fast_verify_sync", "sync_fast_verify_pages",
    "store_fast_hits", "inval_exact_adds", "inval_block_joins",
    "sync_fast_check_word", "sync_fast_check_sync", "sync_fast_check_pages",
    "lock_spin_hit", "lock_spin_timeout", "lock_spin_interrupted", "lock_spin_credit_skip",
    "lock_spin_stale",
    "sched_lock_contended", "sched_lock_sleeps", "sched_lock_wait_ns",
    "lru_first_touches", "lru_lazy_relinks",
    "lru_walk_stop_fresh", "lru_walk_stop_budget", "gc_visit_kept",
    "gpu_va_allocs",
    "sparse_lock_contended", "sparse_lock_drops", "sparse_wait_drops", "gc_sparse_kept",
    "dirty_collect_split", "cpu_write_remarked", "buffer_scrub_other",
    "desc_ring_guard_waits", "sw_blit_fallback", "sw_blit_refused",
    "hv_read_qe_early", "hv_read_qe_wait", "hv_read_qe_wait_us", "hv_read_qe_wait_timeout",
    "hv_read_qe_far", "hv_read_qe_landed", "hv_read_qe_unfenced", "hv_read_qe_unknown",
    "hv_read_qe_refused", "hv_read_qe_final", "hv_read_qe_tick_unknown",
    "hv_read_qe_still_cached", "hv_read_bw", "hv_read_bw_deferred", "hv_read_bw_us", "hv_read_bw_submit",
    "hv_read_bw_timeout", "hv_read_qe_gap_max_us",
    "hs_red_fenced", "hs_red_predicted", "hs_red_unseeded", "hs_red_checked", "hs_red_mismatch",
    "hs_red_base_diff", "hs_chain_words", "hs_chain_seeds", "hs_chain_wr_release",
    "hs_chain_wr_other", "hs_chain_wr_wild", "hs_chain_wr_direct", "hs_chain_mismatch_drops",
    "hs_parks", "hs_parks_gated", "hs_parks_chain", "hs_parks_pass", "hs_parks_pass_gated",
    "hs_park_ns", "hs_park_ns_gated", "hs_park_ns_pass", "hs_park_ns_pass_gated",
    "hs_lw_back_ns_other", "hs_lw_back_ns_fence", "hs_lw_back_ns_back", "hs_lw_back_ns_front",
    "hs_lw_back_ns_vcpu", "hs_lw_back_ns_xfer_gpu", "hs_lw_back_ns_xfer_nogpu",
    "hs_lw_back_ns_read", "hs_lw_back_n_other", "hs_lw_back_n_fence", "hs_lw_back_n_back",
    "hs_lw_back_n_front", "hs_lw_back_n_vcpu", "hs_lw_back_n_xfer_gpu", "hs_lw_back_n_xfer_nogpu",
    "hs_lw_back_n_read", "hs_lw_front_ns_other", "hs_lw_front_ns_fence", "hs_lw_front_ns_back",
    "hs_lw_front_ns_front", "hs_lw_front_ns_vcpu", "hs_lw_front_ns_xfer_gpu",
    "hs_lw_front_ns_xfer_nogpu", "hs_lw_front_ns_read", "hs_lw_front_n_other",
    "hs_lw_front_n_fence", "hs_lw_front_n_back", "hs_lw_front_n_front", "hs_lw_front_n_vcpu",
    "hs_lw_front_n_xfer_gpu", "hs_lw_front_n_xfer_nogpu", "hs_lw_front_n_read", "hs_hold_xfer_gpu",
    "hs_hold_xfer_gpu_ns", "hs_hold_xfer_nogpu", "hs_hold_xfer_nogpu_ns", "hs_hold_read",
    "hs_hold_read_ns", "hs_xfer_ok_gpu", "hs_xfer_ok_nogpu", "hs_xfer_ok_read", "hs_front_park_ns",
    "hs_front_idle_ns", "hs_back_run_ns_draw", "hs_back_run_ns_drawind", "hs_back_run_ns_drawtex",
    "hs_back_run_ns_clear", "hs_back_run_ns_dispatch", "hs_back_run_ns_sync",
    "hs_back_run_ns_other", "hs_back_run_ns_ring", "hs_back_run_n_draw", "hs_back_run_n_drawind",
    "hs_back_run_n_drawtex", "hs_back_run_n_clear", "hs_back_run_n_dispatch", "hs_back_run_n_sync",
    "hs_back_run_n_other", "hs_back_run_n_ring", "hs_back_park_ns_draw", "hs_back_park_ns_drawind",
    "hs_back_park_ns_drawtex", "hs_back_park_ns_clear", "hs_back_park_ns_dispatch",
    "hs_back_park_ns_sync", "hs_back_park_ns_other", "hs_back_park_ns_ring", "hs_back_park_n_draw",
    "hs_back_park_n_drawind", "hs_back_park_n_drawtex", "hs_back_park_n_clear",
    "hs_back_park_n_dispatch", "hs_back_park_n_sync", "hs_back_park_n_other", "hs_back_park_n_ring",
    "hs_back_idle_ns_draw", "hs_back_idle_ns_drawind", "hs_back_idle_ns_drawtex",
    "hs_back_idle_ns_clear", "hs_back_idle_ns_dispatch", "hs_back_idle_ns_sync",
    "hs_back_idle_ns_other", "hs_back_idle_ns_ring", "hs_back_idle_n_draw",
    "hs_back_idle_n_drawind", "hs_back_idle_n_drawtex", "hs_back_idle_n_clear",
    "hs_back_idle_n_dispatch", "hs_back_idle_n_sync", "hs_back_idle_n_other", "hs_back_idle_n_ring",
    "split_wake_syscalls_skipped",
    "inval_skip_ranges", "inval_skip_dropped", "inval_skip_dropped_bytes", "inval_skip_kept_bytes",
    "inval_skip_kept_off", "inval_skip_kept_direct", "inval_skip_kept_gpumod",
    "inval_skip_kept_image", "inval_skip_kept_query", "inval_skip_kept_report",
    "inval_skip_kept_shader", "inval_skip_kept_tracker", "inval_skip_kept_trap",
    "inval_skip_checks", "inval_skip_fail_texture", "inval_skip_fail_buffer",
    "inval_skip_fail_query", "inval_skip_fail_shader", "inval_skip_failed",
    "inval_skip_flushes", "inval_skip_all_dropped", "inval_skip_flush_ns", "inval_skip_inner_ns",
    "inval_skip_tracker_clears_other",
    "cs_publish_skips", "cs_publish_skip_mismatch",
    "cs_written_memo_hits", "cs_written_memo_misses", "cs_written_memo_mismatch",
    "cs_range_memo_hits", "cs_range_memo_misses",
    "cc_tex_refresh", "cc_tex_refresh_ns", "cc_tex_linear_bytes", "cc_tex_deswizzle_bytes",
    "cc_tex_layout_ns", "cc_tex_convert_bytes", "cc_tex_convert_ns", "cc_tex_gpu_decode_bytes",
    "cc_tex_gpu_unswizzle_bytes", "cc_present_raw_bytes",
    "cc_tex_download", "cc_tex_download_bytes", "cc_tex_swizzle_bytes", "cc_tex_swizzle_ns",
    "cc_upload_ns",
    "cc_up_bytes_ubo_gfx", "cc_up_bytes_ubo_compute", "cc_up_bytes_ssbo_ro", "cc_up_bytes_ssbo_rw",
    "cc_up_bytes_texbuf", "cc_up_bytes_vertex", "cc_up_bytes_index", "cc_up_bytes_inline",
    "cc_up_bytes_indirect", "cc_up_bytes_indirect_copy", "cc_up_bytes_dma",
    "cc_up_bytes_multirange", "cc_up_bytes_overlap_join", "cc_up_bytes_cached_write",
    "cc_up_bytes_other",
    "cc_ubo_stream", "cc_ubo_stream_bytes", "cc_ubo_reuse_bytes", "cc_ubo_cs_stream_bytes",
    "cc_ubo_snapshot_bytes", "cc_u8_widen_bytes",
    "cc_ssbo_direct", "cc_ssbo_direct_bytes", "cc_ssbo_legacy", "cc_ssbo_legacy_bytes",
    "cc_ssbo_legacy_wr", "cc_ssbo_legacy_wr_bytes",
    "cc_buf_dl_sync", "cc_buf_dl_sync_bytes", "cc_buf_dl_sync_ns", "cc_dma_copy",
    "cc_dma_copy_bytes", "cc_join_bytes",
    "lc_rounds", "lc_round_pages", "lc_round_p1", "lc_round_p2to4", "lc_round_p5to16",
    "lc_round_p17",
    "lc_round_ubo_gfx", "lc_round_ubo_compute", "lc_round_ssbo_ro", "lc_round_ssbo_rw",
    "lc_round_texbuf", "lc_round_vertex", "lc_round_index", "lc_round_inline",
    "lc_round_indirect", "lc_round_indirect_copy", "lc_round_dma", "lc_round_multirange",
    "lc_round_overlap_join", "lc_round_cached_write", "lc_round_other", "lc_round_ssbo_cs",
    "lc_syncs", "lc_sync_r1", "lc_sync_r2", "lc_sync_r3to4", "lc_sync_r5",
    "lc_pkt_r1", "lc_pkt_r2", "lc_pkt_r3to4", "lc_pkt_r5", "lc_pkt_ksync2",
    "lc_rearm_dirty", "lc_rearm_clean", "lc_kick_deferred", "lc_kick_batched", "lc_kick_cross",
    "lc_lease_01", "lc_lease_02", "lc_lease_12", "lc_lease_21", "lc_lease_10", "lc_lease_20",
    "lc_fault_read", "lc_fault_write", "lc_lazy_keep", "lc_lazy_lift_read", "lc_lazy_lift_write",
    "lc_gfx_leg_resolve_n", "lc_gfx_leg_resolve_ns", "lc_gfx_leg_bind_n", "lc_gfx_leg_bind_ns",
    "lc_gfx_leg_sync_clean_n", "lc_gfx_leg_sync_clean_ns", "lc_gfx_leg_sync_dirty_n",
    "lc_gfx_leg_sync_dirty_ns", "lc_gfx_leg_ro_clean_same",
    "acqfwd_red_predicted", "acqfwd_red_checked", "acqfwd_red_unseeded", "acqfwd_mispredict",
    "acqfwd_base_diff", "acqfwd_flip", "acqfwd_killed", "acqfwd_slot_full", "acqfwd_unchecked",
    "acqfwd_reordered", "acqfwd_write_hazards", "acqfwd_drops_writer", "acqfwd_drops_wild", "acqfwd_drops_direct", "acqfwd_forwards",
    "acqfwd_not_forwarded_invalid", "acqfwd_not_forwarded_no_match",
    "acqfwd_not_forwarded_killed", "acqfwd_not_forwarded_readers",
    "acqfwd_not_forwarded_queued", "acqfwd_lead_words", "acqfwd_lead_words_max",
    "acqfwd_window_reads_gpfifo", "acqfwd_window_reads_sem", "acqfwd_window_reads_mme",
    "acqfwd_window_reads_qmd", "acqfwd_window_reads_cbuf", "acqfwd_window_reads_mem",
    "acqfwd_window_drains_gpfifo", "acqfwd_window_drains_sem", "acqfwd_window_drains_mme",
    "acqfwd_window_drains_qmd", "acqfwd_window_drains_cbuf", "acqfwd_window_drains_mem",
    "acqfwd_yields", "sem_acquire_resume_forward",
    "wk_guest_waits", "wk_guest_rounds", "wk_guest_lag_n", "wk_guest_lag_ns", "wk_guest_lag_b0",
    "wk_guest_lag_b1", "wk_guest_lag_b2", "wk_guest_lag_b3", "wk_guest_lag_b4", "wk_guest_lag_b5",
    "wk_guest_lag_b6", "wk_guest_lag_b7", "wk_retire_waits", "wk_retire_rounds", "wk_retire_lag_n",
    "wk_retire_lag_ns", "wk_retire_lag_b0", "wk_retire_lag_b1", "wk_retire_lag_b2",
    "wk_retire_lag_b3", "wk_retire_lag_b4", "wk_retire_lag_b5", "wk_retire_lag_b6",
    "wk_retire_lag_b7", "wk_front_waits", "wk_front_rounds", "wk_front_lag_n", "wk_front_lag_ns",
    "wk_front_lag_b0", "wk_front_lag_b1", "wk_front_lag_b2", "wk_front_lag_b3", "wk_front_lag_b4",
    "wk_front_lag_b5", "wk_front_lag_b6", "wk_front_lag_b7", "wk_read_waits", "wk_read_rounds",
    "wk_read_lag_n", "wk_read_lag_ns", "wk_read_lag_b0", "wk_read_lag_b1", "wk_read_lag_b2",
    "wk_read_lag_b3", "wk_read_lag_b4", "wk_read_lag_b5", "wk_read_lag_b6", "wk_read_lag_b7",
    "wk_rel_waits", "wk_rel_rounds", "wk_rel_lag_n", "wk_rel_lag_ns", "wk_rel_lag_b0",
    "wk_rel_lag_b1", "wk_rel_lag_b2", "wk_rel_lag_b3", "wk_rel_lag_b4", "wk_rel_lag_b5",
    "wk_rel_lag_b6", "wk_rel_lag_b7", "wk_fault_done", "wk_read_early", "wk_pump_wakes",
    "wk_submit_wakes", "wk_gpu_wakes",
    "rpk_up_slot", "rpk_up_used", "rpk_up_vertex", "rpk_up_site", "rpk_cap_slot",
    "rpk_cap_window", "rpk_slot_gone_le64", "rpk_slot_gone_gt64", "rpk_slot_conflict",
    "rpk_slot_passes", "rpk_holds", "rpk_clear_kept", "rpk_clear_image",
    "ubs_skip", "ubs_compare_equal", "ubs_verify", "ubs_verify_mm", "ubs_no_clean",
    "ubs_front_wild", "ubs_front_dma", "ubs_front_lists", "ubs_front_remap", "ubs_front_writes",
    "ubs_front_async",
    "cond_nis_gone", "cond_nis_invalidated", "cond_nis_nohost", "cond_nis_slots",
    "cond_nis_accumulated", "cond_nis_amend", "cond_nis_phantom", "cond_nis_unsynced",
    "feedback_verify", "feedback_verify_missed", "feedback_verify_needless",
    "pipe_transition_miss", "pipe_transition_evict", "scratch_maps", "scratch_maps_64m",
    "coh_mints", "coh_marks", "coh_repairs_fill", "coh_repairs_up", "coh_repairs_conv",
    "coh_repairs_slow", "coh_repair_bytes", "coh_suspect_bytes", "coh_spurious",
    "coh_stale_accept", "coh_failed", "coh_links", "coh_materialised", "coh_unprotects",
    "coh_invalidates", "coh_reprotects", "coh_retires",
    "coh_possible_binds", "coh_suspect_binds", "coh_ops",
    "coh_dropped_binds", "coh_suspect_outside_op", "coh_suspect_overflow",
    "coh_store_marked", "coh_store_publishes", "coh_store_unstored", "coh_store_overflow",
    "coh_edge_opens", "coh_edge_suspect", "coh_suspect_closes", "coh_close_deferred",
    "coh_hv_writable_tracked", "coh_hv_forced", "coh_faults", "coh_selftest_fail",
    "coh_block_overflow", "coh_block_front", "coh_retire_closes", "coh_close_cross",
    "coh_exact_fragments", "coh_exact_chunks", "coh_exact_fallback", "coh_exact_spared",
    "coh_exact_check_fail", "coh_exact_again", "coh_exact_unstored", "coh_exact_overflow",
    "coh_exact_orphans", "coh_exact_repair_peeked", "coh_exact_land_chunks",
    "coh_exact_saved_land",
    "coh_exact_xfer_chunks", "coh_exact_saved_xfer", "coh_exact_lock_waits",
    "coh_exact_lock_ns", "coh_exact_lock_lt10us", "coh_exact_lock_lt100us",
    "coh_exact_lock_lt1ms", "coh_exact_lock_ge1ms", "coh_exact_saved_gather", "coh_exact_full",
    "coh_exact_lock_busy", "coh_exact_checked_gather", "coh_exact_checked_land",
    "coh_exact_checked_xfer", "coh_exact_fail_gather", "coh_exact_fail_land",
    "coh_exact_fail_xfer", "direct_lazy_done_skips",
    "coh_r1_records", "coh_r1_fills", "coh_r1_fill_bytes", "coh_r1_drop_written",
    "coh_r1_unsupported", "coh_r1_reserves", "coh_r1_stores_over", "coh_r1_take_locked",
    "coh_r1_take_stripes", "coh_r1_take_waits", "coh_r1_take_lock_ns", "coh_r1_direct",
    "coh_r1_cpu_cut",
    "coh_r1_gpu_cut", "coh_r1_suspect", "coh_r1_remnant_bytes", "coh_r1_edge_bytes",
    "coh_r1_demoted", "coh_r1_coh_cleared", "coh_r1_bypass_reads", "coh_r1_unmap_cut",
    "coh_r1_sync_zero", "coh_r1_sync_filtered", "coh_r1_sync_queried", "coh_r1_extent_refresh",
    "coh_r1_download_owed", "coh_r1_download_unfilled",
    "coh_reservations", "coh_r1_cut_uninherited", "coh_op_foreign", "coh_reserve_overflow",
    "coh_reach_records_only",
    "coh_dir_log", "coh_dir_seed_const", "coh_dir_seed_image", "coh_dir_seed_binding",
    "coh_dir_seed_demand",
    "coh_dir_moves", "coh_dir_handover", "coh_dir_handover_drop",
    "coh_dir_unknown", "coh_dir_tie", "coh_dir_cap",
    "coh_dir_ab_cpu", "coh_dir_ab_delete", "coh_dir_ab_unmap", "coh_dir_ab_join",
    "coh_dir_ab_refresh",
    "coh_dir_direct_read", "coh_dir_direct_write",
    "coh_dir_pred_fill", "coh_dir_pred_r3", "coh_dir_pred_r2",
    "coh_dir_miss", "coh_dir_disagree", "coh_dir_fault_fired", "coh_dir_feed_dropped",
    "coh_hold_set", "coh_hold_cert_sync", "coh_hold_cert_debt", "coh_hold_cert_dropped",
    "coh_hold_settled", "coh_hold_superseded", "coh_hold_retired", "coh_hold_interval",
    "coh_hold_abandon_fallback", "coh_hold_abandon_forced",
    "coh_hold_stores", "coh_hold_exit_fallback", "coh_hold_exit_forced", "coh_hold_refused",
    "coh_hold_refs", "coh_hold_overflow", "coh_gate_pass",
    "coh_bind_arm", "coh_bind_guess", "coh_bind_granules", "coh_bind_commit",
    "pt_cas_lost_cache_unmapped", "pt_cas_lost_cache_repointed", "pt_cas_lost_cache_other",
    "pt_cas_lost_uncache_unmapped", "pt_cas_lost_uncache_repointed", "pt_cas_lost_uncache_other",
    "cache_alias_uncache",
    "lr_draws", "lr_clean", "lr_marker",
    "lr_unprov_indirect", "lr_unprov_inline", "lr_unprov_gpu_modified", "lr_unprov_direct_pending",
    "lr_unprov_r1", "lr_unprov_no_span", "lr_unprov_short",
    "lr_scan_bytes", "lr_scan_ns", "lr_exact",
    "quad_cpu", "cc_quad_expand_bytes", "quad_cpu_ns",
    "quad_fb_indirect", "quad_fb_inline", "quad_fb_gpu_modified", "quad_fb_r1",
    "quad_fb_first_nonzero", "quad_fb_short", "quad_fb_direct_pending",
    "quad_base_index_nonzero",
    "lr_nospan_unmapped", "lr_nospan_misaligned", "lr_nospan_gpu_split", "lr_nospan_host_split",
    "lr_split_pieces", "lr_split_clean",
};
static_assert(static_cast<u32>(Counter::ArrayGroupEndDrawWrite) -
                  static_cast<u32>(Counter::ArrayGroupEndUpload) ==
              static_cast<u32>(BreakReason::Count));

inline const bool enabled = std::getenv("EDEN_NX2_PERF_TRIGGER") != nullptr;

/// EDEN_NX2_DRAWPREP_STATS=1 with the perf trigger: the Dp* counters. Some compare bytes and cost
/// GPU-thread time, so measured A/B runs leave them off.
inline bool DrawPrepStats() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_DRAWPREP_STATS");
        return enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

/// EDEN_NX2_HANDOFF_STATS=1 with the perf trigger (diagnostic): the hs_* counters of the front/back
/// handoff: the front value chain for fenced reductions (kept anyway for acquire forwarding)
/// checked by the back, the parks it would
/// pass, cache-lock waits by holder, vCPU transfer holds, and the back's entries by front state.
inline bool HandoffStats() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_HANDOFF_STATS");
        return enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

/// Bumped at each change of what a storage binding's direct resolve depends on: pages marked
/// direct or demoted (Nx2Direct::Pages), CPU-hot granules and pages (DirectMemory::NoteCpuHot,
/// ExpireCpuHot), windows created or retired, GPU mappings (MemoryManager::BumpMappingGeneration).
/// EDEN_NX2_SSBO_BIND_MEMO reuses a direct decision only while it is unchanged
/// (BufferCache::TryDirectStorageMemo); EDEN_NX2_DRAWPREP_STATS counts with it
/// (ssbo_bind_*_valid). Always counted: the events are rare, and an `ab` run's phase 0 must keep
/// it current for phase 1. Bumped after the change (release): a resolve that read the new value
/// sees it.
inline std::atomic<u64> direct_state_gen{1};
inline void BumpDirectStateGen() {
    direct_state_gen.fetch_add(1, std::memory_order_release);
}

/// EDEN_NX2_ALIAS_CENSUS=1 with the perf trigger: the Alias* census (MeasureWriterAliases). It
/// evaluates each writer's provable reach, so measured A/B runs leave it off.
inline bool AliasCensus() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_ALIAS_CENSUS");
        return enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

struct Counters {
    std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> values{};
    std::array<std::atomic<u64>, static_cast<size_t>(BreakReason::Count)> break_requests{};
    std::array<std::atomic<u64>, static_cast<size_t>(BreakReason::Count)> break_ends{};
};

inline Counters counters;

static_assert(counter_names.back() != nullptr, "every counter needs a name");

/// D3.2 census from boot: these counters summed since start (`nx2census` lines on stderr every
/// 600 presents and at exit, with the perf trigger set), no measurement window needed.
inline constexpr std::array census_counters{
    Counter::LegacyGpuWriteStorage, Counter::LegacyGpuWriteMultiRange, Counter::LegacyGpuWriteTexel,
    Counter::LegacyGpuWriteTfb,     Counter::LegacyGpuWriteObtain,     Counter::LegacyGpuWriteDma,
    Counter::LegacyGpuWriteQuery,   Counter::LegacyGpuWriteBytes,      Counter::GuestWrites,
    Counter::GuestWriteBytes,       Counter::DirectQueryCopies,        Counter::DirectQueryFallback,
    Counter::DirectImageToGuest,    Counter::DirectImageToGuestBlocked,
    Counter::DirectConvertBlockedTexDownload,
    Counter::FirstDemoteRoSync,     Counter::FirstDemoteWriterSync, Counter::FirstDemoteLegacyWrite,
    Counter::FirstDemoteAlias,      Counter::FirstDemoteMarkWritten, Counter::FirstDemoteRFault,
    Counter::FirstDemoteHostR,      Counter::FirstDemoteLease,    Counter::FirstDemoteR1,
    Counter::FirstDemoteLateRoSync,
    Counter::FirstDemoteLateWriterSync, Counter::FirstDemoteLateLegacyWrite,
    Counter::FirstDemoteLateAlias,  Counter::FirstDemoteLateMarkWritten,
    Counter::FirstDemoteLateRFault, Counter::FirstDemoteLateHostR, Counter::FirstDemoteLateLease,
    Counter::FirstDemoteLateR1,
    Counter::GpuVaAllocs,           Counter::SparseLockContended, Counter::SparseLockDrops,
    Counter::SparseWaitDrops,       Counter::GcSparseKept,
    // EDEN_NX2_INVAL_SKIP: totals from boot (soaks).
    Counter::InvalSkipRanges,       Counter::InvalSkipDropped,     Counter::InvalSkipChecks,
    Counter::InvalSkipFailTexture,  Counter::InvalSkipFailBuffer,  Counter::InvalSkipFailQuery,
    Counter::InvalSkipFailShader,   Counter::InvalSkipTrackerClearsOther,
};
/// Counters of the 11-30 fork fixes, summed from boot: their own `nx2census_fix` line beside the
/// `nx2census` one. Fault paths (all but sw_blit_fallback, which counts every software 2D blit)
/// are expected at 0 or near it in steady state.
inline constexpr std::array fix_census_counters{
    Counter::DirtyCollectSplit, Counter::CpuWriteRemarked, Counter::BufferScrubOther,
    Counter::DescRingGuardWaits, Counter::SwBlitFallback, Counter::SwBlitRefused,
    Counter::PipeTransitionMiss, Counter::PipeTransitionEvict,
    Counter::ScratchMaps, Counter::ScratchMaps64m,
};
inline void PrintCensusLine(const char* prefix, const char* when, unsigned long long present,
                            std::span<const Counter> list) {
    char line[2048];
    int at = std::snprintf(line, sizeof(line), "%s %s present=%llu", prefix, when, present);
    for (const Counter counter : list) {
        if (at < 0 || static_cast<size_t>(at) >= sizeof(line)) {
            break;
        }
        at += std::snprintf(line + at, sizeof(line) - at, " %s=%llu",
                            counter_names[static_cast<size_t>(counter)],
                            static_cast<unsigned long long>(
                                counters.values[static_cast<size_t>(counter)].load(
                                    std::memory_order_relaxed)));
    }
    if (at > 0 && static_cast<size_t>(at) < sizeof(line)) {
        // Through the logger (whole lines): raw stderr writes got spliced into log lines that
        // other threads write in pieces (log triage then saw new patterns).
        LOG_INFO(HW_GPU, "{}", std::string_view{line, static_cast<size_t>(at)});
    }
}
inline void PrintCensus(const char* when, unsigned long long present) {
    if (!enabled) {
        return;
    }
    PrintCensusLine("nx2census", when, present, census_counters);
    counters.values[static_cast<size_t>(Counter::ScratchMaps)].store(
        Common::ScratchDetail::maps.load(std::memory_order_relaxed), std::memory_order_relaxed);
    counters.values[static_cast<size_t>(Counter::ScratchMaps64m)].store(
        Common::ScratchDetail::maps_over_64m.load(std::memory_order_relaxed),
        std::memory_order_relaxed);
    PrintCensusLine("nx2census_fix", when, present, fix_census_counters);
}
struct CensusAtExit {
    ~CensusAtExit() {
        PrintCensus("exit", 0);
    }
};
inline CensusAtExit census_at_exit; ///< After `counters`: destroyed before them

/// Innermost BreakSite scope of this thread; Counter::Count when there is none.
inline thread_local Counter break_site = Counter::Count;

/// Attributes the render passes ended inside it to `site`.
struct BreakSite {
    explicit BreakSite(Counter site) : previous{break_site} {
        break_site = site;
    }
    ~BreakSite() {
        break_site = previous;
    }
    BreakSite(const BreakSite&) = delete;
    BreakSite& operator=(const BreakSite&) = delete;
    Counter previous;
};

/// What a buffer readback is for, set around the callers that read GPU-written memory back.
enum class ReadbackSite : u32 { Indirect, Dma, Invalidate, Other };

/// How a readback met the GPU work that produced its bytes.
enum class ReadbackWait : u32 { Free, Wait, Flush };

/// Innermost ReadbackSiteScope of this thread.
inline thread_local ReadbackSite readback_site = ReadbackSite::Other;

struct ReadbackSiteScope {
    explicit ReadbackSiteScope(ReadbackSite site) : previous{readback_site} {
        readback_site = site;
    }
    ~ReadbackSiteScope() {
        readback_site = previous;
    }
    ReadbackSiteScope(const ReadbackSiteScope&) = delete;
    ReadbackSiteScope& operator=(const ReadbackSiteScope&) = delete;
    ReadbackSite previous;
};

/// What a buffer upload is for, set by the binding code around its synchronization.
enum class UploadSite : u32 {
    UboGfx, UboCompute, SsboRo, SsboRw, TexBuf, Vertex, Index, Inline, Indirect, IndirectCopy,
    Dma, MultiRange, OverlapJoin, CachedWrite, Other, Count,
};

static_assert(static_cast<u32>(Counter::RbOtherFlush) - static_cast<u32>(Counter::RbIndirectFree) ==
              static_cast<u32>(ReadbackSite::Other) * 3 + static_cast<u32>(ReadbackWait::Flush));
static_assert(static_cast<u32>(Counter::InpassOther) - static_cast<u32>(Counter::InpassUboGfx) + 1 ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::ReorderUboGfx) - static_cast<u32>(Counter::InpassUboGfx) ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::RoSyncOther) - static_cast<u32>(Counter::RoSyncUboGfx) + 1 ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::RoSyncKibUboGfx) - static_cast<u32>(Counter::RoSyncUboGfx) ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::RoSyncLe4K) - static_cast<u32>(Counter::RoSyncKibUboGfx) ==
              static_cast<u32>(UploadSite::Count));

/// Innermost UploadSiteScope of this thread.
inline thread_local UploadSite upload_site = UploadSite::Other;

struct UploadSiteScope {
    explicit UploadSiteScope(UploadSite site) : previous{upload_site} {
        upload_site = site;
    }
    ~UploadSiteScope() {
        upload_site = previous;
    }
    UploadSiteScope(const UploadSiteScope&) = delete;
    UploadSiteScope& operator=(const UploadSiteScope&) = delete;
    UploadSite previous;
};
static_assert(static_cast<u32>(Counter::CcUpBytesOther) - static_cast<u32>(Counter::CcUpBytesUboGfx) +
                  1 ==
              static_cast<u32>(UploadSite::Count));
/// copycensus: `bytes` of a buffer cache upload, by the innermost UploadSite (cc_up_bytes_*).
inline void AddUploadSiteBytes(u64 bytes) {
    if (enabled) {
        counters.values[static_cast<size_t>(Counter::CcUpBytesUboGfx) +
                        static_cast<size_t>(upload_site)]
            .fetch_add(bytes, std::memory_order_relaxed);
    }
}

/// Why a buffer upload that ended a render pass had no shadow snapshot (TryShadowBinding's
/// refusal for an overlapping range), or that the question did not apply.
enum class UploadBreakWhy : u8 {
    TooLarge,     ///< over the shadow cap (UMA_SHADOW_MAX_BYTES)
    GpuWritten,   ///< GPU-written bytes, or GPU data still pending, in the range
    NotReadOnly,  ///< the binding, or another one of the draw aliasing it, is written
    PartialDirty, ///< not every page of the binding CPU-dirty
    ShadowOff,    ///< shadow binds switched off
    NoShadow,     ///< a cache sync upload with no shadow try for its range (a site without one)
    Other,        ///< a copy outside the sync uploads (images, inline index, joins, snapshots)
    Unnoted,      ///< no UploadBreakNote: a barrier or a copy that noted nothing
    Count,
};
/// Why it was not recorded in the upload command buffer instead (CanReorderUpload, CopyBuffer).
enum class UploadReorderFail : u8 {
    Busy,      ///< a recorded use of the range may still run
    Pending,   ///< a transfer into the range is pending (one in the main command buffer)
    Off,       ///< buffer reordering switched off
    NotStream, ///< allowed, but the staging is not in the stream buffer
    NotTried,  ///< the caller does not reorder
    Count,
};
static_assert(static_cast<u32>(Counter::UploadBreakSiteOther) -
                  static_cast<u32>(Counter::UploadBreakSiteUboGfx) + 1 ==
              static_cast<u32>(UploadSite::Count));
static_assert(static_cast<u32>(Counter::UploadBreakWhyUnnoted) -
                  static_cast<u32>(Counter::UploadBreakWhyTooLarge) + 1 ==
              static_cast<u32>(UploadBreakWhy::Count));
static_assert(static_cast<u32>(Counter::UploadBreakReorderNotTried) -
                  static_cast<u32>(Counter::UploadBreakReorderBusy) + 1 ==
              static_cast<u32>(UploadReorderFail::Count));

/// The upload a render pass end with BreakReason::Upload is for, while active (perf mode only).
struct UploadBreakNote {
    u64 bytes = ~u64{};
    u64 addr = 0;
    UploadBreakWhy why = UploadBreakWhy::Other;
    UploadReorderFail reorder = UploadReorderFail::NotTried;
    bool texture = false;
    bool active = false;
};
inline thread_local UploadBreakNote upload_break_note{};

/// Notes `note` for the pass ends inside it (perf mode, `on`), restoring the outer one after.
struct UploadBreakScope {
    explicit UploadBreakScope(const UploadBreakNote& note, bool on_ = true) {
        if (enabled && on_) {
            previous = upload_break_note;
            upload_break_note = note;
            upload_break_note.active = true;
            on = true;
        }
    }
    ~UploadBreakScope() {
        if (on) {
            upload_break_note = previous;
        }
    }
    UploadBreakScope(const UploadBreakScope&) = delete;
    UploadBreakScope& operator=(const UploadBreakScope&) = delete;
    UploadBreakNote previous{};
    bool on = false;
};

/// TryShadowBinding's last refusal on this thread, for the sync upload it leaves (perf mode only).
struct ShadowRefusal {
    u64 addr = 0;
    u64 size = 0;
    UploadBreakWhy why = UploadBreakWhy::NoShadow;
};
inline thread_local ShadowRefusal shadow_refusal{};
/// CanReorderUpload's last refusal on this thread, for the CopyBuffer after it (perf mode only).
inline thread_local UploadReorderFail reorder_refusal = UploadReorderFail::NotTried;

/// The shadow refusal over [addr, addr + size), NoShadow when there is none.
inline UploadBreakWhy ShadowRefusalFor(u64 addr, u64 size) {
    const ShadowRefusal& refusal = shadow_refusal;
    return refusal.size != 0 && refusal.addr < addr + size && addr < refusal.addr + refusal.size
               ? refusal.why
               : UploadBreakWhy::NoShadow;
}

/// Why the caches refused this thread's last ownership transfer (TryTransferGpuOwnership).
enum class XferRefusal : u8 {
    None, Lock, TexQuery, Unregistered, Mark, Used, Pending, Exclusion, Compare,
};
inline thread_local XferRefusal t_xfer_refusal{};
inline thread_local bool t_xfer_used_big{};        ///< Used: the buffer is 16 MiB or larger
inline thread_local bool t_xfer_used_range_free{}; ///< Used: the range's own uses completed
inline thread_local bool t_xfer_lock_retried{};    ///< The cache locks were taken after a retry
inline thread_local u64 t_xfer_lock_spin_ns{};     ///< ns spent retrying the cache locks
inline thread_local bool t_xfer_lock_timed_out{};  ///< The cache-lock retry ran out of time
inline thread_local bool t_xfer_query_only{};      ///< TexQuery: no GPU-modified image, only
                                                   ///< unsynced query results (qrw_ordered_*)
/// Early query read: this read fault's transfer goes on past query results still to be
/// written back (no final value among them, no GPU-modified image): ArmHypervisor sets it around
/// the transfer after RasterizerInterface::EarlyQueryRead said Pass.
inline thread_local bool t_xfer_pass_queries{};
/// Read buffer wait: in, this read fault's ordered read may be deferred
/// (CpuReadCommand::defer_wait); out (ThreadManager::ReadMemory), the tick it was deferred for, 0
/// when it was done.
inline thread_local bool t_read_defer_wait{};
inline thread_local u64 t_read_wait_tick{};
/// A read fault's ordered read follows a refusal for unsynced query results only (qrw_ordered_*).
inline thread_local bool t_query_refused_read{};
/// This thread's last QueryCacheBase::FlushRegion asked for a host sync (qrw_ordered_host_sync).
inline thread_local bool t_query_host_sync{};
/// Perf trigger: the GPU back thread's entry batches run (GpuSplit::RunEntries calls), so
/// query reports can read report_ns once per batch.
inline thread_local u32 t_entry_batch{};

/// CLOCK_MONOTONIC_RAW ns of the window's first present, 0 until the window begins. The PC
/// sampler starts from it.
inline std::atomic<u64> window_begin_ns{};
/// Same for the window's last present; the per-thread CPU time report waits for it.
inline std::atomic<u64> window_end_ns{};

// Identical straight-line increments in training, timing and sample boots.
using Common::SchedClass::CohSite;
template <CohSite site>
inline void CountCohSite(u64 work = 0, u64 extent = 0) noexcept {
    auto& row = Common::SchedClass::t_coh_site<site>;
    ++row.calls;
    row.work += work;
    row.extent += extent;
}

/// EDEN_NX2_AB_PERIOD=<presents> with the perf trigger: in-run A/B phases. Inside the window
/// Nx2PerfOnPresent flips this every that many presents and tags each `nx2perf frame` line with
/// `ab=0|1` (tools/ab_phases.py compares them). A switch under test set to `ab` is on in phase 1
/// only (AbOn): both phases then see the same scene and camera, which alternating runs at a
/// moving-camera spot can't give. 0 outside the window and without the variable.
inline std::atomic<u32> ab_phase{};

/// Raises a per-frame maximum counter (the frame report starts it over).
inline void RaiseMax(Counter counter, u64 value) {
    auto& max = counters.values[static_cast<size_t>(counter)];
    u64 seen = max.load(std::memory_order_relaxed);
    while (value > seen && !max.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

/// A switch under test: off (unset, or not starting with '1'), on ('1...') or `ab`.
enum class AbMode : u8 { Off, On, Ab };

inline AbMode ParseAbMode(const char* value) {
    if (value == nullptr) {
        return AbMode::Off;
    }
    if (std::string_view{value} == "ab") {
        return AbMode::Ab;
    }
    return value[0] == '1' ? AbMode::On : AbMode::Off;
}

/// The WFE event stream probe's result (ProbeWfeEventStream): unknown until it ran.
enum class WfeProbe : u8 { Unknown, Usable, Unusable };
inline std::atomic<WfeProbe> wfe_probe{WfeProbe::Unknown};

/// Whether a WFE wait step ends soon enough without an event: a bare WFE ends on the event
/// stream's tick (or an earlier event), about 1 us on Apple. Where its median sleep is above 20 us
/// a WFE poll step would overshoot that much, so its users (EDEN_NX2_IDLE_POLL_WAIT=wfe, the
/// lease acknowledge wait) yield instead, and also until the probe ran. One relaxed load: safe on hot
/// paths, which never run the probe.
inline bool WfeEventStreamUsable() {
    return wfe_probe.load(std::memory_order_relaxed) == WfeProbe::Usable;
}

/// Runs the WFE probe once (later calls return at once) and logs it with the CPU it ran on. Call
/// only at startup before the guest runs (PhysicalCore construction), never on a hot path. Up to
/// 16 bare WFEs; a bare WFE cannot be interrupted, so without an event stream each one may sleep
/// until the next interrupt (a timer period). Hence the early stop once more than 2 ms passed:
/// the median of the samples so far decides.
inline void ProbeWfeEventStream() {
    static std::atomic<bool> started{};
    if (started.exchange(true, std::memory_order_relaxed)) {
        return;
    }
#if defined(__aarch64__)
    const u64 frequency = __builtin_arm_rsr64("CNTFRQ_EL0");
    const u64 budget = frequency / 500; // 2 ms
    std::array<u64, 16> ticks{};
    size_t count = 0;
    asm volatile("isb" ::: "memory");
    const u64 probe_start = __builtin_arm_rsr64("CNTVCT_EL0");
    while (count < ticks.size()) {
        asm volatile("isb" ::: "memory");
        const u64 start = __builtin_arm_rsr64("CNTVCT_EL0");
        asm volatile("wfe" ::: "memory");
        asm volatile("isb" ::: "memory");
        const u64 end = __builtin_arm_rsr64("CNTVCT_EL0");
        ticks[count++] = end - start;
        if (end - probe_start > budget) {
            break;
        }
    }
    std::nth_element(ticks.begin(), ticks.begin() + count / 2, ticks.begin() + count);
    const double median_us = frequency != 0 ? static_cast<double>(ticks[count / 2]) * 1e6 /
                                                  static_cast<double>(frequency)
                                            : 0.0;
    int cpu = -1;
#ifdef __APPLE__
    size_t cpu_number = 0;
    if (pthread_cpu_number_np(&cpu_number) == 0) {
        cpu = static_cast<int>(cpu_number);
    }
#endif
    if (frequency == 0 || median_us > 20.0) {
        wfe_probe.store(WfeProbe::Unusable, std::memory_order_relaxed);
        LOG_WARNING(Config,
                    "WFE wait: a bare WFE sleeps {:.2f} us (median of {}, cpu {}), above 20 us, "
                    "WFE waits yield instead",
                    median_us, count, cpu);
        return;
    }
    wfe_probe.store(WfeProbe::Usable, std::memory_order_relaxed);
    LOG_INFO(Config, "WFE wait: a bare WFE sleeps {:.2f} us (median of {}, cpu {})", median_us,
             count, cpu);
#else
    wfe_probe.store(WfeProbe::Unusable, std::memory_order_relaxed);
#endif
}

/// Whether a switch in `mode` is on right now (read per use, so `ab` follows the phase).
inline bool AbOn(AbMode mode) {
    return mode == AbMode::On ||
           (mode == AbMode::Ab && ab_phase.load(std::memory_order_relaxed) != 0);
}

/// EDEN_NX2_RP_KEEP_<SITE>=0|1|ab: work that ended the active render pass, which then began again
/// on the same target, is done without ending it. UPLOAD: a sync
/// upload into a range no draw of the pass used goes to the pass's slot, recorded right before
/// the pass's begin (Scheduler::TryPassSlotCopy); CAPTURE: a native indirect capture whose sources
/// nothing wrote since the pass began, likewise; CLEAR: a deferred clear stays deferred over a
/// guest dispatch that accesses none of its attachments. Unset: the default below (UPLOAD and
/// CAPTURE on since 2026-12-03). An empty value counts as unset.
inline AbMode RpKeepMode(const char* name, AbMode fallback) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? ParseAbMode(value) : fallback;
}
inline const AbMode rp_keep_upload = RpKeepMode("EDEN_NX2_RP_KEEP_UPLOAD", AbMode::On);
inline const AbMode rp_keep_capture = RpKeepMode("EDEN_NX2_RP_KEEP_CAPTURE", AbMode::On);
inline const AbMode rp_keep_clear = RpKeepMode("EDEN_NX2_RP_KEEP_CLEAR", AbMode::Off);
/// EDEN_NX2_UBO_TAGS=0|1|ab (default 1): the store-driven uniform
/// stream. The front tags the uniform slots whose guest bytes a store, a bind or another queued
/// writer may have changed (UboFront, draw_prep.cpp); the back takes an untagged slot's ring slice
/// again without comparing guest memory (BufferCacheRuntime::BindCleanUniform). A guest CPU
/// write into a bound uniform buffer is then seen at the slot's first use of a command list, not
/// at every draw (EDEN_NX2_UBO_CPU_ONCE=0: at every draw, as before). The front tags whenever
/// the mode is not off, so `ab` flips only the back's skip.
inline const AbMode ubo_tags = RpKeepMode("EDEN_NX2_UBO_TAGS", AbMode::On);
/// EDEN_NX2_UBO_TAGS_VERIFY=1: each skipped compare is made anyway (ubs_verify, ubs_verify_mm;
/// a mismatch is logged and takes the compare path).
inline const bool ubo_tags_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_UBO_TAGS_VERIFY");
    return value != nullptr && value[0] == '1';
}();
/// EDEN_NX2_UBO_CPU_ONCE (default on; 0: off): the bytes of a bound uniform buffer that nothing
/// queued writes, which only a guest CPU write can change under the back, are compared at the
/// slot's first use of a command list, not at every draw: a guest must not change what a
/// submitted command list reads before the GPU ran it. Off: EDEN_NX2_UBO_TAGS tags every slot at
/// every draw (no compare is skipped).
inline const bool ubo_cpu_once = [] {
    const char* const value = std::getenv("EDEN_NX2_UBO_CPU_ONCE");
    return value == nullptr || value[0] != '0';
}();
/// EDEN_NX2_RP_KEEP_HOLD=<ops> (default 64): while the active pass's slot is open, FlushWork keeps
/// its periodic chunk dispatch back for this many draws, clears and dispatches since the begin
/// (a dispatched chunk closes the slot); 0: never.
inline const u64 rp_keep_hold = [] {
    const char* const value = std::getenv("EDEN_NX2_RP_KEEP_HOLD");
    return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{64};
}();

/// Acquire forwarding: draw prep's front keeps a value chain for the fenced reductions it queues
/// (the value each leaves in its word, checked by the back) and resumes a parked acquire gated
/// on such a reduction at once when the chain value meets it (Puller::CanResumeAcquire, resume
/// source 3). Counters: acqfwd_*. EDEN_NX2_ACQ_FORWARD=verify (diagnostic, with
/// EDEN_NX2_ACQ_FORWARD_HOLDOFF=0 the gate checker): keeps the chain and counts the decisions
/// without acting on them.
inline const bool acq_forward_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// EDEN_NX2_ACQ_FORWARD_HOLDOFF=N (default 2; 0 turns the rule off): no forward while the GPU
/// thread popped a guest read within the last N presents: a guest core waits on such a read,
/// which a forwarded front serves late.
inline const u64 acq_forward_holdoff = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD_HOLDOFF");
    if (value == nullptr) {
        return u64{2};
    }
    const std::string_view text{value};
    u64 presents = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), presents);
    // Decimal digits only and in range, else the default.
    return error == std::errc{} && end == text.data() + text.size() && !text.empty() ? presents
                                                                                      : u64{2};
}();
/// EDEN_NX2_ACQ_FORWARD_QUEUE_FIRST=0|1 (default 1): no forward while the GPU thread's command
/// queue holds commands; the acquire stays parked and is decided again after they are served.
inline const bool acq_forward_queue_first = [] {
    const char* const value = std::getenv("EDEN_NX2_ACQ_FORWARD_QUEUE_FIRST");
    return value == nullptr || std::string_view{value} != "0";
}();
/// GPU thread: the present count (Core::g_nx2_present_count) + 1 at its last pop of a guest read
/// (CpuReadCommand); 0 none yet.
inline std::atomic<u64> acq_forward_reader_stamp{};
/// GPU thread: whether its command queue holds commands (ThreadManager::StartThread sets it, the
/// thread clears it when it ends).
inline std::function<bool()> acq_forward_commands_queued;

/// The GPU back and front threads' waits for the buffer and texture cache locks spin with ISB for
/// EDEN_NX2_CACHELOCK_SPIN_US (default 75, 1 to 1000) before they sleep, and sleep in
/// os_sync_wait_on_address instead of the libc++ wait (Common::SpinRecursiveMutex::WaitCritical).
/// The wait stats are unchanged (hs_lw_*, gc_dl_fence_*). Sets the spin length (the caches'
/// constructors; before the GPU threads use them).
inline void InitCacheLockSpin() {
    // Once (each title load constructs the caches again while other threads may read them).
    static std::atomic<bool> done{};
    if (done.exchange(true, std::memory_order_relaxed)) {
        return;
    }
#if defined(__aarch64__)
    const char* text = std::getenv("EDEN_NX2_CACHELOCK_SPIN_US");
    const long long us = std::clamp(text != nullptr ? std::strtoll(text, nullptr, 10) : 75LL,
                                    1LL, 1000LL);
    const u64 frequency = __builtin_arm_rsr64("CNTFRQ_EL0");
    Common::SpinRecursiveMutex::critical_spin_ticks.store(
        frequency * static_cast<u64>(us) / 1'000'000, std::memory_order_relaxed);
#endif
}

/// EDEN_NX2_GPU_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, on): the GPU thread's hot
/// wait (gpu_thread.cpp). Set at each title load by ResolveHotWaits. Here for the frame line,
/// which carries the gpu_hot_wait_* counters only when it is on.
inline std::atomic<AbMode> gpu_hot_wait{AbMode::Off};

/// EDEN_NX2_BACK_HOT_WAIT=0|1|ab (unset: the gpu_hot_waits setting, on): the GPU back thread's
/// hot wait (gpu_split.cpp). Set at each title load by ResolveHotWaits. Here for the frame line,
/// which carries the back_hot_wait_* counters only when it is on.
inline std::atomic<AbMode> back_hot_wait{AbMode::Off};

/// Resolves gpu_hot_wait and back_hot_wait for the title being loaded (System::Load, before the
/// GPU threads start). Each switch starts at the default: on when `setting_on` (the gpu_hot_waits
/// setting, per-game config applied), else off. A set variable overrides it: 0 off, 1 on, ab A/B;
/// any other value warns and keeps the default.
inline void ResolveHotWaits(bool setting_on) {
    const AbMode default_mode = setting_on ? AbMode::On : AbMode::Off;
    const auto text = [](AbMode mode) {
        return mode == AbMode::Ab ? "ab" : mode == AbMode::On ? "1" : "0";
    };
    struct Resolved {
        AbMode mode;
        const char* source;
    };
    const auto resolve = [default_mode, &text](const char* name) -> Resolved {
        const char* const value = std::getenv(name);
        if (value == nullptr) {
            return {default_mode, "setting"};
        }
        const std::string_view env{value};
        if (env == "0") {
            return {AbMode::Off, "env"};
        }
        if (env == "1") {
            return {AbMode::On, "env"};
        }
        if (env == "ab") {
            return {AbMode::Ab, "env"};
        }
        LOG_WARNING(Config, "{}={}: not 0, 1 or ab, default {} kept", name, env,
                    text(default_mode));
        return {default_mode, "setting"};
    };
    const Resolved gpu = resolve("EDEN_NX2_GPU_HOT_WAIT");
    const Resolved back = resolve("EDEN_NX2_BACK_HOT_WAIT");
    gpu_hot_wait.store(gpu.mode, std::memory_order_relaxed);
    back_hot_wait.store(back.mode, std::memory_order_relaxed);
    LOG_INFO(HW_GPU,
             "Hot waits (gpu_hot_waits setting {}): EDEN_NX2_GPU_HOT_WAIT={} ({}) "
             "EDEN_NX2_BACK_HOT_WAIT={} ({})",
             setting_on ? "on" : "off", text(gpu.mode), gpu.source, text(back.mode),
             back.source);
}

/// EDEN_NX2_CS_PUBLISH_SKIP=0|1|ab|verify (default 0): PrepPublishCompute returns at once for
/// the inputs of the key's last call that changed nothing (Publish kept the record): the same
/// pipeline's shader info (pointer), memory manager, generations, removal clock and programs
/// (as the graphics early skip); else, with a signature built equal to the kept one, before
/// Publish's merge and sort (as the graphics skip). ab: on in A/B phase 1 only. verify: as 1,
/// and every skip also builds the signature and runs Publish, which must keep the record with
/// it (cs_publish_skip_mismatch, the first 8 logged and latched as a prep failure).
enum class CsPublishSkip : u8 { Off, On, Ab, Verify };
inline const CsPublishSkip cs_publish_skip = [] {
    const char* const value = std::getenv("EDEN_NX2_CS_PUBLISH_SKIP");
    const std::string_view mode = value != nullptr ? value : "";
    return mode == "1"        ? CsPublishSkip::On
           : mode == "ab"     ? CsPublishSkip::Ab
           : mode == "verify" ? CsPublishSkip::Verify
                              : CsPublishSkip::Off;
}();

inline bool CsPublishSkipOn() {
    return cs_publish_skip == CsPublishSkip::On || cs_publish_skip == CsPublishSkip::Verify ||
           (cs_publish_skip == CsPublishSkip::Ab && AbOn(AbMode::Ab));
}

/// EDEN_NX2_FRONT_TRIMS_CHECK=1: with a worker, a launch descriptor read that took the grid
/// natively (the QMD grid trim) is read again drained, as without the trim, and compared: every byte but the
/// grid words, and the grid's source (indirect for a GPU copy, or direct with the copied
/// dimensions when it wrote guest memory directly; else the inline dimensions read). The copy's
/// back packet poisons the grid words before it copies (0xdead0000 each: an empty grid when
/// masked), so a copy that wrote nothing can't pass with an equal earlier grid. A failed copy
/// (not dispatched; its packet zeroes the words) is counted apart. Counted: front_trim_qmd_check,
/// front_trim_qmd_mismatch (the first 8 logged), front_trim_qmd_check_failed.
inline bool FrontTrimCheck() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FRONT_TRIMS_CHECK");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

inline void Add(Counter counter, u64 amount = 1) {
#ifdef NX2_COH_DIAG
    if (L5::path) {
        switch (counter) {
        case Counter::CcTexLayoutNs: L5::TexAdd(L5::Layout, amount); break;
        case Counter::CcTexRefreshNs: L5::FrameAdd(L5::Refresh, amount); break;
        case Counter::CcTexDeswizzleBytes: L5::FrameAdd(L5::BlockBytes, amount); break;
        case Counter::CcTexLinearBytes: L5::FrameAdd(L5::LinearBytes, amount); break;
        case Counter::SplitDrainNs: L5::FrontObserved(amount, false); break;
        case Counter::SplitSpaceNs:
        case Counter::PrepUrgentWaitNs: L5::FrontObserved(amount, true); break;
        case Counter::HvReadXfer: L5::FrameAdd(L5::HvRead, amount); break;
        case Counter::HvStoreXfer: L5::FrameAdd(L5::HvStore, amount); break;
        case Counter::DirectRWriteFaults: L5::FrameAdd(L5::Rfault, amount); break;
        case Counter::DirectRWriteWaitUs: L5::FrameAdd(L5::RwaitUs, amount); break;
        default: break;
        }
    }
#endif
    if (enabled || counter == Counter::Draws) {
        counters.values[static_cast<size_t>(counter)].fetch_add(amount, std::memory_order_relaxed);
    }
}

/// EDEN_NX2_HANDOFF_STATS: a contended cache-lock wait (WaitStats::holder_hook):
/// the back's and the front's into hs_lw_{back,front}_{ns,n}_<holder>.
inline void HandoffLockWait(u8 holder, u8 wait_class, u64 ns) {
    constexpr u32 holders = 8; // SpinRecursiveMutex::NumHolders
    static_assert(static_cast<u32>(Counter::HsLwFrontNsOther) -
                      static_cast<u32>(Counter::HsLwBackNsOther) ==
                  2 * holders);
    static_assert(static_cast<u32>(Counter::HsLwBackNRead) + 1 ==
                  static_cast<u32>(Counter::HsLwFrontNsOther));
    if ((wait_class != 1 && wait_class != 2) || holder >= holders) {
        return;
    }
    const u32 base = static_cast<u32>(wait_class == 1 ? Counter::HsLwBackNsOther
                                                      : Counter::HsLwFrontNsOther);
    Add(static_cast<Counter>(base + holder), ns);
    Add(static_cast<Counter>(base + holders + holder));
}

/// Raises a maximum counter to `value` (if the perf trigger is on).
inline void StoreMax(Counter counter, u64 value) {
    if (!enabled) {
        return;
    }
    auto& max = counters.values[static_cast<size_t>(counter)];
    u64 seen = max.load(std::memory_order_relaxed);
    while (value > seen && !max.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

/// EDEN_NX2_D3_STATS=1 with the perf trigger: the D3* counters (clock reads per binding: not for
/// timing runs).
inline bool D3Stats() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_D3_STATS");
        return enabled && value != nullptr && value[0] == '1';
    }();
    return on;
}

/// Guest pointer memo: graphics configure's handle words (per stage, the last 4 KiB page) and the
/// TIC/TSC tables (per table, one entry per 4 KiB page) find the host pointer of their read
/// through a memo kept for one mapping generation (Tegra::MemoryManager::MemoRead, which falls
/// back to a plain read). EDEN_NX2_GUEST_PTR_MEMO=verify (diagnostic): both reads, compared, the
/// plain one used.
inline const bool guest_ptr_memo_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_GUEST_PTR_MEMO");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// The guest_ptr_memo_* counts of one reader, added together (an atomic add per read would
/// cost what the memo saves). Index: Tegra::MemoResult, then checks, then mismatches.
struct GuestPtrMemoCounts {
    static constexpr u32 Checks = 7;
    static constexpr u32 Mismatch = 8;
    std::array<u32, 9> values{};
    void Flush() {
        for (u32 i = 0; i < values.size(); ++i) {
            if (values[i] != 0) {
                Add(static_cast<Counter>(static_cast<u32>(Counter::GuestPtrMemoHits) + i),
                    values[i]);
                values[i] = 0;
            }
        }
    }
};

/// EDEN_NX2_GUEST_PTR_MEMO=verify: logs the first 16 mismatches (first 8 bytes of each read).
inline void GuestPtrMemoMismatchLog(u64 gpu_addr, const char* what, u64 detail, u64 memo_bytes,
                                    u64 old_bytes) {
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "guest_ptr_memo mismatch at {:#x} ({} {}): memo {:#018x} read {:#018x}",
                  gpu_addr, what, detail, memo_bytes, old_bytes);
    }
}

/// Beside each TIC/TSC table an ID array indexed like it (DescriptorTable::ids) holds the image
/// view / sampler ID of each entry, read for an unchanged entry instead of a per-channel hash
/// map. EDEN_NX2_DESC_ID_CACHE=verify (diagnostic): the map (image_view_ids, sampler_ids) is kept
/// and used, the array compared with it on every read.
inline const bool desc_id_cache_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_DESC_ID_CACHE");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// The desc_id_cache_* counts of one table, added by Flush (TextureCache::FillImageViews, at
/// the end of each draw's or dispatch's lookups; as GuestPtrMemoCounts).
struct DescIdCacheCounts {
    static constexpr u32 Hits = 0;
    static constexpr u32 Misses = 1;
    static constexpr u32 Mismatch = 2;
    std::array<u32, 3> values{};
    void Count(u32 which) {
        ++values[which];
    }
    void Flush() {
        for (u32 i = 0; i < values.size(); ++i) {
            if (values[i] != 0) {
                Add(static_cast<Counter>(static_cast<u32>(Counter::DescIdCacheHits) + i),
                    values[i]);
                values[i] = 0;
            }
        }
    }
};

/// EDEN_NX2_DESC_ID_CACHE=verify: logs the first 16 mismatches.
inline void DescIdCacheMismatchLog(const char* what, bool compute, u32 index, u64 table_addr,
                                   u32 map_id, u32 array_id) {
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU,
                  "desc_id_cache mismatch: {} compute={} index={} table={:#x} map={:#x} "
                  "array={:#x}",
                  what, compute, index, table_addr, map_id, array_id);
    }
}


/// Storage binding memo: per storage slot (graphics stage
/// or compute, and index) the previous bind's binding and direct decision are reused while
/// nothing they depend on changed. The pointer and size words are read each time as before (same
/// reader site, waits and SettleDeferredPointer); a bind with the same words and site fields
/// under the same memory manager and GPU mapping generation reuses the decoded binding
/// (BufferCache::StorageBufferBinding, ssbo_bind_memo_decode_hits); a resolve of the same binding
/// that went direct before, under unchanged GPU and device mapping generations and
/// direct_state_gen, binds direct again without TryDirectStorage (a written one asks
/// direct_image_conflict again; ssbo_bind_memo_hits / _misses). Legacy (demoted, shadow,
/// write-back) and deferred bindings are always resolved as before. A reused decision still
/// marks its window used (ssbo_bind_memo_touch); lease notes (DirectMemory::NoteGpuAccess) are
/// made as before. A slot whose decision memo had no hit in 64 of its own misses in a row
/// (another range or write flag, not direct, deferred, image conflict; not generation bumps)
/// keeps no memo (no decode or decision lookups or stores) for its next 64 resolves, doubled
/// up to 1024 while it does not hit in between (ssbo_bind_memo_backoff): always-demoted compute
/// slots never hit and are slower with it. EDEN_NX2_SSBO_BIND_MEMO=verify (diagnostic): the old
/// path is taken and the reused binding / decision compared with it (ssbo_bind_memo_mismatch,
/// the first 16 logged), backoff counted but not applied (ssbo_bind_memo_backoff_lost: the hits
/// it would have cost).
inline const bool ssbo_bind_memo_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_SSBO_BIND_MEMO");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// Sync fast paths: clean ranges skip the buffer cache's sync scans. Bit 1: WordManager::ForEachModifiedRange skips a word with nothing
/// modified in the range (and, clearing CPU state, nothing untracked): its pass would change
/// nothing (upstream c7e807d617's word-manager part). Bit 2: TryShadowBinding tests the CPU
/// coverage before the busy test: a range with no CPU-modified and no untracked page holds no
/// direct page either, so SynchronizeBuffer would do nothing and is skipped. Bit 4:
/// BufferCache::WriteMemory looks the write up in the GPU-modified ranges only when their
/// published page bits (Tegra::Nx2IsRangeGpuModified) are set over it; only where the bits are
/// kept (draw prep on, Tegra::Nx2PublishGpuModified), else as before.
/// EDEN_NX2_SYNC_FAST=verify (diagnostic): the old paths, each fast verdict checked against them
/// (sync_fast_verify_*, the first 16 logged).
inline const bool sync_fast_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_SYNC_FAST");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// The api path: guest stage-1 permission losses are made effective in place by
/// hv_vcpu_invalidate_tlb (macOS 27) from the changing thread, instead of a TLB generation bump,
/// vCPU kicks, a full flush at each vCPU's next entry and the lease acknowledgement wait
/// (Core::Hv::Vm). When a call fails, the kick path runs.
/// Set by Core::Hv::Vm's constructor (cleared if the API refuses for good or the self-test fails).
inline std::atomic<bool> hv_tlbi_usable{};

inline bool HvTlbiApiOn() {
    return hv_tlbi_usable.load(std::memory_order_relaxed);
}
/// Set once by Core::Hv::Vm's constructor (before any vCPU runs); never cleared (unlike
/// hv_tlbi_usable).
inline std::atomic<bool> hv_tlbi_api{};
/// The api path may run: break-before-make in Vm::Map, the self-test scratch page.
inline bool HvTlbiRequested() {
    return hv_tlbi_api.load(std::memory_order_relaxed);
}
/// EDEN_NX2_HV_TLBI_BATCH=1 (default 0) on the api path: a buffer cache sync's re-protects get one
/// covering invalidation at the end of its page pass instead of one per run. Off by default: until
/// that end a vCPU can still store through its old entry untracked, which a page whose upload the
/// pass clips or skips (direct pages) would miss (suspected for an OoT one-frame flash with it).
inline const bool hv_tlbi_batch = [] {
    const char* const value = std::getenv("EDEN_NX2_HV_TLBI_BATCH");
    return value != nullptr && value[0] == '1';
}();

/// EDEN_NX2_SYNC_FAST=verify: a fast verdict the old path contradicted (the first 16 logged).
inline void SyncFastVerifyFail(Counter counter, const char* what, u64 addr, u64 size) {
    Add(counter);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "sync_fast verify: {} at {:#x}+{:#x}", what, addr, size);
    }
}

/// EDEN_NX2_FB_MIN_LAYERS=1 (default off): a framebuffer gets the fewest layers of its
/// attachments, not the most (Vulkan requires every attachment to have at least the framebuffer's
/// layers; with more, a 1-layer target next to a layered one is written past its image's memory),
/// and clears are clipped to the framebuffer's layers (an empty range is skipped; only a clear of
/// all its layers is deferred into a load op). Read once: framebuffers are cached, so no `ab`.
/// fb_layer_mismatch counts the framebuffers it changes, with it off too.
inline bool FbMinLayers() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FB_MIN_LAYERS");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// EDEN_NX2_WAKE_STAMPS=1 with the perf trigger (diagnostic): a guest thread's hand-off to a
/// core, in five cntvct_el0 stamps: (a) it is made runnable from a wait (KThread::SetState, where
/// the frame timeline's READY segment starts), (b) the first PhysicalCore::Interrupt of its core
/// since the core last noticed one, (c) the core notices it (Idle's return after the wait or
/// spin, else CpuManager::HandleInterrupt), (d) that core's scheduler switches to the thread
/// (KScheduler::SwitchThread), (e) the next guest entry there (before hv_vcpu_run). Split by the
/// core's state at (b): wait (blocked in Idle), spin (in the idle poll), kick
/// (running a guest thread: it must leave the guest), other (in host code). A sample is dropped
/// unless a <= b <= c <= d (the interrupt came after the thread was readied), when the core
/// switches to its idle thread first, or enters the guest without a switch. One line per
/// `nx2perf frame` line, right after it:
///   nx2wake present=<p> ab=<phase> <state>_<interval>=<lt1>,<1-2>,<2-4>,<4-8>,<8-16>,<16-32>,
///   <ge32>,<sum_ns> ...
/// for every state (wait, spin, kick, other) and interval (rdy_irq a-b, irq_wake b-c, wake_pick
/// c-d, pick_run d-e, total a-e): counts in those us buckets and the sum in ns. Also the blocking
/// host waits outside the guest cores (HostWait: the GPU thread's queue pop and semaphore park, the
/// split back thread's sleep, the GPU thread's ring sleep, a guest core's wait for its pushed
/// command, the Vulkan worker, the fencing thread): the hw_<site>_* counters of the frame line
/// and, with EDEN_NX2_FRAME_TIMELINE, HostWake records (tools/nx2/frame_timeline.py --classify).
inline const bool wake_stamps = [] {
#if defined(__aarch64__)
    const char* const value = std::getenv("EDEN_NX2_WAKE_STAMPS");
    return enabled && value != nullptr && value[0] == '1';
#else
    return false;
#endif
}();

inline u64 WakeStamp() {
    u64 ticks = 0;
#if defined(__aarch64__)
    asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
#endif
    return ticks;
}

/// EDEN_NX2_WAKE_STAMPS: counts the perf level of the CPU this thread runs on now (0: fastest,
/// hw.perflevel0; 2: level 2 or lower, or unknown) in the three counters from `tier0`
/// (poll_end_tier*, back_tier*, gpu_tier*). pthread_cpu_number_np gives the kernel's CPU number,
/// the device tree's logical-cpu-id, which runs from the slowest level up, not in perflevel
/// order: M1-M4 have their E cores from cpu0; the M5 Max its 12 Performance (level 1) cores at
/// cpu0-11 (cluster-type "M" in IODeviceTree) and its 6 Super (level 0) cores at cpu12-17
/// ("P"), as powermetrics shows. So the first hw.perflevel<last>.logicalcpu numbers are the
/// last level, and so on up to level 0.
inline void CountCpuTier(Counter tier0) {
#ifdef __APPLE__
    static const std::array<u8, 64> tiers = [] {
        std::array<u8, 64> table;
        table.fill(2);
        int levels = 0;
        size_t size = sizeof(levels);
        if (sysctlbyname("hw.nperflevels", &levels, &size, nullptr, 0) != 0) {
            levels = 0;
        }
        size_t cpu = 0;
        for (int level = levels - 1; level >= 0; --level) {
            char name[48];
            std::snprintf(name, sizeof(name), "hw.perflevel%d.logicalcpu", level);
            int count = 0;
            size = sizeof(count);
            if (sysctlbyname(name, &count, &size, nullptr, 0) != 0) {
                count = 0;
            }
            for (int i = 0; i < count && cpu < table.size(); ++i) {
                table[cpu++] = static_cast<u8>(level < 2 ? level : 2);
            }
        }
        return table;
    }();
    size_t cpu = 0;
    if (pthread_cpu_number_np(&cpu) == 0) {
        Add(static_cast<Counter>(static_cast<u32>(tier0) + (cpu < tiers.size() ? tiers[cpu] : 2U)));
    }
#else
    (void)tier0;
#endif
}

/// CountCpuTier once per present: when `present` (Core::g_nx2_present_count) is not `last`.
inline void CountCpuTierPerPresent(u64 present, u64& last, Counter tier0) {
    if (present != last) {
        last = present;
        CountCpuTier(tier0);
    }
}

enum WakeState : u32 { WakeWait, WakeSpin, WakeKick, WakeOther, WakeStates };
inline constexpr std::array<const char*, WakeStates> wake_state_names{"wait", "spin", "kick",
                                                                      "other"};
inline constexpr std::array<const char*, 5> wake_interval_names{"rdy_irq", "irq_wake",
                                                                "wake_pick", "pick_run", "total"};
/// [state][interval][bucket 0-6, 7: sum in ns], since the last nx2wake line.
inline std::array<std::array<std::array<std::atomic<u64>, 8>, 5>, WakeStates> wake_hist{};

/// The core host thread's pending hand-off: stamps (b) to (d), 0 not yet; (a) is taken at (d).
struct WakePending {
    u64 ready;
    u64 interrupt;
    u64 noticed;
    u64 pick;
    u32 state;
};
inline thread_local WakePending t_wake{};

/// This host thread's t_wake (core code runs on fibers: Common::FiberSafeTls).
inline WakePending& CurrentWake() {
    return *Common::FiberSafeTls([] { return &t_wake; });
}

/// WakeStamp ticks in ns.
inline u64 WakeNs(u64 ticks) {
    static const u64 frequency = [] {
        u64 value = 1;
#if defined(__aarch64__)
        asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
#endif
        return value;
    }();
    return static_cast<u64>(static_cast<unsigned __int128>(ticks) * 1'000'000'000ULL / frequency);
}

inline void WakeInterval(u32 state, u32 interval, u64 ticks) {
    const u64 ns = WakeNs(ticks);
    const u64 bucket = (std::min<u64>)(std::bit_width(ns / 1000), 6);
    auto& hist = wake_hist[state][interval];
    hist[bucket].fetch_add(1, std::memory_order_relaxed);
    hist[7].fetch_add(ns, std::memory_order_relaxed);
}

/// Guest entry on a core host thread (with wake_stamps): reports its pending hand-off.
inline void WakeGuestEntry() {
    WakePending& wake = CurrentWake();
    if (wake.interrupt == 0) {
        return;
    }
    const u64 now = WakeStamp();
    if (wake.pick != 0 && wake.ready != 0 && wake.ready <= wake.interrupt &&
        wake.interrupt <= wake.noticed && wake.noticed <= wake.pick && wake.pick <= now) {
        WakeInterval(wake.state, 0, wake.interrupt - wake.ready);
        WakeInterval(wake.state, 1, wake.noticed - wake.interrupt);
        WakeInterval(wake.state, 2, wake.pick - wake.noticed);
        WakeInterval(wake.state, 3, now - wake.pick);
        WakeInterval(wake.state, 4, now - wake.ready);
    }
    wake = {};
}

/// Present thread: writes the frame's nx2wake line (`print`) and starts over.
inline void WakeFrameLine(unsigned long long present, unsigned phase, bool print) {
    char line[4096];
    int at = std::snprintf(line, sizeof(line), "nx2wake present=%llu ab=%u", present, phase);
    for (u32 state = 0; state < WakeStates; ++state) {
        for (u32 interval = 0; interval < wake_interval_names.size(); ++interval) {
            auto& hist = wake_hist[state][interval];
            for (u32 i = 0; i < hist.size(); ++i) {
                const u64 value = hist[i].exchange(0, std::memory_order_relaxed);
                if (at <= 0 || static_cast<size_t>(at) >= sizeof(line)) {
                    continue;
                }
                const auto number = static_cast<unsigned long long>(value);
                at += i == 0 ? std::snprintf(line + at, sizeof(line) - at, " %s_%s=%llu",
                                             wake_state_names[state],
                                             wake_interval_names[interval], number)
                             : std::snprintf(line + at, sizeof(line) - at, ",%llu", number);
            }
        }
    }
    if (print && at > 0 && static_cast<size_t>(at) + 1 < sizeof(line)) {
        line[at++] = '\n';
        std::fwrite(line, 1, static_cast<size_t>(at), stderr); // one write per line
    }
}

/// EDEN_NX2_WAKE_STAMPS: blocking host waits outside the guest cores, by site (the Hw* counters,
/// HostWaitCounters per site in this order, and the frame timeline's HostWake records). The
/// waiter clears its site's notify stamp and stamps the wait's start (HostWaitBegin) before its
/// last look at the condition, and keeps that start only when the condition is still unmet; the
/// notifier, after it made the condition true and just before its notify, publishes its stamp
/// into the cleared slot (HostWaitNotify: the first since the clear wins); the waiter, running
/// again, takes that stamp (HostWaitEnd). A guest core's wait for its pushed command (PushSync)
/// has several waiters at once, each on its own fence: its stamps are per fence
/// (PushSyncNotify, PushSyncNotifyStamp) instead of the site's slot.
enum class HostWait : u32 {
    GpuPop,     ///< GPU thread: the command queue pop (PushCommand notifies)
    GpuPark,    ///< GPU thread: channels suspended, Nx2SemaphoreWaiters::WaitForWake (Wake)
    BackSleep,  ///< split back thread: nothing published (Publish, Kick)
    FrontSpace, ///< GPU thread: no ring space or target, GpuSplit::WaitForConsumed (StoreConsumed)
    PushSync,   ///< guest core: its blocking command pushed to the GPU thread (SignalCommand)
    VkWorker,   ///< Vulkan worker: no chunk queued (DispatchWork)
    FenceWait,  ///< fencing thread: no fence queued (SignalFence)
    Count,
};
inline constexpr u32 HostWaitCounters = 10;
static_assert(static_cast<u32>(Counter::HwFenceWaitNotifyNs) + 1 -
                  static_cast<u32>(Counter::HwGpuPopWaits) ==
              static_cast<u32>(HostWait::Count) * HostWaitCounters);

/// The notifier's stamp per site (0: none since the waiter cleared it). PushSync uses
/// push_sync_notify instead.
inline std::array<std::atomic<u64>, static_cast<size_t>(HostWait::Count)> host_wait_notify{};

/// Notifier, after it made the condition true and just before its notify (with wake_stamps):
/// publishes its stamp unless another notifier's is there since the waiter cleared the slot.
inline void HostWaitNotify(HostWait site) {
    u64 expected = 0;
    host_wait_notify[static_cast<size_t>(site)].compare_exchange_strong(
        expected, WakeStamp(), std::memory_order_seq_cst, std::memory_order_relaxed);
}

/// Waiter, before its last look at the condition (with wake_stamps): clears the site's stamp and
/// returns the wait's start for HostWaitEnd (the caller drops it when the condition is met). The
/// fence orders the clear before that look: a notifier that makes the condition true after it
/// stamps after the clear.
inline u64 HostWaitBegin(HostWait site) {
    host_wait_notify[static_cast<size_t>(site)].store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return WakeStamp();
}

/// Waiter, running again after the wait HostWaitBegin started at `begin`, with the notifier's
/// stamp `notify` (0: none): its count, its blocked time's bucket and, after a notify stamped
/// since `begin`, the notify-to-running time.
inline void HostWaitEnd(HostWait site, u64 begin, u64 notify) {
    const u64 now = WakeStamp();
    const u64 blocked_ns = WakeNs(now - begin);
    const u32 first = static_cast<u32>(Counter::HwGpuPopWaits) +
                      static_cast<u32>(site) * HostWaitCounters;
    const u64 us = blocked_ns / 1000;
    const u32 bucket = us < 5     ? 1
                       : us < 10  ? 2
                       : us < 20  ? 3
                       : us < 50  ? 4
                       : us < 100 ? 5
                       : us < 250 ? 6
                                  : 7;
    Add(static_cast<Counter>(first));
    Add(static_cast<Counter>(first + bucket));
    u64 notify_ns = 0;
    if (notify != 0 && notify >= begin && notify <= now) {
        notify_ns = WakeNs(now - notify);
        Add(static_cast<Counter>(first + 8));
        Add(static_cast<Counter>(first + 9), notify_ns);
    }
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::HostWake, static_cast<u64>(site),
                                  blocked_ns, (std::min<u64>)(notify_ns, 0xFFFF'FFFFULL));
}

/// The same with the site's own stamp (all sites but PushSync), taken and cleared.
inline void HostWaitEnd(HostWait site, u64 begin) {
    HostWaitEnd(site, begin,
                host_wait_notify[static_cast<size_t>(site)].exchange(0, std::memory_order_relaxed));
}

/// PushSync: the notify stamps per fence, in a ring indexed by fence & mask (more than the guest
/// cores that can wait at once). An entry's fence is stored after its stamp, and read before
/// and after it, so a waiter takes only its own fence's stamp.
struct PushSyncStamp {
    std::atomic<u64> fence{};
    std::atomic<u64> stamp{};
};
inline constexpr u64 PushSyncRingMask = 63;
inline std::array<PushSyncStamp, PushSyncRingMask + 1> push_sync_notify{};

/// SignalCommand, after it stored the signaled fence and just before its notify (wake_stamps).
inline void PushSyncNotify(u64 fence) {
    auto& entry = push_sync_notify[fence & PushSyncRingMask];
    entry.fence.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    entry.stamp.store(WakeStamp(), std::memory_order_relaxed);
    entry.fence.store(fence, std::memory_order_release);
}

/// A guest core that waited for `fence`, running again: that fence's notify stamp (0: none, or
/// the entry is another fence's by now).
inline u64 PushSyncNotifyStamp(u64 fence) {
    const auto& entry = push_sync_notify[fence & PushSyncRingMask];
    if (entry.fence.load(std::memory_order_acquire) != fence) {
        return 0;
    }
    const u64 stamp = entry.stamp.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return entry.fence.load(std::memory_order_relaxed) == fence ? stamp : 0;
}

/// P1 wake: the tick waits' sites, each with WakeSiteCounters counters from WkGuestWaits.
enum class WakeSite : u32 {
    Guest,   ///< DirectMemory::WaitTickFromGuest (a guest fault on GPU-owned memory)
    Retire,  ///< DirectMemory::WaitBacking (a new mapping over in-flight GPU work)
    Front,   ///< DirectMemory::WaitTickFromFront (draw prep front read)
    Read,    ///< RasterizerVulkan::WaitReadTick (bounded guest buffer read)
    Release, ///< DirectMemory::ReleaserLoop (lease release after GPU completion)
    Count,
};
inline constexpr u32 WakeSiteCounters = 12;
static_assert(static_cast<u32>(Counter::WkFaultDone) - static_cast<u32>(Counter::WkGuestWaits) ==
              static_cast<u32>(WakeSite::Count) * WakeSiteCounters);

/// Counter `offset` of `site`'s block: 0 waits, 1 rounds, 2 lag samples, 3 lag ns, 4-11 the lag
/// buckets (WakeLag).
inline Counter WakeCounter(WakeSite site, u32 offset) {
    return static_cast<Counter>(static_cast<u32>(Counter::WkGuestWaits) +
                                static_cast<u32>(site) * WakeSiteCounters + offset);
}

/// One sleep round of a wait at `site` (`rounds` before it: the first also counts the wait).
inline void WakeRound(WakeSite site, u32 rounds) {
    if (rounds == 0) {
        Add(WakeCounter(site, 0));
    }
    Add(WakeCounter(site, 1));
}

/// One lag sample of `site`, in buckets below 2, 5, 10, 20, 40, 80, 160 us and the rest.
inline void WakeLag(WakeSite site, u64 ns) {
    const u64 us = ns / 1000;
    const u32 bucket = us < 2     ? 0
                       : us < 5   ? 1
                       : us < 10  ? 2
                       : us < 20  ? 3
                       : us < 40  ? 4
                       : us < 80  ? 5
                       : us < 160 ? 6
                                  : 7;
    Add(WakeCounter(site, 2));
    Add(WakeCounter(site, 3), ns);
    Add(WakeCounter(site, 4 + bucket));
}

/// WakeStamp stamps of tick events by tick & TickStampMask (written only with `enabled`):
/// submissions (MasterSemaphore::NextTick) and completions as the pump or the
/// EDEN_NX2_WAKE_STAMPS observer saw them. An entry's tick is stored after its stamp and read
/// before and after it, as push_sync_notify's.
struct TickStamp {
    std::atomic<u64> tick{};
    std::atomic<u64> stamp{};
};
inline constexpr u64 TickStampMask = 255;
using TickStamps = std::array<TickStamp, TickStampMask + 1>;
inline TickStamps submit_stamps{};
inline TickStamps complete_stamps{};

inline void StampTick(TickStamps& ring, u64 tick, u64 stamp) {
    auto& entry = ring[tick & TickStampMask];
    entry.tick.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    entry.stamp.store(stamp, std::memory_order_relaxed);
    entry.tick.store(tick, std::memory_order_release);
}

/// `tick`'s stamp in `ring` (0: none, or the entry is another tick's by now).
inline u64 TickStampOf(const TickStamps& ring, u64 tick) {
    const auto& entry = ring[tick & TickStampMask];
    if (tick == 0 || entry.tick.load(std::memory_order_acquire) != tick) {
        return 0;
    }
    const u64 stamp = entry.stamp.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return entry.tick.load(std::memory_order_relaxed) == tick ? stamp : 0;
}

/// A lag sample of `site` from `tick`'s stamp in `ring` to now (none without a stamp).
inline void WakeLagSince(WakeSite site, const TickStamps& ring, u64 tick) {
    const u64 stamp = TickStampOf(ring, tick);
    const u64 now = WakeStamp();
    if (stamp != 0 && now >= stamp) {
        WakeLag(site, WakeNs(now - stamp));
    }
}

/// A wait returned for a read of `tick`'s work: RecordedTick(tick) must be at or below the GPU
/// tick by now (wk_read_early, logged the first times; read before `recorded <= gpu`).
inline void WakeReadCheck(u64 recorded, u64 gpu, u64 tick, const char* site) {
    if (recorded <= gpu) [[likely]] {
        return;
    }
    Add(Counter::WkReadEarly);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_ERROR(HW_GPU, "wake: {} read before recorded <= gpu: tick {} recorded {} gpu {}",
                  site, tick, recorded, gpu);
    }
}

/// Adds the nanoseconds of its lifetime to `counter` when `on`.
struct ScopedNs {
    ScopedNs(Counter counter_, bool on_) : counter{counter_}, on{on_} {
        if (on) {
            start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedNs() {
        if (on) {
            Add(counter, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()));
        }
    }
    ScopedNs(const ScopedNs&) = delete;
    ScopedNs& operator=(const ScopedNs&) = delete;
    Counter counter;
    bool on;
    std::chrono::steady_clock::time_point start{};
};

/// Adds the microseconds of its lifetime to `counter` (no clock reads outside perf mode).
struct ScopedUs {
    explicit ScopedUs(Counter counter_) : counter{counter_} {
        if (enabled) {
            start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedUs() {
        if (enabled) {
            Add(counter, static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()));
        }
    }
    ScopedUs(const ScopedUs&) = delete;
    ScopedUs& operator=(const ScopedUs&) = delete;
    Counter counter;
    std::chrono::steady_clock::time_point start{};
};
/// What a host wait for the GPU timeline on the back is for (back_wait_*, BackWaitBufferN order).
enum class HostWaitClass : u8 { Buffer, Query, OrderedRead, Other, Count };
static_assert(static_cast<u32>(Counter::BackWaitOtherUs) + 1 -
                  static_cast<u32>(Counter::BackWaitBufferN) ==
              static_cast<u32>(HostWaitClass::Count) * 2);

/// Outermost HostWaitClassScope of this thread (EDEN_NX2_DRAWPREP_STATS only).
inline thread_local HostWaitClass host_wait_class = HostWaitClass::Other;

/// Tags the host GPU waits inside it with `wait_class` unless an outer scope tagged them already
/// (an ordered read's buffer downloads count as the ordered read). No-op without the stats.
struct HostWaitClassScope {
    explicit HostWaitClassScope(HostWaitClass wait_class) {
        if (DrawPrepStats() && host_wait_class == HostWaitClass::Other) [[unlikely]] {
            active = true;
            host_wait_class = wait_class;
        }
    }
    ~HostWaitClassScope() {
        if (active) [[unlikely]] {
            host_wait_class = HostWaitClass::Other;
        }
    }
    HostWaitClassScope(const HostWaitClassScope&) = delete;
    HostWaitClassScope& operator=(const HostWaitClassScope&) = delete;
    bool active = false;
};

/// A host wait for the GPU timeline on the GPU back thread blocked for `us` (the caller checks
/// DrawPrepStats and the thread).
inline void NoteBackHostWait(u64 us) {
    const u32 first = static_cast<u32>(Counter::BackWaitBufferN) +
                      static_cast<u32>(host_wait_class) * 2;
    Add(static_cast<Counter>(first));
    Add(static_cast<Counter>(first + 1), us);
}

/// Around a host wait for the GPU timeline where it blocks: counted (NoteBackHostWait) when on
/// the GPU back thread (`is_back_thread`, asked only with the stats).
struct BackHostWaitScope {
    explicit BackHostWaitScope(bool (*is_back_thread)()) {
        if (DrawPrepStats() && is_back_thread()) [[unlikely]] {
            on = true;
            start = std::chrono::steady_clock::now();
        }
    }
    ~BackHostWaitScope() {
        if (on) [[unlikely]] {
            NoteBackHostWait(static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - start)
                                                  .count()));
        }
    }
    BackHostWaitScope(const BackHostWaitScope&) = delete;
    BackHostWaitScope& operator=(const BackHostWaitScope&) = delete;
    bool on = false;
    std::chrono::steady_clock::time_point start{};
};

/// Compute dispatch phases (cs_*_ns, CsBindNs order); None outside a timed DispatchCompute.
enum class CsPhase : u8 {
    Bind,
    MarkWritten,
    Sync,
    Desc,
    Barrier,
    Flush,
    Rest,
    BindDirect,
    BindDemoted,
    None
};
static_assert(static_cast<u32>(Counter::CsBindDemotedNs) - static_cast<u32>(Counter::CsBindNs) ==
              static_cast<u32>(CsPhase::BindDemoted));
static_assert(static_cast<u32>(Counter::SsboDemotedRuleLease) -
                  static_cast<u32>(Counter::SsboDemotedRuleUnknown) ==
              14);
// Nx2Direct::Pages::Source order (Source::RoSync = 1 is the first).
static_assert(static_cast<u32>(Counter::FirstDemoteR1) -
                  static_cast<u32>(Counter::FirstDemoteRoSync) ==
              8);
static_assert(static_cast<u32>(Counter::FirstDemoteLateR1) -
                  static_cast<u32>(Counter::FirstDemoteLateRoSync) ==
              8);

static_assert(static_cast<u32>(Counter::SsboDemotedAgeNever) -
                  static_cast<u32>(Counter::SsboDemotedAge0) ==
              5);
static_assert(static_cast<u32>(Counter::SsboResolveCsOtherNs) -
                  static_cast<u32>(Counter::SsboResolveGfxDemotedN) ==
              15);

struct CsPhaseState {
    CsPhase phase = CsPhase::None;
    u64 since = 0; ///< steady_clock ns since which `phase` is charged
};
inline thread_local CsPhaseState cs_phase;

inline u64 CsNowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// Charges the time since the last switch to the current phase.
inline void CsCharge(u64 now) {
    Add(static_cast<Counter>(static_cast<u32>(Counter::CsBindNs) +
                             static_cast<u32>(cs_phase.phase)),
        now - cs_phase.since);
    cs_phase.since = now;
}

/// Inside a timed DispatchCompute (CsDispatchTimer): its time is charged to `phase` (exclusive:
/// an inner scope's time goes to the inner phase). Inert elsewhere and without the stats.
struct CsPhaseScope {
    explicit CsPhaseScope(CsPhase phase) {
        if (!DrawPrepStats() || cs_phase.phase == CsPhase::None) [[likely]] {
            return;
        }
        CsCharge(CsNowNs());
        previous = cs_phase.phase;
        cs_phase.phase = phase;
    }
    ~CsPhaseScope() {
        if (previous != CsPhase::None) [[unlikely]] {
            CsCharge(CsNowNs());
            cs_phase.phase = previous;
        }
    }
    /// The time since the last phase switch (this scope's start if no inner scope ran since)
    /// and the rest of the scope go to `phase` instead (a binding whose kind its resolve told).
    void Retag(CsPhase phase) {
        if (previous != CsPhase::None) [[unlikely]] {
            cs_phase.phase = phase;
            CsCharge(CsNowNs());
        }
    }
    CsPhaseScope(const CsPhaseScope&) = delete;
    CsPhaseScope& operator=(const CsPhaseScope&) = delete;
    CsPhase previous = CsPhase::None;
};

/// A write mark of `bytes` (cs_mark_written_calls / _bytes), counted inside a timed dispatch;
/// `repeat()`: all its bytes are marked GPU-written in the current tick already
/// (cs_mark_repeat_calls / _bytes), asked only then.
template <typename Repeat>
inline void CsNoteMarkWritten(u64 bytes, Repeat&& repeat) {
    if (cs_phase.phase != CsPhase::None) [[unlikely]] {
#ifdef NX2_COH_DIAG
        L5::Charge l5_observer{L5::Observer}; // exclude the stats-only gpu_marks scan
#endif
        Add(Counter::CsMarkWrittenCalls);
        Add(Counter::CsMarkWrittenBytes, bytes);
        if (bytes != 0 && repeat()) {
            Add(Counter::CsMarkRepeatCalls);
            Add(Counter::CsMarkRepeatBytes, bytes);
        }
    }
}

/// A timed storage resolve (ssbo_resolve_*): `path` 0 demoted, 1 direct (memo), 2 direct (full),
/// 3 other.
inline void SsboResolveTime(bool compute, u32 path, u64 ns) {
    const u32 first = static_cast<u32>(Counter::SsboResolveGfxDemotedN) + (compute ? 8 : 0) +
                      path * 2;
    Add(static_cast<Counter>(first));
    Add(static_cast<Counter>(first + 1), ns);
}

/// A compute storage write mark of `bytes` whose extent came from `source` (Binding::SizeSource
/// order, cs_written_*), with EDEN_NX2_DRAWPREP_STATS.
inline void CsNoteWrittenSource(u8 source, u64 bytes) {
    if (DrawPrepStats() && bytes != 0) [[unlikely]] {
        Add(static_cast<Counter>(static_cast<u32>(Counter::CsWrittenExactBytes) + (source & 3)),
            bytes);
    }
}

/// Times a DispatchCompute (cs_dispatches, cs_total_ns); time outside any CsPhaseScope is
/// charged to CsPhase::Rest.
struct CsDispatchTimer {
    CsDispatchTimer() {
        if (!DrawPrepStats() || cs_phase.phase != CsPhase::None) [[likely]] {
            return;
        }
        active = true;
        start = CsNowNs();
        cs_phase = {.phase = CsPhase::Rest, .since = start};
    }
    ~CsDispatchTimer() {
        if (!active) [[likely]] {
            return;
        }
        const u64 now = CsNowNs();
        CsCharge(now);
        cs_phase.phase = CsPhase::None;
        Add(Counter::CsDispatches);
        Add(Counter::CsTotalNs, now - start);
    }
    CsDispatchTimer(const CsDispatchTimer&) = delete;
    CsDispatchTimer& operator=(const CsDispatchTimer&) = delete;
    bool active = false;
    u64 start = 0;
};

/// A readback at `site` met its producing GPU work as `wait`.
inline void Readback(ReadbackSite site, ReadbackWait wait) {
    Add(static_cast<Counter>(static_cast<u32>(Counter::RbIndirectFree) +
                             static_cast<u32>(site) * 3 + static_cast<u32>(wait)));
}

/// A buffer upload copy of `bytes` was recorded, into the upload command buffer when `reorder`.
inline void UploadCopy(bool reorder, u64 bytes) {
    if (!enabled) {
        return;
    }
    const auto first = static_cast<u32>(reorder ? Counter::ReorderUboGfx : Counter::InpassUboGfx);
    Add(static_cast<Counter>(first + static_cast<u32>(upload_site)));
    Add(reorder ? Counter::UploadReorder : Counter::UploadInpass);
    const Counter bucket = bytes <= 256     ? Counter::UpLe256
                           : bytes <= 1024  ? Counter::UpLe1K
                           : bytes <= 4096  ? Counter::UpLe4K
                           : bytes <= 16384 ? Counter::UpLe16K
                           : bytes <= 65536 ? Counter::UpLe64K
                                            : Counter::UpGt64K;
    Add(bucket);
}

/// Someone asked to leave the render pass (whether one was open or not).
inline void BreakRequest(BreakReason reason) {
    if (enabled) {
        counters.break_requests[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    }
}

/// A render pass ended for an upload: its site, size and why it was neither shadowed nor
/// reordered (UploadBreakNote), the first 16 logged.
inline void UploadBreak() {
    static constexpr std::array<const char*, static_cast<size_t>(UploadSite::Count)> site_names{
        "ubo_gfx", "ubo_compute", "ssbo_ro", "ssbo_rw", "texbuf", "vertex", "index", "inline",
        "indirect", "indirect_copy", "dma", "multirange", "overlap_join", "cached_write", "other",
    };
    static constexpr std::array<const char*, static_cast<size_t>(UploadBreakWhy::Count)>
        why_names{"too_large",    "gpu_written", "not_read_only", "partial_dirty",
                  "shadow_off",   "no_shadow",   "other",         "unnoted"};
    static constexpr std::array<const char*, static_cast<size_t>(UploadReorderFail::Count)>
        reorder_names{"busy", "pending", "off", "not_stream", "not_tried"};
    const UploadBreakNote& note = upload_break_note;
    const bool known = note.active && note.bytes != ~u64{};
    const UploadBreakWhy why = note.active ? note.why : UploadBreakWhy::Unnoted;
    const UploadReorderFail reorder = note.active ? note.reorder : UploadReorderFail::NotTried;
    Add(note.active && note.texture
            ? Counter::UploadBreakSiteTexture
            : static_cast<Counter>(static_cast<u32>(Counter::UploadBreakSiteUboGfx) +
                                   static_cast<u32>(upload_site)));
    Add(!known                  ? Counter::UploadBreakSizeUnknown
        : note.bytes <= 256     ? Counter::UploadBreakSizeLe256
        : note.bytes <= 4096    ? Counter::UploadBreakSizeLe4K
        : note.bytes <= 65536   ? Counter::UploadBreakSizeLe64K
                                : Counter::UploadBreakSizeGt64K);
    Add(static_cast<Counter>(static_cast<u32>(Counter::UploadBreakWhyTooLarge) +
                             static_cast<u32>(why)));
    Add(static_cast<Counter>(static_cast<u32>(Counter::UploadBreakReorderBusy) +
                             static_cast<u32>(reorder)));
    static std::atomic<u32> logged{0};
    if (logged.load(std::memory_order_relaxed) < 16 &&
        logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_INFO(HW_GPU, "nx2 upload break: site={} bytes={} addr={:#x} why={} reorder={}",
                 note.active && note.texture ? "texture"
                                             : site_names[static_cast<size_t>(upload_site)],
                 known ? static_cast<s64>(note.bytes) : s64{-1}, note.addr,
                 why_names[static_cast<size_t>(why)], reorder_names[static_cast<size_t>(reorder)]);
    }
}

/// A render pass really ended.
inline void BreakEnd(BreakReason reason) {
    if (enabled) {
        if (reason == BreakReason::Upload) {
            UploadBreak();
        }
        counters.break_ends[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
        counters.values[static_cast<size_t>(Counter::RpEnd)].fetch_add(1, std::memory_order_relaxed);
        if (break_site != Counter::Count) {
            counters.values[static_cast<size_t>(break_site)].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

/// A render pass began on the framebuffer and area of the one that `reason` ended.
inline void SameAsPrevious(BreakReason reason) {
    Counter counter = Counter::SamePrevOther;
    switch (reason) {
    case BreakReason::Texture: counter = Counter::SamePrevTexture; break;
    case BreakReason::Readback: counter = Counter::SamePrevReadback; break;
    case BreakReason::Query: counter = Counter::SamePrevQuery; break;
    case BreakReason::Upload: counter = Counter::SamePrevUpload; break;
    case BreakReason::Clear: counter = Counter::SamePrevClear; break;
    default: break;
    }
    Add(Counter::RpSameAsPrev);
    Add(counter);
}

/// legacycost: kick rounds of this thread so far (LcRound), and the count at the end of its last
/// back packet; syncs with rounds in the current packet; inside a compute storage bind.
inline thread_local u32 t_lc_rounds = 0;
inline thread_local u32 t_lc_packet_mark = 0;
inline thread_local u32 t_lc_packet_ksyncs = 0;
inline thread_local bool t_lc_compute = false;

/// legacycost: a kick round (Hv::Vm::MarkCached took guest access away from `pages` pages).
inline void LcRound(u64 pages) {
    if (!enabled) {
        return;
    }
    ++t_lc_rounds;
    Add(Counter::LcRounds);
    Add(Counter::LcRoundPages, pages);
    Add(pages <= 1    ? Counter::LcRoundP1
        : pages <= 4  ? Counter::LcRoundP2to4
        : pages <= 16 ? Counter::LcRoundP5to16
                      : Counter::LcRoundP17);
    Add(static_cast<Counter>(static_cast<u32>(Counter::LcRoundUboGfx) +
                             static_cast<u32>(upload_site)));
    if (t_lc_compute &&
        (upload_site == UploadSite::SsboRo || upload_site == UploadSite::SsboRw)) {
        Add(Counter::LcRoundSsboCs);
    }
}
static_assert(static_cast<u32>(Counter::LcRoundOther) - static_cast<u32>(Counter::LcRoundUboGfx) +
                  1 ==
              static_cast<u32>(UploadSite::Count));

/// legacycost: a SynchronizeBuffer call that made `rounds` kick rounds.
inline void LcSyncEnd(u32 rounds) {
    if (!enabled) {
        return;
    }
    Add(Counter::LcSyncs);
    if (rounds == 0) {
        return;
    }
    ++t_lc_packet_ksyncs;
    Add(rounds == 1   ? Counter::LcSyncR1
        : rounds == 2 ? Counter::LcSyncR2
        : rounds <= 4 ? Counter::LcSyncR3to4
                      : Counter::LcSyncR5);
}

/// legacycost: a back packet begins (GpuSplit::RunEntries): rounds since the last one's end
/// (between entries) are not its.
inline void LcPacketBegin() {
    t_lc_packet_mark = t_lc_rounds;
    t_lc_packet_ksyncs = 0;
}

/// legacycost: the end of a back packet (GpuSplit::RunEntries).
inline void LcPacketEnd() {
    const u32 rounds = t_lc_rounds - std::exchange(t_lc_packet_mark, t_lc_rounds);
    const u32 ksyncs = std::exchange(t_lc_packet_ksyncs, 0U);
    if (rounds == 0) {
        return;
    }
    Add(rounds == 1   ? Counter::LcPktR1
        : rounds == 2 ? Counter::LcPktR2
        : rounds <= 4 ? Counter::LcPktR3to4
                      : Counter::LcPktR5);
    if (ksyncs >= 2) {
        Add(Counter::LcPktKsync2);
    }
}

/// EDEN_NX2_LC_STATS=1: the legacycost timers (lc_gfx_leg_*). Read once.
inline bool LcStats() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_LC_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return on && enabled;
}

} // namespace VideoCommon::Nx2Perf
