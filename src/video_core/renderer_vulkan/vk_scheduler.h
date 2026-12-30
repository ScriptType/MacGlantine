// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <thread>
#include <utility>
#include <queue>
#include <vector>

#include "common/awake_wait.h"
#include "common/alignment.h"
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_dep_edges.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;

struct QueryCacheParams;

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {},
              std::source_location site = std::source_location::current());
    bool CanRide(bool save);
    void EndFenceEpoch();
    bool MeasuringRide() const { return ride_counts != nullptr; }
    void FenceQueued(std::chrono::steady_clock::time_point queued);
    void FenceReleased(std::chrono::steady_clock::time_point queued);
    bool FenceOwed() const { return submit_owed == Debt::Fence; }
    void HandOverFence(std::source_location site = std::source_location::current()) {
        // Never split the resources being bound from their draw or dispatch.
        if ((FenceOwed() || told_open) && RecordWindowDepth() == 0) Flush({}, {}, site);
    }
    /// EDEN_NX2_EARLY_DONE: the open tick has window writes of a "done" that is told. Nobody is owed their submission: who comes to
    /// their pages asks for it (DirectMemory::RequestSubmit). HandOverFence sends them before the recorder stops where it answers no
    /// request, and at the end of the picture at the latest.
    void NoteTold() noexcept { told_open = true; }
    [[nodiscard]] bool ToldOpen() const noexcept { return told_open; }

    /// Ends the command epoch a submit ends (EndPendingOperations: the Z-pass sample counter's
    /// pause, the render pass, the copy batch) without
    /// submitting; the submit is owed until the next one (SubmitOwed). A requested early submit
    /// (a CPU readback waits) is made now: returns true then.
    bool EndEpoch();

    /// Whether an epoch ended by EndEpoch still waits for its submit.
    [[nodiscard]] bool SubmitOwed() const noexcept {
        return submit_owed != Debt::None;
    }
    /// When the owed submit's debt began (valid while SubmitOwed).
    [[nodiscard]] std::chrono::steady_clock::time_point SubmitOwedSince() const noexcept {
        return submit_owed_since;
    }

    /// Whether a ZPass (occlusion) epoch is open: a submit now cuts it (the carry keeps its
    /// samples).
    [[nodiscard]] bool ZPassEpochOpen() const;

    /// Whether the GPU finished every submitted command buffer (refreshes the known tick).
    [[nodiscard]] bool GpuCaughtUp() {
        master_semaphore->Refresh();
        return master_semaphore->IsFree(master_semaphore->CurrentTick() - 1);
    }

    /// Sends the current execution context to the GPU and waits for it to complete.
    [[nodiscard]] bool Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// Recording thread: the sequence number the work recorded so far has once dispatched (chunks
    /// are numbered as DispatchWork sends them; the open chunk, if not empty, gets the next).
    [[nodiscard]] u64 RecordedChunkSequence() const noexcept {
        return dispatched_chunks + (chunk && !chunk->Empty() ? 1 : 0);
    }
    /// Whether the worker ran every chunk up to `sequence` (RecordedChunkSequence): commands
    /// recorded before it have read what their Record lambdas point at.
    [[nodiscard]] bool WorkerExecuted(u64 sequence) const noexcept {
        return executed_chunks.load(std::memory_order_acquire) >= sequence;
    }

    /// Requests to begin a renderpass. The reason is why a different open pass ends.
    void RequestRenderpass(const Framebuffer* framebuffer, VideoCommon::Nx2Perf::BreakReason reason,
                           std::source_location site = std::source_location::current());

    /// RequestRenderpass for a draw that touches at most `draw_area` (from the origin). On a
    /// framebuffer without attachments the pass's render area is that (KosmicKrisp sizes the
    /// Metal render target of such a pass by it; the VkFramebuffer keeps its extent), and a draw needing more than the active pass has restarts it with the framebuffer's
    /// full area (at most one restart per pass).
    void RequestDrawRenderpass(const Framebuffer* framebuffer, VkExtent2D draw_area,
                               VideoCommon::Nx2Perf::BreakReason reason,
                               std::source_location site = std::source_location::current());

    /// As a draw on a framebuffer without attachments is recorded: its
    /// bound (the last RequestDrawRenderpass's draw_area, unclamped) must lie inside the active
    /// pass's render area, in each dimension where that is smaller than the framebuffer (beyond
    /// it no pass draws). The first 8 violations are logged.
    void CheckNoattDraw();

    /// Defers a full-attachment color clear so it becomes the next render pass.
    bool DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot, const VkClearValue& value);

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    bool DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value);

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    void FlushDeferredClear();

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    void RequestOutsideRenderPassOperationContext(
        VideoCommon::Nx2Perf::BreakReason reason,
        std::source_location site = std::source_location::current());

    /// EDEN_NX2_GPU_CENSUS=1: names the emulator site of the work recorded next for the driver's
    /// census (nx2_gpu_census.h). RequestOutsideRenderPassOperationContext names its caller.
    void CensusSite(VideoCommon::Nx2Perf::BreakReason reason,
                    VideoCommon::GpuCensus::Barrier barrier = VideoCommon::GpuCensus::Barrier::None,
                    std::source_location site = std::source_location::current());

    /// EDEN_NX2_BREAK_SITES=1: call once per presented frame. Every 600 frames it prints which
    /// call sites end render passes that restart on the same framebuffer, and passes ended for
    /// BreakReason::Other (`nx2perf break_site` lines).
    void ReportBreakSites();

#ifdef NX2_COH_DIAG
    /// DIAG builds, with EDEN_NX2_BREAK_SITES=1 (`nx2perf fb_attr` / `nx2perf fragbar` lines next
    /// to the break_site tables; counters only, nothing changes what is recorded).
    bool DiagOn() const {
        return break_site_stats != nullptr;
    }
    /// A draw's depth/stencil register bits: the coarse written mark (depth_write_enabled ||
    /// stencil_enable), WritesDepthStencil, depth writes without zeta/depth test, stencil on
    /// without a stencil write (WritesStencil false).
    static constexpr u32 DiagDsCoarse = 1, DiagDsPrecise = 2, DiagDsDepthWriteNoTest = 4,
                         DiagDsStencilNoWrite = 8;
    /// A draw was recorded into the active pass; its depth/stencil register bits.
    void DiagNoteDraw(u32 ds_bits);
    /// The draw just recorded (right after its record, before any write-back flush can end the
    /// pass): its pending reads count for the fragment-barrier window of this pass.
    void DiagDrawRecorded();
    /// A texture feedback loop ends the active pass; aspect of the sampled depth/stencil view
    /// (1 depth, 2 stencil, 0 unknown).
    void DiagFeedbackEnd(u32 aspect);
    /// A guest fragment barrier ends the active pass: watch the draws after it.
    void DiagFragmentBarrierEnd();
    /// The next draw's bound views read the current targets (1 a colour target, 2 the
    /// depth/stencil); counted when DiagDrawRecorded records the draw in its pass.
    void DiagDrawReads(u32 reads);
#endif

    /// Parts of the active pass's depth/stencil attachment that may differ from its memory (a
    /// clear load op, a draw or clear that may write them, a helper pass): DS_PART bits.
    static constexpr u32 DS_PART_DEPTH = 1, DS_PART_STENCIL = 2;
    /// The single mark of the rule before the parts, which FeedbackBarriers::Full keeps: any clear
    /// load op (colour too), and a draw with depth writes or the stencil test enabled.
    static constexpr u32 DS_COARSE = 4;
    u32 RenderPassDepthStencilWritten() const {
        return renderpass_ds_written;
    }

    /// The colour attachments of the active pass may differ from their memory (a clear load op, a draw or clear that may write one, a helper
    /// pass). One mark for all of them: it may say yes for one that was only bound, never no for one that was written.
    bool RenderPassColorWritten() const {
        return renderpass_color_written;
    }

    /// Something was drawn or cleared into the active pass.
    bool RenderPassWritten() const {
        return renderpass_written;
    }

    /// A draw or clear was recorded into the active pass; whether it may write depth, stencil.
    /// `coarse`: a draw that sets DS_COARSE even if it writes neither.
    /// `color`: whether it may write a colour attachment.
    void MarkRenderPassWritten(bool depth, bool stencil, bool coarse = false, bool color = true) {
        const u32 parts = (depth ? DS_PART_DEPTH : 0u) | (stencil ? DS_PART_STENCIL : 0u);
        renderpass_written = true;
        renderpass_color_written |= color;
#ifdef NX2_COH_DIAG
        if (color) diag_tiled_barrier = false;
#endif
        renderpass_ds_written |= parts | (parts != 0 || coarse ? DS_COARSE : 0u);
#ifdef NX2_COH_DIAG
        if ((parts & diag_ds_read) != 0) [[unlikely]] {
            DiagReadThenWritten(parts & diag_ds_read);
        }
#endif
    }

#ifdef NX2_COH_DIAG
    /// DIAG, every boot: a draw that samples parts of its own depth/stencil target was recorded
    /// (after its MarkRenderPassWritten). A later write of such a part in the same pass is one the
    /// feedback check does not see; `nx2feedback` lines count both (at powers of two).
    void DiagFeedbackRead(u32 parts);
    /// The game sent a tiled cache barrier (0xf7c), which ends no pass here (0x110, 0xde0 and 0xf74 do; 0x1288 is not recorded).
    void DiagTiledBarrier() noexcept {
        diag_tiled_barrier = true;
    }
    /// ... since the last colour write or parked colour clear.
    [[nodiscard]] bool DiagTiledBarrierSinceWrite() const noexcept {
        return diag_tiled_barrier;
    }
    void DiagReadThenWritten(u32 parts);
#endif

    /// An occlusion query began; counts the active pass once (Nx2Perf rp_with_query).
    void MarkRenderPassQuery() {
        renderpass_query = renderpass_query || IsRenderPassActive();
    }

    /// Whether work outside a render pass (or a submit) may have written memory since the last
    /// indirect-read barrier. Only draws ran since then otherwise.
    bool NeedsIndirectReadBarrier() const {
        return indirect_read_barrier_needed;
    }

    /// Records a MEMORY_WRITE -> INDIRECT_COMMAND_READ barrier (outside a render pass). From the
    /// first one on, a render pass begun after work outside a pass gets it right before its
    /// begin, so a native indirect draw ends the pass for it only when a draw in that pass wrote
    /// memory.
    void RecordIndirectReadBarrier();

    /// A draw may have written memory outside its attachments.
    void RequestIndirectReadBarrier() {
        indirect_read_barrier_needed = true;
    }

    /// A draw in the active pass wrote memory from a shader (storage buffers or images); the end
    /// of the pass makes those writes visible.
    void MarkRenderPassMemoryWritten() {
        renderpass_memory_written = true;
    }

    /// Whether `image` is an attachment of the active pass.
    [[nodiscard]] bool PassHasImage(VkImage image) const {
        return IsRenderPassActive() &&
               std::ranges::find(renderpass_images.begin(),
                                 renderpass_images.begin() + num_renderpass_images,
                                 image) != renderpass_images.begin() + num_renderpass_images;
    }

    /// Names the active render pass (0: none).
    [[nodiscard]] u64 RenderPassSerial() const {
        return IsRenderPassActive() ? renderpass_serial : 0;
    }

    /// The active pass has a draw that wrote memory from a shader.
    [[nodiscard]] bool PassWroteMemory() const {
        return IsRenderPassActive() && renderpass_memory_written;
    }

    /// The draw being set up (its record window is open) reads device memory [begin, end) through
    /// a direct window as a uniform buffer.
    void NoteWindowRead(u64 begin, u64 end);
    /// The same for an index list, in a list of its own: a pass has hundreds, each another range, and no other note searches them.
    void NoteIndexWindowRead(u64 begin, u64 end);

    /// An earlier draw of the active pass reads bytes of [begin, end) that way.
    [[nodiscard]] bool PassReadsWindow(u64 begin, u64 end) const;

    /// A guest dispatch was recorded. Its writes get one barrier before the next render pass or
    /// operation outside one (guest dispatches order themselves with their pre-barrier).
    void MarkComputeWrites() {
        compute_writes_pending = true;
    }

    /// The caller records a barrier that covers earlier guest dispatch writes, so the next
    /// RequestOutsideRenderPassOperationContext skips its flush. A deferred clear realized inside
    /// that request still flushes, since it runs before the caller's barrier.
    void SkipComputeWritesBarrier() {
        skip_next_compute_flush = true;
    }

    /// A guest compute pipeline is configured: from here to EndDispatchCapture every guest
    /// descriptor it adds notes its access.
    void BeginDispatchCapture() {
        if (dep_recording) [[unlikely]] {
            BeginDepCapture();
        }
        if (dep_fast.on) {
            BeginDepFast();
        }
        dispatch_capture.accesses.clear();
        dispatch_capture.notes = 0;
        dispatch_capture.unknown = false;
        dispatch_capture.complete = false;
        dispatch_capture.active = true;
    }

    /// The hazard tracking's key for guest memory itself, bound through a direct window (no real buffer handle).
    static constexpr u64 GuestMemoryKey = 1;

    /// The dispatch accesses bytes [offset, offset + size) of `buffer` (a descriptor's range).
    [[gnu::always_inline]] void NoteDispatchBuffer(VkBuffer buffer, VkDeviceSize offset,
                                                   VkDeviceSize size, bool write) {
        if (dep_fast.active) {
            DepFastBuffer(buffer, offset, size, write);
        }
        if (dep_capture.active) [[unlikely]] {
            DepNoteBuffer(buffer, offset, size, write);
            if (!dispatch_capture.active) {
                dispatch_reach_set = false;
                return;
            }
        }
        if (!dispatch_capture.active) {
            dispatch_reach_set = false;
            return;
        }
        ++dispatch_capture.notes;
        if (buffer != VK_NULL_HANDLE && size != 0) {
            const u64 end = size == VK_WHOLE_SIZE ? ~u64{0} : offset + size;
            u64 reach_end = end;
            bool unproven = false;
            if (dispatch_reach_set) [[unlikely]] {
                unproven = dispatch_reach_unproven;
                if (!unproven) {
                    reach_end = offset + (std::min)(dispatch_reach, end - offset);
                }
            }
            dispatch_capture.accesses.Add(
                {reinterpret_cast<u64>(buffer), offset, end, false, reach_end, unproven}, write);
        }
        dispatch_reach_set = false;
    }

    /// EDEN_NX2_GPU_CENSUS: the next noted buffer access is a guessed (native) size whose
    /// provable reach is `reach` bytes, none if unknown.
    void SetDispatchReach(std::optional<u64> reach) {
        dispatch_reach = reach.value_or(0);
        dispatch_reach_unproven = !reach;
        dispatch_reach_set = true;
    }

    /// The dispatch accesses `image` (any part of it). EDEN_NX2_DEP_CENSUS: the view's mip
    /// levels and layers (the dispatch capture keeps the whole image).
    [[gnu::always_inline]] void NoteDispatchImage(VkImage image, bool write, u32 level = 0,
                                                  u32 levels = ~0U, u32 layer = 0,
                                                  u32 layers = ~0U) {
        if (dep_fast.active) {
            DepFastImage(image, write, level, levels, layer, layers);
        }
        if (dep_capture.active) [[unlikely]] {
            DepNoteImage(image, write, level, levels, layer, layers);
        }
        if (!dispatch_capture.active) {
            return;
        }
        ++dispatch_capture.notes;
        dispatch_reach_set = false;
        if (image != VK_NULL_HANDLE) {
            dispatch_capture.accesses.Add({reinterpret_cast<u64>(image), 0, ~u64{0}, true, ~u64{0}},
                                          write);
        }
    }

    /// The dispatch adds a descriptor whose memory the capture can't describe.
    void NoteDispatchUnknown() {
        if (dep_fast.on) {
            dep_fast.draw_unknown = true;
        }
        if (dep_fast.active) {
            ++dep_fast.notes;
            dep_fast.unknown = true;
        }
        if (dep_capture.active) [[unlikely]] {
            ++dep_capture.notes;
            dep_capture.unknown = true;
        }
        if (!dispatch_capture.active) {
            return;
        }
        ++dispatch_capture.notes;
        dispatch_reach_set = false;
        dispatch_capture.unknown = true;
    }

    /// A guest dispatch's descriptors are being configured (its uploads end the pass anyway).
    [[nodiscard]] bool DispatchCaptureActive() const noexcept {
        return dispatch_capture.active;
    }

    /// EDEN_NX2_DEP_CENSUS (nx2_dep_census.h): the dump window is open on the recording side.
    /// ... or EDEN_NX2_DEP_EDGES hands the edges on: the callers note what either needs
    /// (helper dispatch buffers, provable reaches of guessed storage sizes).
    [[nodiscard]] bool DepRecording() const noexcept {
        return dep_recording || dep_fast.on;
    }

    /// The census capture itself runs (the dump window, or EDEN_NX2_DEP_VERIFY). Only it gets
    /// the provable reach of guessed (native) storage sizes worked out: the edges count such an
    /// access to the end of its bound range, which the driver's bounds checks enforce.
    [[nodiscard]] bool DepCensusCapture() const noexcept {
        return dep_recording;
    }

    /// EDEN_NX2_DEP_EDGES (nx2_dep_edges.h): the fast capture runs (recording side).
    [[nodiscard]] bool DepEdges() const noexcept {
        return dep_fast.on;
    }

    /// EDEN_NX2_DEP_EDGES: a guest dispatch's descriptors are configured from here; every Note*
    /// adds its access, exactly, to the fast capture.
    void BeginDepFast();

    /// EDEN_NX2_DEP_EDGES: a guest draw's descriptors are configured from here. The worker reads
    /// the draw's accesses from the descriptor payload of its configure command
    /// (DepCensus::WorkerDrawPayload); the recording thread only notices a descriptor over
    /// memory the payload cannot name (NoteDispatchUnknown).
    void BeginDepFastDraw() noexcept {
        dep_fast.active = false; // a dispatch capture nothing took
        dep_fast.pending = false;
        dep_fast.draw_unknown = false;
    }

    /// The flags for the draw's configure command (DepCensus::DRAW_*).
    [[nodiscard]] u8 EndDepFastDraw() const noexcept {
        using namespace VideoCommon::DepCensus;
        return dep_fast.draw_unknown ? DRAW_CAPTURED : u8{DRAW_CAPTURED | DRAW_COMPLETE};
    }

    /// EDEN_NX2_DEP_CENSUS: a guest draw's descriptors are configured from here (guest
    /// dispatches begin with BeginDispatchCapture); every Note* adds to the capture.
    void BeginDepCapture();

    /// Ends the dep capture; complete if every one of the `descriptor_entries` descriptors noted
    /// an access (as EndDispatchCapture).
    void EndDepCapture(size_t descriptor_entries);

    /// Hands the last dep capture to the worker for the next draw (compute: the next dispatch;
    /// `sticky`: for every dispatch call until other work, a split first-workgroup dispatch).
    void DepAttach(bool compute, bool sticky = false);

    /// EDEN_NX2_COH_CENSUS (nx2_coh_census.h): the pipeline's descriptors by note ordinal, for
    /// the capture being made.
    [[gnu::noinline]] void DepSetSites(const VideoCommon::CohCensus::SiteTable* sites) noexcept;

    /// EDEN_NX2_COH_CENSUS: records the events noted since the last call (CPU stores, write-back
    /// landings, resource deaths, presents) for the worker, in order with the commands around
    /// them. Recording thread; a no-op when the variable is unset or nothing waits.
    [[gnu::noinline]] void CohDrain() noexcept;

    /// EDEN_NX2_DEP_CENSUS: a helper dispatch's buffers ([begin, end) bytes, written) for the next
    /// dispatch call (no-op unless the window is open).
    struct DepBuffer {
        VkBuffer buffer;
        u64 begin;
        u64 end;
        bool write;
    };
    void DepAttachBuffers(std::initializer_list<DepBuffer> buffers);

    /// Ends the capture; the accesses are known only if every one of the `descriptor_entries`
    /// guest descriptors noted one.
    void EndDispatchCapture(size_t descriptor_entries) {
        if (dep_fast.active) {
            dep_fast.active = false;
            dep_fast.complete = !dep_fast.unknown && dep_fast.notes == descriptor_entries;
        }
        if (dep_capture.active) [[unlikely]] {
            EndDepCapture(descriptor_entries);
        }
        if (!dispatch_capture.active) {
            return;
        }
        dispatch_capture.active = false;
        dispatch_capture.complete =
            !dispatch_capture.unknown && dispatch_capture.notes == descriptor_entries;
    }

    /// A guest dispatch is about to be recorded, outside a render pass. Classifies its
    /// pre-barrier (nx2perf hz_*) and returns whether it needs one. Indirect dispatches always do.
    bool PrepareGuestDispatch(bool indirect);

    /// Pass-window serial: bumped by every operation outside a render pass (a request for one,
    /// the end of an active pass, a submit, a guest dispatch, a hoisted copy) and by draws that
    /// write memory (BumpPassWindow). While it keeps a value, no recorded GPU work that may write
    /// guest memory ran after work recorded at that value: a copy made then still holds what a
    /// copy made now would read (EDEN_NX2_ARRAY_CAPTURE_GROUP).
    u64 PassWindowSerial() const {
        return pass_window_serial;
    }

    /// A draw that may write memory outside its attachments is recorded.
    void BumpPassWindow() {
        BumpPassWindowSerial();
    }

    /// Returns true when a render pass is currently active in the scheduler state.
    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// Whether a clear waits to become the load op of the next pass (DeferColorClear): work outside
    /// a pass makes it a pass of its own.
    [[nodiscard]] bool IsClearDeferred() const noexcept {
        return deferred_clear.framebuffer != nullptr;
    }

    /// Update the pipeline to the current execution context.
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline);

    /// Command side only: set by each draw's configure command. When its graphics pipeline
    /// failed to build, the draw commands up to the next configure skip themselves instead of
    /// running with the pipeline bound before.
    struct FailedGraphicsPipeline {
        bool failed;
        u64 hash;
    } worker_failed_graphics{};

    /// Update the rescaling state. Returns true if the state has to be updated.
    bool UpdateRescaling(bool is_rescaling);

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    bool UpdateDescriptorBufferChunk(u32 descriptor_chunk);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        // addressof: no ADL operator& lookup, which would instantiate the template here (this
        // header is also included before QueryCacheParams is complete)
        query_cache = std::addressof(query_cache_);
    }

    /// Opens the window from noting a draw's or copy's buffer uses and writes (MarkUsage,
    /// GPU-modified marks, pending transfers, all at CurrentTick()) to recording it. A submit
    /// inside it moves the work to a later command buffer than its notes say; closing the
    /// outermost window then makes RecordedTick lift the ticks it spans to the one the work was
    /// recorded in. Recording thread only.
    void OpenRecordWindow();

    /// Ends the innermost window once its work is recorded (or abandoned); windows nest, the
    /// outermost one spans them all. No-op when none is open.
    void CloseRecordWindow();

    /// Closes windows down to `depth` (a RecordWindowDepth() taken before a callee may have
    /// opened one): a no-op when it opened none.
    void CloseRecordWindowsTo(u32 depth);

    [[nodiscard]] u32 RecordWindowDepth() const noexcept {
        return record_window_depth;
    }

    /// Names the open record window (0: none open). Recording thread only.
    [[nodiscard]] u64 RecordWindowSerial() const noexcept {
        return record_window_depth != 0 ? record_window_serial : 0;
    }

    /// The tick whose completion covers GPU work noted at `tick`: `tick`, or a later one when a
    /// submit came between the note and the recording.
    [[nodiscard]] u64 RecordedTick(u64 tick);

    /// Early submit: GPU work a CPU readback will wait for was just noted. The submit happens
    /// at SubmitIfRequested, outside any record window, once that work is recorded.
    void RequestEarlySubmit() noexcept {
        early_submit_requested = true;
    }

    /// Submits (without waiting) if an early submit was requested and no record window is open:
    /// called where every noted write of the draw, dispatch or copy is recorded (also inside an
    /// open Z-pass sample counter epoch: the carry keeps its samples over a submit,
    /// EndPendingOperations); any submit meanwhile takes the request.
    void SubmitIfRequested();

    /// IsFree for a tick noted with buffer state (marks, uses, pending transfers): every such
    /// freedom check goes through it. The GPU tick is loaded before RecordedTick reads the
    /// current tick (the invariant: GPU tick before current tick): a submit plus completion
    /// between the two reads then finds the lifted tick past `gpu` instead of the GPU past a
    /// stale current tick.
    [[nodiscard]] bool IsFreeRecorded(u64 tick) {
        const u64 gpu = master_semaphore->KnownGpuTick();
        return RecordedTick(tick) <= gpu;
    }

    /// IsFreeRecorded's state, read once in its order to check many ticks noted before it: a
    /// tick noted later is past `gpu` (not free), as IsFreeRecorded would have answered then.
    /// The GPU tick is loaded before the current tick: a reader on another thread then sees
    /// `current > gpu` (both only grow, gpu stays below current), so a tick of an open window
    /// is never taken as free because the GPU passed a stale current tick it was not recorded
    /// into (a submit inside the window moves its work to a later tick).
    struct FreeRecordedState {
        u64 window_begin; ///< record_window_begin (0: no window open)
        u64 current;      ///< CurrentTick() when a window is open
        u64 late_max;     ///< Ticks below it may lie in a late span (0: none can)
        u64 gpu;          ///< The known GPU tick
        /// Every tick through it, noted before or after this state, is free for good (0: none
        /// known): ticks noted later are at least the current tick read first, and through it
        /// no window or late span can lift a tick past `gpu`.
        u64 through;
    };
    [[nodiscard]] FreeRecordedState LoadFreeRecorded() const noexcept {
        FreeRecordedState state{};
        const u64 noted_from = CurrentTick();
        state.window_begin = record_window_begin.load(std::memory_order_acquire);
        state.gpu = master_semaphore->KnownGpuTick();
        if (state.window_begin != 0) {
            state.current = CurrentTick();
        }
        if (late_tick_count.load(std::memory_order_acquire) != 0) {
            state.late_max = late_max_recorded.load(std::memory_order_acquire);
        }
        if (state.late_max <= state.gpu) {
            state.late_max = 0; // completed: every tick a span holds has too
        }
        if (state.late_max == 0 && noted_from != 0) {
            state.through = (std::min)(state.gpu, noted_from - 1);
            if (state.window_begin != 0) {
                state.through = (std::min)(state.through, state.window_begin - 1);
            }
        }
        return state;
    }
    /// IsFreeRecorded(tick) as of `state`; a tick a late span may lift is looked up now.
    [[nodiscard]] bool IsFreeRecorded(const FreeRecordedState& state, u64 tick) {
        if (tick > state.gpu) {
            return false; // RecordedTick(tick) >= tick
        }
        if (state.window_begin != 0 && tick >= state.window_begin && state.current > state.gpu) {
            return false;
        }
        if (tick >= state.late_max) {
            return true;
        }
        return IsFreeRecorded(tick);
    }

    /// Registers a callback that records work right after each render pass ends.
    void RegisterOnRenderPassEnd(std::function<void()>&& func) {
        on_render_pass_end = std::move(func);
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

    /// Registers a callback that runs before every queue submission (direct memory: the guest
    /// acknowledges the leases of the work submitted).
    void RegisterBeforeSubmit(std::function<void()>&& func) {
        before_submit = std::move(func);
    }

    /// Registers a callback that runs as the outermost record window closes after a submit inside
    /// it: what was noted in the window was recorded in the current tick at the latest.
    void RegisterOnWindowLifted(std::function<void()>&& func) {
        on_window_lifted = std::move(func);
    }

    /// Records a buffer-to-buffer copy that needs transfer barriers around it. Consecutive copies
    /// with nothing else recorded between them share one pre-copy barrier, and their post-copy
    /// barrier waits for the next other command (Record) or the submit. Within such a batch a copy
    /// that touches what an earlier copy wrote, or writes what one read, gets a transfer barrier.
    /// The copies between two barriers don't conflict, so they are recorded when the next barrier
    /// is: one vkCmdCopyBuffer per src/dst pair, with contiguous regions merged.
    void RecordBatchedBufferCopy(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies);

    /// Adds a barriered buffer copy to the copies of the last copy batch instead of beginning a
    /// new batch: if nothing but guest dispatches and commands without memory access were
    /// recorded since that batch closed, and the copy conflicts neither with its copies nor
    /// with an access of those dispatches. It then runs before them. Returns whether it did.
    bool TryHoistBufferCopy(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies);

    /// EDEN_NX2_RP_KEEP_UPLOAD/CAPTURE: whether copies may still join the active pass's slot,
    /// recorded right before the pass's begin command: the begin is still in the open chunk (a
    /// dispatched one may already have been recorded by the worker).
    [[nodiscard]] bool PassSlotOpen() const noexcept {
        return pass_slot != nullptr && dispatched_chunks == pass_slot_chunk;
    }

    /// The use stamp (UseStamp) when the active pass began: a buffer use noted at it or later
    /// may be recorded after the pass's begin, every earlier one before it.
    [[nodiscard]] u64 PassSlotStamp() const noexcept {
        return pass_slot_stamp;
    }

    /// PassSlotOpen, and nothing that may write guest memory was recorded since the pass began
    /// but the slot's own copies: a copy in the slot reads what one made now would.
    [[nodiscard]] bool PassSlotWindowOpen() const noexcept {
        return PassSlotOpen() && pass_window_serial == pass_slot_window;
    }

    /// A draw that may write memory was recorded into the active pass: copies reading guest memory
    /// may no longer go to its slot (the draw's BumpPassWindow came before its RequestRenderpass,
    /// so a pass it began saw the serial already bumped).
    void ClosePassSlotWindow() noexcept {
        pass_slot_window = ~u64{0};
    }

    /// Records the copy in the active pass's slot: it runs before the pass begins (after a
    /// pre-copy barrier, with a post-copy barrier before the begin), unordered against the
    /// slot's other copies. The caller has checked that no command recorded since the begin
    /// accesses its destination or writes its source. `writes_guest`: it writes guest memory's
    /// cache copy (an upload): the pass window moves. Returns false (nothing recorded) when the
    /// slot is closed or the copy conflicts with one already in it.
    bool TryPassSlotCopy(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies,
                         bool writes_guest);

    /// Use stamp: FlushWork advances it as each draw, clear or guest dispatch starts. A buffer
    /// use (Buffer::MarkUsage) notes it; the work noting a use records it before the next.
    void AdvanceUseStamp() noexcept {
        ++use_stamp;
    }
    [[nodiscard]] u64 UseStamp() const noexcept {
        return use_stamp;
    }

    /// FlushWork's periodic DispatchWork is held back: the active pass's slot is open and the
    /// pass is younger than EDEN_NX2_RP_KEEP_HOLD use stamps.
    [[nodiscard]] bool HoldsPassSlot() const noexcept {
        namespace Perf = VideoCommon::Nx2Perf;
        return PassSlotOpen() && use_stamp - pass_slot_stamp < Perf::rp_keep_hold &&
               (Perf::AbOn(Perf::rp_keep_upload) ||
                (Perf::AbOn(Perf::rp_keep_capture) && pass_window_serial == pass_slot_window));
    }

    /// Batched copies reading `buffer` skip read tracking. Only the host may write it while a
    /// batch is open; a batched copy writing it conflicts with the whole batch.
    void SetHostWrittenCopySource(VkBuffer buffer) {
        copy_batch_ranges.SetUntrackedSource(buffer);
    }

    /// Worker thread only, inside a recorded command: the upload command buffer of the
    /// submission being recorded, allocated and begun now if it is not yet. It is only allocated
    /// on first use, so a submission without reordered uploads (most of them) is one command
    /// buffer, one Metal commit under KosmicKrisp, instead of two. Commands get no upload
    /// buffer handed to them: upload work asks for it here.
    vk::CommandBuffer EnsureUploadCmdbuf();

    /// Send work to a separate thread. Work for the main command buffer goes through Record (it
    /// ends an open copy batch first); this records as is, for upload buffer work
    /// (EnsureUploadCmdbuf) and the submit.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        ++record_seq;
        RecordCommand(command);
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        if (copy_batch_open) {
            CloseCopyBatch();
        }
        this->RecordWithUploadBuffer(std::move(c));
    }

    /// Record for commands that access no memory themselves: binds, pipeline barriers, CPU-side
    /// waits. Unlike other commands they don't end the windows of the hazard tracking.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void RecordNoAccess(T&& c) {
        if (copy_batch_open) {
            CloseCopyBatch();
        }
        RecordCommand(c);
    }

    /// Whether the recording thread submitted `tick` within 20 ms.
    [[nodiscard]] bool WaitForSubmission(u64 tick) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{20};
        while (tick >= master_semaphore->CurrentTick()) {
            if (master_semaphore->Cancelled() || std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds{100});
        }
        return true;
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits for the given GPU tick, optionally pacing frames. Threads other than the one that
    /// records (the async present thread) pass may_flush = false: flushing from there records
    /// into the current chunk while that thread does (corrupt command buffers, crashes). They
    /// wait for the recording thread to submit the tick instead, and give up after 20 ms (it may
    /// be waiting for them).
    [[nodiscard]] bool Wait(u64 tick, double target_fps = 0.0, bool may_flush = true) {
        bool reached = tick == 0;
        if (tick > 0 && (may_flush || WaitForSubmission(tick))) {
            if (tick >= master_semaphore->CurrentTick()) {
                if (master_semaphore->Cancelled()) {
                    return false;
                }
                Flush();
            }
            reached = master_semaphore->Wait(tick);
        }
        if (Settings::values.use_speed_limit.GetValue() && target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                constexpr auto spin_tail = std::chrono::milliseconds(1);
                auto sleep_time = target_time - now;
                if (sleep_time > spin_tail * 2) {
                    std::this_thread::sleep_for(sleep_time - spin_tail);
                }
                // Short naps, the end awake: a yield can come back 10 ms too late (AwakeWait).
                while ((now = std::chrono::steady_clock::now()) < target_time) {
                    if (target_time - now > Common::AwakeWait::Limit) {
                        std::this_thread::sleep_for(Common::AwakeWait::Nap);
                    } else {
                        Common::AwakeWait::Pause();
                    }
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
        return reached;
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    std::mutex submit_mutex;

private:
    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf) const override {
            command(cmdbuf);
        }

    private:
        T command;
    };

    class CommandChunk final {
    public:
        /// A chunk a command's exception interrupted destroys that command and those after it
        /// when it is deleted (ExecuteAll keeps `first` on the command it runs). A destroying
        /// delete, out of line, in place of a destructor: for the chunks' owners, which are
        /// profiled, deleting a chunk stays the one call it was.
        [[gnu::noinline]] static void operator delete(CommandChunk* chunk,
                                                      std::destroying_delete_t) noexcept;

        void ExecuteAll(vk::CommandBuffer cmdbuf);
        /// Destroys the commands without running them.
        void DiscardAll();

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        bool executing = false; ///< In ExecuteAll (stays set when a command throws)
        alignas(std::max_align_t) std::array<u8, 0x8000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        /// The framebuffer's own render pass. The active pass may be a clear/discard variant of
        /// it (other load/store ops, same compatibility); later draws on that framebuffer keep it.
        VkRenderPass framebuffer_renderpass{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool is_rescaling = false;
        bool rescaling_defined = false;
        bool needs_state_enable_refresh = false;
        u32 descriptor_buffer_chunk = 0;
        bool descriptor_buffer_bound = false;
        /// Why the pass in `framebuffer` ended (Nx2Perf same-as-previous attribution).
        VideoCommon::Nx2Perf::BreakReason last_end_reason{};
    };

    /// Byte ranges the copies of the open copy batch read and wrote, indexed by 256-byte cell.
    class CopyBatchRanges {
    public:
        void SetUntrackedSource(VkBuffer buffer) {
            untracked_src = buffer;
        }

        /// Adds the copy unless it conflicts with an earlier copy of the batch. A conflicting copy
        /// may be partly added: Reset, then Add it.
        bool ConflictsOrAdd(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies);

        /// Adds the copy without checking it.
        void Add(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies);

        void Reset();

    private:
        static constexpr u8 READ = 1;
        static constexpr u8 WRITE = 2;
        static constexpr size_t MAX_INTERVALS = 4;

        /// Bytes [first, last] of the cell, with READ or WRITE.
        struct Interval {
            u8 first;
            u8 last;
            u8 flags;
        };

        struct Cell {
            VkBuffer buffer;
            u32 index;
            u32 generation;
            u8 num_intervals;
            /// Accesses somewhere in the cell that didn't fit in `intervals`.
            u8 coarse;
            std::array<Interval, MAX_INTERVALS> intervals;
        };

        /// The cell of `index` in `buffer`, or the free slot it would take.
        Cell& Find(VkBuffer buffer, u32 index);

        /// Adds `flags` (the access) on bytes [first, last] of a live cell.
        static void MarkCell(Cell& cell, u32 first, u32 last, u8 flags);

        /// Adds the access of the range to its cells; false when the table is full.
        bool Mark(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, u8 access);

        /// Whether accessing the range with `access` conflicts with the batch.
        bool RangeConflicts(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, u8 access);

        std::vector<Cell> cells;
        VkBuffer untracked_src{};
        u32 used = 0;
        u32 generation = 1;
        /// Something the cells don't describe (a large region, a full table) is in the batch.
        bool saturated = false;
    };

    template <typename T>
    void RecordCommand(T& command) {
        if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
            VideoCommon::GpuSplit::CheckOwner("Scheduler::Record");
        }
        VideoCommon::EntryCheck::Recorded();
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        (void)chunk->Record(command);
    }

    /// A buffer byte range or a whole image a guest dispatch reads or writes.
    struct HazardAccess {
        u64 handle; ///< VkBuffer or VkImage
        u64 begin;
        u64 end;
        bool image;
        /// Census (EDEN_NX2_GPU_CENSUS): end of the provable reach (end when the size is exact),
        /// and whether the size is a guess without one.
        u64 reach_end{};
        bool unproven{};

        bool Overlaps(const HazardAccess& other) const {
            return handle == other.handle && image == other.image && begin < other.end &&
                   other.begin < end;
        }
    };

    /// Accesses split by kind: a write conflicts with any earlier access, a read only with
    /// earlier writes (there are far fewer writes than reads).
    struct HazardSet {
        std::vector<HazardAccess> reads;
        std::vector<HazardAccess> writes;

        void Add(const HazardAccess& access, bool write) {
            (write ? writes : reads).push_back(access);
        }
        void Append(const HazardSet& other) {
            reads.insert(reads.end(), other.reads.begin(), other.reads.end());
            writes.insert(writes.end(), other.writes.begin(), other.writes.end());
        }
        void Assign(const HazardSet& other) {
            reads.assign(other.reads.begin(), other.reads.end());
            writes.assign(other.writes.begin(), other.writes.end());
        }
        void clear() {
            reads.clear();
            writes.clear();
        }
        size_t size() const {
            return reads.size() + writes.size();
        }
    };

    /// The dispatches since the last pre-barrier. Accesses under different keys never overlap: most
    /// writes are guest memory's, most reads uniform slices and textures, so the two are
    /// kept apart and a full window costs less than half the comparisons.
    struct BarrierWindow {
        std::array<HazardSet, 2> sets;

        static size_t Of(const HazardAccess& access) {
            return access.handle != GuestMemoryKey;
        }
        void Append(const HazardSet& other) {
            for (const HazardAccess& read : other.reads) sets[Of(read)].Add(read, false);
            for (const HazardAccess& write : other.writes) sets[Of(write)].Add(write, true);
        }
        void Assign(const HazardSet& other) {
            for (HazardSet& set : sets) set.clear();
            Append(other);
        }
        size_t size() const {
            return sets[0].size() + sets[1].size();
        }
        bool Conflicts(const HazardSet& later) const;
    };

    struct DispatchCapture {
        HazardSet accesses;
        size_t notes = 0;
        bool active = false;
        bool unknown = false;
        /// Every descriptor of the dispatch noted its access.
        bool complete = false;
    };

    /// Census: whether the conflicts remain with the accesses cut to their provable reach.
    static VideoCommon::GpuCensus::Barrier ReachConflict(const HazardSet& later,
                                                         const HazardSet& earlier);

    /// Census: records the driver site change (census_want) unless a copy batch is open.
    void CensusMark();

    /// Whether the copy reads what one of `earlier` writes or writes what one accesses.
    static bool CopyConflicts(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies,
                              const HazardSet& earlier);

    /// A batched copy region waiting for the next barrier of its batch.
    struct BatchedCopy {
        VkBuffer src;
        VkBuffer dst;
        VkBufferCopy region;
        [[no_unique_address]] VideoCommon::EntryCheck::Asked asked{};
    };

    /// Records the deferred post-copy barrier of the open copy batch and ends the batch.
    void CloseCopyBatch();

    /// Records the copies deferred since the last barrier of the open copy batch. Returns the
    /// recorded command's copies (more may be added until the chunk is dispatched), or null.
    std::vector<BatchedCopy>* FlushBatchedCopies();

    /// Records the copies of a batch segment: one vkCmdCopyBuffer per src/dst pair.
    static void RecordBatchedCopies(vk::CommandBuffer cmdbuf, std::vector<BatchedCopy>& copies);

    /// An empty copy vector with capacity, from the ones the worker recorded.
    std::vector<BatchedCopy>* TakeCopyVector();

    /// The worker hands back a recorded copy vector.
    void ReturnCopyVector(std::vector<BatchedCopy>* copies);

    struct DeferredClear {
        const Framebuffer* framebuffer = nullptr;
        u32 color_clear_mask = 0;
        std::array<VkClearValue, 8> color_values{};
        bool depth_stencil = false;
        VkClearValue depth_stencil_value{};
        /// EDEN_NX2_COH_CENSUS: per target (8: depth and stencil) the guest operation whose
        /// clear this is, 0 when the cache zeroes a new image (CohCensus::GuestClearOp)
        std::array<u32, 9> coh_op{};
    };

    /// Begins a render pass for the given framebuffer, optionally with clear values, over the
    /// framebuffer's render area or a non-zero `area` (within it).
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count,
                             std::source_location site, VkExtent2D area = {});

    /// If a deferred clear is pending.
    void RealizeDeferredClear(VideoCommon::Nx2Perf::BreakReason reason,
                              std::source_location site = std::source_location::current());

    void WorkerThread(std::stop_token stop_token);
    /// The worker after a host graphics fault ended WorkerThread with an exception: chunks are
    /// still taken (nobody may wait for this thread for ever), their commands are not run.
    void DiscardThread(std::stop_token stop_token);

    void AllocateWorkerCommandBuffer();

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();

    void EndRenderPass(VideoCommon::Nx2Perf::BreakReason reason,
                       std::source_location site = std::source_location::current());

    /// EDEN_NX2_BREAK_SITES: a break request or deferred clear between a pass end and the next
    /// begin.
    void NoteBreakSiteBetween(const char* what, std::source_location site);

    /// Records the barrier after guest dispatches if one ran since the last.
    void FlushComputeWrites();

    void AcquireNewChunk();

    const Device& device;
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    std::unique_ptr<CommandPool> command_pool;

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;

    DeferredClear deferred_clear;
    /// EDEN_NX2_GPU_CENSUS: the last real render pass end, until the next pass begins.
    struct CensusPassEnd {
        VideoCommon::Nx2Perf::BreakReason reason{};
        u8 site{};
        bool big{};
        bool pending{};
    } census_pass_end;
    u64 pass_window_serial = 0; ///< PassWindowSerial
    void BumpPassWindowSerial() noexcept {
        ++pass_window_serial;
    }
    bool indirect_read_barrier_needed = true;
    bool hoist_indirect_read_barrier = false;
    bool renderpass_written = false;
    bool renderpass_color_written = false; ///< RenderPassColorWritten
    u32 renderpass_ds_written = 0; ///< DS_PART bits, DS_COARSE
#ifdef NX2_COH_DIAG
    bool diag_tiled_barrier = false; ///< DiagTiledBarrierSinceWrite
    u32 diag_ds_read = 0; ///< DS_PART bits sampled by draws of the active pass
    u64 diag_feedback_reads = 0, diag_read_then_written = 0;
#endif
    bool renderpass_query = false;
    bool renderpass_memory_written = false;
    u64 renderpass_serial = 0; ///< RenderPassSerial
    /// NoteWindowRead's ranges with the first and last record window (draw) that read them. The
    /// end of a pass keeps those of the draw being set up: it goes into the next pass.
    struct WindowRead {
        u64 begin;
        u64 end;
        u64 first;
        u64 last;
    };
    std::vector<WindowRead> window_reads;
    /// NoteIndexWindowRead's ranges with the draw that read them, in the order of the draws, and what they all lie in: a write that does not meet that
    /// meets none of them. The end of a pass keeps those of the draw being set up, as with window_reads.
    struct IndexRead {
        u64 begin;
        u64 end;
        u64 draw;
    };
    std::vector<IndexRead> index_reads;
    u64 index_reads_begin{~u64{0}}, index_reads_end{};
    [[nodiscard]] bool PassReadsIndices(u64 begin, u64 end, u64 draw) const;
    bool compute_writes_pending = false;
    bool skip_next_compute_flush = false;

    /// A pre-copy barrier and only batched copies were recorded since the last other command.
    bool copy_batch_open = false;
    /// Copies recorded since the last post-copy barrier.
    u32 copy_batch_copies = 0;
    CopyBatchRanges copy_batch_ranges;
    /// Copies of the open batch recorded since its last barrier, not yet in the chunk.
    std::vector<BatchedCopy> batched_copies;

    /// Bumped by every recorded command that may access memory (and by DispatchWork). A window
    /// below is valid while the sequence still has the value it was taken at.
    u64 record_seq = 1;
    DispatchCapture dispatch_capture;
    /// SetDispatchReach for the next NoteDispatchBuffer.
    u64 dispatch_reach = 0;
    bool dispatch_reach_set = false;
    bool dispatch_reach_unproven = false;
    /// EDEN_NX2_DEP_CENSUS: the window is open (recording thread), and the draw's or dispatch's
    /// descriptor capture (nx2_dep_edges.h).
    bool dep_recording = false;
    struct DepCapture {
        std::shared_ptr<VideoCommon::DepCensus::Capture> capture;
        size_t notes = 0;
        bool active = false;
        bool unknown = false;
    } dep_capture;
    /// EDEN_NX2_DEP_EDGES: the fast capture (BeginDepFast).
    struct DepFast {
        bool on = false;       ///< the edges are handed to the driver (from the first submit on)
        bool active = false;   ///< a dispatch's descriptors are being configured
        bool unknown = false;  ///< a descriptor whose memory the capture can't describe
        bool complete = false; ///< the dispatch's capture noted every descriptor
        bool pending = false;  ///< a dispatch capture waits for DepAttach
        bool draw_unknown = false; ///< the draw being configured has such a descriptor
        size_t notes = 0;
        /// The dispatch's accesses, handed to the worker
        std::vector<VideoCommon::DepCensus::Access> delta;
    } dep_fast;
    void DepFastBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, bool write);
    void DepFastImage(VkImage image, bool write, u32 level, u32 levels, u32 layer, u32 layers);
    void DepNoteBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, bool write);
    void DepNoteImage(VkImage image, bool write, u32 level, u32 levels, u32 layer, u32 layers);
    /// At a submit: opens or closes the dump window (worker commands in order).
    void DepCensusTick();
    /// The render pass about to begin: its attachments for the worker.
    void DepPassAttach(const Framebuffer& framebuffer);
    /// EDEN_NX2_COH_CENSUS: records each attachment's slot and load-op clear and the render
    /// area for the oracle, as a command before the pass's attachments. Out of line; a no-op
    /// when the variable is unset.
    [[gnu::noinline]] void CohPassMeta(const Framebuffer& framebuffer) noexcept;
    /// EDEN_NX2_COH_CENSUS: sets the two masks below for the pass RealizeDeferredClear begins.
    [[gnu::noinline]] void CohClearMasks(const DeferredClear& dc) noexcept;
    /// EDEN_NX2_COH_CENSUS: the attachments (by image index) the next pass's load ops clear,
    /// and those cleared with an all-zero colour (RealizeDeferredClear, taken by DepPassAttach).
    u32 coh_clear_mask = 0;
    u32 coh_clear_zero_mask = 0;
    /// ... and per attachment the guest operation that accepted its clear
    std::array<u32, 9> coh_clear_ops{};
    /// ... and per colour attachment the clear's value as the pass takes it (raw words)
    std::array<std::array<u32, 4>, 8> coh_clear_values{};
    /// Census: the site the next work belongs to, and the last one handed to the driver.
    u8 census_want = 0;
    u8 census_marked = 0;
    /// Accesses of the direct guest dispatches since the last dispatch pre-barrier, with only
    /// RecordNoAccess commands between them.
    BarrierWindow barrier_window;
#ifdef NX2_COH_DIAG
    bool DiagPair(bool free);
    std::vector<std::pair<HazardAccess, bool>> diag_pairs; ///< Every access since the last pre-barrier; written
    HazardSet barrier_window_64;                           ///< The window as it was with 64 accesses, replayed
    u32 diag_plants = 0;
    u32 diag_missed = 0;
#endif
    u64 barrier_window_seq = 0;
    /// record_seq right after the last copy batch closed: its copies are the slot later copies
    /// could join. slot_window holds the accesses of the direct dispatches recorded since.
    u64 slot_seq = 0;
    u32 slot_dispatches = 0;
    /// The recorded copies of that batch's last segment.
    std::vector<BatchedCopy>* slot_copies = nullptr;
    HazardSet slot_window;
    /// EDEN_NX2_RP_KEEP_UPLOAD/CAPTURE: the active pass's slot, copies its begin command records
    /// before beginning the pass (the command owns the vector; null: no slot), the chunk count
    /// (dispatched_chunks) once the begin was recorded, the use stamp and pass window serial at
    /// the begin (the window moved on by the slot's uploads), and the ranges its copies access.
    std::vector<BatchedCopy>* pass_slot = nullptr;
    u64 pass_slot_chunk = 0;
    u64 pass_slot_stamp = 0;
    u64 pass_slot_window = 0;
    CopyBatchRanges pass_slot_ranges;
    u64 use_stamp = 0;
    /// Recorded copy vectors back from the worker, for reuse.
    std::vector<std::unique_ptr<std::vector<BatchedCopy>>> copy_vector_pool;
    std::mutex copy_vector_mutex;

    /// EDEN_NX2_BREAK_SITES tables; null when off.
    struct BreakSiteStats;
    std::unique_ptr<BreakSiteStats> break_site_stats;

    std::unique_ptr<CommandChunk> chunk;
    std::function<void()> on_submit;
    std::function<void()> before_submit;
    std::function<void()> on_render_pass_end;
    std::function<void()> on_window_lifted;

    /// Start tick of the open record window, 0 when none is open (ticks start at 1).
    std::atomic<u64> record_window_begin{};
    u32 record_window_depth{};
    u64 record_window_serial{};
    bool early_submit_requested{};
    enum class Debt : u8 { None, Park, Fence };
    Debt submit_owed{}; ///< EndEpoch without a submit since (SubmitExecution clears it)
    bool told_open{};   ///< NoteTold without a submit since. The recorder only
    struct RideCounts;
    std::unique_ptr<RideCounts> ride_counts;
    bool ride_enabled{};
    std::chrono::steady_clock::time_point submit_owed_since{}; ///< ... the first such EndEpoch
    bool record_window_submitted{};
    /// Latest recording tick of the spans in late_ticks.
    std::atomic<u64> late_max_recorded{};
    /// Ticks in [begin, end) whose noted work may have been recorded as late as `recorded`.
    struct LateTicks {
        u64 begin;
        u64 end;
        u64 recorded;
    };
    std::vector<LateTicks> late_ticks;
    std::atomic<size_t> late_tick_count{};
    std::mutex late_ticks_mutex;

    State state;
    /// The last RequestDrawRenderpass's draw area and its framebuffer's area (CheckNoattDraw).
    VkExtent2D noatt_draw_area{};
    VkExtent2D noatt_full_area{};

    u32 num_renderpass_images = 0;
    std::array<VkImage, 9> renderpass_images{};
    std::array<VkImageSubresourceRange, 9> renderpass_image_ranges{};

    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    u64 dispatched_chunks = 0;              ///< Chunks DispatchWork sent (recording thread)
    std::atomic<u64> executed_chunks{0};    ///< Chunks the worker ran (in order)
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    std::condition_variable_any event_cv;
    bool worker_waiting{}; ///< The worker is waiting for work (guarded by queue_mutex)
    /// Chunks DispatchWork pushed (stored under queue_mutex),
    /// alone on its cache line: the worker's hot wait watches the line (a push ends its WFE).
    /// Equal to the worker's pop count with none queued (one worker, DispatchWork the only
    /// pusher, TryPopQueue the only pop).
    struct alignas(128) PushCount {
        std::atomic<u32> value{};
    } pushed_chunks;
    std::jthread worker_thread;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};
};

} // namespace Vulkan
