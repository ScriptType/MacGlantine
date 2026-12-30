// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The counters of nx2_perf_counters.h, one line each: X(enum name, "name in the log").
// Add a new counter at the END. A comment above a line is about that line and those that follow.
// Order matters: some code computes a counter from its neighbour (static_asserts guard that), and
// the `nx2perf frame` line prints them in this order. X_WHEN(when, ...): the frame line has it only
// with that switch on (Stats, WakeStamps, GpuHotWait, BackHotWait: FrameLineHas in nx2_gsv.h).
//
// A counter without a tag stays. The tagged ones go together with what needs them (2026-12-22):
//   [waits]        waiting times and their reasons: when the wait work (ubowait, coherence plan) ends
//   [guest reads]  when step 2b of the coherence plan (guest reads) is done
//   [gate price]   when the timing run of step 2 of that plan (the page gate) is done
//   [swarm]        when the ranked plan of the 2026-12-22 findings is done
//   [coherence]    when the new page gate has replaced the old records

#ifndef X_WHEN
#define X_WHEN(when, name, text) X(name, text)
#endif

X(RpBegin, "rp_begin") // Render passes begun (scheduler and direct helper passes)
X(RpEnd, "rp_end") // Render passes ended; equals the sum of all break ends
X(Uploads, "uploads") // Upload operations (buffer upload batches, image uploads)
X(UploadBytes, "upload_bytes")
X(Clears, "clears") // Guest clears
X(ClearsDeferred, "clears_deferred") // Clear requests folded into the next render pass's load op
X(QueryReset, "query_reset")
X(QueryResolve, "query_resolve")
X(U8DrawLut, "u8_draw_lut") // Draws bound to an 8-bit quad index LUT (never on Apple)
X(U8DrawGuest, "u8_draw_guest") // [swarm] Non-quad draws with a guest 8-bit index buffer
X(QuadPass, "quadpass") // Indexed quad to triangle conversion passes
X(Draws, "draws")
X(UploadReorder, "upload_reorder") // Buffer uploads recorded in the upload command buffer, no break
X(UploadInpass, "upload_inpass") // Buffer uploads recorded in the main command buffer, with a break
// Render passes begun on the framebuffer and area of the one just ended
X(RpSameAsPrev, "rp_same_as_prev")
X(PipelineBuilds, "pipeline_builds") // Graphics and compute pipelines created
X(DrawsSkipped, "draws_skipped") // Draws the renderer dropped (no pipeline, rejected)
// Of those: native, pipeline still compiling (skip setting)
X(UnbuiltDrawsSkipped, "unbuilt_draws_skipped")
// [swarm] Guest 8-bit index draws widened on the CPU into the upload ring
X(U8CpuWiden, "u8_cpu_widen")
// Last-vertex draws with flat fragment inputs Metal can't provoke
X(ProvokingLastDraws, "provoking_last_draws")
// Of those, indexed triangle draws rotated on the CPU to first-vertex
X(FlatCpuRotate, "flat_cpu_rotate")
// Break sites: render passes ended inside a BreakSite scope, by the innermost scope.
X(SiteTexFeedback, "site_tex_feedback") // TextureCacheRuntime::BarrierFeedbackLoop
X(SiteTexFragBarrier, "site_tex_fragbar") // [swarm] Guest fragment_barrier method
X(SiteTexLayout, "site_tex_layout") // TransitionImageLayout (unbacked/MSAA/sparse images)
// TextureCache::CopyImage (alias sync, join of aliased images)
X(SiteTexAliasCopy, "site_tex_alias_copy")
X(SiteTexJoinCopy, "site_tex_join_copy") // Overlap copies when joining images
X(SiteTexBlit, "site_tex_blit") // Guest 2D engine blits (runtime BlitImage)
X(SiteTexBlitScale, "site_tex_blit_scale") // Rescale blits
X(SiteTexDecode, "site_tex_decode") // ASTC decode, BC encode, 3D unswizzle compute passes
X(SiteRbIndirectCapture, "site_rb_indirect_capture") // Native indirect parameter snapshot copies
X(SiteRbIndirectRead, "site_rb_indirect_read") // Native indirect parameter CPU reads that must wait
X(SiteRbBufferMapped, "site_rb_buffer_mapped") // [swarm] Coherent mapped buffer readback
X(SiteRbAsyncFlush, "site_rb_async_flush") // Buffer cache async download batches
X(SiteRbBufferDownload, "site_rb_buffer_download") // Synchronous buffer downloads
X(SiteRbImageDownload, "site_rb_image_download") // [swarm] Image downloads
X(SiteRbScreen, "site_rb_screen") // Screenshots and applet captures
// Render passes begun on the framebuffer and area of the one just ended, by the end reason.
X(SamePrevTexture, "same_prev_texture")
X(SamePrevReadback, "same_prev_readback") // [swarm]
X(SamePrevQuery, "same_prev_query")
X(SamePrevUpload, "same_prev_upload")
X(SamePrevClear, "same_prev_clear")
X(SamePrevOther, "same_prev_other")
X(RpSmall, "rp_small") // Render passes begun with a render area of at most 256x256
X(QueryBegin, "query_begin") // Occlusion (samples) queries begun
X(QueryEnd, "query_end") // Occlusion (samples) queries ended
X(CondEval, "cond_eval") // Query-based render_enable evaluations on the CPU
X(CondHost, "cond_host") // render_enable handled by host conditional rendering
X(CondDropped, "cond_dropped") // Draws dropped by a false render_enable
X(RpWithQuery, "rp_with_query") // Render passes ended that had an occlusion query begun inside them
X(Submits, "submits") // vkQueueSubmit calls (on the Vulkan worker thread)
X(SubmitUs, "submit_us") // Microseconds spent in them
X(Flushes, "flushes") // Scheduler::Flush calls (submit without waiting)
X(ToldSent, "told_sent") // ... of those, behind a completion that was told early (EDEN_NX2_SEND_TOLD)
X(Finishes, "finishes") // Scheduler::Finish calls (submit, then wait for the GPU)
X(FinishUs, "finish_us") // Microseconds spent in Scheduler::Finish
X(SemWaits, "sem_waits") // [waits] MasterSemaphore::Wait calls that blocked on the GPU (any thread)
X(SemWaitUs, "sem_wait_us") // Microseconds blocked in them
X(FencesReal, "fences_real") // [guest reads] Fences backed by a host GPU tick (SignalFence)
// [guest reads] Fences released without the host GPU: skipped (callback inline) or stubbed
X(FencesStubbed, "fences_stubbed")
X(FenceWaitUs, "fence_wait_us") // Microseconds the fencing thread blocked on a fence's GPU tick
// [swarm] nx2:syncpt slot requests not yet reached when made
X(SyncptSlotWaits, "syncpt_slot_waits")
// Microseconds from such a request to the completion that signals it
X(SyncptSlotWaitUs, "syncpt_slot_wait_us")
// Buffer readbacks by site (ReadbackSite) and how the producing GPU work was met: already finished
// (no wait, no submit), in a submitted command buffer (wait for its tick), or in the current one
// (barrier, submit and wait).
X(RbIndirectFree, "rb_indirect_free")
X(RbIndirectWait, "rb_indirect_wait")
X(RbIndirectFlush, "rb_indirect_flush")
X(RbDmaFree, "rb_dma_free")
X(RbDmaWait, "rb_dma_wait")
X(RbDmaFlush, "rb_dma_flush")
X(RbInvalidateFree, "rb_invalidate_free")
X(RbInvalidateWait, "rb_invalidate_wait")
X(RbInvalidateFlush, "rb_invalidate_flush")
X(RbOtherFree, "rb_other_free")
X(RbOtherWait, "rb_other_wait")
X(RbOtherFlush, "rb_other_flush")
X(RbWaitUs, "rb_wait_us") // Microseconds in readback waits for a submitted tick
X(RbFlushUs, "rb_flush_us") // Microseconds in readback submits and waits for the current tick
X(RbWaitLag, "rb_wait_lag") // Sum over the waits of the current tick minus the producer's tick
// 4 KiB pages added to a readback by the prefetch window (finished work)
X(RbPrefetchPages, "rb_prefetch_pages")
// Window pages left out: their GPU work had not finished
X(RbPrefetchSkipped, "rb_prefetch_skipped")
// 64-byte chunks a readback left alone: CPU writes collected, not applied
X(RbMaskedChunks, "rb_masked_chunks")
// Readback pages written without the page lock (EDEN_NX2_HV_OWNERSHIP_CHECK only)
X(RbMaskBusy, "rb_mask_busy")
// [waits] Submits between noting a draw's/copy's buffer accesses and recording it
X(RecordWindowSubmits, "record_window_submits")
// [waits] Submits (no wait) right after recording a GPU write a CPU readback waited for
X(EarlySubmits, "early_submits")
// [waits] GPU writes marked over such a range (each requests one; requests coalesce)
X(EarlySubmitHits, "early_submit_hits")
// [waits] Requests left to the next submit: a Z-pass sample epoch was open
X(EarlySubmitDeferred, "early_submit_deferred")
// Hypervisor read faults on GPU-cached pages (reactive flushing) tried as ownership transfers.
X(HvReadXfer, "hv_read_xfer") // Transferred: the page is readable, no flush through the GPU thread
// [guest reads] Not tried: a transfer of the page failed lately
X(HvReadXferBackoff, "hv_read_xfer_backoff")
X(HvReadXferBusy, "hv_read_xfer_busy") // [guest reads] Refused: the page's CPU write lock was held
// [guest reads] Refused: not one device alias (or no guest backing)
X(HvReadXferAlias, "hv_read_xfer_alias")
// [guest reads] Refused by the caches: unfinished or pending GPU work, locks, writers
X(HvReadXferCache, "hv_read_xfer_cache")
// [guest reads] Transferred, but another cache keeps the page protected
X(HvReadXferStillCached, "hv_read_xfer_still_cached")
// Read transfers the caches refused, by reason (as the hv_store_ref_* below). A refused page is not
// tried again for a while: its read exits in that time count under the refusal's reason too.
X(HvReadRefMark, "hv_read_ref_mark") // [guest reads] A GPU-modified mark's work has not completed
X(HvReadSlow, "hv_read_slow") // Read faults served by the flush through the GPU thread
X(HvReadSlowUs, "hv_read_slow_us") // [guest reads] us spent in that flush
// [guest reads] Of those, of a page another vCPU was flushing at the same time
X(HvReadSlowDupPage, "hv_read_slow_dup_page")
// Busy read refusals (hv_read_xfer_busy) that waited for the page's CPU write lock instead of
// taking the flush.
X(HvReadBusyWait, "hv_read_busy_wait") // [guest reads] Waits for the page lock
X(HvReadBusyWaitUs, "hv_read_busy_wait_us") // [guest reads] us spent in them
// [guest reads] Of those, the lock stayed held for the whole wait
X(HvReadBusyTimeout, "hv_read_busy_timeout")
// [guest reads] Of those, the page was readable after it (another core transferred it)
X(HvReadBusyReadable, "hv_read_busy_readable")
// [guest reads] Of those, the transfer tried again made the page readable
X(HvReadBusyRetryXfer, "hv_read_busy_retry_xfer")
// [guest reads] Of those, the transfer tried again was refused
X(HvReadBusyRetryRefused, "hv_read_busy_retry_refused")
// [guest reads] Of those, not tried again: the page was in backoff after the wait
X(HvReadBusyBackoff, "hv_read_busy_backoff")
// Hypervisor store faults on GPU-cached pages (precise stores), by how the ownership transfer went.
// A refused page is not tried again for a while: its exits in that time count under the refusal's
// reason too (and under hv_store_backoff).
X(HvStoreXfer, "hv_store_xfer") // Transferred and retried natively
// [swarm] Transferred, but another cache keeps the page protected
X(HvStoreXferStillCached, "hv_store_xfer_still_cached")
// [swarm] Precise stores not tried: a transfer of the page failed lately
X(HvStoreBackoff, "hv_store_backoff")
// [swarm] Refused: not one device alias (or no guest backing)
X(HvStoreRefAlias, "hv_store_ref_alias")
// [gate price] Refused: GPU-modified images or unsynced query results
X(HvStoreRefTexQuery, "hv_store_ref_tex_query")
// [swarm] Refused: no buffer of the cache holds the page
X(HvStoreRefUnregistered, "hv_store_ref_unregistered")
// [gate price] Refused: a GPU-modified mark's work has not completed
X(HvStoreRefMark, "hv_store_ref_mark")
// [gate price] Refused: a pending transfer writes the range
X(HvStoreRefPending, "hv_store_ref_pending")
// [waits] ns spent retrying the cache locks (refused or not)
X(HvStoreLockSpinNs, "hv_store_lock_spin_ns")
X(CopyCmds, "copy_cmds") // vkCmdCopyBuffer calls recording batched copies (one per src/dst pair)
// Guest Z-pass pixel count (occlusion) counter. An epoch runs from the first draw or clear with the
// counter enabled to the next guest counter reset.
X(OcclEpochs, "occl_epochs_started") // Epochs started
X(OcclReports, "occl_reports") // Guest ZPassPixelCount64 reports (semaphore/report writes)
X(OcclHostReads, "occl_host_reads") // Blocking vkGetQueryPoolResults reads of report values
// MME DMA reads over reports whose values their fences have not written yet: waited for those
// fences (QUERY_READ_WAIT=0: counted)
X(OcclReadWaits, "occl_read_waits")
X(OcclReadWaitUs, "occl_read_wait_us") // Time those reads waited: the sum of the three below
// [waits] (MME DMA reads over reports recorded since the last fence (they wait only for the older
// reports to the slot)) ... until the host GPU reached the fence's tick
X(OcclWaitGpuUs, "occl_wait_gpu_us")
// [waits] (MME DMA reads over reports recorded since the last fence (they wait only for the older
// reports to the slot)) ... then until the fencing thread released the fence
X(OcclWaitPubUs, "occl_wait_pub_us")
// [waits] (MME DMA reads over reports recorded since the last fence (they wait only for the older
// reports to the slot)) ... then until the reading thread resumed
X(OcclWaitWakeUs, "occl_wait_wake_us")
// Occlusion carry (vk_query_cache.cpp SamplesStreamer::CloseCounter)
// (Submits / epoch ends with samples since the guest's reset) ... that paused a running query
// instead of resetting it
X(OcclCarries, "occl_carries")
// EDEN_NX2_OCCL_CHECK (diagnostic): reports against the sum of every slot since the reset
X(OcclCheckReports, "occl_check_reports") // Reports checked
// Query render_enable compares the CPU made over report values still to land (it waited for them;
// the host GPU couldn't compare)
X(CondCpuFallback, "cond_cpu_fallback")
X(CondCpuWaitUs, "cond_cpu_wait_us") // Time those compares waited (and flushed)
// Buffer upload copies recorded in the main command buffer (with a break), by UploadSite.
X(InpassUboGfx, "inpass_ubo_gfx")
X(InpassUboCompute, "inpass_ubo_compute")
X(InpassSsboRo, "inpass_ssbo_ro")
X(InpassSsboRw, "inpass_ssbo_rw")
X(InpassTexBuf, "inpass_texbuf")
X(InpassVertex, "inpass_vertex")
X(InpassIndex, "inpass_index")
X(InpassInline, "inpass_inline")
X(InpassIndirect, "inpass_indirect")
X(InpassIndirectCopy, "inpass_indirect_copy")
X(InpassDma, "inpass_dma")
X(InpassMultiRange, "inpass_multirange")
X(InpassOverlapJoin, "inpass_overlap_join")
X(InpassCachedWrite, "inpass_cached_write")
X(InpassOther, "inpass_other")
// The same for the ones recorded in the upload command buffer (no break).
X(ReorderUboGfx, "reorder_ubo_gfx")
X(ReorderUboCompute, "reorder_ubo_compute")
X(ReorderSsboRo, "reorder_ssbo_ro")
X(ReorderSsboRw, "reorder_ssbo_rw")
X(ReorderTexBuf, "reorder_texbuf")
X(ReorderVertex, "reorder_vertex")
X(ReorderIndex, "reorder_index")
X(ReorderInline, "reorder_inline")
X(ReorderIndirect, "reorder_indirect")
X(ReorderIndirectCopy, "reorder_indirect_copy")
X(ReorderDma, "reorder_dma")
X(ReorderMultiRange, "reorder_multirange")
X(ReorderOverlapJoin, "reorder_overlap_join")
X(ReorderCachedWrite, "reorder_cached_write")
X(ReorderOther, "reorder_other")
// Buffer upload copies by bytes copied: <=256, <=1K, <=4K, <=16K, <=64K, more.
X(UpLe256, "up_le256")
X(UpLe1K, "up_le1k")
X(UpLe4K, "up_le4k")
X(UpLe16K, "up_le16k")
X(UpLe64K, "up_le64k")
X(UpGt64K, "up_gt64k")
X(UploadTex, "upload_tex") // Image uploads (also counted in Uploads)
X(UploadTexBytes, "upload_tex_bytes")
// Buffer uploads the CPU wrote straight into the mapped cache buffer
X(UploadDirect, "upload_direct")
X(UploadDirectBytes, "upload_direct_bytes") // [swarm]
X(ClearDirect, "clear_direct") // [swarm] New buffers cleared by the CPU instead of a GPU fill
X(UploadShadow, "upload_shadow") // Read-only bindings bound as a guest snapshot in the upload ring
X(DirectRejectInUse, "direct_reject_in_use") // A recorded or in-flight GPU command uses the range
// A recorded transfer still writes the range
X(DirectRejectPendingTransfer, "direct_reject_pending_transfer")
// The cache buffer is not host-mapped and coherent
X(DirectRejectNotMapped, "direct_reject_not_mapped")
// Dirty in-use read-only binding above the shadow cap
X(ShadowRejectTooBig, "shadow_reject_too_big")
// Dirty in-use binding with GPU-written bytes
X(ShadowRejectWritten, "shadow_reject_written") // Dirty in-use binding the shader writes
// Dirty in-use binding with a queued GPU data write (query values)
X(ShadowRejectGpuPending, "shadow_reject_gpu_pending")
// In-use binding with CPU-clean pages (cached bytes may be newer)
X(ShadowRejectPartialDirty, "shadow_reject_partial_dirty")
X(MeshDraws, "mesh_draws") // Task/mesh draws recorded (vkCmdDrawMeshTasksEXT)
// Barriers after guest dispatches, before the next other GPU work
X(ComputePostBarriers, "compute_post_barriers")
X(WfiBarriers, "wfi_barriers") // Guest wait-for-idles recorded as a memory barrier
// Native 3D macro calls (GPU thread; added every 256 calls, so per frame they come in steps).
X(MacroJitCalls, "macro_jit_calls") // [swarm] Calls run by the AArch64 macro JIT
X(MacroJitWrites, "macro_jit_writes") // [swarm] Method writes they made
// Draw preparation (graphics Configure), only with EDEN_NX2_DRAWPREP_STATS=1: see DrawPrepStats.
// [swarm] Texture handles visited (FillImageViews elements, each pass)
X(DpTexViews, "dp_tex_views")
X(DpSamplers, "dp_samplers") // [swarm] GetSamplerId calls
// [swarm] Of those, TSC changed since its last read (or first read)
X(DpSamplerNew, "dp_sampler_new")
// Guest dispatch hazards (vk_scheduler.h PrepareGuestDispatch): why each direct dispatch keeps or
// could drop its pre-barrier, and whether a copy batch could take copies past dispatches.
X(HzDispatches, "hz_dispatches") // [swarm] Guest dispatches recorded (direct and indirect)
#ifdef NX2_COH_DIAG
X(HzChecked, "hz_checked")   // Direct dispatches whose pair decision was made twice (Scheduler::DiagPair)
X(HzWindowFull64, "hz_window_full64")             // ... where a window of 64 accesses, replayed beside, is full
X(HzWindowNewlyFree, "hz_window_newly_free")       // ... without a barrier the window of 64 would have cost
X(HzWindowNewlyOrdered, "hz_window_newly_ordered") // ... with a barrier the window of 64 would not have cost
X(HzMissed, "hz_missed")     // ... without a barrier although an access overlaps: must be 0
#endif
// vkCmdPipelineBarrier(2) commands recorded (vk::CommandBuffer::PipelineBarrier), by content (image
// barriers, else buffer barriers, else global memory barriers, else execution only) and by
// destination stage (a barrier can count in several).
X(Barriers, "barriers")
// [swarm] Destination includes the compute shader stage
X(BarriersDstCompute, "barriers_dst_compute")
// Direct guest memory (direct storage buffers, on with the hypervisor; Vulkan::DirectMemory).
// [waits] Legacy binding: no external memory host support or backing
X(DirectFallbackUnavailable, "direct_fallback_unavailable")
// [waits] Legacy binding: a page without memory
X(DirectFallbackUnmapped, "direct_fallback_unmapped")
// [waits] Legacy binding: not one host range
X(DirectFallbackNonContiguous, "direct_fallback_noncontiguous")
// [waits] Legacy binding: host range outside the DRAM backing
X(DirectFallbackOutsideBacking, "direct_fallback_outside_backing")
X(DirectFallbackTooLarge, "direct_fallback_too_large") // [waits] Legacy binding: over maxBufferSize
// [waits] Legacy binding: the window import failed
X(DirectFallbackImport, "direct_fallback_import")
// [waits] Legacy binding: live window cap, nothing to retire
X(DirectFallbackCap, "direct_fallback_cap")
// [waits] Legacy binding: a page another process owns (no lease)
X(DirectFallbackUnleasable, "direct_fallback_unleasable")
// [waits] Legacy binding: a multi-range (sparse/gather) binding
X(DirectFallbackMultiRange, "direct_fallback_multirange")
X(DirectFallbackDemoted, "direct_fallback_demoted") // Legacy binding: over demoted (class S) pages
// [waits] Legacy binding: written, with EDEN_NX2_DIRECT_RO_ONLY=1
X(DirectFallbackRoOnly, "direct_fallback_ro_only")
// [waits] Direct bindings sent legacy: a legacy alias in the draw
X(DirectFallbackAlias, "direct_fallback_alias")
// [waits] Uniform buffers bound as a window slice (D2)
X(DirectUniformBindings, "direct_uniform_bindings")
// [waits] GPU-thread reads of guest memory that waited for GPU writes
X(DirectPendingWaits, "pending_waits")
// [waits] Of those, the writes were still being recorded: submitted first
X(DirectPendingFlushes, "pending_flushes")
X(DirectPendingWaitUs, "pending_wait_us") // Microseconds those waits took
// [waits] Split front thread reads near pending GPU writes (not waited)
X(DirectFrontReads, "direct_front_reads")
// [waits] Of the pending waits, DMA pusher command reads
X(DirectPendingWaitsPusher, "pending_waits_pusher")
X(DirectPendingWaitUsPusher, "pending_wait_us_pusher") // [waits] Their microseconds
X(DirectPointerWaits, "pointer_waits") // [waits] Of the pending waits, storage buffer pointer words
// Native bindings cut where their host pages stop being consecutive
X(DirectClampHost, "direct_clamp_host")
// GPU-modified images under a written direct binding (kept)
X(DirectTexConflict, "direct_tex_conflict")
X(DirectLeaseRevokes, "revokes") // Acknowledged revocations (every vCPU flushed its TLB)
X(DirectProtects, "protects") // Owned ranges protected or tightened (demand ownership)
X(DirectUnprotects, "unprotects") // Owned ranges unprotected or loosened at completion
// [waits] Microseconds they waited for the GPU. Also needed until "write sizes" (lane extent1) has
// measured its steps 2 and 3
X(DirectGWaitUs, "g_wait_us")
// [waits] Guest writes into GPU-read direct pages (demote to class S)
X(DirectRWriteFaults, "r_write_faults")
X(DirectRWriteWaitUs, "r_write_wait_us") // [waits] Microseconds they waited for the GPU
X(DirectDemotes, "demotes") // Ranges demoted to class S
// [swarm] GPU-thread CPU writes into owned pages that waited
X(DirectOwnedWriteWaits, "owned_write_waits")
// Deferred storage buffer pointers (D2 stage 1).
X(PointerWaitOff, "ptr_wait_off") // [waits] Pointer word waits: deferral off
// [waits] Pointer word waits: a pointer read through a table
X(PointerWaitIndirect, "ptr_wait_indirect")
// [waits] Pointer word waits: the shader has no host bases (push constants)
X(PointerWaitNoBases, "ptr_wait_nobases")
X(PointerWaitOther, "ptr_wait_other") // [waits] Pointer word waits: other (alias checks)
// [waits] Deferred bindings that can't go direct: waited, made again
X(PointerWaitLegacy, "ptr_wait_legacy")
// [waits] Deferred bindings sent legacy after all: waited, made again
X(PointerWaitLate, "ptr_wait_late")
// [waits] Pointer words that moved under a deferred binding: waited since
X(PointerWaitMoved, "ptr_wait_moved")
// [waits] Graphics uniform buffers over pending writes (they wait)
X(UboPendingGraphics, "ubo_pending_gfx")
// D2: vertex and index buffers over direct pages bound as window slices.
X(DirectVertexBindings, "direct_vertex_bindings") // [swarm] Vertex buffers bound as a window slice
// D2: query/report results and semaphore releases into direct pages on the GPU timeline.
// [waits] Query values copied on the GPU into windows (no cache buffer)
X(DirectQueryCopies, "direct_query_copies")
// [waits] Fencing-thread report/semaphore writes into direct pages, reserved
X(DirectHostWrites, "direct_host_writes")
X(DirectHostUnlocked, "direct_host_unlocked") // claimed the physical page without the host lock
X(DirectHostNoLanding, "direct_host_no_landing")
X(DoneLooks, "done_looks")
X(DoneLooksFreed, "done_looks_freed")
X(DoneLooksClosed, "done_looks_closed")
X(DoneLooksClosedFreed, "done_looks_closed_freed")
X(DoneLookNs, "done_look_ns")
X(DoneJoined, "done_joined")
X(DoneOwnFence, "done_own_fence")
X(DoneOwnReal, "done_own_real")
X(DirectHostSplit, "direct_host_split")
X(DirectHostActive, "direct_host_active")
X(DirectHostRetry, "direct_host_retry")
X(DirectHostOtherReport, "direct_host_other_report")
X(DirectHostArmed, "direct_host_armed")
X(DirectArmMetReport, "direct_arm_met_report") // once per admission, not once per rollback
// ... GPU work owned the bytes: written anyway (CRITICAL)
X(DirectHostWritesUnguarded, "direct_host_writes_unguarded")
// SDR: why pages become class S, and whether the ownership that sent them there was real.
X(DemoteRFault, "demote_r_fault") // [waits] Ranges demoted: guest write fault into class R
// [waits] Class R write faults (guest or kernel/HLE) with a read in flight
X(RFaultReadPending, "r_fault_read_pending")
X(RFaultReadDone, "r_fault_read_done") // ... with every read done (the releaser had not run yet)
X(RFaultGuessWaitUs, "r_fault_guess_wait_us") // [waits] Microseconds the guessed-only ones waited
// SDR runtime-weighted gate: read-only storage bindings sent legacy over class S pages
// (direct_fallback_demoted), by Shader::ReadBoundClass of their shader's reach (in that order:
// static, bound, loop, wide, data, float, fallback, other), and their KiB.
X(SGateHitsStatic, "s_gate_static") // [swarm]
X(SGateHitsBound, "s_gate_bound") // [swarm]
X(SGateHitsLoop, "s_gate_loop") // [swarm]
X(SGateHitsWide, "s_gate_wide") // [swarm]
X(SGateHitsData, "s_gate_data") // [swarm]
X(SGateHitsFloat, "s_gate_float") // [swarm]
X(SGateHitsFallback, "s_gate_fallback") // [swarm]
X(SGateHitsOther, "s_gate_other") // [swarm]
X(SGateKibStatic, "s_gate_kib_static") // [swarm]
X(SGateKibBound, "s_gate_kib_bound") // [swarm]
X(SGateKibLoop, "s_gate_kib_loop") // [swarm]
X(SGateKibWide, "s_gate_kib_wide") // [swarm]
X(SGateKibData, "s_gate_kib_data") // [swarm]
X(SGateKibFloat, "s_gate_kib_float") // [swarm]
X(SGateKibFallback, "s_gate_kib_fallback") // [swarm]
X(SGateKibOther, "s_gate_kib_other") // [swarm]
// The api path: guest TLB revocation through hv_vcpu_invalidate_tlb (Hv::Vm).
X(HvTlbiCalls, "hv_tlbi_calls") // [gate price] hv_vcpu_invalidate_tlb calls that succeeded
X(HvTlbiNs, "hv_tlbi_ns") // [gate price] ns in hv_vcpu_invalidate_tlb
X(HvGuestNs, "hv_guest_ns") // EDEN_NX2_HYPERVISOR_STATS: ns inside hv_vcpu_run, all vCPUs
X(HvExitNs, "hv_exit_ns") // ... ns from a run's exit to the next run in the same RunThread
// [swarm] KiB of class S pages a legacy sync uploaded (CPU-written), per sync
X(SDirtyKib, "s_dirty_kib")
// [swarm] KiB of class S pages a legacy sync found clean (summed per sync)
X(WouldPromoteKib, "would_promote_kib")
// Direct uses refused: their lease missed (NoteGpuAccess false; also EDEN_NX2_DIRECT_TEST=nolease),
// the range demoted
X(DirectRefusedLease, "direct_refused_lease")
// Commit 4: backing lifetime (DirectMemory::BackingChanged, KMemoryManager holds).
// [waits] New mappings that waited for in-flight GPU work over their backing
X(RetireWaits, "retire_waits")
X(RetireWaitUs, "retire_wait_us") // [waits] ... microseconds waited
// D3.2: GPU writes into cache copies (data guest memory gets only by a download), by site; step 7
// (deleting the download half) needs them all 0 from boot.
// Written storage bindings bound as cache copies
X(LegacyGpuWriteStorage, "legacy_gpu_write_storage")
// ... multi-range storage segments
X(LegacyGpuWriteMultiRange, "legacy_gpu_write_multi_range")
// [guest reads] Written texel/image buffers (graphics and compute)
X(LegacyGpuWriteTexel, "legacy_gpu_write_texel")
X(LegacyGpuWriteTfb, "legacy_gpu_write_tfb") // Transform feedback buffers
// ObtainBuffer users marking writes (image/buffer DMA, others)
X(LegacyGpuWriteObtain, "legacy_gpu_write_obtain")
// [guest reads] DMA buffer copies carrying cache-only GPU data
X(LegacyGpuWriteDma, "legacy_gpu_write_dma")
X(LegacyGpuWriteQuery, "legacy_gpu_write_query") // Query values copied into cache buffers
X(LegacyGpuWriteBytes, "legacy_gpu_write_bytes") // Bytes of all of them
// [waits] (Conversions to direct refused: a texture readback is queued) ... of them in
// TryDirectStorage (bindings sent legacy)
// D3.3 S0: CPU-hot pages and lease origins
X(LeaseRKibStorage, "lease_r_kib_storage") // [waits]
X(LeaseRKibUniform, "lease_r_kib_uniform") // [waits]
X(LeaseRKibGeometry, "lease_r_kib_geometry") // [waits]
X(LeaseRKibUniformPatch, "lease_r_kib_uniform_patch") // [waits]
X(LeaseRKibObtainRead, "lease_r_kib_obtain_read") // [waits]
X(LeaseRKibGuestWrite, "lease_r_kib_guest_write") // [waits]
X(LeaseRKibDmaSource, "lease_r_kib_dma_source") // [waits]
X(LeaseRKibDmaDest, "lease_r_kib_dma_dest") // [waits]
X(LeaseRKibQuery, "lease_r_kib_query") // [waits]
X(LeaseRKibSnapshot, "lease_r_kib_snapshot") // [waits]
X(LeaseGKibStorage, "lease_g_kib_storage") // [waits]
X(LeaseGKibUniform, "lease_g_kib_uniform") // [waits]
X(LeaseGKibGeometry, "lease_g_kib_geometry") // [waits]
X(LeaseGKibUniformPatch, "lease_g_kib_uniform_patch") // [waits]
X(LeaseGKibObtainRead, "lease_g_kib_obtain_read") // [waits]
X(LeaseGKibGuestWrite, "lease_g_kib_guest_write") // [waits]
X(LeaseGKibDmaSource, "lease_g_kib_dma_source") // [waits]
X(LeaseGKibDmaDest, "lease_g_kib_dma_dest") // [waits]
X(LeaseGKibQuery, "lease_g_kib_query") // [waits]
X(LeaseGKibSnapshot, "lease_g_kib_snapshot") // [waits]
// [swarm] Writers over class S with a guessed (native) size
X(SGateWrittenNative, "s_gate_written_native")
X(SGateWrittenExact, "s_gate_written_exact") // ... with an exact size
X(SGateWrittenRangeKib, "s_gate_written_range_kib") // ... KiB of their ranges
// ... KiB they can write (written_size, else the range)
X(SGateWrittenBytesKib, "s_gate_written_bytes_kib")
// Census (D3.3 demote sources): the first demote source of each 2 MiB granule, by source, and those
// after the first 600 frames (Nx2Direct::DemoteSource order)
X(FirstDemoteRoSync, "first_demote_ro_sync")
X(FirstDemoteWriterSync, "first_demote_writer_sync")
X(FirstDemoteLegacyWrite, "first_demote_legacy_write")
X(FirstDemoteAlias, "first_demote_alias")
X(FirstDemoteMarkWritten, "first_demote_mark_written")
X(FirstDemoteRFault, "first_demote_r_fault")
X(FirstDemoteHostR, "first_demote_host_r")
X(FirstDemoteLease, "first_demote_lease")
X(FirstDemoteR1, "first_demote_r1")
X(FirstDemoteLateRoSync, "first_demote_late_ro_sync")
X(FirstDemoteLateWriterSync, "first_demote_late_writer_sync")
X(FirstDemoteLateLegacyWrite, "first_demote_late_legacy_write")
X(FirstDemoteLateAlias, "first_demote_late_alias")
X(FirstDemoteLateMarkWritten, "first_demote_late_mark_written")
X(FirstDemoteLateRFault, "first_demote_late_r_fault")
X(FirstDemoteLateHostR, "first_demote_late_host_r")
X(FirstDemoteLateLease, "first_demote_late_lease")
X(FirstDemoteLateR1, "first_demote_late_r1")
// GPU thread split queue (gpu_split.h): the front waiting for the back
X(SplitDrainNs, "split_drain_ns") // [waits] Their nanoseconds
X(SplitLagWaits, "split_lag_waits") // [waits] Entries that waited for the lag cap
// [swarm] Nanoseconds the front waited for the lag cap or ring space
X(SplitSpaceNs, "split_space_ns")
// Draw prep (draw_prep.h)
X(PrepPackets, "prep_packets") // Packets sent
X(PrepBytes, "prep_bytes") // Their ring bytes
X(PrepStoreRecords, "prep_store_records") // Of them, guest memory stores kept for forwarding
X(PrepWildcardPackets, "prep_wildcard_packets") // Packets that may write anything
// Synchronous calls for native indirect draws and dimensions
X(PrepNativeBackcalls, "prep_native_backcalls")
X(PrepApplyNs, "prep_apply_ns") // [swarm] Nanoseconds the back spent applying packets
X(PrepBackcalls, "prep_backcalls") // Synchronous calls (all)
X(PrepWildcardHazards, "prep_wildcard_hazards") // Of the hazards, only over a wildcard packet
X(PrepForwardedReads, "prep_forwarded_reads") // Front reads over queued stores only (forwarded)
X(PrepFrontReads, "prep_front_reads") // [swarm] Front reads checked
X(PrepFrontBusyNs, "prep_front_busy_ns") // Worker: front time in command lists minus its waits
X(PrepBackBusyNs, "prep_back_busy_ns") // Worker: back time running entries (per batch)
// Worker: front waits (drains, calls, ring space, GPU writes)
X(PrepFrontWaitNs, "prep_front_wait_ns")
X(PrepBackIdleNs, "prep_back_idle_ns") // Worker: back time between batches
X(PrepDrainGpfifo, "prep_drain_gpfifo") // Worker: front drains by reason: GPFIFO entry reads
X(PrepDrainSem, "prep_drain_sem") // ... semaphore reads
X(PrepDrainMme, "prep_drain_mme") // ... MME DMA reads
X(PrepDrainQmd, "prep_drain_qmd") // ... QMDs and launch descriptors
X(PrepDrainBackcall, "prep_drain_backcall") // ... synchronous calls
X(PrepDrainOther, "prep_drain_other") // ... anything else (storage pointers, ledger room)
// [waits] Worker: front reads that waited for pending direct GPU writes
X(PrepFrontGpuWaits, "prep_front_gpu_waits")
X(PrepFrontGpuWaitUs, "prep_front_gpu_wait_us") // [waits] ... microseconds
// [waits] Worker: front wait for synchronous calls (all)
X(PrepBackcallWaitNs, "prep_backcall_wait_ns")
// [waits] ... for the native indirect ones (urgent reads included)
X(PrepNativeWaitNs, "prep_native_wait_ns")
X(PrepUrgentCalls, "prep_urgent_calls") // Worker: calls the back ran between two packets, unqueued
X(PrepUrgentWaitNs, "prep_urgent_wait_ns") // [waits] ... front wait for them
// [swarm] Worker: buffer flush queries answered on the front (no GPU write)
X(PrepFrontFlushSkips, "prep_front_flush_skips")
// [waits] Urgent calls by type: native indirect parameter reads
X(PrepUrgentNativeRead, "prep_urgent_native_read")
// [waits] ... fence releases (semaphore acquires)
X(PrepUrgentReleaseFences, "prep_urgent_release_fences")
// [waits] ... report write waits (MME DMA reads over queries)
X(PrepUrgentQueryWait, "prep_urgent_query_wait")
X(PrepUrgentFlush, "prep_urgent_flush") // [waits] ... buffer cache flushes
X(PrepUrgentMustFlush, "prep_urgent_must_flush") // [waits] ... buffer cache flush queries
X(PrepUrgentSemRelease, "prep_urgent_sem_release") // [waits] ... pending semaphore release lookups
// [waits] Synchronous calls by type: native indirect preflights
X(PrepBackcallNativeCan, "prep_backcall_native_can")
// [waits] ... native indirect captures (dimensions copies too)
X(PrepBackcallNativeCapture, "prep_backcall_native_capture")
// [waits] ... cache flushes and flush queries the back must order
X(PrepBackcallFlush, "prep_backcall_flush")
X(PrepBackcallOther, "prep_backcall_other") // [waits] ... anything else
// [swarm] Native indirect captures sent as packets (front tokens)
X(PrepNativeTokens, "prep_native_tokens")
// Worker: front wait time by type (sampled as the waits' counts).
X(PrepDrainGpfifoNs, "prep_drain_gpfifo_ns") // Drains: GPFIFO entry reads
X(PrepDrainSemNs, "prep_drain_sem_ns") // [waits] ... semaphore reads
X(PrepDrainMmeNs, "prep_drain_mme_ns") // [waits] ... MME DMA reads
X(PrepDrainQmdNs, "prep_drain_qmd_ns") // [waits] ... QMDs and launch descriptors
X(PrepDrainBackcallNs, "prep_drain_backcall_ns") // [waits] ... synchronous calls
X(PrepDrainOtherNs, "prep_drain_other_ns") // [waits] ... anything else
X(PrepDrainWildcardNs, "prep_drain_wildcard_ns") // Drains to a wildcard packet (any read type)
// [waits] Urgent calls: native indirect parameter reads
X(PrepUrgentNativeReadNs, "prep_urgent_native_read_ns")
// [waits] ... fence releases
X(PrepUrgentReleaseFencesNs, "prep_urgent_release_fences_ns")
X(PrepUrgentQueryWaitNs, "prep_urgent_query_wait_ns") // [waits] ... report write waits
X(PrepUrgentFlushNs, "prep_urgent_flush_ns") // [waits] ... buffer cache flushes
X(PrepUrgentMustFlushNs, "prep_urgent_must_flush_ns") // [waits] ... buffer cache flush queries
// [waits] ... pending semaphore release lookups
X(PrepUrgentSemReleaseNs, "prep_urgent_sem_release_ns")
// [waits] Synchronous calls: native indirect preflights
X(PrepBackcallNativeCanNs, "prep_backcall_native_can_ns")
// [waits] ... native indirect captures
X(PrepBackcallNativeCaptureNs, "prep_backcall_native_capture_ns")
X(PrepBackcallFlushNs, "prep_backcall_flush_ns") // [waits] ... cache flushes and flush queries
X(PrepBackcallOtherNs, "prep_backcall_other_ns") // [waits] ... anything else
// [waits] Synchronous calls by type: AccelerateConditionalRendering
X(PrepBackcallCondRender, "prep_backcall_cond_render")
// [waits] ... TakeDirectUseSinceFence (fence manager)
X(PrepBackcallDirectUse, "prep_backcall_direct_use")
X(PrepBackcallTfb, "prep_backcall_tfb") // [waits] ... HasDrawTransformFeedback
// [waits] ... AccelerateSurfaceCopy (2D blits, compute copies)
X(PrepBackcallSurfaceCopy, "prep_backcall_surface_copy")
// [waits] ... cache invalidation and ownership queries
X(PrepBackcallInvalidate, "prep_backcall_invalidate")
X(PrepBackcallOwner, "prep_backcall_owner") // [waits] ... ownership descriptions (diagnostics)
// [waits] ... their wait times
X(PrepBackcallCondRenderNs, "prep_backcall_cond_render_ns")
// [waits]
X(PrepBackcallDirectUseNs, "prep_backcall_direct_use_ns")
X(PrepBackcallTfbNs, "prep_backcall_tfb_ns") // [waits]
// [waits]
X(PrepBackcallSurfaceCopyNs, "prep_backcall_surface_copy_ns")
// [waits]
X(PrepBackcallInvalidateNs, "prep_backcall_invalidate_ns")
X(PrepBackcallOwnerNs, "prep_backcall_owner_ns") // [waits]
// Wildcard packets by cause.
X(PrepWildUnknownGfx, "prep_wild_unknown_gfx") // Draws whose program set has no signature yet
X(PrepWildSigGfx, "prep_wild_sig_gfx") // Draws whose signature writes outside storage buffers
X(PrepWildTfb, "prep_wild_tfb") // Draws with transform feedback
// Dispatches: no signature, or writes outside storage buffers
X(PrepWildCompute, "prep_wild_compute")
X(PrepWildDma, "prep_wild_dma") // Block-linear DMA copies
X(PrepWildBlit, "prep_wild_blit") // 2D blits
X(PrepWildUpload, "prep_wild_upload") // Block-linear inline uploads
// [swarm] Shader cache removals (their programs' signatures turn unknown)
X(PrepShaderRemovals, "prep_shader_removals")
// Back: packet time by kind (sampled one of 64, scaled) and the sampled packets (scaled).
X(PrepBackNsDraw, "prep_back_ns_draw") // [waits]
X(PrepBackNsDrawIndirect, "prep_back_ns_draw_indirect")
X(PrepBackNsDrawTexture, "prep_back_ns_draw_texture")
X(PrepBackNsClear, "prep_back_ns_clear")
X(PrepBackNsDispatch, "prep_back_ns_dispatch")
X(PrepBackNsSync, "prep_back_ns_sync")
X(PrepBackNsOther, "prep_back_ns_other")
X(PrepBackNDraw, "prep_back_n_draw")
X(PrepBackNDrawIndirect, "prep_back_n_draw_indirect")
X(PrepBackNDrawTexture, "prep_back_n_draw_texture")
X(PrepBackNClear, "prep_back_n_clear")
X(PrepBackNDispatch, "prep_back_n_dispatch")
X(PrepBackNSync, "prep_back_n_sync")
X(PrepBackNOther, "prep_back_n_other")
// Back: packet time by guest channel (bind id 0..6, 7: 7 and above or none; sampled as the by-kind
// time) and the sampled packets (scaled).
X(PrepBackChNs0, "prep_back_ch_ns_0")
X(PrepBackChNs1, "prep_back_ch_ns_1")
X(PrepBackChNs2, "prep_back_ch_ns_2")
X(PrepBackChNs3, "prep_back_ch_ns_3")
X(PrepBackChNs4, "prep_back_ch_ns_4")
X(PrepBackChNs5, "prep_back_ch_ns_5")
X(PrepBackChNs6, "prep_back_ch_ns_6")
X(PrepBackChNs7, "prep_back_ch_ns_7")
X(PrepBackChN0, "prep_back_ch_n_0")
X(PrepBackChN1, "prep_back_ch_n_1")
X(PrepBackChN2, "prep_back_ch_n_2")
X(PrepBackChN3, "prep_back_ch_n_3")
X(PrepBackChN4, "prep_back_ch_n_4")
X(PrepBackChN5, "prep_back_ch_n_5")
X(PrepBackChN6, "prep_back_ch_n_6")
X(PrepBackChN7, "prep_back_ch_n_7")
// 1 in every frame line once a draw prep failure latched (level)
X(PrepVerifyFailed, "prep_verify_failed")
// [waits] Front reads that waited for a fence callback's write
X(PrepCompletionWaits, "prep_completion_waits")
// [swarm] Pending semaphore release lookups made on the front
X(PrepSemReleaseFront, "prep_sem_release_front")
// Reductions not predicted: a wildcard is the newest record
X(PrepReduceUnpredWildcard, "prep_reduce_unpred_wildcard")
// ... a writer or a non-inline (or partial) store is the newest
X(PrepReduceUnpredWriter, "prep_reduce_unpred_writer")
// [waits] ... a fence callback write over the word is queued or waits
X(PrepReduceUnpredAwaiting, "prep_reduce_unpred_awaiting")
X(PrepReduceUnpredNoBase, "prep_reduce_unpred_no_base") // ... no live inline store over the word
X(PrepReduceUnpredSplit, "prep_reduce_unpred_split") // ... the word is not one device range
// ... a release (its value may land at its fence) is the newest
X(PrepReduceUnpredRelease, "prep_reduce_unpred_release")
// ... the word is not direct (the back reduces at the fence)
X(PrepReduceUnpredNotDirect, "prep_reduce_unpred_not_direct")
X(PrepReduceKilled, "prep_reduce_killed") // 1 once a mispredict turned predictions off (level)
// prep_reduce_unpred_not_direct by case: word unmapped
X(PrepReduceUnpredNdUnmapped, "prep_reduce_unpred_nd_unmapped")
// ... its page not direct (never promoted)
X(PrepReduceUnpredNdNotPromoted, "prep_reduce_unpred_nd_not_promoted")
// ... its page demoted
X(PrepReduceUnpredNdDemoted, "prep_reduce_unpred_nd_demoted")
// Worker drains: ring words written and not consumed (sum)
X(PrepDrainBacklogWords, "prep_drain_backlog_words")
X(SemAcquireParks, "sem_acquire_parks") // Ampere semaphore acquires that parked their channel
X(SemAcquireParkNs, "sem_acquire_park_ns") // [swarm] ... nanoseconds from park to resume (sum)
// ... resumed by the waiter latch (a write met it and woke)
X(SemAcquireResumeWake, "sem_acquire_resume_wake")
// [swarm] ... resumed by a read (or a pending release) that met it, no gate passed
// (SemAcquireResumeGate: one passed)
X(SemAcquireResumePoll, "sem_acquire_resume_poll")
// The longest park resumed in the frame (max, not a sum)
X(SemAcquireParkMaxNs, "sem_acquire_park_max_ns")
X(SemAcquireParksOver1ms, "sem_acquire_parks_over_1ms") // Parks resumed after more than 1 ms
// Parks resumed by a read after the back passed their gate
X(SemAcquireResumeGate, "sem_acquire_resume_gate")
// [swarm] Shader cache entries marked for removal (code written)
X(PrepRemovalEntries, "prep_removal_entries")
// [swarm] ... registered again at the address with the same hash
X(PrepRemovalSameCode, "prep_removal_same_code")
// [swarm] Signatures not used: a copy without a bound was queued
X(PrepSigDepCopyPending, "prep_sig_dep_copy_pending")
// DirectRejectInUse split by the command buffer the latest unrun use of the range is recorded in
// (Scheduler::RecordedTick):
// The current one, while a park epoch's submit is owed (SubmitOwed)
X(DirectRejectCurOwed, "direct_reject_cur_owed")
X(DirectRejectCur, "direct_reject_cur") // ... the current one, no submit owed
X(DirectRejectInflight, "direct_reject_inflight") // A submitted one the GPU has not finished
// GPU split waits (gpu_split.cpp)
X(SplitSleepsLag, "split_sleeps_lag") // Front sleeps (ulock waits) for the lag cap
X(SplitSleepsSpace, "split_sleeps_space") // ... for ring space
X(SplitSleepsDrain, "split_sleeps_drain") // ... in drains
// Multi-range storage resolution (VirtualRangeCache)
// [swarm] Bindings MaxContinuousRange proved one device range (no lookup)
X(RangeFastpath, "range_fastpath")
// GPU front thread trims (always on)
// [swarm] bit 1: native-parameter flush queries the page summary answered
// [swarm] RT clip width: render target lookups taken at the clip width (an existing image or level
// of that shape)
X(RtClipWidthHits, "rt_clip_width_hits")
// [swarm] ... narrower clip, not taken: linear, 3D, MSAA or scaled
X(RtClipWidthSkipOther, "rt_clip_width_skip_other")
X(RtClipWidthSkipOffset, "rt_clip_width_skip_offset") // ... the surface clip's x or y is not 0
// ... the clip height is not the register height
X(RtClipWidthSkipHeight, "rt_clip_width_skip_height")
// ... the register width is not the clip width's block padding
X(RtClipWidthSkipPad, "rt_clip_width_skip_pad")
// [swarm] ... no image or level of the clip shape at the address
X(RtClipWidthSkipNone, "rt_clip_width_skip_none")
// [swarm] ... taken, then given back: it would shrink the render area
X(RtClipWidthSkipFb, "rt_clip_width_skip_fb")
// [swarm] ... found, not taken: block size, tile spacing or samples differ
X(RtClipWidthSkipLayout, "rt_clip_width_skip_layout")
// [swarm] ... draws sampling a level and layer a clip-width target would take or has (given back
// before the lookup)
X(RtClipWidthFeedbackOverlap, "rt_clip_width_feedback_overlap")
// [swarm] ... draws sampling only other levels or layers of its image
X(RtClipWidthFeedbackDisjoint, "rt_clip_width_feedback_disjoint")
// [swarm] ... not taken: an overlap draw gave this target back for good
X(RtClipWidthSkipFeedback, "rt_clip_width_skip_feedback")
// [swarm] ... alias syncs copying a clip-width target into another image
X(RtClipWidthSyncTToP, "rt_clip_width_sync_t_to_p")
// [swarm] Full-geometry clears of a bound target not invalidating it (a channel or aspect not
// cleared)
X(FullClearDeniedAspect, "full_clear_denied_aspect")
// [waits] (Guest CPU core reads (ThreadManager::ReadMemory) blocked over 2 ms) ... the longest in
// the frame (max, not a sum)
X(HvReadBlockMaxUs, "hv_read_block_max_us")
// RT clip width: clip-width targets still over a sampled level and layer after the lookup (the
// gate: must stay 0)
X(RtClipWidthOverlapAfter, "rt_clip_width_overlap_after")
// [swarm] ... targets given back for good (the list's size; a level)
X(RtClipWidthBlocked, "rt_clip_width_blocked")
X(IdlePollHits, "idle_poll_hits") // [swarm] idle polls that saw the interrupt
X(IdlePollTimeouts, "idle_poll_timeouts") // [swarm] ... that ran out (the core then blocked)
X(IdlePollNs, "idle_poll_ns") // [swarm] ... ns spent polling
X(IdlePollDenied, "idle_poll_denied") // [swarm] ... polls the budget denied a slot
// ... that ended because the budget shrank (the core then blocked)
X(IdlePollBudgetExit, "idle_poll_budget_exit")
// [waits] ... wait steps (YIELD, ISB or WFE) between the flag checks
X(IdlePollWaits, "idle_poll_waits")
// ... idle gaps (Idle entry to the interrupt noticed, polled or not, with the switch not 0): under
// 5 us
X(IdleGapLt5, "idle_gap_lt5")
X(IdleGap5To10, "idle_gap_5_10") // ... 5 to 10 us
X(IdleGap10To20, "idle_gap_10_20") // ... 10 to 20 us
X(IdleGap20To50, "idle_gap_20_50") // ... 20 to 50 us
X(IdleGap50To100, "idle_gap_50_100") // ... 50 to 100 us
X(IdleGap100To250, "idle_gap_100_250") // [swarm] ... 100 to 250 us
X(IdleGapGe250, "idle_gap_ge250") // [swarm] ... 250 us or more
// Process CPU time (user + system, proc_pid_rusage) in us, set at each present of the perf window
// (the frame line's delta)
X(ProcCpuUs, "proc_cpu_us")
// [swarm] Fast-path ownership transfers refused (TryTransferGpuOwnership, XferRefusal::TexQuery): a
// GPU-modified image in the range
X(XferRefImage, "xfer_ref_image")
X(XferRefQuery, "xfer_ref_query") // [swarm] ... no such image, but unsynced query results
// ... of these: every unsynced query's final value on the CPU
X(XferRefQueryFinal, "xfer_ref_query_final")
X(XferRefQueryHost, "xfer_ref_query_host") // [swarm] ... of these: some still needing the host
// [waits] (Ordered reads (GPU thread) of read faults whose last transfer was refused for unsynced
// query results only) ... their ns from the push until the guest core had the result
X(QrwOrderedIdleNs, "qrw_ordered_idle_ns")
// [waits] EDEN_NX2_WAKE_STAMPS: blocking host waits (the condition unmet when reached), ten
// counters per site. The GPU thread's queue pop (PopWait, nothing pending)
X_WHEN(WakeStamps, HwGpuPopWaits, "hw_gpu_pop_waits")
// [waits] ... its blocked time (wait start to running again): under 5 us
X_WHEN(WakeStamps, HwGpuPopLt5, "hw_gpu_pop_lt5")
X_WHEN(WakeStamps, HwGpuPop5To10, "hw_gpu_pop_5_10") // [waits] ... 5 to 10 us
X_WHEN(WakeStamps, HwGpuPop10To20, "hw_gpu_pop_10_20") // [waits] ... 10 to 20 us
X_WHEN(WakeStamps, HwGpuPop20To50, "hw_gpu_pop_20_50") // [waits] ... 20 to 50 us
// [waits] ... 50 to 100 us
X_WHEN(WakeStamps, HwGpuPop50To100, "hw_gpu_pop_50_100")
// [waits] ... 100 to 250 us
X_WHEN(WakeStamps, HwGpuPop100To250, "hw_gpu_pop_100_250")
X_WHEN(WakeStamps, HwGpuPopGe250, "hw_gpu_pop_ge250") // [waits] ... 250 us or more
// [waits] ... of these: woken after a notify (stamped just before it)
X_WHEN(WakeStamps, HwGpuPopNotified, "hw_gpu_pop_notified")
// [waits] ... their notify-to-running ns, summed
X_WHEN(WakeStamps, HwGpuPopNotifyNs, "hw_gpu_pop_notify_ns")
// [waits] ... the same for the GPU thread's semaphore park (WaitForWake)
X_WHEN(WakeStamps, HwGpuParkWaits, "hw_gpu_park_waits")
X_WHEN(WakeStamps, HwGpuParkLt5, "hw_gpu_park_lt5") // [waits]
X_WHEN(WakeStamps, HwGpuPark5To10, "hw_gpu_park_5_10") // [waits]
// [waits]
X_WHEN(WakeStamps, HwGpuPark10To20, "hw_gpu_park_10_20")
// [waits]
X_WHEN(WakeStamps, HwGpuPark20To50, "hw_gpu_park_20_50")
// [waits]
X_WHEN(WakeStamps, HwGpuPark50To100, "hw_gpu_park_50_100")
// [waits]
X_WHEN(WakeStamps, HwGpuPark100To250, "hw_gpu_park_100_250")
X_WHEN(WakeStamps, HwGpuParkGe250, "hw_gpu_park_ge250") // [waits]
// [waits]
X_WHEN(WakeStamps, HwGpuParkNotified, "hw_gpu_park_notified")
// [waits]
X_WHEN(WakeStamps, HwGpuParkNotifyNs, "hw_gpu_park_notify_ns")
// [waits] ... the same for the split back thread's sleep (BackLoop)
X_WHEN(WakeStamps, HwBackSleepWaits, "hw_back_sleep_waits")
X_WHEN(WakeStamps, HwBackSleepLt5, "hw_back_sleep_lt5") // [waits]
// [waits]
X_WHEN(WakeStamps, HwBackSleep5To10, "hw_back_sleep_5_10")
// [waits]
X_WHEN(WakeStamps, HwBackSleep10To20, "hw_back_sleep_10_20")
// [waits]
X_WHEN(WakeStamps, HwBackSleep20To50, "hw_back_sleep_20_50")
// [waits]
X_WHEN(WakeStamps, HwBackSleep50To100, "hw_back_sleep_50_100")
// [waits]
X_WHEN(WakeStamps, HwBackSleep100To250, "hw_back_sleep_100_250")
// [waits]
X_WHEN(WakeStamps, HwBackSleepGe250, "hw_back_sleep_ge250")
// [waits]
X_WHEN(WakeStamps, HwBackSleepNotified, "hw_back_sleep_notified")
// [waits]
X_WHEN(WakeStamps, HwBackSleepNotifyNs, "hw_back_sleep_notify_ns")
// [waits] ... the same for the GPU thread's ring sleep (WaitForConsumed)
X_WHEN(WakeStamps, HwFrontSpaceWaits, "hw_front_space_waits")
// [waits]
X_WHEN(WakeStamps, HwFrontSpaceLt5, "hw_front_space_lt5")
// [waits]
X_WHEN(WakeStamps, HwFrontSpace5To10, "hw_front_space_5_10")
// [waits]
X_WHEN(WakeStamps, HwFrontSpace10To20, "hw_front_space_10_20")
// [waits]
X_WHEN(WakeStamps, HwFrontSpace20To50, "hw_front_space_20_50")
// [waits]
X_WHEN(WakeStamps, HwFrontSpace50To100, "hw_front_space_50_100")
// [waits]
X_WHEN(WakeStamps, HwFrontSpace100To250, "hw_front_space_100_250")
// [waits]
X_WHEN(WakeStamps, HwFrontSpaceGe250, "hw_front_space_ge250")
// [waits]
X_WHEN(WakeStamps, HwFrontSpaceNotified, "hw_front_space_notified")
// [waits]
X_WHEN(WakeStamps, HwFrontSpaceNotifyNs, "hw_front_space_notify_ns")
// [waits] ... the same for the guest core's pushed command (PushCommand)
X_WHEN(WakeStamps, HwPushSyncWaits, "hw_push_sync_waits")
X_WHEN(WakeStamps, HwPushSyncLt5, "hw_push_sync_lt5") // [waits]
// [waits]
X_WHEN(WakeStamps, HwPushSync5To10, "hw_push_sync_5_10")
// [waits]
X_WHEN(WakeStamps, HwPushSync10To20, "hw_push_sync_10_20")
// [waits]
X_WHEN(WakeStamps, HwPushSync20To50, "hw_push_sync_20_50")
// [waits]
X_WHEN(WakeStamps, HwPushSync50To100, "hw_push_sync_50_100")
// [waits]
X_WHEN(WakeStamps, HwPushSync100To250, "hw_push_sync_100_250")
// [waits]
X_WHEN(WakeStamps, HwPushSyncGe250, "hw_push_sync_ge250")
// [waits]
X_WHEN(WakeStamps, HwPushSyncNotified, "hw_push_sync_notified")
// [waits]
X_WHEN(WakeStamps, HwPushSyncNotifyNs, "hw_push_sync_notify_ns")
// [waits] ... the same for the Vulkan worker's wait for a chunk
X_WHEN(WakeStamps, HwVkWorkerWaits, "hw_vk_worker_waits")
X_WHEN(WakeStamps, HwVkWorkerLt5, "hw_vk_worker_lt5") // [waits]
// [waits]
X_WHEN(WakeStamps, HwVkWorker5To10, "hw_vk_worker_5_10")
// [waits]
X_WHEN(WakeStamps, HwVkWorker10To20, "hw_vk_worker_10_20")
// [waits]
X_WHEN(WakeStamps, HwVkWorker20To50, "hw_vk_worker_20_50")
// [waits]
X_WHEN(WakeStamps, HwVkWorker50To100, "hw_vk_worker_50_100")
// [waits]
X_WHEN(WakeStamps, HwVkWorker100To250, "hw_vk_worker_100_250")
// [waits]
X_WHEN(WakeStamps, HwVkWorkerGe250, "hw_vk_worker_ge250")
// [waits]
X_WHEN(WakeStamps, HwVkWorkerNotified, "hw_vk_worker_notified")
// [waits]
X_WHEN(WakeStamps, HwVkWorkerNotifyNs, "hw_vk_worker_notify_ns")
// [waits] ... the same for the fencing thread's wait for a fence
X_WHEN(WakeStamps, HwFenceWaitWaits, "hw_fence_wait_waits")
X_WHEN(WakeStamps, HwFenceWaitLt5, "hw_fence_wait_lt5") // [waits]
// [waits]
X_WHEN(WakeStamps, HwFenceWait5To10, "hw_fence_wait_5_10")
// [waits]
X_WHEN(WakeStamps, HwFenceWait10To20, "hw_fence_wait_10_20")
// [waits]
X_WHEN(WakeStamps, HwFenceWait20To50, "hw_fence_wait_20_50")
// [waits]
X_WHEN(WakeStamps, HwFenceWait50To100, "hw_fence_wait_50_100")
// [waits]
X_WHEN(WakeStamps, HwFenceWait100To250, "hw_fence_wait_100_250")
// [waits]
X_WHEN(WakeStamps, HwFenceWaitGe250, "hw_fence_wait_ge250")
// [waits]
X_WHEN(WakeStamps, HwFenceWaitNotified, "hw_fence_wait_notified")
// [waits]
X_WHEN(WakeStamps, HwFenceWaitNotifyNs, "hw_fence_wait_notify_ns")
// [waits] EDEN_NX2_GPU_HOT_WAIT: GPU thread polls that saw their wake
X_WHEN(GpuHotWait, GpuHotWaitHits, "gpu_hot_wait_hits")
// [waits] ... that ran out (the thread then blocked)
X_WHEN(GpuHotWait, GpuHotWaitTimeouts, "gpu_hot_wait_timeouts")
X_WHEN(GpuHotWait, GpuHotWaitNs, "gpu_hot_wait_ns") // [waits] ... ns spent polling
// [waits] EDEN_NX2_BACK_HOT_WAIT: GPU back thread polls that saw their wake
X_WHEN(BackHotWait, BackHotWaitHits, "back_hot_wait_hits")
// [waits] ... that ran out (the thread then slept)
X_WHEN(BackHotWait, BackHotWaitTimeouts, "back_hot_wait_timeouts")
X_WHEN(BackHotWait, BackHotWaitNs, "back_hot_wait_ns") // [waits] ... ns spent polling
// [waits] Lease revocation acknowledgements that waited for a vCPU (one per vCPU waited for)
X(AckWaits, "ack_waits")
X(AckWaitNs, "ack_wait_ns") // [waits] ... ns spent in those waits
// TryTransferGpuOwnership calls whose first try of both cache locks failed, by outcome: the
// transfer made, refused for unsynced query results, for GPU-modified images, the locks not got
// (retry timed out, a CachedWriteLock waiter, or no retry), refused by the buffer cache.
X(XferRetryOk, "xfer_retry_ok")
X(XferRetryQuery, "xfer_retry_query")
X(XferRetryImage, "xfer_retry_image")
X(XferRetryTimeout, "xfer_retry_timeout")
X(XferRetryOther, "xfer_retry_other")
// ... the ns they spent retrying the locks, by the same outcomes
X(XferRetryNsOk, "xfer_retry_ns_ok")
X(XferRetryNsQuery, "xfer_retry_ns_query")
X(XferRetryNsImage, "xfer_retry_ns_image")
X(XferRetryNsTimeout, "xfer_retry_ns_timeout")
X(XferRetryNsOther, "xfer_retry_ns_other")
X(NoattPasses, "noatt_passes") // [swarm] Render passes begun on a framebuffer without attachments
// Pipeline driver compiles a draw waited for (promoted, PipelineBuildJob)
X(DemandBuildWaits, "demand_build_waits") // such builds finished
// ... ns from the first promotion to the build start (0 when it started before)
X(DemandBuildQueueNs, "demand_build_queue_ns")
X(DemandBuildRunNs, "demand_build_run_ns") // ... ns of the builds themselves
// Render passes an upload ended (BreakReason::Upload), by the code that asked: the buffer upload's
// UploadSite, then image uploads
X(UploadBreakSiteUboGfx, "upload_break_site_ubo_gfx") // [swarm]
// [swarm]
X(UploadBreakSiteUboCompute, "upload_break_site_ubo_compute")
X(UploadBreakSiteSsboRo, "upload_break_site_ssbo_ro") // [swarm]
X(UploadBreakSiteSsboRw, "upload_break_site_ssbo_rw") // [swarm]
X(UploadBreakSiteTexBuf, "upload_break_site_texbuf") // [swarm]
X(UploadBreakSiteVertex, "upload_break_site_vertex") // [swarm]
X(UploadBreakSiteIndex, "upload_break_site_index") // [swarm]
X(UploadBreakSiteInline, "upload_break_site_inline") // [swarm]
// [swarm]
X(UploadBreakSiteIndirect, "upload_break_site_indirect")
// [swarm]
X(UploadBreakSiteIndirectCopy, "upload_break_site_indirect_copy")
X(UploadBreakSiteDma, "upload_break_site_dma") // [swarm]
// [swarm]
X(UploadBreakSiteMultiRange, "upload_break_site_multirange")
// [swarm]
X(UploadBreakSiteOverlapJoin, "upload_break_site_overlap_join")
// [swarm]
X(UploadBreakSiteCachedWrite, "upload_break_site_cached_write")
X(UploadBreakSiteOther, "upload_break_site_other") // [swarm]
X(UploadBreakSiteTexture, "upload_break_site_texture") // [swarm]
// svcSleepThread with a positive timeout (steady clock ns from the call)
X(GuestSleeps, "guest_sleeps") // such sleeps
X(GuestSleepRequestedNs, "guest_sleep_requested_ns") // [swarm] ... their requested ns
X(GuestSleepActualNs, "guest_sleep_actual_ns") // ... ns until the thread ran again
// [swarm] ... sum of max(0, actual - requested)
X(GuestSleepOvershootNs, "guest_sleep_overshoot_ns")
X(GuestSleepOverLt50Us, "guest_sleep_over_lt50us") // [swarm] ... overshoot under 50 us
X(GuestSleepOverLt200Us, "guest_sleep_over_lt200us") // [swarm] ... under 200 us
X(GuestSleepOverLt1Ms, "guest_sleep_over_lt1ms") // [swarm] ... under 1 ms
X(GuestSleepOverGe1Ms, "guest_sleep_over_ge1ms") // [swarm] ... 1 ms or more
X(GuestSleepRunnableNs, "guest_sleep_runnable_ns") // [waits] ... ns until it was runnable again
// [swarm] ... sum of max(0, runnable - requested)
X(GuestSleepWakeOvershootNs, "guest_sleep_wake_overshoot_ns")
X(GuestSleepReqLe20Us, "guest_sleep_req_le20us") // [swarm] ... requested 20 us or less
X(GuestSleepReqLe50Us, "guest_sleep_req_le50us") // [swarm] ... up to 50 us
X(GuestSleepReqLe100Us, "guest_sleep_req_le100us") // [swarm] ... up to 100 us
X(GuestSleepReqLe1Ms, "guest_sleep_req_le1ms") // [swarm] ... up to 1 ms
X(GuestSleepReqGt1Ms, "guest_sleep_req_gt1ms") // [swarm] ... more than 1 ms
// [swarm] EDEN_NX2_SSBO_BIND_MEMO: storage binding resolves whose binding and direct decision were
// the slot's previous ones (verify: compared with TryDirectStorage's)
X(SsboBindMemoHits, "ssbo_bind_memo_hits")
X(SsboBindMemoMisses, "ssbo_bind_memo_misses") // [swarm] ... the others (through TryDirectStorage)
// [swarm] ... verify: a reused decode or decision unlike the fresh one (the first 16 logged)
X(SsboBindMemoMismatch, "ssbo_bind_memo_mismatch")
// [swarm] ... binds whose binding was decoded from the same words before (verify: compared)
X(SsboBindMemoDecodeHits, "ssbo_bind_memo_decode_hits")
// [swarm] ... hits that marked their window used (DirectMemory::Resolve)
X(SsboBindMemoTouch, "ssbo_bind_memo_touch")
// [swarm] ... resolves of a slot in backoff (no hit in 64 of its own misses: no memo for its next
// 64..1024 resolves), through TryDirectStorage (verify: would-be, memo used and compared)
X(SsboBindMemoBackoff, "ssbo_bind_memo_backoff")
// [swarm] ... verify: hits in a would-be backoff (lost with 1)
X(SsboBindMemoBackoffLost, "ssbo_bind_memo_backoff_lost")
// [waits] Back idle ns within 50 us after a resume (overlapping windows merged)
X_WHEN(Stats, SemResumeBackIdleNs, "sem_resume_back_idle_ns")
// EDEN_NX2_DRAWPREP_STATS: host waits for the GPU timeline on the GPU back thread that blocked
// (MasterSemaphore::Wait, WaitGpuTick, sparse bind fences), by the outermost HostWaitClassScope
// (HostWaitClass order): waits, then their us.
// [waits] ... legacy buffer downloads (BufferCache::DownloadBuffer(s)Memory)
X_WHEN(Stats, BackWaitBufferN, "back_wait_buffer_n")
X_WHEN(Stats, BackWaitBufferUs, "back_wait_buffer_us") // [swarm]
// [waits] ... query readbacks (WaitQueryWrites, query cache FlushRegion syncs)
X_WHEN(Stats, BackWaitQueryN, "back_wait_query_n")
X_WHEN(Stats, BackWaitQueryUs, "back_wait_query_us") // [waits]
// [waits] ... ordered guest reads and flushes deferred to the back (gpu_thread)
X_WHEN(Stats, BackWaitOrderedReadN, "back_wait_ordered_read_n")
// [waits]
X_WHEN(Stats, BackWaitOrderedReadUs, "back_wait_ordered_read_us")
// [waits] ... any other (Finish of DMA/inline copies, fences, indirect reads)
X_WHEN(Stats, BackWaitOtherN, "back_wait_other_n")
X_WHEN(Stats, BackWaitOtherUs, "back_wait_other_us") // [waits]
// Tegra::Texture::TextureHeaderIndex at bind time (TextureCache::FillImageViews, VisitImageView):
// Switch 2 view handles past the pool read as a header byte offset.
X(TexHeaderOffsetRemaps, "tex_header_offset_remaps")
// EDEN_NX2_DRAWPREP_STATS: scheduler lock acquires that found it held (KAlignedSpinLock::Lock).
// [waits] ... ns from the first try until they held it, summed
X_WHEN(Stats, SchedLockWaitNs, "sched_lock_wait_ns")
// Always on the line: sparse backings on host threads (nx2:gpu BackSparseWrite) that found the
// guest page table lock taken (and then waited, bounded); those that gave up past the bound,
// leaving the block unbacked and the write's part on it dropped; writes dropped because another
// thread's backing of a block they need did not end within the bound (or gave up); collector images
// kept because their download's sparse write was dropped (retried later).
X(SparseLockDrops, "sparse_lock_drops")
X(SparseWaitDrops, "sparse_wait_drops") // [waits]
// Rare fault paths (fix_census_counters, the `nx2census_fix` line).
// CPU writes collected for the GPU that crossed a 2 KiB transform page
X(DirtyCollectSplit, "dirty_collect_split")
// CPU stores marked again: a cache tracked their page between mark and store
X(CpuWriteRemarked, "cpu_write_remarked")
// Bindings of a deleted buffer cleared on channels other than the bound one
X(BufferScrubOther, "buffer_scrub_other")
// Descriptor payload frames reused before the worker ran them (waited)
X(DescRingGuardWaits, "desc_ring_guard_waits")
// 2D engine blits the rasterizer didn't take (software blitter)
X(SwBlitFallback, "sw_blit_fallback")
// 2D blits refused for a format that can't be decoded (Fermi2D, blitter)
X(RectStores, "rect_stores") // Software copies into part of a surface (nx2_store_rect.h)
X(RectStoreBytes, "rect_store_bytes")
X(RectSurfaceBytes, "rect_surface_bytes") // ... the size of these surfaces
X(SwBlitRefused, "sw_blit_refused")
// Early query read: read faults whose transfer was refused only for query results (no GPU-modified
// image) and that went on without the ordered read (ArmHypervisor).
X(HvReadQeEarly, "hv_read_qe_early") // Served without the ordered read
// [waits] ... after waiting for the page's report fences due soon
X(HvReadQeWait, "hv_read_qe_wait")
X(HvReadQeWaitUs, "hv_read_qe_wait_us") // [waits] us spent in those waits
// [waits] Waits that ran out (the ordered read follows)
X(HvReadQeWaitTimeout, "hv_read_qe_wait_timeout")
X(HvReadQeFar, "hv_read_qe_far") // Nothing due soon on the page: no wait
// The page's fences were all released since they were looked up
X(HvReadQeLanded, "hv_read_qe_landed")
// A report of the page may not be fenced yet (ordered read)
X(HvReadQeUnfenced, "hv_read_qe_unfenced")
// No pending report write found for the page (ordered read)
X(HvReadQeUnknown, "hv_read_qe_unknown")
X(HvReadQeRefused, "hv_read_qe_refused") // The transfer past the queries was refused (ordered read)
X(HvReadQeFinal, "hv_read_qe_final") // A final value not written yet on the page (ordered read)
// A fence made but not queued yet in the walk (ordered read)
X(HvReadQeTickUnknown, "hv_read_qe_tick_unknown")
// Transferred, but another cache keeps the page protected
X(HvReadQeStillCached, "hv_read_qe_still_cached")
// Read buffer wait: ordered reads of read faults hand the tick a buffer download would wait for
// back instead of waiting on the GPU back thread; the vCPU waits and faults again.
// [guest reads] (Ordered reads that may be deferred) ... deferred (the download would have waited):
// vCPU waits
X(HvReadBwDeferred, "hv_read_bw_deferred")
X(HvReadBwUs, "hv_read_bw_us") // [guest reads] us spent in those waits
// [guest reads] Waits that ran out (the retry's ordered read waits for the rest)
X(HvReadBwTimeout, "hv_read_bw_timeout")
// Longest fault-to-resume time of an early read, from its first transfer try (max, not a sum). Not
// hv_read_block_max_us: that one times only the ordered reads (ThreadManager::ReadMemory)
X(HvReadQeGapMaxUs, "hv_read_qe_gap_max_us")
// copycensus: per-frame guest<->GPU copy census (counters only). Texture refreshes that upload
// (RefreshContents of a CPU-modified image) and their ns; CPU layout work on guest texels: pitch-
// linear plain copies, block-linear deswizzles (UnswizzleImage/UnswizzleImageRows) and their ns,
// CPU format conversion (ConvertImage) input bytes and ns; guest bytes handed to GPU decode
// (accelerated ASTC) and GPU unswizzle (async BCn 3D); presentation raw-image deswizzle.
X(CcTexRefresh, "cc_tex_refresh")
X(CcTexRefreshNs, "cc_tex_refresh_ns")
X(CcTexLinearBytes, "cc_tex_linear_bytes")
X(CcTexDeswizzleBytes, "cc_tex_deswizzle_bytes")
X(CcTexLayoutNs, "cc_tex_layout_ns")
// ... image downloads (Image::DownloadMemory) and their bytes; CPU swizzles back into guest memory
// (SwizzleImage) and their ns.
X(CcTexDownload, "cc_tex_download")
// ... buffer cache uploads (UploadMemory, inline index and inline-memory copies): ns of
// UploadMemory, and their bytes by UploadSite (sum = upload_bytes - upload_tex_bytes).
X(CcUploadNs, "cc_upload_ns")
X(CcUpBytesUboGfx, "cc_up_bytes_ubo_gfx") // [swarm]
X(CcUpBytesUboCompute, "cc_up_bytes_ubo_compute") // [swarm]
X(CcUpBytesSsboRo, "cc_up_bytes_ssbo_ro") // [swarm]
X(CcUpBytesSsboRw, "cc_up_bytes_ssbo_rw") // [swarm]
X(CcUpBytesTexBuf, "cc_up_bytes_texbuf") // [swarm]
X(CcUpBytesVertex, "cc_up_bytes_vertex") // [swarm]
X(CcUpBytesIndex, "cc_up_bytes_index") // [swarm]
X(CcUpBytesInline, "cc_up_bytes_inline") // [swarm]
X(CcUpBytesIndirect, "cc_up_bytes_indirect") // [swarm]
X(CcUpBytesIndirectCopy, "cc_up_bytes_indirect_copy") // [swarm]
X(CcUpBytesDma, "cc_up_bytes_dma") // [swarm]
X(CcUpBytesMultiRange, "cc_up_bytes_multirange") // [swarm]
X(CcUpBytesOverlapJoin, "cc_up_bytes_overlap_join") // [swarm]
X(CcUpBytesCachedWrite, "cc_up_bytes_cached_write") // [swarm]
X(CcUpBytesOther, "cc_up_bytes_other") // [swarm]
// ... uniform buffers streamed into the upload ring for compute, bytes.
X(CcUboCsStreamBytes, "cc_ubo_cs_stream_bytes") // [swarm]
// ... storage bindings at the host bind (graphics + compute): direct window slices and legacy
// cache-buffer bindings, count and bound bytes (binding span, not traffic), legacy written.
X(CcSsboDirect, "cc_ssbo_direct") // [swarm]
X(CcSsboDirectBytes, "cc_ssbo_direct_bytes") // [swarm]
X(CcSsboLegacy, "cc_ssbo_legacy") // [swarm]
X(CcSsboLegacyBytes, "cc_ssbo_legacy_bytes") // [swarm]
X(CcSsboLegacyWr, "cc_ssbo_legacy_wr") // [swarm]
X(CcSsboLegacyWrBytes, "cc_ssbo_legacy_wr_bytes") // [swarm]
// ... synchronous buffer downloads (DownloadBuffersMemory / DownloadBufferMemory): calls with
// bytes, bytes, ns (with their GPU waits); DMA engine buffer copies and bytes; buffer overlap join
// bytes (old cache buffer copied into the new one).
X(CcBufDlSync, "cc_buf_dl_sync") // [swarm]
X(CcBufDlSyncBytes, "cc_buf_dl_sync_bytes") // [swarm]
X(CcBufDlSyncNs, "cc_buf_dl_sync_ns") // [swarm]
X(CcDmaCopy, "cc_dma_copy") // [swarm]
X(CcDmaCopyBytes, "cc_dma_copy_bytes") // [swarm]
X(CcJoinBytes, "cc_join_bytes") // [swarm]
// ... rounds by the innermost UploadSite; of the storage ones (SsboRo/SsboRw), those of a compute
// storage bind.
X(LcRoundUboGfx, "lc_round_ubo_gfx") // [swarm]
X(LcRoundUboCompute, "lc_round_ubo_compute") // [swarm]
X(LcRoundSsboRo, "lc_round_ssbo_ro") // [swarm]
X(LcRoundSsboRw, "lc_round_ssbo_rw") // [swarm]
X(LcRoundTexBuf, "lc_round_texbuf") // [swarm]
X(LcRoundVertex, "lc_round_vertex") // [swarm]
X(LcRoundIndex, "lc_round_index") // [swarm]
X(LcRoundInline, "lc_round_inline") // [swarm]
X(LcRoundIndirect, "lc_round_indirect") // [swarm]
X(LcRoundIndirectCopy, "lc_round_indirect_copy") // [swarm]
X(LcRoundDma, "lc_round_dma") // [swarm]
X(LcRoundMultiRange, "lc_round_multirange") // [swarm]
X(LcRoundOverlapJoin, "lc_round_overlap_join") // [swarm]
X(LcRoundCachedWrite, "lc_round_cached_write") // [swarm]
X(LcRoundOther, "lc_round_other") // [swarm]
// Guest faults into owned pages (DirectMemory::WaitOwnership), reads and writes; lazy leases:
// written pages left armed at their write's completion (no protection change), and faults that
// lowered such a page (a read to 1, a write to 0).
X(LcFaultRead, "lc_fault_read")
X(LcFaultWrite, "lc_fault_write")
// Acquire forwarding (always printed): the fenced reductions' value chain (red_*: predicted,
// checked by the back, unseeded, the back made another value or read another base, flipped to the
// direct path; killed: forwarding turned off; slot_full: no chain slot left; unchecked: a
// prediction the back could not check; reordered: failed checks a later queued write over the word
// explains; write_hazards: a write over a word queued before a forwarded reduction over it wrote, a
// kill), chain drops by a writer, a wildcard or a direct-path reduction over the word, the
// decisions at gated parks (forwards: the chain met the acquire; EDEN_NX2_ACQ_FORWARD=verify
// counts, does not act; readers / queued: a forward held off, once per gate, by a guest read the
// GPU thread served within EDEN_NX2_ACQ_FORWARD_HOLDOFF presents / by queued GPU thread commands),
// the front's ring lead at the forwards that acted (sum, frame maximum), its reads and their drains
// or completion waits by kind while a forwarded gate is not passed, the resume loop's returns to
// queued commands after a forward, and the resumes forwarding made.
X(AcqFwdForwards, "acqfwd_forwards")
X(AcqFwdNotForwardedInvalid, "acqfwd_not_forwarded_invalid")
X(AcqFwdNotForwardedNoMatch, "acqfwd_not_forwarded_no_match")
X(AcqFwdNotForwardedKilled, "acqfwd_not_forwarded_killed")
X(AcqFwdNotForwardedReaders, "acqfwd_not_forwarded_readers")
X(AcqFwdNotForwardedQueued, "acqfwd_not_forwarded_queued")
X(SemAcquireResumeForward, "sem_acquire_resume_forward")
// P1 wake: the tick waits by site (WakeSite, WakeSiteCounters each): waits that slept, sleep
// rounds, event-to-resume lag samples (count, ns sum, WakeLag buckets). Guest/retire/front/read:
// submission (NextTick) to the waiter running again; release: GPU completion (as the pump or the
// EDEN_NX2_WAKE_STAMPS observer saw it) to the releaser's pass (its waits: passes with due work;
// rounds: its sleeps). Then: guest faults on a done tick (a timely release avoids them), waits that
// returned for a read with RecordedTick above the GPU tick (must stay 0), the pump's completions,
// NextTick's and Refresh's address wakes.
X(WkGuestWaits, "wk_guest_waits") // [waits]
X(WkGuestRounds, "wk_guest_rounds") // [waits]
X(WkGuestLagN, "wk_guest_lag_n") // [waits]
X(WkGuestLagNs, "wk_guest_lag_ns") // [waits]
X(WkGuestLag0, "wk_guest_lag_b0") // [waits]
X(WkGuestLag1, "wk_guest_lag_b1") // [waits]
X(WkGuestLag2, "wk_guest_lag_b2") // [waits]
X(WkGuestLag3, "wk_guest_lag_b3") // [waits]
X(WkGuestLag4, "wk_guest_lag_b4") // [waits]
X(WkGuestLag5, "wk_guest_lag_b5") // [waits]
X(WkGuestLag6, "wk_guest_lag_b6") // [waits]
X(WkGuestLag7, "wk_guest_lag_b7") // [waits]
X(WkRetireWaits, "wk_retire_waits") // [waits]
X(WkRetireRounds, "wk_retire_rounds") // [waits]
X(WkRetireLagN, "wk_retire_lag_n") // [waits]
X(WkRetireLagNs, "wk_retire_lag_ns") // [waits]
X(WkRetireLag0, "wk_retire_lag_b0") // [waits]
X(WkRetireLag1, "wk_retire_lag_b1") // [waits]
X(WkRetireLag2, "wk_retire_lag_b2") // [waits]
X(WkRetireLag3, "wk_retire_lag_b3") // [waits]
X(WkRetireLag4, "wk_retire_lag_b4") // [waits]
X(WkRetireLag5, "wk_retire_lag_b5") // [waits]
X(WkRetireLag6, "wk_retire_lag_b6") // [waits]
X(WkRetireLag7, "wk_retire_lag_b7") // [waits]
X(WkFrontWaits, "wk_front_waits") // [waits]
X(WkFrontRounds, "wk_front_rounds") // [waits]
X(WkFrontLagN, "wk_front_lag_n") // [waits]
X(WkFrontLagNs, "wk_front_lag_ns") // [waits]
X(WkFrontLag0, "wk_front_lag_b0") // [waits]
X(WkFrontLag1, "wk_front_lag_b1") // [waits]
X(WkFrontLag2, "wk_front_lag_b2") // [waits]
X(WkFrontLag3, "wk_front_lag_b3") // [waits]
X(WkFrontLag4, "wk_front_lag_b4") // [waits]
X(WkFrontLag5, "wk_front_lag_b5") // [waits]
X(WkFrontLag6, "wk_front_lag_b6") // [waits]
X(WkFrontLag7, "wk_front_lag_b7") // [waits]
X(WkReadWaits, "wk_read_waits") // [waits]
X(WkReadRounds, "wk_read_rounds") // [waits]
X(WkReadLagN, "wk_read_lag_n") // [waits]
X(WkReadLagNs, "wk_read_lag_ns") // [waits]
X(WkReadLag0, "wk_read_lag_b0") // [waits]
X(WkReadLag1, "wk_read_lag_b1") // [waits]
X(WkReadLag2, "wk_read_lag_b2") // [waits]
X(WkReadLag3, "wk_read_lag_b3") // [waits]
X(WkReadLag4, "wk_read_lag_b4") // [waits]
X(WkReadLag5, "wk_read_lag_b5") // [waits]
X(WkReadLag6, "wk_read_lag_b6") // [waits]
X(WkReadLag7, "wk_read_lag_b7") // [waits]
X(WkReleaseWaits, "wk_rel_waits") // [waits]
X(WkReleaseRounds, "wk_rel_rounds") // [waits]
X(WkReleaseLagN, "wk_rel_lag_n") // [waits]
X(WkReleaseLagNs, "wk_rel_lag_ns") // [waits]
X(WkReleaseLag0, "wk_rel_lag_b0") // [waits]
X(WkReleaseLag1, "wk_rel_lag_b1") // [waits]
X(WkReleaseLag2, "wk_rel_lag_b2") // [waits]
X(WkReleaseLag3, "wk_rel_lag_b3") // [waits]
X(WkReleaseLag4, "wk_rel_lag_b4") // [waits]
X(WkReleaseLag5, "wk_rel_lag_b5") // [waits]
X(WkReleaseLag6, "wk_rel_lag_b6") // [waits]
X(WkReleaseLag7, "wk_rel_lag_b7") // [waits]
X(WkFaultDone, "wk_fault_done") // [waits]
// Graphics pipeline lookups a current pipeline's transitions missed
X(PipeTransitionMiss, "pipe_transition_miss")
// Transitions dropped by the 16-per-pipeline cap (AddTransition)
X(PipeTransitionEvict, "pipe_transition_evict")
X(ScratchMaps, "scratch_maps") // ScratchBuffers mapped (>= 8 MiB; copied from Common at the census)
X(ScratchMaps64m, "scratch_maps_64m") // ... of those over 64 MiB
// Coherence fabric: guest writes emitted and bytes of uncertain reach.
X(CohMints, "coh_mints") // [coherence]
X(CohSuspectBytes, "coh_suspect_bytes") // [coherence]
// ... written storage bindings whose base lies in a GPU-modified image (a link, once per binding
// and draw), emits reached inside a materialisation (not minted), and CPU read faults' unprotects
// (not minted).
X(CohLinks, "coh_links") // [coherence]
X(CohMaterialised, "coh_materialised") // [coherence]
X(CohUnprotects, "coh_unprotects") // [coherence]
// ... the CPU's signals: stores announced before they are in guest memory (no tick), publishes when
// pages go back under protection (they tick: also in coh_mints), and device unmaps (a retire, no
// tick).
X(CohInvalidates, "coh_invalidates") // [coherence]
X(CohReprotects, "coh_reprotects") // [coherence]
X(CohRetires, "coh_retires") // [coherence]
// ... written storage bindings by reach class: of guessed size with the base in an image's page
// (possible: they mint), and of guessed size elsewhere (suspect: they never mint).
X(CohPossibleBinds, "coh_possible_binds") // [coherence]
X(CohSuspectBinds, "coh_suspect_binds") // [coherence]
// ... guest operations (a draw, clear or dispatch) that minted: their GPU-side emits share one
// sequence number.
X(CohOps, "coh_ops") // [coherence]
// ... binds reserved in an operation that ended without a commit (nothing minted), and guessed
// binds that could not be resolved: outside any operation. (coh_suspect_binds:
// resolved, no image holds the base.)
X(CohDroppedBinds, "coh_dropped_binds") // [coherence]
X(CohSuspectOutsideOp, "coh_suspect_outside_op") // [coherence]
// ... host stores that are not collected (plan, amendment 4): device aliases noted for the store's
// page-lock section, published at its end, not published because the store did not happen, and
// noted past the list of 8. marked = publishes + unstored.
X(CohStoreMarked, "coh_store_marked") // [coherence]
X(CohStorePublishes, "coh_store_publishes") // [coherence]
X(CohStoreUnstored, "coh_store_unstored") // [coherence]
X(CohStoreOverflow, "coh_store_overflow") // [coherence]
// ... write epochs: pages whose cached count reached 0 inside a hand-over funnel (a guest write:
// the close mints) and outside one (suspect: no mint), suspect epochs closed, closes queued behind
// a revocation this thread owed, pages the hypervisor made writable while caches count them (a
// store fault's deferred unprotect; the fault handler's forced one).
X(CohEdgeOpens, "coh_edge_opens") // [coherence]
X(CohEdgeSuspect, "coh_edge_suspect") // [coherence]
X(CohSuspectCloses, "coh_suspect_closes") // [coherence]
X(CohCloseDeferred, "coh_close_deferred") // [coherence]
X(CohHvWritableTracked, "coh_hv_writable_tracked") // [coherence]
X(CohHvForced, "coh_hv_forced") // [coherence]
// ... signals dropped by EDEN_NX2_COH_FAULT, and failed checks of the boot self-test.
X(CohFaults, "coh_faults") // [coherence]
X(CohSelftestFail, "coh_selftest_fail")
// Closes under a range being unmapped (no mint).
X(CohRetireCloses, "coh_retire_closes") // [coherence]
// ... EDEN_NX2_EXACT_STORES: store fragments recorded (one per alias), chunks the gather inlined
// from fragments, chunks it inlined whole (no fragment), with verify the bytes it left to the GPU
// (the chunk path would have overwritten them) and failed byte checks.
X(CohExactFragments, "coh_exact_fragments") // [coherence]
X(CohExactFallback, "coh_exact_fallback") // [coherence]
X(CohExactSpared, "coh_exact_spared") // [coherence]
X(CohExactCheckFail, "coh_exact_check_fail") // [coherence]
// Store sections that did not write.
X(CohExactUnstored, "coh_exact_unstored") // [coherence]
// (2C-c: pending bytes only a repair holds, in the chunks a landing or a transfer looked at)
X(CohExactRepairPeeked, "coh_exact_repair_peeked") // [coherence]
// GPU bytes a gather saved and chunks inlined whole because the table was full.
X(CohExactSavedGather, "coh_exact_saved_gather") // [coherence]
X(CohExactFull, "coh_exact_full") // [coherence]
// EDEN_NX2_DIRECT_LAZY_DONE: GPU write release entries not queued (QueueWriteRelease)
X(DirectLazyDoneSkips, "direct_lazy_done_skips")
// The operation transaction: reservations and operations committed by another thread.
X(CohReservations, "coh_reservations") // [coherence]
X(CohOpForeign, "coh_op_foreign") // [coherence]
// Binds past the reservation limit, and guessed binds resolved without a texture lookup.
X(CohReserveOverflow, "coh_reserve_overflow") // [coherence]
X(CohReachRecordsOnly, "coh_reach_records_only") // [coherence]
// A device page's cache count 1 -> 0 while another device page backed by the same physical page
// still counts it cached (DeviceMemoryManager, keyed by physical page: over-reports)
X(CacheAliasUncache, "cache_alias_uncache")
// perf-v031 P1, EDEN_NX2_LIST_RESTART_PROOF (RasterizerVulkan::PrepareDraw): indexed list draws
// with guest restart on that the proof looked at (lr_draws = lr_clean + lr_marker + the
// lr_unprov_*), drawn with restart off (no index-type maximum in their indices), holding one, and
// kept exact unproven by reason (short: the host index binding, cut at the index limit, ends before
// the draw's last index); bytes scanned and the proof's time (gates and scan); eligible draws an
// `alt` exact block left alone (not in lr_draws)
X(LrDraws, "lr_draws")
X(LrClean, "lr_clean")
X(LrMarker, "lr_marker")
X(LrUnprovIndirect, "lr_unprov_indirect")
X(LrUnprovInline, "lr_unprov_inline")
X(LrUnprovGpuModified, "lr_unprov_gpu_modified")
X(LrUnprovDirectPending, "lr_unprov_direct_pending")
X(LrUnprovNoSpan, "lr_unprov_no_span")
X(LrUnprovShort, "lr_unprov_short")
X(LrScanBytes, "lr_scan_bytes")
X(LrScanNs, "lr_scan_ns")
X(LrExact, "lr_exact")
// perf-v031 P2, EDEN_NX2_QUAD_CPU (BufferCache::BindHostIndexBuffer): indexed quad draws expanded
// on the CPU into the upload ring, the guest bytes read for it (copy census) and the time; quad
// draws left to QuadIndexedPass by reason (short: under 4 indices or a range the mapping cuts;
// direct pending: a direct GPU write may still change the bytes, whose read would wait for it);
// observed only: indexed quad draws with a nonzero guest base index
X(QuadCpu, "quad_cpu")
X(CcQuadExpandBytes, "cc_quad_expand_bytes")
X(QuadCpuNs, "quad_cpu_ns")
X(QuadFbIndirect, "quad_fb_indirect")
X(QuadFbInline, "quad_fb_inline")
X(QuadFbGpuModified, "quad_fb_gpu_modified")
X(QuadFbR1, "quad_fb_r1")
X(QuadFbFirstNonzero, "quad_fb_first_nonzero")
X(QuadFbShort, "quad_fb_short")
X(QuadFbDirectPending, "quad_fb_direct_pending")
X(QuadBaseIndexNonzero, "quad_base_index_nonzero")
// perf-v031 P1b: where the bound device range came from or how it was read: no device address or a
// page without one (both lr_unprov_no_span), a start that is not index-aligned (lr_unprov_no_span),
// GPU-VA view split over several device ranges (informational: proven over the bound bytes), host
// backing split (read page by page: pieces, proven clean)
X(LrNospanUnmapped, "lr_nospan_unmapped")
X(LrNospanMisaligned, "lr_nospan_misaligned")
X(LrNospanGpuSplit, "lr_nospan_gpu_split")
X(LrNospanHostSplit, "lr_nospan_host_split")
X(LrSplitPieces, "lr_split_pieces")
X(LrSplitClean, "lr_split_clean")
// Graphics uniform buffers over pending direct writes (EDEN_NX2_UBO_DIRECT): bound as a
// window slice; left to the copy (which waits): pages not direct, CPU-hot, a report the CPU
// still has to write, no usable slice, lease refused; passes ended before such a read and
// before a write over one; fences made real for a report over one, or over a pending direct
// write; such reports, by kind (their fence may be real anyway). DIAG: shader writes over a
// report the CPU still has to write; values the recording thread wrote over such work.
X(UboWindowBinds, "ubo_window_binds")
X(UboWindowNoPage, "ubo_window_no_page")
X(UboWindowHot, "ubo_window_hot")
X(UboWindowNoSlice, "ubo_window_no_slice")
X(UboWindowNoLease, "ubo_window_no_lease")
X(UboWindowEndRead, "ubo_window_end_read")
X(UboWindowEndWrite, "ubo_window_end_write")
X(UboWindowFences, "ubo_window_fences")
X(ReportOverWindowRead, "report_over_window_read")
X(ReportOverWrite, "report_over_write")
X(ReportRecorderOverGpu, "report_recorder_over_gpu")
// Instance loops (DrawManager::DeferInstance), counted in diagnostic builds only: loops whose
// first instance is drawn with the rest (each saves a draw), loops outside a macro call
// (their first instance is still drawn twice), batches that start in the middle of a loop
// (a register write or other parameters cut it), and the cuts by other parameters
X(InstLoops, "inst_loops")
X(InstLoopsDirect, "inst_loops_direct")
X(InstSplits, "inst_splits")
X(InstSplitParams, "inst_split_params")
// Command stream stores made under the buffer cache lock, over marked bytes
X(CohCutStores, "coh_cut_stores")
// Folded geometry draws (MESA_KK_GS_FOLD, nx2_pass_ranges.h): draws whose buffer ranges the pass
// rule noted, those that write memory, passes ended because of such a draw (it writes what the
// pass wrote, writes what it read, reads what it wrote, or a range was not known) or of one that
// only reads (the pass wrote memory or it samples its target), and the CPU ns of the rule in the
// window with the draws timed for it
X(FoldNoted, "fold_noted")
X(FoldWriters, "fold_writers")
X(FoldEndWritten, "fold_end_w")
X(FoldEndRead, "fold_end_r")
X(FoldEndOwn, "fold_end_o")
X(FoldEndUnknown, "fold_end_unknown")
X(FoldEndReader, "fold_end_reader")
X(FoldNs, "fold_ns")
X(FoldNsDraws, "fold_ns_draws")

#ifdef NX2_COH_DIAG
// Dispatches that repeated their buffer update (once each), then written storage slots
// rejected by the early bound or by the final word, bound, reach or write-lease extent.
X(ComputeRetried, "compute_retried")
X(ComputeEarlyNo, "compute_early_no")
X(ComputeWidened, "compute_widened") // Windows that reach behind the size word's end, to the program's proven write bound
X(ComputeWidenedBytes, "compute_widened_bytes") // ... by how much
X(ComputeWidenedRefused, "compute_widened_refused") // ... refused by the door at the first look
X(ComputeLateUnproven, "compute_late_unproven") // ... refused at the second look: the bound is not proven any more
X(ComputeLateWord, "compute_late_word")
X(ComputeLateWordMissing, "compute_late_word_missing") // ... of these: the bytes of c0 were not kept
X(ComputeLateWordHeld, "compute_late_word_held") // ... of these: the word is only in a copy, or still to come from the chip
X(ComputeLateBound, "compute_late_bound")
X(ComputeLateReach, "compute_late_reach")
X(ComputeLateLeaseEnd, "compute_late_lease_end")
// Storage bindings through a window (LeaseDirectStorage): what lies behind the bytes the program can write is not leased, for it only stores there
X(LeaseTailFree, "lease_tail_free")
X(LeaseTailFreeKib, "lease_tail_free_kib")
X(LeaseLookSame, "lease_look_same") // Draws' bounds, the second look (LookAgain): the end is the same or shorter
X(LeaseLookOther, "lease_look_other") // ... another pointer or a larger end: all of the binding is leased and told as written
X(LeaseLookUnread, "lease_look_unread") // ... something of it is not to be read there (below): told as at the first look, the tail is leased as read
X(LeaseUnreadUniform, "lease_unread_uniform") // By kind, each word: a uniform buffer bound from a window or a buffer copy
X(LeaseUnreadImage, "lease_unread_image") // ... whose bytes an image has newer
X(LeaseUnreadIndex, "lease_unread_index") // ... the indices
X(LeaseUnreadSlot, "lease_unread_slot") // Told reaches cut by the size word of the binding's slot, read once
X(LeaseTailNothing, "lease_tail_nothing") // It only stores, but this time nothing, or the mapping moved: leased as read, as ever
X(LeaseTailNothingKib, "lease_tail_nothing_kib")
X(LeaseTailMayLoad, "lease_tail_may_load") // Written bindings whose rest stays leased as read: the program loads, or may
X(LeaseTailMayLoadKib, "lease_tail_may_load_kib")
X(LeaseTailByMemory, "lease_tail_by_memory") // ... or it only stores, but how far rests on guest memory (StoresOnly::by_memory)
X(LeaseTailByMemoryKib, "lease_tail_by_memory_kib")
// CPU render conditions: preliminary dirty flushes; then one decision per mapped read piece.
X(CondReadDirty, "cond_read_dirty")
X(CondReadGuard, "cond_read_guard")
X(CondReadDirect, "cond_read_direct")
X(CondReadMapping, "cond_read_mapping")
X(CondReadBook, "cond_read_book")
X(CondReadMemory, "cond_read_memory")
// Index buffers whose copy lacks bytes (GeometryFromWindow): the chip wrote them in this picture or the last, a window is tried; else the copy is loaded
X(IndexWindowLately, "index_window_lately")
X(IndexWindowLatelyBytes, "index_window_lately_bytes")
X(IndexCopyLoaded, "index_copy_loaded")
X(IndexCopyLoadedBytes, "index_copy_loaded_bytes")
X(IndexWindowEndsPass, "index_window_ends_pass") // Window writes over an index list that a draw of the open pass reads: the pass ends
X(IndexWindowGap, "index_window_gap") // ... that only fell between two such lists: it goes on
// Buffer::MarkUsage, diagnosis form: a copy's 16 uses still full behind the purge; of these all of one command buffer; ... and those in the order of their begins; pairs merged
X(UseListFull, "use_list_full")
X(UseListOneTick, "use_list_one_tick")
X(UseListOrdered, "use_list_ordered")
X(UseListMerges, "use_list_merges")
// Dispatches with PointerWords, in Result order; then still-open ticks a pointer read did not wait for.
X(PtrProofStood, "ptr_proof_stood")
X(PtrProofDriver, "ptr_proof_driver")
X(PtrProofOverlap, "ptr_proof_overlap")
X(PtrProofInput, "ptr_proof_input")
X(PtrProofAlignment, "ptr_proof_alignment")
X(PtrProofWrap, "ptr_proof_wrap")
X(PtrProofNoHolder, "ptr_proof_no_holder")
X(PtrProofNoRange, "ptr_proof_no_range")
X(PtrProofNoStamp, "ptr_proof_no_stamp")
X(PtrWaitAvoided, "ptr_wait_avoided")
#endif

#undef X_WHEN
