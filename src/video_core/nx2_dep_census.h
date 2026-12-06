// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <memory>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan.h"

// EDEN_NX2_DEP_CENSUS=<file> (diagnostic, off by default; depcensus 2026-12-03): once <file>
// exists (the harness's perf trigger, the same file as KK's MESA_KK_STATS_SEQ_TRIGGER, KK patches
// 0209/0210), the next ~12 presents of recorded GPU work are written to <file>.dep.jsonl, one
// line per operation in recording order: a render pass instance, or one command outside a pass
// (dispatch, copy, fill, clear, blit, resolve, query copy or reset). Each line holds the
// operation's tag and the resources it reads and writes: buffer byte ranges (with the provable
// reach of guessed storage buffer sizes, as the GPU census's barrier classes), image
// subresources (mip and layer ranges) and query slots. The worker thread hands each operation's
// tag to the driver (kk_seq_set_tag) right before its Vulkan command, so every encoder in KK's
// kkseq dump names the operations it holds; tools offline join the two and derive the data
// dependency edges between encoders. Nothing is changed: no barrier, no command, no state.
//
// Sources: the worker's vk::CommandBuffer calls (copies, clears, blits, query commands, vertex,
// index and indirect buffers, render pass begins and ends) and, for descriptors, the recording
// thread's captures (Scheduler::BeginDepCapture .. DepAttach for guest draws and dispatches,
// render pass attachments in Scheduler::BeginRenderPassImpl), carried to the worker by commands
// that touch no Vulkan state.
//
// EDEN_NX2_DEP_EDGES=off|safe|full (default full; overlap since 2026-12-03) is the source of KosmicKrisp's
// dependency mode (MESA_KK_DEP_FENCES, KK patch 0209; both switches are needed and name the
// same mode). Per worker command buffer it tracks which earlier operation last wrote or read
// every buffer range and image subresource, and hands the driver, before each render pass
// begin, dispatch, copy, fill, clear, blit, resolve and query pool reset or copy, the command's
// operation tag and the tags of the earlier operations of the command buffer it conflicts with
// (kk_dep_begin after vkBeginCommandBuffer, kk_dep_op before the command), and before a draw
// the further producers of its pass (kk_dep_add). The driver then lets encoders wait only on
// their producers instead of on the queue's stages; it orders attachments and occlusion query
// slots itself and ends every command buffer drained, so edges never cross command buffers.
// - Draws: the worker reads a draw's accesses from the descriptor payload of its configure
//   command (WorkerDrawPayload: a table per pipeline says what each entry is, the driver's
//   kk_dep_view names a view's image and range) and from its index, vertex, indirect, count
//   and predicate bindings, each once per render pass instance (buffer ranges widened to
//   64 KiB granules). Nothing is handed on for a draw that reads nothing new. The recording
//   thread only notices descriptors over memory the payload cannot name.
// - Unknown (the driver waits for all earlier work and all later work waits for it): a pass
//   whose attachments are unknown, a draw or dispatch without a complete descriptor capture, a
//   draw that writes a buffer or image, transform feedback.
// - A storage buffer access counts to the end of its bound range, also when the guest's size
//   was guessed: the driver's bounds checks keep every access inside the bound range
//   (KosmicKrisp bounds every storage buffer access by its descriptor's range; the renderer
//   needs robustBufferAccess for the edges). Index, indirect, count and predicate data whose
//   producer wrote an open-ended range: the consumer waits for all earlier work.
// EDEN_NX2_DEP_VERIFY=1 (diagnostic) also runs the census capture (exact ranges, every draw)
// and checks that every conflict it finds is covered by the edges handed on (through the
// earlier operations' own edges); "dep edges" log lines count the misses, which must stay 0.
namespace VideoCommon::DepCensus {

/// EDEN_NX2_DEP_CENSUS is set or EDEN_NX2_DEP_EDGES is not off (read once).
[[nodiscard]] bool Enabled() noexcept;
/// EDEN_NX2_DEP_EDGES: 0 off, 1 safe, 2 full (read once).
[[nodiscard]] u32 EdgeLevel() noexcept;
/// EDEN_NX2_DEP_VERIFY=1 with the edges on (read once).
[[nodiscard]] bool EdgesVerify() noexcept;
/// Buffer ranges of draws are tracked in granules of this many bits.
inline constexpr u32 GRANULE_SHIFT = 16;
/// A draw's configure command (Scheduler::EndDepFastDraw): it carries a descriptor payload; the
/// payload describes every access (no descriptor over memory it cannot name).
inline constexpr u8 DRAW_CAPTURED = 1;
inline constexpr u8 DRAW_COMPLETE = 2;
/// What one entry of a draw's descriptor payload is (a table per pipeline, one byte per entry):
/// a VkDescriptorBufferInfo, a VkDescriptorImageInfo, a VkBufferView (taken as written, as the
/// buffer cache binds texture and image buffers), and whether the shader writes through it.
inline constexpr u8 PAYLOAD_BUFFER = 1;
inline constexpr u8 PAYLOAD_VIEW = 2;
inline constexpr u8 PAYLOAD_TEXEL = 3;
inline constexpr u8 PAYLOAD_KIND_MASK = 0x7f;
inline constexpr u8 PAYLOAD_WRITE = 0x80;

/// The worker thread is inside the dump window (any thread reads it; hooks check the thread).
extern std::atomic<bool> g_on;
/// The command buffer the next hook call records into (set by the vk::CommandBuffer hook).
extern thread_local VkCommandBuffer t_cmd;

/// One resource access. Buffers: key VkBuffer (1: guest memory by host address), [begin, end)
/// bytes, reach_end the provable end (end when the size is exact), unproven: a guessed size
/// without one. Images: key VkImage, [begin, end) mip levels, [layer_begin, layer_end) layers.
/// Queries: key VkQueryPool, [begin, end) query slots.
struct Access {
    enum Type : u8 { Buffer, Image, Query };
    u64 key;
    u64 begin;
    u64 end;
    u64 reach_end;
    u32 layer_begin;
    u32 layer_end;
    u8 type;
    bool write;
    bool unproven;
    /// Read as index, indirect, count or predicate data (EDEN_NX2_DEP_EDGES)
    bool strict = false;
};

/// A draw's or dispatch's descriptor accesses, captured on the recording thread.
struct Capture {
    std::vector<Access> accesses;
    /// Every descriptor noted its access
    bool complete = false;
};

/// Direct guest memory windows (vk_direct_memory.h, registered while EDEN_NX2_DEP_CENSUS is
/// set): a buffer access through one is keyed as guest memory by host address (key 1), as the
/// dispatch hazard keys of direct storage buffers, so both views of the same bytes meet.
void RegisterWindow(VkBuffer buffer, u64 host_base, u64 size);
void UnregisterWindow(VkBuffer buffer);
/// Rekeys a buffer access through a window (any thread).
void KeyBuffer(Access& access);

/// Recording thread, at a submit: opens the window once the trigger file exists, closes it
/// ~12 presents later. Returns +1 to start, -1 to stop, 0 for nothing (the caller records
/// WorkerStart/WorkerStop in order).
int RecordTick() noexcept;

/// Worker thread commands (in recording order).
void WorkerStart();
void WorkerStop();
/// The next render pass begin's attachments.
void WorkerPassAttach(const std::vector<Access>& attachments);
/// The next draw's (compute: dispatch's) descriptor accesses; `sticky`: every dispatch call until
/// other work takes them (a split first-workgroup dispatch).
void WorkerAttach(const std::shared_ptr<Capture>& capture, bool compute, bool sticky);
/// EDEN_NX2_DEP_EDGES: the next draw's descriptor payload (`count` entries of `stride` bytes,
/// `kinds` says what each is: PAYLOAD_*) and its verdict (DRAW_*; without DRAW_COMPLETE the
/// payload is not read). The draw hook reads the accesses new to its pass from it. And the next dispatch's
/// accesses (`sticky` as above).
void WorkerDrawPayload(const u8* kinds, const void* entries, u32 count, u32 stride, u8 flags);
void WorkerDispatchAccesses(const std::vector<Access>& accesses, bool complete, bool sticky);
/// The guest dispatch command the accesses were attached for has run (or was skipped): no later
/// dispatch takes them.
void WorkerDispatchDone();

// vk::CommandBuffer hooks: called while g_on, before the Vulkan command (HookBegin: after
// vkBeginCommandBuffer).
void HookBegin();
void HookEndConditionalRendering();
void HookBeginRenderPass();
void HookEndRenderPass();
void HookClearAttachments();
void HookEnd(); ///< vkEndCommandBuffer
void HookDraw(VkBuffer indirect, VkDeviceSize offset, u32 draw_count, u32 stride,
              VkBuffer count_buffer, VkDeviceSize count_offset, bool indexed, u32 index_count,
              u32 first_index, u32 vertex_count, u32 first_vertex);
void HookDispatch(VkBuffer indirect, VkDeviceSize offset);
void HookBindIndexBuffer(VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
void HookBindVertexBuffers(u32 first, u32 count, const VkBuffer* buffers,
                           const VkDeviceSize* offsets, const VkDeviceSize* sizes);
void HookCopyBuffer(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> regions);
void HookCopyImage(VkImage src, VkImage dst, std::span<const VkImageCopy> regions);
void HookCopyBufferToImage(VkBuffer src, VkImage dst, std::span<const VkBufferImageCopy> regions);
void HookCopyImageToBuffer(VkImage src, VkBuffer dst, std::span<const VkBufferImageCopy> regions);
void HookFillBuffer(VkBuffer dst, VkDeviceSize offset, VkDeviceSize size);
void HookClearColorImage(VkImage image, std::span<const VkImageSubresourceRange> ranges);
void HookBlitImage(VkImage src, VkImage dst, std::span<const VkImageBlit> regions);
void HookResolveImage(VkImage src, VkImage dst, std::span<const VkImageResolve> regions);
void HookBeginQuery(VkQueryPool pool, u32 query);
void HookEndQuery(VkQueryPool pool, u32 query);
void HookResetQueryPool(VkQueryPool pool, u32 first, u32 count);
void HookCopyQueryPoolResults(VkQueryPool pool, u32 first, u32 count, VkBuffer dst,
                              VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags);
void HookBindTransformFeedback(u32 first, u32 count, const VkBuffer* buffers,
                               const VkDeviceSize* offsets, const VkDeviceSize* sizes);
void HookBeginTransformFeedback();
void HookConditionalRendering(VkBuffer buffer, VkDeviceSize offset);

} // namespace VideoCommon::DepCensus
