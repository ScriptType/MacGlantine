// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <optional>
#include <span>

#include "video_core/query_cache/query_cache_base.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
namespace VideoCore {
class RasterizerInterface;
}

namespace VideoCommon {
class StreamerInterface;
}

namespace Tegra {
class GPU;
}

namespace Vulkan {
class Device;
class Scheduler;
class StagingBufferPool;

/// EDEN_NX2_OCCL_CHECK=n > 1 (diagnostic): extra submits at draw, dispatch and copy ends inside an
/// open Z-pass epoch (Scheduler::SubmitIfRequested). OcclCheckStress: the mode is on;
/// OcclCheckStressSubmit, called for each eligible end: whether this one submits (every n-th).
[[nodiscard]] bool OcclCheckStress();
[[nodiscard]] bool OcclCheckStressSubmit();

struct QueryCacheRuntimeImpl;

class QueryCacheRuntime {
public:
    explicit QueryCacheRuntime(VideoCore::RasterizerInterface* rasterizer,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Vulkan::BufferCache& buffer_cache_, const Device& device_,
                               const MemoryAllocator& memory_allocator_, Scheduler& scheduler_,
                               StagingBufferPool& staging_pool_,
                               ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                               DescriptorPool& descriptor_pool, TextureCache& texture_cache_);
    ~QueryCacheRuntime();

    template <typename SyncValuesType>
    void SyncValues(std::span<SyncValuesType> values, VkBuffer base_src_buffer = VkBuffer{});

    void Barriers(bool is_prebarrier);

    /// EDEN_NX2_OCCL_CHECK: the copies SyncValues recorded in this WFI (every streamer), noted
    /// only with the checker on: null when it is off. `check`: an in-stream Z-pass value (the
    /// Z-pass streamer marks its own after SyncValues).
    struct QueryCopy {
        DAddr address;       ///< Guest address of the value
        DAddr end;           ///< End of what its copies may write (value slot, a timestamp)
        VkBuffer buffer;     ///< The value copy's destination
        VkDeviceSize offset;
        size_t query;        ///< The streamer's query
        u32 width;           ///< The guest's width (4, or 8 before a timestamp)
        bool check;
    };
    std::vector<QueryCopy>* QueryCopyLog();

    /// EDEN_NX2_OCCL_CHECK: the bytes the GPU copy of the Z-pass report `query` wrote (read back
    /// right after Barriers(false)) and their width, once that readback is done; consumed.
    std::optional<std::pair<u64, u32>> TakeQueryCopySnapshot(size_t query);

    void EndHostConditionalRendering();

    void PauseHostConditionalRendering();

    void ResumeHostConditionalRendering();

    /// Conditional mode (both u32 words at `address` nonzero) on the GPU, for a report value
    /// QueryCacheBase found in stream. False (host conditional rendering ended): the CPU compares.
    bool HostConditionalRenderingCompareValue(DAddr address);

    /// A GPU predicate is set (draws and clears in render passes are predicated by it).
    bool HostConditionalRenderingSet() const;

    /// HostConditionalRenderingSet at async skip level 1: a counted draw under a GPU predicate
    /// then waits for its unbuilt pipeline (RasterizerVulkan::PrepareDraw). False at level 2.
    bool CountedDrawWaitsForPredicate() const;

    /// EDEN_NX2_COND_HOIST=verify: compares the checks whose command buffers are done (per frame,
    /// and after the final Finish, which `report` logs the run's totals after).
    void DrainHoistChecks(bool report = false);

    /// Hoisted GPU predicates: the set predicate was resolved ahead of the submission and is not
    /// running: a plain draw may take it as its instance count (HoistedDrawArgs).
    bool HoistedPredicateIdle() const;

    /// The draw's indirect command (VkDrawIndirectCommand, or VkDrawIndexedIndirectCommand when
    /// `indexed`) in a slot whose instance count the upload command buffer copies from the
    /// predicate's flag (1 = draw). None (no free slot): the draw takes the predicate.
    std::optional<std::pair<VkBuffer, u32>> HoistedDrawArgs(bool indexed, u32 count, u32 first,
                                                            u32 vertex_offset,
                                                            u32 first_instance);

    /// Hoist dry run: the kind of work a draw or clear about to resume the predicate is.
    enum class HcrUse : u8 { Draw, Instanced, Mesh, Indirect, Clear, Texture };
    /// Counts the first consumer of the predicate set last (cond_use_*, cond_hoist_draw).
    void NoteHostConditionalUse(HcrUse use);

    /// IfEqual/IfNotEqual of the u64 values at `first` and `second` on the GPU, for operands
    /// QueryCacheBase found landed or written into the cache buffer in stream (`*_in_stream`).
    /// False (host conditional rendering ended) when it can't be exact: the CPU compares.
    bool HostConditionalRenderingCompareReports(DAddr first, DAddr second, bool first_in_stream,
                                                bool second_in_stream, bool equal);

    VideoCommon::StreamerInterface* GetStreamerInterface(VideoCommon::QueryType query_type);

    void Bind3DEngine(Tegra::Engines::Maxwell3D* maxwell3d);

    /// Timestamps of query values copied into direct memory (QueryCacheBase).
    void SetGpu(Tegra::GPU& gpu);

    /// A release into direct guest memory (direct storage buffers): recorded as a copy into its
    /// window, in order with the GPU work around it, and noted as a pending GPU write (class G).
    /// False when [addr, addr + data.size()) is not direct: the caller writes guest memory.
    bool DirectWrite(DAddr addr, std::span<const u8> data);

    template <typename Func>
    void View3DRegs(Func&& func);

private:
    /// Resolves the predicate on the GPU from the cache buffer at `address`: the 8 bytes there
    /// against `compare_value`, or (none) the u64 at address against the one at address + 16,
    /// or with `compare_to_zero` the Conditional mode test of the 8 bytes.
    void HostConditionalRenderingCompareBCImpl(DAddr address, bool is_equal,
                                               bool compare_to_zero = false,
                                               std::optional<u64> compare_value = std::nullopt);
    friend struct QueryCacheRuntimeImpl;
    std::unique_ptr<QueryCacheRuntimeImpl> impl;
};

struct QueryCacheParams {
    using RuntimeType = typename Vulkan::QueryCacheRuntime;
};

using QueryCache = VideoCommon::QueryCacheBase<QueryCacheParams>;

} // namespace Vulkan
