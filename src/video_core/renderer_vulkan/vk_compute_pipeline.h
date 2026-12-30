// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/pointer_words.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

class Device;
class PipelineStatistics;
class Scheduler;

/// Set by the thread that creates a compute pipeline only so the driver's disk caches hold it
/// (the shader precache; synchronous build): KosmicKrisp then keeps it out of its pipeline
/// archive. Runtime creates never set it.
inline thread_local bool compute_pipeline_warm_up = false;

class ComputePipeline {
public:
    [[nodiscard]] u64 ShaderHash() const noexcept { return shader_hash; }

    /// EDEN_NX2_COH_CENSUS (nx2_coh_census.h): the pipeline's descriptors in the order Configure
    /// notes them (made at the first call; null when the variable is unset).
    [[nodiscard, gnu::noinline]] const VideoCommon::CohCensus::SiteTable* CohSites() noexcept;
    [[nodiscard]] const Shader::Info& Info() const noexcept { return info; }
    Shader::PointerWords pointer_words; ///< From this module's final SPIR-V, rebuilt with the pipeline.
    /// Global stores whose address could not be tracked to a storage buffer (provenance).
    [[nodiscard]] u32 UntrackedGlobalWrites() const noexcept {
        return info.untracked_global_writes;
    }
    /// Detected by FirstWorkgroupInitPass: built with
    /// VK_PIPELINE_CREATE_DISPATCH_BASE_BIT so a direct dispatch can run workgroup 0 alone
    /// before the others (vk_rasterizer.cpp).
    [[nodiscard]] bool SplitFirstWorkgroup() const noexcept {
        return split_first_wg;
    }
    /// Bit m (1-7): the split covers grids with more than one workgroup exactly along the axes
    /// in mask m (bit k of m is axis k).
    [[nodiscard]] u8 SplitFirstWorkgroupAxisMasks() const noexcept {
        return split_first_wg_axis_masks;
    }
    explicit ComputePipeline(const SessionStop& session_stop, const Device& device, Scheduler& scheduler, vk::PipelineCache& pipeline_cache,
                             DescriptorPool& descriptor_pool,
                             GuestDescriptorQueue& guest_descriptor_queue,
                             DescriptorBufferRing& descriptor_buffer_ring,
                             Common::ThreadWorker* thread_worker,
                             PipelineStatistics* pipeline_statistics,
                             VideoCore::ShaderNotify* shader_notify, const Shader::Info& info,
                             vk::ShaderModule spv_module, u64 shader_hash,
                             std::shared_ptr<VideoCommon::PipelineLog::Build> build_log = {});

    ComputePipeline& operator=(ComputePipeline&&) noexcept = delete;
    ComputePipeline(ComputePipeline&&) noexcept = delete;

    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(const ComputePipeline&) = delete;

    [[nodiscard]] bool Configure(Tegra::Engines::KeplerCompute& kepler_compute,
                                 Tegra::MemoryManager& gpu_memory, Scheduler& scheduler,
                                 BufferCache& buffer_cache, TextureCache& texture_cache);

    /// Runs `callback` once the driver compile is over: now if it is, else on the thread that
    /// finishes it. Once.
    void OnBuilt(std::function<void()> callback);

    /// Built with a pipeline. Read on the command side, after the build wait recorded first.
    bool IsBound() const noexcept {
        return static_cast<bool>(pipeline);
    }

    /// The driver compile is over and gave a pipeline: a dispatch recorded now runs.
    [[nodiscard]] bool IsBuiltAndBound() const noexcept {
        return is_built.load(std::memory_order::acquire) && !BuildFailed();
    }

    /// The driver compile failed: dispatches are skipped (pipeline_failed_dispatches).
    [[nodiscard]] bool BuildFailed() const noexcept {
        return build_failed.load(std::memory_order::acquire);
    }

    /// The scheduler can see is_built before the worker finishes notifying under build_mutex.
    /// A rebuild or retirement must also observe that unlock before reclaiming the pipeline.
    [[nodiscard]] bool BuildOver() noexcept {
        if (!is_built.load(std::memory_order::acquire)) {
            return false;
        }
        std::unique_lock lock{build_mutex, std::try_to_lock};
        return lock.owns_lock();
    }

    /// Only translations with local instructions are scoped to a dispatch layout.
    std::optional<u64> local_layout;
    /// Slow lookup: unbound slots, or a failed boot build to retry from live state.
    std::atomic_bool check_dispatch{};
    bool from_record{};

    /// Native programs (upstream 6645721f2c, 0e4bed82a9): pointer slots left unbound at
    /// translation, null or unmapped plain slots and pointer-table entries
    /// (Shader::Environment::UnboundStoragePointerSlots), the slots bound as storage buffer
    /// pointers (MappedStoragePointerKeys) and how often this key was translated again.
    std::vector<Shader::StoragePointerSlot> unbound_pointer_slots;
    std::vector<u64> mapped_pointers;
    u32 pointer_rebuilds{};
    /// Its rebuild while the driver compiles it: this pipeline keeps running until then
    /// (upstream af5b4e2a73: waiting in the dispatch froze every channel for 2-3 s).
    std::unique_ptr<ComputePipeline> pending_rebuild;

private:
    const SessionStop& session_stop;
    const Device& device;
    vk::PipelineCache& pipeline_cache;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    Shader::Info info;
    /// A texture handle word is a storage buffer's address (VideoCommon::HasStoragePointerHandle):
    /// those handles bind the null view and sampler.
    bool storage_pointer_handles{};
    u64 shader_hash{};
    const VideoCommon::CohCensus::SiteTable* coh_sites{};
    /// Nx2Diag: storage bindings already reported smaller than the shader reaches (bit = index).
    std::atomic<u64> small_ssbo_reported{};
    /// Nx2Diag: the shader stores through untracked pointers with no buffer to route them to.
    u64 never_loaded{}; ///< StorageBufferDescriptor::never_loaded, by index
    Shader::StoresOnly stores_only;
    bool untracked_stores_dropped{};
    bool split_first_wg{};
    u8 split_first_wg_axis_masks{};
    bool warned_shared_spill_indirect{};
    u32 num_descriptor_entries{};

    VideoCommon::ComputeUniformBufferSizes uniform_buffer_sizes{};

    vk::ShaderModule spv_module;
    vk::DescriptorSetLayout descriptor_set_layout;
    bool uses_push_descriptor{false};
    bool uses_descriptor_buffer{false};
    DescriptorBufferLayout descriptor_buffer_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;

    /// EDEN_NX2_PIPELINE_LOG record of this build, null when the log is off.
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log;

    /// The driver compile on the pipeline workers, null when it ran in the constructor.
    std::shared_ptr<PipelineBuildJob> build_job;
    /// OnBuilt's callback while the compile runs (build_mutex).
    std::function<void()> on_built;

    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false};
    std::atomic_bool build_failed{false};
};

} // namespace Vulkan
