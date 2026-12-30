// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
struct NativeIndirectProof;
}

namespace Vulkan {

struct GraphicsPipelineCacheKey {
    std::array<u64, 6> unique_hashes;
    FixedPipelineState state;

    size_t Hash() const noexcept;

    bool operator==(const GraphicsPipelineCacheKey& rhs) const noexcept;

    bool operator!=(const GraphicsPipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }

    size_t Size() const noexcept {
        return sizeof(unique_hashes) + state.Size();
    }
};
static_assert(std::has_unique_object_representations_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<GraphicsPipelineCacheKey>);

} // namespace Vulkan

namespace std {
template <>
struct hash<Vulkan::GraphicsPipelineCacheKey> {
    size_t operator()(const Vulkan::GraphicsPipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};
} // namespace std

namespace Vulkan {

/// SPIR-V modules of the graphics stages, null for unused stages. Shared by the pipelines whose
/// keys differ only in state the shaders do not see (ShaderReuseCache).
using GraphicsShaderModules =
    std::array<vk::ShaderModule, Tegra::Engines::Maxwell3D::Regs::MaxShaderStage>;

class Device;
class PipelineStatistics;
class RenderPassCache;
class RescalingPushConstant;
class RenderAreaPushConstant;
class Scheduler;

/// No-attachment render passes: the extent from the origin that a draw with the current registers can
/// touch, rounded up: the union of its viewports (all with `multi_viewport`, a shader writing the
/// viewport index or mask, else viewport 0) each within its scissor. Only filled triangles from
/// vertex shaders alone (`vertex_only`: no tessellation, geometry, task or mesh stage) without
/// conservative rasterization are bounded by the viewport, others by the scissor. 1x1 with
/// rasterizer discard; u32 max where nothing bounds it. Defined in vk_rasterizer.cpp, next to
/// GetViewportState and GetScissorState.
[[nodiscard]] VkExtent2D NoAttachmentDrawArea(const Device& device,
                                              const Tegra::Engines::Maxwell3D& maxwell3d,
                                              bool is_rescaling, bool multi_viewport,
                                              bool vertex_only);

/// Set by the thread that creates a graphics pipeline only so the driver's disk caches hold it
/// (the shader precache; synchronous build): KosmicKrisp then keeps it out of its pipeline
/// archive. Such a pipeline is destroyed before play: a live one would be handed to a runtime
/// create with the same driver key, which then goes unrecorded. Runtime creates never set it.
inline thread_local bool graphics_pipeline_warm_up = false;

class GraphicsPipeline {
    static constexpr size_t NUM_STAGES = Tegra::Engines::Maxwell3D::Regs::MaxShaderStage;

public:
    explicit GraphicsPipeline(
        const SessionStop& session_stop, Scheduler& scheduler, BufferCache& buffer_cache,
        TextureCache& texture_cache, vk::PipelineCache& pipeline_cache,
        VideoCore::ShaderNotify* shader_notify, const Device& device, DescriptorPool& descriptor_pool,
        GuestDescriptorQueue& guest_descriptor_queue,
        DescriptorBufferRing& descriptor_buffer_ring, Common::ThreadWorker* worker_thread,
        PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
        const GraphicsPipelineCacheKey& key,
        std::shared_ptr<const GraphicsShaderModules> modules,
        std::shared_ptr<const std::array<Shader::Info, NUM_STAGES>> infos,
        std::shared_ptr<VideoCommon::PipelineLog::Build> build_log = {});

    bool HasDynamicVertexInput() const noexcept { return key.state.dynamic_vertex_input; }
    [[nodiscard]] const GraphicsPipelineCacheKey& CacheKey() const noexcept { return key; }
    /// `proof` (meaningful when it accepts): the checks it made (VideoCore::NativeIndirectProof).
    bool SupportsNativeIndirectParameters(const Tegra::Engines::Maxwell3D& engine,
                                          Tegra::MemoryManager& memory,
                                          VideoCore::NativeIndirectProof* proof = nullptr) const;
    bool SupportsAlphaToCoverage() const noexcept {
        return fragment_has_color0_output;
    }

    bool SupportsAlphaToOne() const noexcept {
        return fragment_has_color0_output;
    }

    /// Colour components of a render target the fragment shader writes (VkColorComponentFlags).
    /// Only the static write mask uses it: KK keeps blending static (no EDS3 blend); the dynamic
    /// mask of upstream 79c151694a is left out until a host with EDS3 blending matters.
    /// EDEN_NX2_BOOK=paper+cover=N.plant: this pipeline once more, but each target's colour write mask without `left_out`. Null: not
    /// to be had (not built yet, or the driver takes the masks from the command buffer). The caller owns it.
    [[nodiscard]] vk::Pipeline CoverVariant(RenderPassCache& render_passes, const std::array<u8, 8>& left_out);
    [[nodiscard]] VkColorComponentFlags ColorOutputMask(size_t render_target) const noexcept {
        return (color_output_mask >> (render_target * 4)) & 0xF;
    }

    /// True when the fragment stage reads a flat generic input (its value comes from the
    /// provoking vertex).
    bool FragmentReadsFlatInputs() const noexcept {
        return fragment_reads_flat_inputs;
    }

    /// True when no stage writes memory or images: skipping the draw only loses attachment output.
    [[nodiscard]] bool WritesOnlyAttachments() const noexcept;

    /// The stages' shader infos (draw-prep write signatures).
    [[nodiscard]] std::span<const Shader::Info> StageInfos() const noexcept {
        return stage_infos;
    }
    /// The stages whose bindings Configure sets (bit per stage, its Spec): the others keep the
    /// last pipeline's (draw-prep write signatures).
    [[nodiscard]] u8 ConfiguredStages() const noexcept {
        return configured_stages;
    }
    /// The stages whose storage and texel bindings Configure replaces: all five (its Spec's are
    /// bound again, the others' emptied).
    static constexpr u8 ReplacedStages() noexcept {
        return static_cast<u8>((1U << NUM_STAGES) - 1);
    }
    /// ConfiguredStages of a pipeline that would be made of these shaders.
    [[nodiscard]] static u8 SpecStages(const GraphicsShaderModules& modules,
                                       const std::array<Shader::Info, NUM_STAGES>& infos);

    /// Pipeline log: a native draw met the pipeline unbuilt at guest present `present`; whether
    /// it could have been skipped, and whether it was.
    void NoteUnbuiltDraw(bool skippable, bool skipped, u64 present) noexcept {
        if (!build_log) {
            return;
        }
        VideoCommon::PipelineLog::NoteUnbuiltDraw(*build_log, skipped, present);
        if (!skippable) {
            build_log->skippable.store(0, std::memory_order_relaxed);
            build_log->rejects.fetch_or(
                std::exchange(VideoCommon::PipelineLog::predicate_wait_reject, 0),
                std::memory_order_relaxed);
            return;
        }
        u8 unset = 2;
        build_log->skippable.compare_exchange_strong(unset, 1, std::memory_order_relaxed);
    }

    [[nodiscard]] bool HasBuildLog() const noexcept {
        return build_log != nullptr;
    }

    bool UsesExtendedDynamicState() const noexcept {
        return key.state.extended_dynamic_state != 0;
    }

    /// Switch 2 task/mesh pipeline: drawn with vkCmdDrawMeshTasksEXT.
    [[nodiscard]] bool IsMeshPipeline() const noexcept {
        return stage_infos[0].is_task || stage_infos[0].is_mesh;
    }
    GraphicsPipeline& operator=(GraphicsPipeline&&) noexcept = delete;
    GraphicsPipeline(GraphicsPipeline&&) noexcept = delete;

    GraphicsPipeline& operator=(const GraphicsPipeline&) = delete;
    GraphicsPipeline(const GraphicsPipeline&) = delete;

    void AddTransition(GraphicsPipeline* transition);

    bool Configure(bool is_indexed) {
        return configure_func(this, is_indexed);
    }

    [[nodiscard]] GraphicsPipeline* Next(const GraphicsPipelineCacheKey& current_key) noexcept {
        if (key == current_key) {
            return this;
        }
        const auto it{std::find(transition_keys.begin(), transition_keys.end(), current_key)};
        return it != transition_keys.end() ? transitions[std::distance(transition_keys.begin(), it)]
                                           : nullptr;
    }

    /// Runs `callback` once the driver compile is over: now if it is, else on the thread that
    /// finishes it. Once.
    void OnBuilt(std::function<void()> callback);

    /// Acquire: a built pipeline's handle is read after it. Also false while a built pipeline's
    /// draw is decided with its pair (SuspendForPairDrop). One load of one flag, as before the
    /// pair ledger: the functions it is inlined into keep the control flow their PGO profiles
    /// match.
    [[nodiscard]] bool IsBuilt() const noexcept {
        return drawable.load(std::memory_order::acquire);
    }

    /// Pair ledger (ProbePairDrop, GPU thread): the draw being decided belongs to an object
    /// whose other pass was dropped, so the pipeline counts as unbuilt until RasterizerVulkan::
    /// PrepareDraw's unbuilt-draw decision is over, also when its build finishes meanwhile.
    /// Whatever that decision is, it resumes the pipeline before anything else looks (the
    /// ledger's EndPairSuspension).
    void SuspendForPairDrop() noexcept {
        std::scoped_lock lock{build_mutex};
        pair_held = true;
        drawable.store(false, std::memory_order::relaxed);
    }

    /// True when the pipeline is built.
    bool ResumeFromPairDrop() noexcept {
        std::scoped_lock lock{build_mutex};
        pair_held = false;
        const bool built = is_built.load(std::memory_order::relaxed);
        drawable.store(built, std::memory_order::release);
        return built;
    }

    /// The driver compile failed. Its draws are skipped and counted (pipeline_failed_draws),
    /// never run with the pipeline bound before.
    [[nodiscard]] bool BuildFailed() const noexcept {
        return build_failed.load(std::memory_order::acquire);
    }

    /// The last Configure was recorded before the build finished (GPU thread): its draw must
    /// check on the command side whether the build failed.
    [[nodiscard]] bool ConfigureWaitedForBuild() const noexcept {
        return configure_waited;
    }

    /// After a Configure that succeeded: the render targets its draw writes once it is recorded
    /// with a count known not to be zero and outside a GPU predicate (colour slots 0-7, bit 8
    /// depth/stencil; may be none: the draw's storage image writes still happen). Never none for
    /// a draw that may write: such an image would have no number, as if guest memory had its bytes.
    /// NoCertainWrites when the draw may still be dropped (recorded before the pipeline's build
    /// finished). Computed on demand (the rasterizer asks only for the first draws of a frame
    /// into a set of targets), so Configure itself does nothing for it.
    static constexpr u32 NoCertainWrites = ~0U;
    [[nodiscard]] u32 CertainWriteSlots() const noexcept;
    /// EDEN_NX2_COH_CENSUS: the colour outputs the fragment shader stores (bit n: output n;
    /// with dual-source blending only output 0), for the oracle's own account of what a draw
    /// writes.
    [[nodiscard]] u32 FragmentColorOutputs() const noexcept;
    /// ... whether a shader of the pipeline chooses the viewport (and scissor) of what it draws.
    [[nodiscard]] bool ChoosesViewport() const noexcept {
        return std::ranges::any_of(stage_infos, [](const Shader::Info& info) {
            return info.stores[Shader::IR::Attribute::ViewportIndex] ||
                   info.stores[Shader::IR::Attribute::ViewportMask];
        });
    }

    /// The pipeline log's rej= column: why CanSkipUnbuiltNativeDraw kept a draw of the unbuilt
    /// pipeline waiting (GPU thread; all such draws' reasons).
    void NoteUnbuiltRejects(u64 rejects) const noexcept {
        if (build_log) {
            build_log->rejects.fetch_or(rejects, std::memory_order_relaxed);
        }
    }

    /// A draw met the unbuilt pipeline (GPU thread, PipelineCache::BuiltPipeline): build it at
    /// demand priority, unless such draws may still be dropped (LeaveMetBuildBackground). The
    /// same test and call as before BuildAdmission, on another pointer: BuiltPipeline, which
    /// this and Promote are inlined into, keeps the control flow its PGO profile matches.
    void PromoteBuild() {
        if (met_job) {
            met_job->Promote();
        }
    }

    /// BuildAdmission, a native (Switch 2) pipeline: async shader building may drop the draws
    /// that meet it unbuilt, so meeting it promotes nothing; a draw that waits does
    /// (PromoteWaitedBuild). Before the pipeline is handed to the GPU thread.
    void LeaveMetBuildBackground() noexcept {
        met_job.reset();
    }

    /// A draw waits for the unbuilt pipeline (GPU thread): build it at demand priority.
    void PromoteWaitedBuild() {
        if (build_job) {
            build_job->Promote();
        }
    }

    /// Async shader building dropped a draw of the unbuilt pipeline (GPU thread, BuildAdmission:
    /// its build stays background work). Once its draws were dropped for a second the build is
    /// promoted: it then queues with the builds draws wait for instead of behind all of them.
    void NoteDroppedDraw() {
        const auto now = std::chrono::steady_clock::now();
        if (first_dropped_draw == std::chrono::steady_clock::time_point{}) {
            first_dropped_draw = now;
        } else if (now - first_dropped_draw >= std::chrono::seconds{1}) {
            PromoteWaitedBuild();
        }
    }

    template <typename Spec>
    static auto MakeConfigureSpecFunc() {
        return [](GraphicsPipeline* pl, bool is_indexed) { return pl->ConfigureImpl<Spec>(is_indexed); };
    }

    void SetEngine(Tegra::Engines::Maxwell3D* maxwell3d_, Tegra::MemoryManager* gpu_memory_) {
        maxwell3d = maxwell3d_;
        gpu_memory = gpu_memory_;
    }

private:
    template <typename Spec>
    bool ConfigureImpl(bool is_indexed);

    /// The draw's geometry binds went to a command buffer that was submitted before its record.
    [[gnu::noinline]] void RebindGeometryAfterSubmit(bool is_indexed);

    /// Before the draw asks for its pass, with folded geometry programs (FoldsGeometry): collects
    /// what it reads and writes and orders it. Returns it for NotePassDraw, if draws are noted.
    std::optional<VideoCommon::PassRanges::Draw> OrderFoldedDraw(
        bool is_indexed, std::span<const VideoCommon::ImageViewInOut> views);

    bool ConfigureDraw(bool is_indexed, std::span<const VideoCommon::ImageViewInOut> views,
                       const RescalingPushConstant& rescaling,
                       const RenderAreaPushConstant& render_are);

    /// Scheduler thread, at the first draw recorded while the pipeline was unbuilt.
    void WaitForBuild();

    void MakePipeline(VkRenderPass render_pass);

    void Validate();

    const GraphicsPipelineCacheKey key;
    const SessionStop& session_stop;
    Tegra::Engines::Maxwell3D* maxwell3d;
    Tegra::MemoryManager* gpu_memory;
    const Device& device;
    TextureCache& texture_cache;
    BufferCache& buffer_cache;
    vk::PipelineCache& pipeline_cache;
    Scheduler& scheduler;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;

    bool (*configure_func)(GraphicsPipeline*, bool){};
    u8 configured_stages{};

    std::vector<GraphicsPipelineCacheKey> transition_keys;
    std::vector<GraphicsPipeline*> transitions;

    /// Until MakePipeline ran (then reset: ShaderReuseCache keeps the set for new pipelines).
    std::shared_ptr<const GraphicsShaderModules> spv_modules;
    u8 stage_mask{}; ///< Stages with a module (bit per stage), for after the modules are gone

    /// The shaders' infos, shared with their ReusableShaders (immutable): stages without a
    /// module hold a default Info.
    std::shared_ptr<const std::array<Shader::Info, NUM_STAGES>> stage_infos_owner;
    const std::array<Shader::Info, NUM_STAGES>& stage_infos;
    std::array<u32, 5> enabled_uniform_buffer_masks{};
    VideoCommon::UniformBufferSizes uniform_buffer_sizes{};
    /// A stage stores or does atomics through pointers the storage pass left untracked (Nx2Diag).
    bool untracked_global_stores{};
    /// Of those, a stage with no buffer to route them to: the stores are dropped.
    bool untracked_stores_dropped{};
    /// A stage's translation stubbed or dropped something (Info::degraded, Nx2Diag).
    bool degraded{};
    /// The pipeline's hash when the host draws another topology than the guest's (Nx2Diag).
    u64 topology_substituted_hash{};
    /// Nx2Diag: storage bindings already reported smaller than the shader reaches (bit = index).
    std::array<std::atomic<u64>, NUM_STAGES> small_ssbo_reported{};
    u32 num_descriptor_entries{};
    /// EDEN_NX2_COH_CENSUS (nx2_coh_census.h): the pipeline's descriptors in the order Configure
    /// notes them (made at the first call; null when the variable is unset).
    [[nodiscard, gnu::noinline]] const VideoCommon::CohCensus::SiteTable* CohSites() noexcept;
    const VideoCommon::CohCensus::SiteTable* coh_sites{};
    /// EDEN_NX2_DEP_EDGES: what each entry of a draw's descriptor payload is
    /// (DepCensus::PAYLOAD_*, for the worker), and whether that table holds (else the
    /// pipeline's draws make their passes unknown).
    std::vector<u8> dep_payload_kinds;
    bool dep_payload_valid{};
    size_t num_image_elements{};
    u32 num_textures{};
    /// Stages with a texture handle word that is a storage buffer's address (bit = stage,
    /// VideoCommon::HasStoragePointerHandle): those handles bind the null view and sampler.
    u32 storage_pointer_handle_stages{};
    /// Stages binding a handle table (VideoCommon::IsHandleTable, light tables): an
    /// array of handle program results, read per draw (bit = stage).
    u32 handle_table_stages{};
    bool fragment_has_color0_output{};
    u32 color_output_mask{}; ///< 4 bits a render target, see ColorOutputMask
    bool fragment_reads_flat_inputs{};

    vk::DescriptorSetLayout descriptor_set_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;
    vk::Pipeline* cover_into{}; ///< CoverVariant is asking: MakePipeline builds into this
    std::array<u8, 8> cover_left_out{};

    DescriptorBufferLayout descriptor_buffer_layout;
    std::vector<DescriptorUpdateEntry> last_descriptor_payload;
    VkDeviceSize last_descriptor_buffer_offset{};
    u32 last_descriptor_buffer_chunk{};
    u64 last_descriptor_buffer_generation{};
    /// EDEN_NX2_DRAWPREP_STATS: image views of the previous configure.
    std::vector<VideoCommon::ImageViewId> stats_last_views;
    /// EDEN_NX2_GPU_CENSUS (step 7e): the previous configure's binding identities (views,
    /// samplers, uniform and storage buffers) and descriptor payload; census_seen once one ran.
    std::vector<std::pair<u64, u64>> census_last_ids;
    std::vector<DescriptorUpdateEntry> census_last_payload;
    bool census_seen{};
    /// ... step 9: the identities by kind (GpuCensus::Key::BindViewResources order), with the
    /// vertex buffers and the index buffer.
    std::array<std::vector<std::pair<u64, u64>>, 6> census_last_kind_ids;
    /// ... the census of this configure (ConfigureImpl), `uploads_before`: the Uploads counter
    /// at its start.
    void CensusBindings(std::span<const VideoCommon::ImageViewInOut> views,
                        std::span<const VideoCommon::SamplerId> samplers, u64 uploads_before,
                        bool is_indexed);

    /// EDEN_NX2_PIPELINE_LOG record of this build, null when the log is off.
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log;

    /// The driver compile on the pipeline workers, null when it ran in the constructor.
    std::shared_ptr<PipelineBuildJob> build_job;
    std::shared_ptr<PipelineBuildJob> met_job; ///< build_job, or none (LeaveMetBuildBackground)
    std::chrono::steady_clock::time_point first_dropped_draw{}; ///< NoteDroppedDraw (GPU thread)
    /// OnBuilt's callback while the compile runs (build_mutex).
    std::function<void()> on_built;

    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false}; ///< the driver compile is over (build_mutex, waiters)
    /// IsBuilt: is_built, and not suspended for a pair drop. Written under build_mutex: by the
    /// build right before is_built, by the GPU thread around a pair-drop decision.
    std::atomic_bool drawable{false};
    bool pair_held{}; ///< SuspendForPairDrop until ResumeFromPairDrop (build_mutex)
    std::atomic_bool build_failed{false};
    bool configure_waited{};
    bool uses_push_descriptor{false};
    bool geometry_writes{};       ///< The geometry program writes memory
    bool geometry_writes_image{}; ///< The geometry program writes an image
    bool writes_image{};          ///< Some program writes an image
    bool untracked_writes{};      ///< Some program writes through a pointer of unknown origin
    u64 geometry_unread_ssbos{};  ///< Its storage buffers it never reads (bit = index)
    std::array<Shader::StoresOnly, NUM_STAGES> stores_only{};
    VkShaderStageFlags push_constant_stages{VK_SHADER_STAGE_ALL_GRAPHICS};
    bool uses_descriptor_buffer{false};
};

} // namespace Vulkan
