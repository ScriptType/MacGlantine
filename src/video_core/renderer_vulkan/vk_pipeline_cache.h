// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <deque>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include "common/container/unordered_map.h"
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_shader_reuse.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_precache/shader_precache.h"

namespace Core {
class System;
}

namespace Shader::IR {
struct Program;
}

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

using Maxwell = Tegra::Engines::Maxwell3D::Regs;

struct ComputePipelineCacheKey {
    u64 unique_hash;
    u32 shared_memory_size;
    std::array<u32, 3> workgroup_size;

    size_t Hash() const noexcept;

    bool operator==(const ComputePipelineCacheKey& rhs) const noexcept;

    bool operator!=(const ComputePipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }
};
static_assert(std::has_unique_object_representations_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<ComputePipelineCacheKey>);

} // namespace Vulkan

namespace std {

template <>
struct hash<Vulkan::ComputePipelineCacheKey> {
    size_t operator()(const Vulkan::ComputePipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};

} // namespace std

namespace Vulkan {

class ComputePipeline;
class DescriptorPool;
class Device;
class PipelineBuildJob;
class PipelineStatistics;
class RenderPassCache;
class Scheduler;

using VideoCommon::GraphicsEnvironment;
using VideoCommon::ShaderInfo;

struct ShaderPools {
    void ReleaseContents() {
        flow_block.ReleaseContents();
        block.ReleaseContents();
        inst.ReleaseContents();
    }

    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
};

/// EDEN_NX2_BUILD_ADMISSION (default on): the pipeline builds a draw or dispatch waits for come
/// first (vk_pipeline_cache.cpp).
[[nodiscard]] bool BuildAdmission() noexcept;


/// Async shader building dropped a draw of `pipeline`: the pair ledger notes it, and under
/// BuildAdmission its build is hurried after a second (GraphicsPipeline::NoteDroppedDraw). Out
/// of line for RasterizerVulkan::PrepareDraw.
void NoteDroppedUnbuiltDraw(GraphicsPipeline& pipeline) noexcept;

/// Pair ledger (EDEN_NX2_PAIR_DROP, vk_pipeline_cache.cpp), for every native draw right before
/// RasterizerVulkan::PrepareDraw's unbuilt-draw decision: when the draw belongs to an object
/// whose other pass was dropped, a built `pipeline` counts as unbuilt for that decision
/// (GraphicsPipeline::SuspendForPairDrop). Out of line and without a result: PrepareDraw keeps
/// the control flow its PGO profile matches.
void ProbePairDrop(GraphicsPipeline& pipeline, Tegra::Engines::Maxwell3D& maxwell3d,
                   bool is_indexed, u32 instances,
                   const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* indirect) noexcept;

/// The pair ledger's frame (RasterizerVulkan::TickFrame).
void TickPairLedger() noexcept;

/// Pair ledger: the unbuilt-draw decision keeps the probed draw (`kept`) without asking
/// CanSkipUnbuiltNativeDraw, so its suspended pipeline counts as built again. Out of line and
/// unconditional for its caller's control flow.
void EndPairDropIf(bool kept) noexcept;

/// Async shader building (setting async_shader_building): native draws of
/// pipelines still compiling may be dropped (CanSkipUnbuiltNativeDraw). Set per game start.
[[nodiscard]] bool SkipsUnbuiltDraws();

/// EDEN_NX2_ASYNC_SKIP_LEVEL: 1 or 2 (default), which also drops depth-only draws and counted
/// draws the guest may observe (vk_pipeline_cache.cpp).
[[nodiscard]] u32 AsyncSkipLevel() noexcept;

/// Whether draws note the targets they wrote (TextureCache::NoteDrawn): with the
/// unbuilt-pipeline draw skip or the pipeline log.
[[nodiscard]] bool TracksDrawnTargets();

[[nodiscard]] constexpr bool IsNever(Tegra::Engines::Maxwell3D::Regs::ComparisonOp op) noexcept {
    using Op = Tegra::Engines::Maxwell3D::Regs::ComparisonOp;
    return op == Op::Never_D3D || op == Op::Never_GL;
}

/// Unbuilt-pipeline draw skip: whether a draw with these registers writes its stencil buffer (the
/// stencil test on with an operation other than keep and a nonzero write mask on a face it uses).
/// `passes` false (TestsNeverPass): only operations that still run count, the one for a failed
/// stencil test, and on a face whose stencil test can pass the one for a failed depth test.
[[nodiscard]] inline bool WritesStencil(const Tegra::Engines::Maxwell3D::Regs& regs,
                                        bool passes = true) {
    using Op = Tegra::Engines::Maxwell3D::Regs::StencilOp::Op;
    if (regs.zeta_enable == 0 || regs.stencil_enable == 0) {
        return false;
    }
    const auto changes = [passes](const auto& op) {
        const auto keep = [](Op value) { return value == Op::Keep_D3D || value == Op::Keep_GL; };
        if (!passes) {
            return !keep(op.fail) || (!IsNever(op.func) && !keep(op.zfail));
        }
        return !keep(op.fail) || !keep(op.zfail) || !keep(op.zpass);
    };
    if ((regs.stencil_front_mask & 0xff) != 0 && changes(regs.stencil_front_op)) {
        return true;
    }
    return regs.stencil_two_side_enable != 0 && (regs.stencil_back_mask & 0xff) != 0 &&
           changes(regs.stencil_back_op);
}

/// Whether a draw with these registers writes its depth buffer.
[[nodiscard]] inline bool WritesDepth(const Tegra::Engines::Maxwell3D::Regs& regs) {
    return regs.zeta_enable != 0 && regs.depth_test_enable != 0 && regs.depth_write_enabled != 0;
}

/// Whether a draw with these registers may write any colour target.
[[nodiscard]] inline bool WritesColor(const Tegra::Engines::Maxwell3D::Regs& regs) {
    const size_t masks = regs.color_mask_common ? 1 : regs.color_mask.size();
    return std::any_of(regs.color_mask.begin(), regs.color_mask.begin() + masks, [](const auto& mask) { return mask.raw != 0; });
}

/// Unbuilt-pipeline draw skip, and the depth/stencil modification mark of a draw
/// (UpdateRenderTargets, EDEN_NX2_DS_READONLY_NOMOD): whether a draw with these registers writes
/// its depth/stencil target (depth test and depth writes on, or WritesStencil). It must never
/// miss a host write: a missed one leaves a sampled alias of the target stale.
[[nodiscard]] inline bool WritesDepthStencil(const Tegra::Engines::Maxwell3D::Regs& regs) {
    return WritesDepth(regs) || WritesStencil(regs);
}

/// Whether the depth or the stencil test lets no fragment of a draw with these registers through.
/// `target()`: its framebuffer, asked only when a test says never (without the aspect in it that
/// test does not run). With two-sided stencil both faces must say never.
[[nodiscard]] bool TestsNeverPass(const Tegra::Engines::Maxwell3D::Regs& regs, auto&& target) {
    const bool depth{regs.depth_test_enable != 0 && IsNever(regs.depth_test_func)};
    const bool stencil{
        regs.stencil_enable != 0 && IsNever(regs.stencil_front_op.func) &&
        (regs.stencil_two_side_enable == 0 || IsNever(regs.stencil_back_op.func))};
    if (!depth && !stencil) {
        return false;
    }
    const auto& framebuffer = target();
    return (depth && framebuffer.HasAspectDepthBit()) ||
           (stencil && framebuffer.HasAspectStencilBit());
}

/// Whether every scissor a draw with these registers can reach is empty. `picks_viewport()`:
/// whether its shaders can choose another viewport than the first, asked only when the first
/// scissor is empty. As RasterizerVulkan::UpdateScissorsState sets them: without
/// viewport_scale_offset_enabled the surface clip counts, not these registers, and one whose
/// maximum lies below its minimum is not empty (the host draws there).
[[nodiscard]] bool ScissorsEmpty(const Tegra::Engines::Maxwell3D::Regs& regs,
                                 auto&& picks_viewport) {
    const auto empty = [](const auto& scissor) {
        return scissor.enable != 0 && (scissor.max_x.Value() == scissor.min_x.Value() ||
                                       scissor.max_y.Value() == scissor.min_y.Value());
    };
    return empty(regs.scissor_test[0]) && regs.viewport_scale_offset_enabled != 0 &&
           (!picks_viewport() || std::ranges::all_of(regs.scissor_test, empty));
}

/// Unbuilt-pipeline draw skip: whether a native draw of `pipeline` with these registers may be
/// dropped while the pipeline compiles. Called before the draw changes any state
/// (RasterizerVulkan::PrepareDraw, after the pipeline lookup). `written` gets the target slots it
/// would write (bit NUM_RT: depth/stencil), whose images TargetDrawnRejects looked up last.
/// Counts every evaluation's rejection reasons in the "unbuilt-skip census" log line
/// (`indirect`: a native indirect draw; `dirty_targets`: render targets dirty at the decision).
/// `counted_observed`: the guest reported the Z-pass count since its last reset.
[[nodiscard]] bool CanSkipUnbuiltNativeDraw(const Tegra::Engines::Maxwell3D::Regs& regs,
                                            const GraphicsPipeline& pipeline,
                                            TextureCache& texture_cache, bool indirect,
                                            bool dirty_targets, bool counted_observed,
                                            u32& written);


class PipelineCache : public VideoCommon::ShaderCache {
public:
    explicit PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, const Device& device,
                           Scheduler& scheduler, DescriptorPool& descriptor_pool,
                           GuestDescriptorQueue& guest_descriptor_queue,
                           DescriptorBufferRing& descriptor_buffer_ring,
                           RenderPassCache& render_pass_cache, BufferCache& buffer_cache,
                           TextureCache& texture_cache, VideoCore::ShaderNotify& shader_notify_);
    ~PipelineCache();

    /// A draw that may be dropped until its programs are translated.
    struct LateDraw {
        bool indirect{};
        bool counted_observed{}; ///< As CanSkipUnbuiltNativeDraw's.
        /// Out: the draw is to be dropped, and the target slots it would have written.
        bool dropped{};
        u32 written{};
    };

    /// `late`: when the pipeline's programs are not translated yet and the draw may be dropped
    /// (async shader building), they are translated on a worker and the draw is dropped (null).
    /// Without it, or when the draw must be shown, this waits for the translation.
    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipeline(LateDraw* late = nullptr);

    /// Whether the current draw leaves nothing behind, so that no pipeline is needed for it:
    /// rasterisation off, transform feedback on that the device cannot write, and no program
    /// that can store to memory (StagesStoreFree, which says no when unsure). Xenoblade 3's
    /// particle programs: 14 such pipelines took 5.7 of 16 s of waiting on a cold cache.
    [[nodiscard]] bool DrawLeavesNothing();

    /// The session ends: no queued build begins any more, the running ones end at their next
    /// step, and the workers go on at a normal priority, so that no thread waits long for
    /// pipelines nobody will draw with. Any thread, before the guest is paused.
    void StopBuilds();

    /// Draw prep, a draw the back drops: the shader infos of the current state's programs and
    /// the stages a pipeline of them configures (its write signature). Programs not in the
    /// cache get their infos made (ShaderCache::PrepMakeStages); then the key's pipeline (built
    /// or not: its infos are set when it is made), else a translation of the key queued here
    /// earlier from a dropped draw's environments, taken when this draw's environments answer
    /// its recorded reads alike (one at a time, on the translation workers, native programs and
    /// shader reuse only). Nothing waits, is built, promoted or bound, and the current pipeline
    /// is kept. Nullopt: not known yet.
    struct PrepStageInfos {
        std::span<const Shader::Info> infos;
        u8 configured_stages;
        /// A store-free proof: 0, a dropped draw rebinds nothing (stale bindings stay predicted).
        u8 replaced_stages{GraphicsPipeline::ReplacedStages()};
        /// The programs looked up, and the mapping generation read before.
        VideoCommon::PrepProgramDeps deps{};
        u64 mapping_gen{};
    };
    [[nodiscard]] std::optional<PrepStageInfos> FindPrepStageInfos();

    [[nodiscard]] ComputePipeline* CurrentComputePipeline();

    /// EDEN_NX2_COMPUTE_LOOKAHEAD (measurement): a compute pipeline is new (GPU thread).
    void ComputeLookaheadNew(const ShaderInfo* shader) noexcept;

    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback);

    /// Fixed pipeline states of task/mesh pipelines with the number of records that have each.
    using MeshStateCounts = std::unordered_map<FixedPipelineState, u32>;

    /// The shader precache's build step (video_core/shader_precache/shader_precache.h), after
    /// the disk load: the game files' compute programs that the title's cache does not hold
    /// are translated with guessed reads and built on the pipeline workers, then destroyed (the
    /// driver's cache keeps them); then the files' task/mesh pipelines the same way: at a
    /// title's first start with a generic fixed pipeline state, later with the states its
    /// records were drawn with (most records first, for a bounded time). Blocks until done,
    /// skipped or stopped (the builds in flight always finish first);
    /// reports LoadCallbackStage::Precache. `load_compiles_left`: the load's driver compiles
    /// still queued or running, which the task/mesh part lets finish first.
    void RunPrecache(u64 title_id, std::stop_token stop_loading,
                     const VideoCore::DiskResourceLoadCallback& callback,
                     const MeshStateCounts& recorded_mesh_states,
                     const std::atomic<size_t>& load_compiles_left);

private:
    struct PrecacheProgress;

    /// RunPrecache: every task/mesh variation of `programs` with `state`, as driver warm-ups
    /// (never entered into graphics_cache or the shader reuse table: play builds its pipelines
    /// from the real state and finds these in the driver's caches). `built_records`: the
    /// task/mesh pipelines the load built, not built again; `tried`: the marker's lists for the
    /// state, which get what this call built or saw fail; `failed_elsewhere`: variations that
    /// failed with another state, not tried; `deadline`: variations not started by then are
    /// left for the next start. Counts into `result`.
    void PrecacheMeshState(const VideoCommon::ShaderPrecache::GamePrograms& programs,
                           const FixedPipelineState& state,
                           const std::unordered_set<u64>& built_records,
                           const std::unordered_set<u64>& failed_elsewhere,
                           VideoCommon::ShaderPrecache::Marker::MeshState& tried,
                           PrecacheProgress& progress, std::stop_token stop_loading,
                           std::optional<std::chrono::steady_clock::time_point> deadline,
                           VideoCommon::ShaderPrecache::Result& result);

    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipelineSlowPath(LateDraw* late);

    /// A translation whose draws are dropped until it arrives. The worker fills `shaders` and
    /// `emit_ns`, then sets `done`; everything else is the GPU thread's.
    struct LateTranslation {
        std::shared_ptr<const ReusableShaders> shaders; ///< Null: the GPU thread translates.
        std::array<GraphicsEnvironment, Maxwell::MaxShaderProgram> envs;
        /// The page table the worker asks which pointers are mapped, and its state when the
        /// draw was dropped.
        std::shared_ptr<Tegra::MemoryManager> memory;
        u64 mapping_generation{};
        std::shared_ptr<VideoCommon::PipelineLog::Build> build_log;
        u64 emit_ns{};
        std::shared_ptr<PipelineBuildJob> job; ///< The translation, queued behind Demand work.
        std::atomic_bool done{};
    };

    /// Whether the draw of graphics_key, which has no pipeline yet, may be dropped by the rules
    /// of CanSkipUnbuiltNativeDraw. Their facts about the programs come from before translation:
    /// the store proof, which says no when unsure, and the fragment program's header.
    [[nodiscard]] bool MayDropUntranslated(LateDraw& late);

    /// Queues graphics_key's translation for draws that may be dropped. False: not possible.
    bool QueueLateTranslation();

    /// graphics_key's pipeline from its finished late translation. Null: translate as usual.
    std::unique_ptr<GraphicsPipeline> AdoptLateTranslation(LateTranslation& translation);

    /// The pipeline of translated shaders; its driver compile goes to the pipeline workers with
    /// `build_in_parallel`.
    std::unique_ptr<GraphicsPipeline> MakeGraphicsPipeline(
        const GraphicsPipelineCacheKey& key, const ReusableShaders& shaders,
        PipelineStatistics* statistics, bool build_in_parallel,
        std::shared_ptr<VideoCommon::PipelineLog::Build> build_log);

    /// Clears the vertex attribute types of a task/mesh draw's key, which has no vertex input.
    /// The key held the types the last vertex draw left in the registers, so the same programs
    /// got a pipeline (a translation on the GPU thread and a driver compile) per leftover
    /// format, also on a warm cache (OoT's grass: 64-67 such builds per cold walk). Nothing
    /// for vertex draws, programs that are not native, or without dynamic vertex input (the
    /// field then holds the divisors). Out of line and called without a test so that the
    /// callers keep their control flow (PGO profile); can move inline with the next profile.
    void MaskMeshAttributes(FixedPipelineState& state) const noexcept;

    [[nodiscard]] GraphicsPipeline* BuiltPipeline(GraphicsPipeline* pipeline) const noexcept;

    /// Whether the current draw may be skipped while its pipeline is being built.
    [[nodiscard]] bool CanSkipDraw() const noexcept;

    /// Builds the pipeline of graphics_key, which is not in graphics_cache. Null if the build
    /// failed.
    /// `build_log`: its EDEN_NX2_PIPELINE_LOG record, null when the log is off (here and below).
    std::unique_ptr<GraphicsPipeline> BuildNewGraphicsPipeline(
        const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log);

    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline(
        const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log);

    /// Builds graphics_key's pipeline on the GPU thread if the shaders of an earlier pipeline
    /// fit it, so only the driver compile is left (on the pipeline workers). Null otherwise.
    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipelineFromReusedShaders(
        const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log);

    // Asynchronous translation of native graphics pipelines (NX2_SHADER_STUTTER.md).
    using GraphicsEnvironmentArray = std::array<GraphicsEnvironment, Maxwell::MaxShaderProgram>;

    /// A graphics pipeline translated on a worker thread, handed to the GPU thread.
    struct TranslatedGraphicsPipeline {
        GraphicsPipelineCacheKey key;
        std::unique_ptr<GraphicsPipeline> pipeline; ///< Null when the build failed.
        GraphicsEnvironmentArray envs;              ///< For the disk cache.
        std::chrono::steady_clock::duration build_time{};
    };

    [[nodiscard]] bool CanTranslateAsynchronously() const;

    /// Queues the translation of graphics_key's pipeline on a worker thread. Nothing when the
    /// environments could not be detached from the engine.
    std::optional<std::future<TranslatedGraphicsPipeline>> QueueGraphicsTranslation(
        const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log);

    /// Runs on a translation worker thread.
    TranslatedGraphicsPipeline TranslateGraphicsPipeline(
        const GraphicsPipelineCacheKey& key, GraphicsEnvironmentArray envs,
        std::shared_ptr<VideoCommon::PipelineLog::Build> build_log);

    /// Waits for a queued translation and serializes its pipeline like CreateGraphicsPipeline()
    /// (GPU thread).
    std::unique_ptr<GraphicsPipeline> AdoptTranslatedGraphicsPipeline(
        std::future<TranslatedGraphicsPipeline>& translated);

    void SerializeGraphicsPipeline(const GraphicsPipelineCacheKey& key,
                                   GraphicsEnvironmentArray envs);

    /// With `allow_translation` false, only builds pipelines from reused shaders (else null).
    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline(
        ShaderPools& pools, const GraphicsPipelineCacheKey& key,
        std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
        bool build_in_parallel, bool allow_translation = true,
        std::shared_ptr<VideoCommon::PipelineLog::Build> build_log = {});

    // Reuse of translated shaders between graphics pipelines (vk_shader_reuse.h).

    /// Shaders an earlier pipeline built that fit `envs`, null if none (or reuse is off).
    [[nodiscard]] std::shared_ptr<const ReusableShaders> FindReusableShaders(
        const ShaderTranslationKey& key, std::span<Shader::Environment* const> envs,
        u64 pipeline_hash) const;

    /// Whether shaders with key's translation key exist (they may still not fit).
    [[nodiscard]] bool HasReusableShaders(const GraphicsPipelineCacheKey& key) const;

    /// Translates the programs and emits their SPIR-V. Null for programs with known issues.
    [[nodiscard]] std::shared_ptr<ReusableShaders> BuildGraphicsShaders(
        ShaderPools& pools, const ShaderTranslationKey& key,
        std::span<Shader::Environment* const> pipeline_envs, u64 pipeline_hash);

    struct ComputeSlot {
        std::unique_ptr<ComputePipeline> pipeline;
        std::optional<u32> refused_bound_buffer{};
        u32 handle_bank_retries{};
    };
    struct ComputeEntry {
        // The common case uses exactly the original lookup, without reading the local layout.
        std::unique_ptr<ComputePipeline> pipeline;
        std::unordered_map<u64, ComputeSlot> layouts;

        [[nodiscard]] bool Contains(u64 layout) const;
        void Install(std::unique_ptr<ComputePipeline> built);
    };
    ComputePipeline* LookupComputeLayout(const ComputePipelineCacheKey& key, const ShaderInfo* shader,
                                        ComputeEntry& entry);

    /// keep_pointers: bound as storage buffer pointers whatever their slots hold now (a rebuild
    /// keeps every pointer the translation it replaces binds).
    std::unique_ptr<ComputePipeline> CreateComputePipeline(
        const ComputePipelineCacheKey& key, const ShaderInfo* shader,
        const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log,
        std::span<const u64> keep_pointers = {}, std::optional<u32>* refused_bank = nullptr);

    /// A native compute pipeline translated while some of its pointer slots were unbound (null or
    /// unmapped plain slots, pointer-table entries): rebuilds it once such a slot points at mapped
    /// memory (upstream 6645721f2c, 0e4bed82a9). The dispatch's pipeline.
    [[nodiscard]] ComputePipeline* RebuildIfUnboundSlotFilled(const ComputePipelineCacheKey& key,
                                                              const ShaderInfo* shader,
                                                              ComputeEntry& entry,
                                                              std::unique_ptr<ComputePipeline>& slot);

    std::unique_ptr<ComputePipeline> CreateComputePipeline(ShaderPools& pools,
                                                           const ComputePipelineCacheKey& key,
                                                           Shader::Environment& env,
                                                           PipelineStatistics* statistics,
                                                           bool build_in_parallel,
                                                           std::shared_ptr<VideoCommon::PipelineLog::Build> build_log = {},
                                                           bool* missing_layout = nullptr);

    void SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                      const vk::PipelineCache& pipeline_cache, u32 cache_version);

    vk::PipelineCache LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                              u32 expected_cache_version);

    /// GPU thread: after a runtime build.
    void QueueVulkanPipelineCacheFlush();

    /// Queues a driver pipeline cache snapshot on the serialization thread, shared by the runtime
    /// flush and disk loads: one at a time, at most every max(VULKAN_CACHE_FLUSH_MIN_SECONDS, a
    /// second per MiB) unless `final` (the last compile of a disk load; never lost: one running
    /// now is followed by another). Any thread. True when one was queued.
    bool RequestDriverCacheSnapshot(bool final);

    const Device& device;
    Scheduler& scheduler;
    DescriptorPool& descriptor_pool;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    RenderPassCache& render_pass_cache;
    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    VideoCore::ShaderNotify& shader_notify;
    bool use_asynchronous_shaders{};
    bool use_vulkan_pipeline_cache{};
    bool use_async_translation{};
    size_t num_translation_threads{};

    GraphicsPipelineCacheKey graphics_key{};
    /// graphics_key's vertex attribute types as FixedPipelineState::Refresh left them. The key
    /// itself holds them masked (MaskMeshAttributes).
    u64 vertex_attribute_types{};
    GraphicsPipeline* current_pipeline{};

    /// Kept dispatch signatures are invalidated before a retired pipeline is reclaimed.
    ::Common::unordered_map<ComputePipelineCacheKey, ComputeEntry> compute_cache;
    /// Compute pipelines a rebuild replaced, destroyed once the GPU passed their tick and their
    /// build ran (tick, pipeline)
    std::deque<std::pair<u64, std::unique_ptr<ComputePipeline>>> retired_compute_pipelines;
    u64 compute_slot_rebuilds{};  ///< Rebuilds because an unbound pointer slot filled (session)
    /// "watched unbound" lines this session (capped; boot cache workers translate too)
    std::atomic<u32> compute_unbound_logged{};
    ::Common::unordered_map<GraphicsPipelineCacheKey, std::unique_ptr<GraphicsPipeline>> graphics_cache;

    /// GPU thread only: keys that are not in graphics_cache yet. A finished one stays until a draw
    /// of its key takes it, like the pipeline it stands for. The translation workers use the
    /// entries; the destructor waits for them.
    ::Common::unordered_map<GraphicsPipelineCacheKey, std::shared_ptr<LateTranslation>>
        late_translations;
    /// Texture pool copies of late translations that did not run yet.
    std::atomic<size_t> late_snapshot_bytes{};

    /// GPU thread only. Consecutive failed builds of keys that are not in graphics_cache; at
    /// MaxGraphicsBuildFailures a key's draws are dropped without building. Cleared when programs
    /// are removed (stage_removals_seen moves past graphics_build_failures_removals).
    ::Common::unordered_map<GraphicsPipelineCacheKey, u32> graphics_build_failures;
    u64 graphics_build_failures_removals{};
    /// Keys whose failure was logged (once each).
    std::unordered_set<GraphicsPipelineCacheKey> graphics_build_failures_logged;

    ShaderPools main_pools;

    /// Declared before every thread pool, which all use it.
    ShaderReuseCache shader_reuse;

    Shader::Profile profile;
    Shader::HostTranslateInfo host_info;

    std::filesystem::path pipeline_cache_filename;

    /// Disk loads' pipeline statistics: their driver compiles outlive LoadDiskResources.
    std::unique_ptr<PipelineStatistics> disk_statistics;

    std::filesystem::path vulkan_pipeline_cache_filename;
    vk::PipelineCache vulkan_pipeline_cache;
    size_t pipelines_since_flush{};
    std::atomic<size_t> last_cache_size{};
    /// Driver cache snapshots: when the last one started (or the cache loaded; PipelineLog::
    /// NowNs), one queued or running, a final request it may not cover.
    std::atomic<u64> last_snapshot_ns{};
    std::atomic_bool flush_in_flight{};
    std::atomic_bool snapshot_dirty{};
    /// Set first in the destructor: queued snapshots leave the work to its final one.
    std::atomic_bool shutting_down{};

    SessionStop session_stop; ///< Before the workers: their builds read it.
    Common::ThreadWorker workers;
    /// pipeline_cache_filename, open from the first record on (serialization_thread only)
    std::ofstream pipeline_cache_file;
    Common::ThreadWorker serialization_thread;
    DynamicFeatures dynamic_features;

    /// Declared last so it is destroyed first: its threads finish the translation they are
    /// running (and drop the queued ones) while everything they use is still alive.
    Common::ThreadWorker translation_workers;
};

} // namespace Vulkan
