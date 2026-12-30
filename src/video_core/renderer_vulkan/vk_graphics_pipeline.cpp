// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <bit>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <fmt/format.h>

#include "video_core/nx2_upcensus.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"

#include "common/bit_field.h"
#include "common/scope_exit.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/nx2_prov_mesh.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_book_op.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_notify.h"
#include "video_core/shader_handle_program.h"
#include "video_core/shader_environment.h"
#include "video_core/nx2.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/settings.h"
#include "common/sound_hold.h"
#include "shader_recompiler/backend/nvn_storage_descriptor.h"
#include "shader_recompiler/write_bound.h"
#include "video_core/draw_prep.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_cover_check.h"
#include "video_core/nx2_gpu_census.h"

#if defined(__clang__) && defined(NDEBUG)
#define LAMBDA_FORCEINLINE __attribute__((always_inline))
#elif defined(_MSC_VER) && defined(NDEBUG)
#define LAMBDA_FORCEINLINE [[msvc::forceinline]]
#else
#define LAMBDA_FORCEINLINE
#endif

// The texture cache's members are instantiated in vk_texture_cache_base.cpp. This file sees their
// definitions (texture_cache.h) so that the per-draw ones are inlined here, and with them it gets
// copies of its own of everything they reach. A copy can come out with another shape than the
// one there (the inliner treats the two linkages differently), and then one function has two
// profile hashes, of which the profile keeps one. The tile refresh is not instantiated here.
// (Not the whole class: the per-draw members would no longer be part of this file.)
extern template void VideoCommon::TextureCache<Vulkan::TextureCacheParams>::RefreshSparseTiles(
    Vulkan::Image&, std::span<const u32>);

namespace Vulkan {
namespace {
using boost::container::small_vector;
using boost::container::static_vector;
using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

constexpr size_t NUM_STAGES = Maxwell::MaxShaderStage;

// The stage of a program: task and mesh programs sit in the vertex and tessellation slots.
VkShaderStageFlagBits StageFlag(const Shader::Info& info, VkShaderStageFlagBits slot_stage) {
    if (info.is_task) {
        return VK_SHADER_STAGE_TASK_BIT_EXT;
    }
    if (info.is_mesh) {
        return VK_SHADER_STAGE_MESH_BIT_EXT;
    }
    return slot_stage;
}

DescriptorLayoutBuilder MakeBuilder(const Device& device, std::span<const Shader::Info> infos) {
    DescriptorLayoutBuilder builder{device};
    for (size_t index = 0; index < infos.size(); ++index) {
        static constexpr std::array stages{
            VK_SHADER_STAGE_VERTEX_BIT,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_SHADER_STAGE_GEOMETRY_BIT,
            VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        builder.Add(infos[index], StageFlag(infos[index], stages.at(index)));
    }
    return builder;
}

template <class StencilFace>
VkStencilOpState GetStencilFaceState(const StencilFace& face) {
    return {
        .failOp = MaxwellToVK::StencilOp(face.ActionStencilFail()),
        .passOp = MaxwellToVK::StencilOp(face.ActionDepthPass()),
        .depthFailOp = MaxwellToVK::StencilOp(face.ActionDepthFail()),
        .compareOp = MaxwellToVK::ComparisonOp(face.TestFunc()),
        .compareMask = 0,
        .writeMask = 0,
        .reference = 0,
    };
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    static constexpr std::array unsupported_topologies{
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        // VK_PRIMITIVE_TOPOLOGY_QUAD_LIST_EXT,
    };
    return std::ranges::find(unsupported_topologies, topology) == unsupported_topologies.end();
}

bool IsLine(VkPrimitiveTopology topology) {
    static constexpr std::array line_topologies{
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        // VK_PRIMITIVE_TOPOLOGY_LINE_LOOP_EXT,
    };
    return std::ranges::find(line_topologies, topology) != line_topologies.end();
}

VkViewportSwizzleNV UnpackViewportSwizzle(u16 swizzle) {
    union Swizzle {
        u32 raw;
        BitField<0, 3, Maxwell::ViewportSwizzle> x;
        BitField<4, 3, Maxwell::ViewportSwizzle> y;
        BitField<8, 3, Maxwell::ViewportSwizzle> z;
        BitField<12, 3, Maxwell::ViewportSwizzle> w;
    };
    const Swizzle unpacked{swizzle};
    return VkViewportSwizzleNV{
        .x = MaxwellToVK::ViewportSwizzle(unpacked.x),
        .y = MaxwellToVK::ViewportSwizzle(unpacked.y),
        .z = MaxwellToVK::ViewportSwizzle(unpacked.z),
        .w = MaxwellToVK::ViewportSwizzle(unpacked.w),
    };
}

PixelFormat DecodeFormat(u8 encoded_format) {
    const auto format{static_cast<Tegra::RenderTargetFormat>(encoded_format)};
    if (format == Tegra::RenderTargetFormat::NONE) {
        return PixelFormat::Invalid;
    }
    return PixelFormatFromRenderTargetFormat(format);
}

RenderPassKey MakeRenderPassKey(const FixedPipelineState& state, const Device& device) {
    RenderPassKey key{};
    std::ranges::transform(state.color_formats, key.color_formats.begin(), DecodeFormat);
    if (state.depth_enabled != 0) {
        const auto depth_format{static_cast<Tegra::DepthFormat>(state.depth_format.Value())};
        key.depth_format = PixelFormatFromDepthFormat(depth_format);
    } else {
        key.depth_format = PixelFormat::Invalid;
    }
    key.samples = MaxwellToVK::MsaaMode(state.msaa_mode);
    const bool has_color = std::ranges::any_of(key.color_formats, [](PixelFormat format) {
        return format != PixelFormat::Invalid;
    });
    key.resolve_color =
        key.samples != VK_SAMPLE_COUNT_1_BIT && has_color && device.IsTiler();
    return key;
}

size_t NumAttachments(const FixedPipelineState& state) {
    size_t num{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        const auto format{static_cast<Tegra::RenderTargetFormat>(state.color_formats[index])};
        if (format != Tegra::RenderTargetFormat::NONE) {
            num = index + 1;
        }
    }
    return num;
}

/// The pNext of a graphics create: KosmicKrisp's KK_STRUCTURE_TYPE_PIPELINE_WARM_UP_INFO
/// (kk_shader.h: the whole call is compiled and cached, not recorded into its pipeline archive)
/// for a warm-up create on KosmicKrisp, else none. Out of line so MakePipeline keeps its PGO
/// profile.
[[gnu::noinline]] const void* WarmUpNext(const Device& device) noexcept {
    static constexpr VkBaseInStructure warm_up_info{
        .sType = static_cast<VkStructureType>(0x4B4B5701),
        .pNext = nullptr,
    };
    return graphics_pipeline_warm_up && device.GetDriverID() == VK_DRIVER_ID_MESA_KOSMICKRISP
               ? &warm_up_info
               : nullptr;
}

template <typename Spec>
bool Passes(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
            const std::array<Shader::Info, NUM_STAGES>& stage_infos) {
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!Spec::enabled_stages[stage] && modules[stage]) {
            return false;
        }
        const auto& info{stage_infos[stage]};
        if constexpr (!Spec::has_storage_buffers) {
            if (!info.storage_buffers_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_texture_buffers) {
            if (!info.texture_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_image_buffers) {
            if (!info.image_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_images) {
            if (!info.image_descriptors.empty()) {
                return false;
            }
        }
    }
    return true;
}

using ConfigureFuncPtr = bool (*)(GraphicsPipeline*, bool);

template <typename Spec, typename... Specs>
ConfigureFuncPtr FindSpec(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                          const std::array<Shader::Info, NUM_STAGES>& stage_infos, u8& stages) {
    if constexpr (sizeof...(Specs) > 0) {
        if (!Passes<Spec>(modules, stage_infos)) {
            return FindSpec<Specs...>(modules, stage_infos, stages);
        }
    }
    stages = 0;
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        stages |= Spec::enabled_stages[stage] ? static_cast<u8>(1U << stage) : 0;
    }
    return GraphicsPipeline::MakeConfigureSpecFunc<Spec>();
}

struct SimpleVertexFragmentSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleVertexSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, false};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleStorageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleImageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = true;
};

struct DefaultSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, true, true, true, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = true;
    static constexpr bool has_image_buffers = true;
    static constexpr bool has_images = true;
};

// Select the root-aware resolver once. Ordinary pipelines keep the original specializations.
struct RootSpec : DefaultSpec {};
using RootTables = Tegra::Engines::Maxwell3D::RootTables;

bool UsesRootResources(const Shader::Info& info) {
    const auto root = [](const auto& desc) {
        if constexpr (requires { desc.has_secondary; }) {
            if (desc.has_secondary && desc.secondary_cbuf_index == RootTables::Bank) {
                return true;
            }
        }
        return desc.cbuf_index == RootTables::Bank;
    };
    // Conservatively include computed handles whose bytecode contains bank 17 as an operand.
    return std::ranges::any_of(info.storage_buffers_descriptors, root) ||
           std::ranges::any_of(info.texture_descriptors, root) ||
           std::ranges::any_of(info.texture_buffer_descriptors, root) ||
           std::ranges::any_of(info.image_descriptors, root) ||
           std::ranges::any_of(info.image_buffer_descriptors, root) ||
           std::ranges::any_of(info.handle_programs, [](const auto& program) {
               return std::ranges::find(program, RootTables::Bank) != program.end();
           });
}

ConfigureFuncPtr ConfigureFunc(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                               const std::array<Shader::Info, NUM_STAGES>& infos, u8& stages) {
    if (std::ranges::any_of(infos, UsesRootResources)) {
        return FindSpec<RootSpec>(modules, infos, stages);
    }
    return FindSpec<SimpleVertexSpec, SimpleVertexFragmentSpec, SimpleStorageSpec, SimpleImageSpec,
                    DefaultSpec>(modules, infos, stages);
}
} // Anonymous namespace

// TODO(crueter): This is the worst-formatted code I have EVER seen
GraphicsPipeline::GraphicsPipeline(
    const SessionStop& session_stop_, Scheduler& scheduler_, BufferCache& buffer_cache_, TextureCache& texture_cache_,
    vk::PipelineCache& pipeline_cache_, VideoCore::ShaderNotify* shader_notify,
    const Device& device_, DescriptorPool& descriptor_pool,
    GuestDescriptorQueue& guest_descriptor_queue_, DescriptorBufferRing& descriptor_buffer_ring_,
    Common::ThreadWorker* worker_thread,
    PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
    const GraphicsPipelineCacheKey& key_, std::shared_ptr<const GraphicsShaderModules> modules,
    std::shared_ptr<const std::array<Shader::Info, NUM_STAGES>> infos,
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log_)
    : key{key_}, session_stop{session_stop_}, device{device_}, texture_cache{texture_cache_}, buffer_cache{buffer_cache_},
      pipeline_cache(pipeline_cache_), scheduler{scheduler_},
      guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, spv_modules{std::move(modules)},
      stage_infos_owner{std::move(infos)}, stage_infos{*stage_infos_owner},
      build_log{std::move(build_log_)} {
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        stage_mask |= (*spv_modules)[stage] ? static_cast<u8>(1U << stage) : u8{0};
    }
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!(*spv_modules)[stage]) {
            continue;
        }
        const Shader::Info* const info{&stage_infos[stage]};
        degraded |= info->degraded != 0;
        if (info->untracked_global_stores != 0) {
            untracked_global_stores = true;
            untracked_stores_dropped |= Shader::Backend::RoutableStorageBuffers(*info) == 0;
        }
        enabled_uniform_buffer_masks[stage] = info->constant_buffer_mask;
        std::ranges::copy(info->constant_buffer_used_sizes, uniform_buffer_sizes[stage].begin());
        num_image_elements += Shader::NumDescriptors(info->texture_buffer_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_buffer_descriptors);
        num_textures += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_descriptors);
        num_descriptor_entries += NumDescriptorEntries(*info);
        if (VideoCommon::HasStoragePointerHandle(*info)) {
            storage_pointer_handle_stages |= 1U << stage;
        }
        if (std::ranges::any_of(info->texture_descriptors, VideoCommon::IsHandleTable)) {
            handle_table_stages |= 1U << stage;
        }
    }
    for (const Shader::Info& info : stage_infos) {
        untracked_writes |= info.untracked_global_writes != 0;
    }
    std::ranges::transform(stage_infos, stores_only.begin(), [](const Shader::Info& info) { return Shader::FindStoresOnly(info); });
    const auto& geometry_ssbos = stage_infos[3].storage_buffers_descriptors;
    for (size_t index = 0; index < geometry_ssbos.size(); ++index) {
        geometry_writes |= geometry_ssbos[index].is_written;
        geometry_unread_ssbos |= u64{!geometry_ssbos[index].is_read} << index;
    }
    geometry_writes |= stage_infos[3].untracked_global_writes != 0;
    const auto image_written = [](const Shader::Info& info) {
        const auto written = [](const auto& desc) { return desc.is_written; };
        return info.uses_atomic_image_u32 || std::ranges::any_of(info.image_descriptors, written);
    };
    geometry_writes_image = image_written(stage_infos[3]);
    geometry_writes |= geometry_writes_image ||
                       std::ranges::any_of(stage_infos[3].image_buffer_descriptors,
                                           [](const auto& desc) { return desc.is_written; });
    writes_image = std::ranges::any_of(stage_infos, image_written);
    fragment_has_color0_output = stage_infos[NUM_STAGES - 1].stores_frag_color[0];
    // The guest leaves render target components the fragment shader doesn't output untouched,
    // while Vulkan writes undefined values to them, so they are masked out (upstream 79c151694a:
    // OoT's depth-only visibility draw with RT0 bound left NaN and saturated pixels on AMD).
    for (size_t rt = 0; rt < Maxwell::NumRenderTargets; ++rt) {
        color_output_mask |= u32{stage_infos[NUM_STAGES - 1].frag_color_components[rt]}
                             << (rt * 4);
    }
    {
        // As MakePipeline: tessellation forces a patch list, a patch list without it draws
        // points. Its draws are counted (Nx2Diag topology_substituted_draw).
        const bool has_tess_stages = (stage_mask & 0b110) != 0;
        const bool patch_list = MaxwellToVK::PrimitiveTopology(device, key.state.topology) ==
                                VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        if (!IsMeshPipeline() && patch_list != has_tess_stages) {
            topology_substituted_hash = key.Hash();
        }
    }
    if (build_log) {
        build_log->kind = IsMeshPipeline() ? "mesh" : "gfx";
        if (worker_thread) {
            build_log->thread = "worker";
        }
    }
    if ((*spv_modules)[NUM_STAGES - 1]) {
        const Shader::Info& fs_info{stage_infos[NUM_STAGES - 1]};
        for (size_t index = 0; index < fs_info.interpolation.size(); ++index) {
            if (fs_info.loads.Generic(index) &&
                fs_info.interpolation[index] == Shader::Interpolation::Flat) {
                fragment_reads_flat_inputs = true;
                break;
            }
        }
    }

    DescriptorLayoutBuilder builder{MakeBuilder(device, stage_infos)};
    uses_push_descriptor = builder.CanUsePushDescriptor();
    uses_descriptor_buffer = builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_WARNING(Render_Vulkan,
                        "Graphics pipeline {:016X} needs {} descriptor bytes per draw, falling back "
                        "to sets",
                        key.Hash(), descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(uses_push_descriptor);
        }
    }

    if (!uses_descriptor_buffer && VideoCommon::DepCensus::EdgeLevel() != 0) {
        // EDEN_NX2_DEP_EDGES: the payload entries as the stages add them, checked against the
        // types of the layout the payload is written for (any difference: no table, and the
        // pipeline's draws make their passes unknown)
        using namespace VideoCommon::DepCensus;
        std::vector<u8> kinds;
        std::vector<VkDescriptorType> expect;
        const auto add = [&](VkDescriptorType type, u8 kind, u32 count) {
            kinds.insert(kinds.end(), count, kind);
            expect.insert(expect.end(), count, type);
        };
        for (const Shader::Info& info : stage_infos) {
            for (const auto& desc : info.constant_buffer_descriptors) {
                add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, PAYLOAD_BUFFER, desc.count);
            }
            for (const auto& desc : info.storage_buffers_descriptors) {
                add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    desc.is_written ? u8{PAYLOAD_BUFFER | PAYLOAD_WRITE} : PAYLOAD_BUFFER,
                    desc.count);
            }
            for (const auto& desc : info.texture_buffer_descriptors) {
                add(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, PAYLOAD_TEXEL, desc.count);
            }
            for (const auto& desc : info.image_buffer_descriptors) {
                add(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, PAYLOAD_TEXEL, desc.count);
            }
            for (const auto& desc : info.texture_descriptors) {
                add(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, PAYLOAD_VIEW, desc.count);
            }
            for (const auto& desc : info.image_descriptors) {
                add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    desc.is_written ? u8{PAYLOAD_VIEW | PAYLOAD_WRITE} : PAYLOAD_VIEW,
                    desc.count);
            }
            // The spill, trace and bound check buffers: the shader's own, written
            add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, PAYLOAD_BUFFER | PAYLOAD_WRITE,
                (info.shared_spill_stride != 0 ? 1U : 0U) + (info.mesh_trace ? 1U : 0U) +
                    (info.write_bound_check ? 1U : 0U));
        }
        if (kinds.size() == num_descriptor_entries && expect == builder.PayloadTypes()) {
            dep_payload_kinds = std::move(kinds);
            dep_payload_valid = true;
        }
    }

    const VkDescriptorSetLayout set_layout{*descriptor_set_layout};
    pipeline_layout = builder.CreatePipelineLayout(set_layout);
    push_constant_stages = builder.PushConstantStages();
    if (!uses_descriptor_buffer) {
        descriptor_update_template =
            builder.CreateTemplate(set_layout, *pipeline_layout, uses_push_descriptor);
        if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, set_layout, stage_infos);
        }
    }

    if (build_log) {
        build_log->queued_ns = VideoCommon::PipelineLog::NowNs();
    }
    // The build is over: wake the scheduler thread and finish the log record.
    const auto mark_built = [this] {
        // Copied first: once is_built is set the pipeline may go away.
        const std::shared_ptr<VideoCommon::PipelineLog::Build> log{build_log};
        std::function<void()> built_callback;
        {
            std::scoped_lock lock{build_mutex};
            if (log && log->sched_wait_begin_ns != 0) {
                log->sched_wait_end_ns = VideoCommon::PipelineLog::NowNs();
                log->sched_wait_ns = log->sched_wait_end_ns - log->sched_wait_begin_ns;
            }
            built_callback = std::move(on_built);
            drawable.store(!pair_held, std::memory_order::release);
            is_built = true;
            build_condvar.notify_one();
        }
        if (log) {
            VideoCommon::PipelineLog::AddFrameWait(*log, log->sched_wait_ns, true);
        }
        VideoCommon::PipelineLog::Done(log);
        if (built_callback) {
            built_callback();
        }
    };
    auto func{[this, shader_notify, &render_pass_cache, pipeline_statistics, mark_built] {
        if (build_log) {
            build_log->start_ns = VideoCommon::PipelineLog::NowNs();
        }
        const VkRenderPass render_pass{render_pass_cache.Get(MakeRenderPassKey(key.state, device))};
        Validate();
        try {
            if (session_stop.Stopped()) {
                throw vk::Exception(VK_ERROR_UNKNOWN); // As the driver's: dropped, not failed.
            }
            MakePipeline(render_pass);
        } catch (const vk::Exception& exception) {
            if (!session_stop.Stopped()) {
                LOG_CRITICAL(Render_Vulkan, "Graphics pipeline {:016x} build failed: {}", key.Hash(),
                             BuildFailureText(exception));
            }
            if (build_log) {
                build_log->failed = true;
            }
            spv_modules.reset();
            build_failed.store(true, std::memory_order::release);
            mark_built();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }
        if (pipeline_statistics && pipeline) {
            pipeline_statistics->Collect(device, *pipeline);
        }
        // The driver holds what it needs now; the module set lives on in ShaderReuseCache while
        // pipelines may still need it (KK keeps each module's SPIR-V: 248 MiB in MKW).
#ifdef NX2_COH_DIAG
        static const bool cover_controls = VideoCommon::CoverCheck::ReadOption(VideoCommon::CohBook::Feed::CoverOption()).plant;
        if (!cover_controls) // (CoverVariant builds from them)
#endif
        spv_modules.reset();

        mark_built();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    // Before the build is queued: the build drops the modules.
    configure_func = ConfigureFunc(*spv_modules, stage_infos, configured_stages);
    if (worker_thread) {
        build_job = PipelineBuildJob::Queue(*worker_thread, std::move(func), build_log);
        met_job = build_job;
    } else {
        func();
    }
}

u8 GraphicsPipeline::SpecStages(const GraphicsShaderModules& modules,
                                const std::array<Shader::Info, NUM_STAGES>& infos) {
    u8 stages = 0;
    ConfigureFunc(modules, infos, stages);
    return stages;
}

const VideoCommon::CohCensus::SiteTable* GraphicsPipeline::CohSites() noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on) {
        return nullptr;
    }
    if (coh_sites == nullptr) {
        try {
            // Stage n's shader is program n + 1 (vertex A and B share stage 0); a stage the
            // pipeline does not have has no descriptors
            Census::SiteTable* const table = Census::NewSiteTable();
            for (u32 stage = 0; stage < NUM_STAGES; ++stage) {
                table->shader[stage] = key.unique_hashes[stage + 1];
                Census::AppendStageSites(*table, stage_infos[stage], stage);
            }
            coh_sites = table;
        } catch (...) {
        }
    }
    return coh_sites;
}

bool GraphicsPipeline::WritesOnlyAttachments() const noexcept {
    const auto written = [](const auto& desc) { return desc.is_written; };
    return std::ranges::none_of(stage_infos, [&](const Shader::Info& info) {
        return info.stores_global_memory || info.untracked_global_writes != 0 ||
               info.uses_global_increment || info.uses_global_decrement ||
               info.uses_atomic_f32_add || info.uses_atomic_f16x2_add ||
               info.uses_atomic_f16x2_min || info.uses_atomic_f16x2_max ||
               info.uses_atomic_f32x2_add || info.uses_atomic_f32x2_min ||
               info.uses_atomic_f32x2_max || info.uses_atomic_s32_min ||
               info.uses_atomic_s32_max || info.uses_int64_bit_atomics ||
               info.uses_atomic_image_u32 || info.uses_typeless_image_writes ||
               std::ranges::any_of(info.storage_buffers_descriptors, written) ||
               std::ranges::any_of(info.image_buffer_descriptors, written) ||
               std::ranges::any_of(info.image_descriptors, written);
    });
}

void GraphicsPipeline::AddTransition(GraphicsPipeline* transition) {
    // The newest successors only: the lists grew without bound over a session (MKW: 2386
    // pipelines, 42 MiB of keys after 24 min, and still growing). A dropped one is found again
    // through the cache (CurrentGraphicsPipelineSlowPath) and comes back here.
    constexpr size_t MaxTransitions = 16;
    if (transition_keys.size() >= MaxTransitions) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PipeTransitionEvict);
        transition_keys.erase(transition_keys.begin());
        transitions.erase(transitions.begin());
    }
    transition_keys.push_back(transition->key);
    transitions.push_back(transition);
}

bool GraphicsPipeline::SupportsNativeIndirectParameters(
    const Tegra::Engines::Maxwell3D& engine, Tegra::MemoryManager& memory,
    VideoCore::NativeIndirectProof* proof) const {
    if (handle_table_stages != 0) {
        // A handle table's elements are read from storage buffers at offsets each element
        // computes: no fixed handle range to check against the parameters.
        return false;
    }
    std::scoped_lock lock{buffer_cache.mutex};
    const GPUVAddr target = engine.regs.const_buffer.Address() + 0x640;
    const auto storage_aliases = [&](GPUVAddr descriptor, u32 bank, bool table_pointer) {
        std::pair<GPUVAddr, u32> binding{};
        const bool aliases = buffer_cache.StorageBufferAliases(descriptor, bank, target, 12,
                                                               &binding, table_pointer);
        if (proof != nullptr && !aliases) {
            proof->bindings.push_back({memory.Read<u64>(descriptor),
                                       memory.Read<u64>(descriptor + 8), binding.first,
                                       binding.second, table_pointer});
        }
        return aliases;
    };
    for (size_t stage = 0; stage < stage_infos.size(); ++stage) {
        const auto& info = stage_infos[stage];
        if (stage != 0 && info.native_draw_parameter_reads != 0) return false;
        const auto& cbufs = engine.state.shader_stages[stage].const_buffers;
        const auto handle_is_safe = [&](u32 bank, u32 offset, u64 bytes) {
            if (bank >= cbufs.size() || bytes > std::numeric_limits<u32>::max()) return false;
            if (proof != nullptr) {
                proof->handles.push_back({static_cast<u32>(stage), bank, offset, bytes});
            }
            const auto& cbuf = cbufs[bank];
            return cbuf.enabled && offset <= cbuf.size && bytes <= cbuf.size - offset &&
                !buffer_cache.GuestBuffersAlias(cbuf.address + offset, static_cast<u32>(bytes),
                                                target, 12);
        };
        const auto descriptors_are_safe = [&](const auto& descriptors) {
            for (const auto& descriptor : descriptors) {
                if (!descriptor.count || descriptor.size_shift >= 32) return false;
                const u64 bytes = (u64{descriptor.count - 1} << descriptor.size_shift) + 4;
                if (!handle_is_safe(descriptor.cbuf_index, descriptor.cbuf_offset, bytes)) return false;
                if constexpr (requires { descriptor.has_secondary; }) {
                    if (descriptor.has_secondary &&
                        !handle_is_safe(descriptor.secondary_cbuf_index,
                                        descriptor.secondary_cbuf_offset, bytes)) return false;
                }
            }
            return true;
        };
        if (!descriptors_are_safe(info.texture_descriptors) ||
            !descriptors_are_safe(info.image_descriptors) ||
            !descriptors_are_safe(info.texture_buffer_descriptors) ||
            !descriptors_are_safe(info.image_buffer_descriptors)) return false;
        for (const auto& descriptor : info.storage_buffers_descriptors) {
            if (descriptor.count != 1 || descriptor.cbuf_index >= cbufs.size()) return false;
            if (proof != nullptr) {
                proof->storages.push_back({static_cast<u32>(stage), descriptor.cbuf_index,
                                           descriptor.cbuf_offset, descriptor.indirect_offset});
            }
            const auto& cbuf = cbufs[descriptor.cbuf_index];
            if (!cbuf.enabled || descriptor.cbuf_offset > cbuf.size ||
                cbuf.size - descriptor.cbuf_offset < 16 ||
                storage_aliases(cbuf.address + descriptor.cbuf_offset, descriptor.cbuf_index,
                                false)) {
                return false;
            }
            if (descriptor.indirect_offset != ~0U) {
                // The buffer pointer is a table entry: check the buffer it points to as well.
                const GPUVAddr table = memory.Read<u64>(cbuf.address + descriptor.cbuf_offset);
                if (table != 0 &&
                    storage_aliases(table + descriptor.indirect_offset, descriptor.cbuf_index,
                                    true)) {
                    return false;
                }
            }
        }
    }
    return true;
}

template <typename Spec>
constexpr u32 PROV_STAGE_MASK = (Spec::enabled_stages[0] ? 1U : 0U) |
                                (Spec::enabled_stages[1] ? 2U : 0U) |
                                (Spec::enabled_stages[2] ? 4U : 0U) |
                                (Spec::enabled_stages[3] ? 8U : 0U) |
                                (Spec::enabled_stages[4] ? 16U : 0U);

template <typename Spec>
bool GraphicsPipeline::ConfigureImpl(bool is_indexed) {
    // 128: a 64-element handle table (light tables) and the pipeline's other textures
    // stay inline.
    boost::container::small_vector<VideoCommon::ImageViewInOut, 128> views;
    boost::container::small_vector<VideoCommon::SamplerId, 128> samplers;
    views.reserve(num_image_elements);
    samplers.reserve(num_textures);

    // EDEN_NX2_GPU_CENSUS (step 7e): the uploads made while this draw is configured.
    static const bool census = VideoCommon::GpuCensus::On();
    const u64 census_uploads =
        census ? VideoCommon::Nx2Perf::counters
                     .values[static_cast<size_t>(VideoCommon::Nx2Perf::Counter::Uploads)]
                     .load(std::memory_order_relaxed)
               : 0;
    {
        texture_cache.SynchronizeDescriptors(false);
    }

    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        buffer_cache.CohUniformReads(stage, stage_infos[stage].constant_buffer_read_sizes);
        buffer_cache.CohStoresOnly(stage, stores_only[stage]);
    }
    if (topology_substituted_hash != 0) [[unlikely]] {
        const u64 hash = topology_substituted_hash;
        const u32 topology = static_cast<u32>(key.state.topology.Value());
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::TopologySubstitutedDraw, hash,
            [&] { return fmt::format("{:016x}:{}", hash, topology); },
            [&] {
                return fmt::format("guest topology {} drawn as {}", topology,
                                   (stage_mask & 0b110) != 0 ? "a patch list" : "points");
            });
    }
    if (degraded) [[unlikely]] {
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            const u32 bits = stage_infos[stage].degraded;
            const u64 hash = key.unique_hashes[stage + 1];
            if (bits != 0) {
                VideoCommon::Nx2Diag::NoteKey(
                    VideoCommon::Nx2Diag::Counter::ShaderDegraded, hash,
                    [&] { return fmt::format("{:016x}:{:x}", hash, bits); },
                    [&] { return fmt::format("stage {}: {}", stage, Shader::Degraded::Names(bits)); });
            }
        }
    }
    if (untracked_global_stores) [[unlikely]] {
        VideoCommon::Nx2Diag::Note(untracked_stores_dropped
                                       ? VideoCommon::Nx2Diag::Counter::UntrackedStoreDraws
                                       : VideoCommon::Nx2Diag::Counter::UntrackedRoutedStores,
                                   [&] {
            std::string stages;
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                if (stage_infos[stage].untracked_global_stores != 0) {
                    stages += fmt::format(" stage {} shader {:016x}: {}", stage,
                                          key.unique_hashes[stage + 1],
                                          stage_infos[stage].untracked_global_stores);
                }
            }
            return "draw, stores/atomics through untracked pointers," + stages;
        });
    }

    const auto& regs{maxwell3d->regs};
    const bool via_header_index{regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding};
    // Linked samplers take the header's index: a header byte offset (Tegra::Texture::
    // TextureHeaderIndex, which FillImageViews applies to the view) names the sampler too.
    const bool switch2_handles{via_header_index && gpu_memory->UsesNativeTiling()};
    namespace Perf = VideoCommon::Nx2Perf;
    // Guest pointer memo: handle words through the stage's last host page (handle_memo).
    const bool memo_verify = Perf::guest_ptr_memo_verify;
    const auto config_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        const Shader::Info& info{stage_infos[stage]};
        constexpr bool root_aware = std::is_same_v<Spec, RootSpec>;
        const auto& cbufs{maxwell3d->state.shader_stages[stage].const_buffers};
        buffer_cache.UnbindGraphicsStorageBuffers(stage);
        buffer_cache.CohNvnSlots(stage, info.nvn_storage_slots);
        if constexpr (Spec::has_storage_buffers) {
            size_t ssbo_index{};
            for (const auto& desc : info.storage_buffers_descriptors) {
                ASSERT(desc.count == 1);
                if constexpr (root_aware) {
                    if (desc.cbuf_index == RootTables::Bank && !cbufs[RootTables::Bank].enabled) {
                        if (desc.is_written) buffer_cache.CohDeclare(stage, ssbo_index, key.unique_hashes[stage + 1], desc, true);
                        buffer_cache.BindGraphicsRootStorageBuffer(
                            stage, ssbo_index++, desc, key.unique_hashes[stage + 1],
                            &small_ssbo_reported[stage], info.storage_bases_first != ~0U);
                        continue;
                    }
                }
                buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                       desc.cbuf_offset, desc.is_written,
                                                       key.unique_hashes[stage + 1],
                                                       desc.static_size,
                                                       &small_ssbo_reported[stage],
                                                       desc.written_size,
                                                       desc.indirect_offset, desc.access_size,
                                                       info.storage_bases_first != ~0U,
                                                       static_cast<u8>(Shader::ClassifyReadBound(desc)),
                                                       &desc.read_bound, &desc.written_bound);
                if (desc.is_written) buffer_cache.CohDeclare(stage, ssbo_index, key.unique_hashes[stage + 1], desc);
                ++ssbo_index;
            }
        }
        Tegra::GuestPtrMemo handle_memo;
        const auto read_word{[&](GPUVAddr word_addr) -> u32 {
            u32 value;
            const auto result = gpu_memory->MemoRead(handle_memo, word_addr, &value, sizeof(value));
            if (result <= Tegra::MemoResult::MissGen) {
                if (!memo_verify) {
                    return value;
                }
                const u32 old_value = gpu_memory->Read<u32>(word_addr);
                if (old_value != value) {
                    Perf::GuestPtrMemoMismatchLog(word_addr, "handle word, stage", stage, value,
                                                  old_value);
                }
                return old_value;
            }
            return gpu_memory->Read<u32>(word_addr);
        }};
        const auto read_cbuf = [&](u32 bank, u32 offset) -> u32 {
            if constexpr (root_aware) {
                if (bank == RootTables::Bank && !cbufs[bank].enabled) {
                    return Tegra::Nx2RootTables::on
                               ? VideoCommon::ReadRootTable<u32>(maxwell3d->root_tables, offset)
                                     .value_or(0)
                               : 0;
                }
            }
            ASSERT(cbufs[bank].enabled);
            return read_word(cbufs[bank].address + offset);
        };
        const auto program_word = [&](u32 bank, u32 offset, auto type) {
            using T = decltype(type);
            if constexpr (root_aware) {
                if (bank == RootTables::Bank && !cbufs[bank].enabled) {
                    return Tegra::Nx2RootTables::on
                               ? VideoCommon::ReadRootTable<T>(maxwell3d->root_tables, offset)
                                     .value_or(0)
                               : T{};
                }
            }
            const GPUVAddr base = bank < cbufs.size() && cbufs[bank].enabled
                                      ? cbufs[bank].address : GPUVAddr{};
            return base ? gpu_memory->Read<T>(base + offset) : T{};
        };
        const auto read_handle{[&](const auto& desc, u32 index) {
            if (desc.handle_program != ~0U) {
                // Read by the shader from a storage buffer: computed for this draw.
                return TexturePair(VideoCommon::EvaluateTextureHandle(
                                       info, desc.handle_program, *gpu_memory,
                                       device.GetStorageBufferAlignment(),
                                       program_word),
                                   via_header_index);
            }
            const u32 index_offset{index << desc.size_shift};
            const u32 offset{desc.cbuf_offset + index_offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                if (desc.has_secondary) {
                    const u32 second_offset{desc.secondary_cbuf_offset + index_offset};
                    const u32 lhs_raw{read_cbuf(desc.cbuf_index, offset) << desc.shift_left};
                    const u32 rhs_raw{read_cbuf(desc.secondary_cbuf_index, second_offset)
                                      << desc.secondary_shift_left};
                    const u32 raw{lhs_raw | rhs_raw};
                    return TexturePair(raw, via_header_index);
                }
            }
            return TexturePair(read_cbuf(desc.cbuf_index, offset), via_header_index);
        }};
        const auto add_image{[&](const auto& desc, bool blacklist, bool written = false) LAMBDA_FORCEINLINE {
            for (u32 index = 0; index < desc.count; ++index) {
                const auto handle{read_handle(desc, index)};
                views.push_back({
                    .index = handle.first,
                    .blacklist = blacklist,
                    .written = written,
                    .id = {}
                });
            }
        }};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        const bool storage_pointer_handles{((storage_pointer_handle_stages >> stage) & 1) != 0};
        const bool handle_tables{((handle_table_stages >> stage) & 1) != 0};
        for (const auto& desc : info.texture_descriptors) {
            if (handle_tables && VideoCommon::IsHandleTable(desc)) [[unlikely]] {
                // A table of handles the shader indexes (one shadow map per light), read in one
                // go; elements repeating a sampler share its lookup.
                // The sampler of the run of equal sampler indices so far (none before the first).
                bool have_sampler{};
                u32 last_sampler_index{};
                VideoCommon::SamplerId sampler{};
                VideoCommon::EvaluateTextureHandles(
                    info, desc.handle_program, *gpu_memory, device.GetStorageBufferAlignment(),
                    program_word,
                    desc.count, [&](u32, u32 raw) {
                        auto handle{TexturePair(raw, via_header_index)};
                        if (switch2_handles) {
                            handle.second = Tegra::Texture::TextureHeaderIndex(
                                handle.second, regs.tex_header.limit, true);
                        }
                        views.push_back({.index = handle.first,
                                         .fetched = static_cast<bool>(
                                             desc.is_fetched & texture_cache.fetch_whole),
                                         .table = true,
                                         .table_depth = desc.is_depth,
                                         .table_type = desc.type});
                        if (!have_sampler || handle.second != last_sampler_index) {
                            sampler = texture_cache.GetSamplerId(handle.second, false);
                            last_sampler_index = handle.second;
                            have_sampler = true;
                        }
                        samplers.push_back(sampler);
                    });
                continue;
            }
            for (u32 index = 0; index < desc.count; ++index) {
                const bool pointer_word{storage_pointer_handles &&
                                        VideoCommon::HandleIsStoragePointer(info, desc, index)};
                auto handle{pointer_word ? VideoCommon::NULL_TEXTURE_HANDLE
                                         : read_handle(desc, index)};
                if (switch2_handles) {
                    handle.second = Tegra::Texture::TextureHeaderIndex(
                        handle.second, regs.tex_header.limit, true);
                }
                // (Read by texel or its size asked: a trimmed image is replaced whole, as
                // for a storage binding.)
                views.push_back(
                    {.index = handle.first,
                     .fetched = static_cast<bool>(desc.is_fetched & texture_cache.fetch_whole)});

                VideoCommon::SamplerId sampler{texture_cache.GetSamplerId(handle.second, false)};
                samplers.push_back(sampler);
                if (desc.count == 1 && !desc.is_fetched) views.back().only_sampled = sampler;
            }
        }
        if constexpr (Spec::has_images) {
            for (const auto& desc : info.image_descriptors) {
                // (Storage images: written, or read where the memory profile trims images.)
                add_image(desc, desc.is_written | texture_cache.storage_read, desc.is_written);
            }
        }

        return true;
    }};
    {
        if constexpr (Spec::enabled_stages[0]) {
            config_stage(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            config_stage(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            config_stage(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            config_stage(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            config_stage(4);
        }
    }
    ASSERT(views.size() == num_image_elements);
    ASSERT(samplers.size() == num_textures);
    {
        texture_cache.FillImageViews(std::span(views.data(), views.size()), false,
                                     Spec::has_images);
    }
    // Provenance (EDEN_NX2_PROV): the enabled stages' views. One unconditional out-of-line
    // call, a no-op outside a window (PGO profile kept).
    ProvNoteGraphicsViews(stage_infos.data(), PROV_STAGE_MASK<Spec>, views.data(), texture_cache);
    if (VideoCommon::Nx2Perf::DrawPrepStats()) {
        stats_last_views.resize(views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            stats_last_views[i] = views[i].id;
        }
    }

    VideoCommon::ImageViewInOut* texture_buffer_it{views.data()};
    const auto bind_stage_info{[&](size_t stage) LAMBDA_FORCEINLINE {
        size_t index{};
        const auto add_buffer{[&](const auto& desc) {
            constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
            for (u32 i = 0; i < desc.count; ++i) {
                bool is_written{false};
                if constexpr (is_image) {
                    is_written = desc.is_written;
                }
                ImageView& image_view{texture_cache.GetImageView(texture_buffer_it->id)};
                PixelFormat format{image_view.format};
                if constexpr (is_image) {
                    if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                        format = *explicit_format;
                    }
                }
                buffer_cache.BindGraphicsTextureBuffer(stage, index, image_view.GpuAddr(),
                                                       image_view.BufferSize(), format,
                                                       is_written, is_image);
                if (is_written) {
                    VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Image,
                                               image_view.GpuAddr(), image_view.BufferSize());
                }
                ++index;
                ++texture_buffer_it;
            }
        }};
        buffer_cache.UnbindGraphicsTextureBuffers(stage);

        const Shader::Info& info{stage_infos[stage]};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        texture_buffer_it += Shader::NumDescriptors(info.texture_descriptors);
        if constexpr (Spec::has_images) {
            texture_buffer_it += Shader::NumDescriptors(info.image_descriptors);
        }
    }};
    {
        if constexpr (Spec::enabled_stages[0]) {
            bind_stage_info(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            bind_stage_info(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            bind_stage_info(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            bind_stage_info(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            bind_stage_info(4);
        }
    }

    if (regs.transform_feedback_enabled != 0) {
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
    }

    // From here until the draw is recorded nothing may submit (texture cache staging).
    texture_cache.draw_setup_in_progress = true;
    if (VideoCommon::BookDoor::decide) {
        buffer_cache.book_window_image = [this, &views](DAddr addr, u64 size) {
            return texture_cache.WindowImageOutput({views.data(), views.size()}, true, addr, size);
        };
    }
    SCOPE_EXIT {
        if (VideoCommon::BookDoor::decide) buffer_cache.book_window_image = {};
        texture_cache.draw_setup_in_progress = false;
    };
    // Buffer uses and writes are noted from here on; RasterizerVulkan::PrepareDraw closes the
    // window once the draw is recorded.
    scheduler.OpenRecordWindow();
    // EDEN_NX2_DEP_CENSUS: the draw's descriptor accesses while the dump window is open
    // EDEN_NX2_DEP_EDGES: the fast capture (the pass's new reads only)
    // EDEN_NX2_DEP_EDGES: the worker reads the accesses from the descriptor payload
    // (ConfigureDraw); the census capture beside it only to verify (EDEN_NX2_DEP_VERIFY)
    const bool dep_census = scheduler.DepCensusCapture();
    if (dep_census) [[unlikely]] {
        scheduler.BeginDepCapture();
    }
    if (scheduler.DepEdges()) {
        scheduler.BeginDepFastDraw();
    }
    // The stages the Spec does not set have no program: their storage and texel bindings are
    // emptied, not kept from an earlier pipeline (the buffer cache updates all five stages and
    // would resolve and mark them written at every draw).
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!Spec::enabled_stages[stage]) {
            buffer_cache.UnbindGraphicsStorageBuffers(stage);
            buffer_cache.UnbindGraphicsTextureBuffers(stage);
        }
    }
    // A submit between here and the draw's record (a render target update can finish the tick)
    // leaves the geometry binds in the previous command buffer (upstream fced4c09e3).
    const u64 geometry_tick = scheduler.CurrentTick();
    {
        buffer_cache.UpdateGraphicsBuffers(is_indexed);
        buffer_cache.BindHostGeometryBuffers(is_indexed);
    }

    {
        guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    }

    RescalingPushConstant rescaling;
    RenderAreaPushConstant render_area;
    std::optional<StagingBufferRef> mesh_trace;
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    const auto prepare_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        {
            buffer_cache.BindHostStageBuffers(stage);
            rescaling.PushStorageBases(stage_infos[stage], buffer_cache.StorageHostBases(stage));
        }
        const VideoCommon::ImageViewInOut* const stage_views{views_it};
        {
            PushImageDescriptors(texture_cache, guest_descriptor_queue, stage_infos[stage],
                                 rescaling, samplers_it, views_it);
        }
        const auto& info{stage_infos[stage]};
        if (dep_census) {
            // As PushImageDescriptors adds them: textures, then storage images (the buffer views
            // before them are noted where the buffer cache binds them).
            const VideoCommon::ImageViewInOut* view{
                stage_views + Shader::NumDescriptors(info.texture_buffer_descriptors) +
                Shader::NumDescriptors(info.image_buffer_descriptors)};
            // `bound`: the view PushImageDescriptors really binds for a texture (a handle table
            // element it rejects, or a view without a handle of the sampled type, binds the null
            // image: no access).
            const auto note = [&](bool write, const Shader::TextureDescriptor* texture) {
                const VideoCommon::ImageViewId id{(view++)->id};
                if (!id) {
                    scheduler.NoteDispatchImage(VK_NULL_HANDLE, write);
                    return;
                }
                ImageView& image_view{texture_cache.GetImageView(id)};
                if (texture != nullptr &&
                    ((VideoCommon::IsHandleTable(*texture) &&
                      id != VideoCommon::NULL_IMAGE_VIEW_ID &&
                      !image_view.TableBindable(texture->type, texture->is_depth)) ||
                     image_view.Handle(texture->type) == VK_NULL_HANDLE)) {
                    scheduler.NoteDispatchImage(VK_NULL_HANDLE, write);
                    return;
                }
                const auto& range{image_view.range};
                // A slice view of a 3D image: layer 0, as its attachment range
                // (MakeSubresourceRange), so both uses of a slice meet. The levels are the host
                // image's.
                const bool slice{True(image_view.flags & VideoCommon::ImageViewFlagBits::Slice)};
                scheduler.NoteDispatchImage(
                    image_view.ImageHandle(), write, image_view.dep_level, image_view.dep_levels,
                    slice ? 0U : static_cast<u32>(range.base.layer),
                    slice ? 1U : static_cast<u32>(range.extent.layers));
            };
            for (const auto& desc : info.texture_descriptors) {
                for (u32 index = 0; index < desc.count; ++index) {
                    note(false, &desc);
                }
            }
            for (const auto& desc : info.image_descriptors) {
                for (u32 index = 0; index < desc.count; ++index) {
                    note(desc.is_written, nullptr);
                }
            }
        }
        if (info.mesh_trace) {
            // Task and mesh stage share the draw's slot.
            if (!mesh_trace) {
                mesh_trace = ProvMesh::Acquire(buffer_cache.runtime, key.unique_hashes);
            }
            guest_descriptor_queue.AddBuffer(mesh_trace->buffer, mesh_trace->device_address,
                                             mesh_trace->offset, Shader::MESH_TRACE_BYTES);
        }
        if (info.uses_render_area) {
            render_area.uses_render_area = true;
            // Switch 2 titles may never program the surface clip; use colour target 0 then.
            const u32 clip_width = regs.surface_clip.width, clip_height = regs.surface_clip.height;
            const bool clip_set = clip_width != 0 && clip_height != 0;
            render_area.words = {static_cast<float>(clip_set ? clip_width : u32{regs.rt[0].width}),
                                 static_cast<float>(clip_set ? clip_height : u32{regs.rt[0].height})};
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        prepare_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        prepare_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        prepare_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        prepare_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        prepare_stage(4);
    }
    if (VideoCommon::g_prep_check_writes) [[unlikely]] {
        // Draw-prep verify: the draw's storage buffer writes (texel buffer ones are noted where
        // they are bound; storage images stay in the texture cache).
        const auto& channel = buffer_cache.CurrentChannel();
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            for (u64 mask = channel.enabled_storage_buffers[stage] &
                            channel.written_storage_buffers[stage];
                 mask != 0; mask &= mask - 1) {
                const auto& binding = channel.storage_buffers[stage][std::countr_zero(mask)];
                VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Storage, binding.gpu_addr,
                                           binding.written_size != 0 ? binding.written_size
                                                                     : binding.size);
            }
        }
    }
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason::Upload);
        buffer_cache.any_buffer_uploaded = false;
    }
    {
        // RT clip width: targets over a sampled view take their register shape in this
        // lookup (no second lookup after the descriptors were taken).
        texture_cache.RtClipWidthPreCheck(
            std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()});
        texture_cache.UpdateRenderTargets(false, WritesDepthStencil(maxwell3d->regs));
        texture_cache.CheckFeedbackLoop(
            std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()});
    }
    if (census) [[unlikely]] {
        CensusBindings(std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()},
                       std::span<const VideoCommon::SamplerId>{samplers.data(), samplers.size()},
                       census_uploads, is_indexed);
    }
    if (IsBuilt() && !pipeline) {
        return false;
    }
    if (scheduler.CurrentTick() != geometry_tick) [[unlikely]] {
        RebindGeometryAfterSubmit(is_indexed);
    }
    if (!ConfigureDraw(is_indexed,
                       std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()},
                       rescaling, render_area)) {
        return false;
    }
    if (TracksDrawnTargets()) {
        // Unbuilt-pipeline draw skip: the targets this recorded draw may write (a potential
        // write, not a proven one). Colour slots with an enabled mask the fragment shader stores
        // (attachments are bound in slot order; a dual-source draw writes slot 0 only), and the
        // depth/stencil target when the draw writes it. Nothing for the provable no-ops: no
        // rasterization, a NEVER depth or stencil test, a draw under a GPU render-enable
        // predicate (conditional rendering); nor for a pipeline whose build failed (the worker
        // drops such a draw). A draw recorded before its build finished counts: it waits for it.
        using CmpOp = Maxwell::ComparisonOp;
        const auto never = [](CmpOp op) { return op == CmpOp::Never_D3D || op == CmpOp::Never_GL; };
        // The register alone does not say it: a game that never writes render_enable leaves mode 0
        // (False) and draws all the same; a False it wrote ends in !ShouldExecute().
        using Mode = Maxwell::RenderEnable::Mode;
        const auto condition_mode{maxwell3d->CurrentRenderCondition().mode};
        const bool predicated{!maxwell3d->ShouldExecute() ||
                              (regs.render_enable_override ==
                                   Maxwell::RenderEnable::Override::UseRenderEnable &&
                               condition_mode != Mode::True && condition_mode != Mode::False)};
        const bool no_op{(regs.depth_test_enable != 0 && never(regs.depth_test_func)) ||
                         (regs.stencil_enable != 0 &&
                          (never(regs.stencil_front_op.func) ||
                           (regs.stencil_two_side_enable != 0 && never(regs.stencil_back_op.func))))};
        if (regs.rasterize_enable != 0 && !predicated && !no_op && !BuildFailed()) {
            const auto& fragment{stage_infos[NUM_STAGES - 1]};
            const bool dual_source{key.state.attachment0_dual_source_blend != 0};
            const u32 count{std::min<u32>(regs.rt_control.count, dual_source ? 1U : 8U)};
            u32 written{};
            for (u32 index = 0; index < count; ++index) {
                const auto& mask{regs.color_mask[regs.color_mask_common ? 0 : index]};
                if ((mask.raw & 0x1111) != 0 && fragment.stores_frag_color[index]) {
                    written |= 1U << index;
                }
            }
            if (WritesDepthStencil(regs)) {
                written |= 1U << 8;
            }
            texture_cache.NoteDrawn(written);
        }
    }
    return true;
}

u32 GraphicsPipeline::CertainWriteSlots() const noexcept {
    // As NoteDrawn's mask above, but for what the draw writes for certain (CohCommitDraw): a
    // draw under a render-enable condition the CPU evaluated runs like any other (one the GPU
    // decides is left out by the rasterizer), and one recorded before its build finished does
    // not count, the build can still fail.
    if (configure_waited || BuildFailed()) {
        return NoCertainWrites;
    }
    const auto& regs{maxwell3d->regs};
    const auto picks_viewport = [this] {
        return std::ranges::any_of(stage_infos, [](const Shader::Info& info) {
            return info.stores[Shader::IR::Attribute::ViewportIndex] ||
                   info.stores[Shader::IR::Attribute::ViewportMask];
        });
    };
    // (Which texels a draw reaches is not looked at.)
    if (regs.rasterize_enable == 0 || ScissorsEmpty(regs, picks_viewport)) {
        return 0;
    }
    u32 written{};
    if (TestsNeverPass(regs, [this]() -> const Framebuffer& {
            return *texture_cache.GetFramebuffer();
        })) {
        // Its fail operations can still write the stencil.
        written = WritesStencil(regs, false) ? 1U << 8 : 0U;
    } else {
        const auto& fragment{stage_infos[NUM_STAGES - 1]};
        const bool dual_source{key.state.attachment0_dual_source_blend != 0};
        const u32 count{std::min<u32>(regs.rt_control.count, dual_source ? 1U : 8U)};
        for (u32 index = 0; index < count; ++index) {
            const auto& mask{regs.color_mask[regs.color_mask_common ? 0 : index]};
            if ((mask.raw & 0x1111) != 0 && fragment.stores_frag_color[index]) {
                written |= 1U << index;
            }
        }
        if (WritesDepthStencil(regs)) {
            written |= 1U << 8;
        }
    }
    return written;
}

u32 GraphicsPipeline::FragmentColorOutputs() const noexcept {
    const auto& fragment{stage_infos[NUM_STAGES - 1]};
    const u32 count{key.state.attachment0_dual_source_blend != 0 ? 1U : 8U};
    u32 outputs{};
    for (u32 index = 0; index < count; ++index) {
        outputs |= fragment.stores_frag_color[index] ? 1U << index : 0U;
    }
    return outputs;
}

void GraphicsPipeline::CensusBindings(std::span<const VideoCommon::ImageViewInOut> views,
                                      std::span<const VideoCommon::SamplerId> samplers,
                                      u64 uploads_before, bool is_indexed) {
    namespace GpuCensus = VideoCommon::GpuCensus;
    using GpuCensus::Key;
    // Identities in a fixed order: views, samplers, then per stage its uniform and storage
    // buffers (device address and full size).
    std::vector<std::pair<u64, u64>> ids;
    ids.reserve(views.size() + samplers.size() + 16);
    // Step 9: the same by kind (Key::BindViewResources order), with vertex and index buffers.
    enum : size_t { View, Sampler, Uniform, Storage, Vertex, Index, NumKinds };
    std::array<std::vector<std::pair<u64, u64>>, NumKinds> kind_ids;
    for (const auto& view : views) {
        ids.emplace_back(view.id.index, 0);
        kind_ids[View].push_back(ids.back());
    }
    for (const auto sampler : samplers) {
        ids.emplace_back(sampler.index, 1);
        kind_ids[Sampler].push_back(ids.back());
    }
    const auto& channel = buffer_cache.CurrentChannel();
    const auto identity = [](const auto& binding) {
        return std::pair<u64, u64>{binding.device_addr, u64{binding.size} | (u64{1} << 63)};
    };
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        for (u32 mask = channel.enabled_uniform_buffer_masks[stage]; mask != 0; mask &= mask - 1) {
            ids.push_back(identity(channel.uniform_buffers[stage][std::countr_zero(mask)]));
            kind_ids[Uniform].push_back(ids.back());
        }
        for (u64 mask = channel.enabled_storage_buffers[stage]; mask != 0; mask &= mask - 1) {
            ids.push_back(identity(channel.storage_buffers[stage][std::countr_zero(mask)]));
            kind_ids[Storage].push_back(ids.back());
        }
    }
    for (size_t slot = 0; slot < channel.vertex_buffers.size(); ++slot) {
        const auto& binding = channel.vertex_buffers[slot];
        if (binding.buffer_id != VideoCommon::NULL_BUFFER_ID && binding.size != 0) {
            auto id = identity(binding);
            id.second |= u64{slot} << 32;
            kind_ids[Vertex].push_back(id);
        }
    }
    if (is_indexed) {
        kind_ids[Index].push_back(identity(channel.index_buffer));
    }
    for (size_t kind = 0; kind < NumKinds; ++kind) {
        const auto& now = kind_ids[kind];
        const auto& last = census_last_kind_ids[kind];
        const auto key = [kind](size_t changed) {
            return static_cast<Key>(static_cast<size_t>(Key::BindViewResources) + 2 * kind +
                                    changed);
        };
        GpuCensus::Add(key(0), now.size());
        if (census_seen) {
            size_t changed = now.size();
            if (now.size() == last.size()) {
                changed = 0;
                for (size_t i = 0; i < now.size(); ++i) {
                    changed += now[i] != last[i] ? 1 : 0;
                }
            }
            GpuCensus::Add(key(1), changed);
        }
    }
    census_last_kind_ids = std::move(kind_ids);
    GpuCensus::Add(Key::BindConfigures, 1);
    GpuCensus::Add(Key::BindResources, ids.size());
    if (!census_seen) {
        GpuCensus::Add(Key::BindFirst, 1);
    } else {
        size_t changed = 0;
        if (ids.size() != census_last_ids.size()) {
            changed = ids.size();
        } else {
            for (size_t i = 0; i < ids.size(); ++i) {
                changed += ids[i] != census_last_ids[i] ? 1 : 0;
            }
        }
        GpuCensus::Add(Key::BindChanged, changed);
        if (changed <= 2) {
            GpuCensus::Add(Key::BindLe2Changed, 1);
        }
    }
    census_last_ids = std::move(ids);
    const u64 refreshes =
        VideoCommon::Nx2Perf::counters
            .values[static_cast<size_t>(VideoCommon::Nx2Perf::Counter::Uploads)]
            .load(std::memory_order_relaxed) -
        uploads_before;
    GpuCensus::Add(Key::BindRefreshes, refreshes);
    if (refreshes != 0) {
        GpuCensus::Add(Key::BindRefreshDraws, 1);
    }
    // The payload as ConfigureDraw's descriptor buffer reuse compares it (whole entries).
    const auto* const entries =
        static_cast<const DescriptorUpdateEntry*>(guest_descriptor_queue.UpdateData());
    if (census_seen && census_last_payload.size() == num_descriptor_entries &&
        std::memcmp(census_last_payload.data(), entries,
                    num_descriptor_entries * sizeof(DescriptorUpdateEntry)) == 0) {
        GpuCensus::Add(Key::BindPayloadReused, 1);
    }
    census_last_payload.assign(entries, entries + num_descriptor_entries);
    census_seen = true;
}

void GraphicsPipeline::RebindGeometryAfterSubmit(bool is_indexed) {
#ifdef NX2_COH_DIAG
    // The end of a store rests on the indices as they were bound the first time: nobody looks again.
    if (is_indexed && buffer_cache.coh_end_by_index) VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::LeaseUnreadIndex);
#endif
    Tegra::UpCensus::Add(Tegra::UpCensus::C::MidDrawGeometryRebinds);
    buffer_cache.BindHostGeometryBuffers(is_indexed);
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason::Upload);
        buffer_cache.any_buffer_uploaded = false;
    }
}

std::optional<VideoCommon::PassRanges::Draw> GraphicsPipeline::OrderFoldedDraw(
    bool is_indexed, std::span<const VideoCommon::ImageViewInOut> views) {
    BufferCacheRuntime& runtime = buffer_cache.runtime;
    const bool has_geometry = !IsMeshPipeline() && key.unique_hashes[4] != 0;
    const bool samples_target =
        has_geometry && std::ranges::any_of(views, [&](const VideoCommon::ImageViewInOut& view) {
            return view.id && !view.rejected &&
                   scheduler.PassHasImage(texture_cache.GetImageView(view.id).ImageHandle());
        });
    if (has_geometry && !geometry_writes) {
        runtime.OrderPassReader(samples_target);
    }
    if (!geometry_writes && !runtime.OrdersPassDraws()) {
        return std::nullopt;
    }
    using VideoCommon::Nx2Perf::Counter;
    static u32 sample{};
    const bool timed = VideoCommon::Nx2Perf::enabled && (++sample & 63) == 0;
    const u64 start = timed ? VideoCommon::Nx2Perf::CsNowNs() : 0;
    auto& writes = runtime.pass_draw_writes;
    auto& reads = runtime.pass_draw_reads;
    bool limited = buffer_cache.CollectPassRanges(writes, reads, is_indexed,
                                                  geometry_unread_ssbos) &&
                   !untracked_writes && !geometry_writes_image;
#ifdef NX2_COH_DIAG
    // EDEN_NX2_DIAG_FOLD_EXTENT_MIB: every write of a folded draw taken for this large, so that
    // the rule has to end the passes it otherwise never does
    static const u64 planted = [] {
        const char* const mib = std::getenv("EDEN_NX2_DIAG_FOLD_EXTENT_MIB");
        return mib != nullptr ? std::strtoull(mib, nullptr, 10) << 20 : 0;
    }();
    if (geometry_writes && planted != 0) {
        for (VideoCommon::PassRange& range : writes) {
            range.end = range.begin != range.end ? range.begin + planted : range.end;
        }
    }
#endif
    if (geometry_writes && limited) {
        // Textures are no part of the ranges: a sampled image is a copy of its own, refreshed
        // outside the pass after a write under it. A program that writes under one is not joined,
        // nor one that samples an image the pass itself writes.
        constexpr u64 MaxExtent = 1ULL << 20;
        limited = std::ranges::none_of(writes, [&](const VideoCommon::PassRange& range) {
            return range.end - range.begin > MaxExtent ||
                   (range.begin != range.end &&
                    texture_cache.HasImageOver(range.begin, range.end - range.begin));
        });
    }
    const VideoCommon::PassRanges::Draw draw{writes, reads, !limited};
    runtime.OrderPassDraw(draw, geometry_writes, !views.empty(), samples_target);
    if (timed) {
        VideoCommon::Nx2Perf::Add(Counter::FoldNs, VideoCommon::Nx2Perf::CsNowNs() - start);
        VideoCommon::Nx2Perf::Add(Counter::FoldNsDraws);
    }
    return draw;
}

bool GraphicsPipeline::ConfigureDraw(bool is_indexed,
                                     std::span<const VideoCommon::ImageViewInOut> views,
                                     const RescalingPushConstant& rescaling,
                                     const RenderAreaPushConstant& render_area) {
    const void* const descriptor_data{guest_descriptor_queue.UpdateData()};

    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (descriptor_set_layout && uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        const bool reuse_allocation =
            last_descriptor_buffer_generation == descriptor_buffer_ring.CurrentGeneration() &&
            last_descriptor_payload.size() == num_descriptor_entries &&
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) == 0;
        if (reuse_allocation) {
            descriptor_buffer_offset = last_descriptor_buffer_offset;
            descriptor_buffer_chunk = last_descriptor_buffer_chunk;
            descriptor_buffer_ring.TouchFrame(scheduler);
        } else {
            const DescriptorBufferRing::Allocation alloc{
                descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
            if (!alloc.host) {
                VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::DescriptorRingFull, [&] {
                    return fmt::format("descriptor buffer ring full: graphics {:016x} draw skipped",
                                       key.Hash());
                });
                return false;
            }
            WriteDescriptorBuffer(device, descriptor_buffer_layout, entries, alloc.host);
            descriptor_buffer_offset = alloc.offset;
            descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_offset = alloc.offset;
            last_descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_generation = alloc.generation;
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }

    // Native indirect draws read GPU-written parameters. Once one barrier ran, a later one is
    // needed only after work outside a render pass (the only writers besides draws; the scheduler
    // then records it before the next pass begins) or after a draw that wrote memory.
    if (maxwell3d->engine_state != Tegra::Engines::Maxwell3D::EngineHint::None &&
        maxwell3d->GetNativeMacroEngine().native_turing && scheduler.NeedsIndirectReadBarrier()) {
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
        scheduler.RecordIndirectReadBarrier();
    }

    const std::optional<VideoCommon::PassRanges::Draw> pass_draw{
        buffer_cache.runtime.FoldsGeometry() ? OrderFoldedDraw(is_indexed, views) : std::nullopt};
    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    // The last thing before the draw's number that can land an image: a target left for its load op may be loaded there, and
    // so may a written image that was told of a landing since it was prepared
    texture_cache.LookAgain(views, true);
    OperateForBook(texture_cache, buffer_cache, views, true, is_indexed, false, this);
    if (framebuffer->NumImages() == 0) {
        // No attachments: the pass needs the area the draw can touch only.
        const auto writes_viewport = [](const Shader::Info& info) {
            return info.stores[Shader::IR::Attribute::ViewportIndex] ||
                   info.stores[Shader::IR::Attribute::ViewportMask];
        };
        const bool vertex_only = !IsMeshPipeline() && key.unique_hashes[2] == 0 &&
                                 key.unique_hashes[3] == 0 && key.unique_hashes[4] == 0;
        scheduler.RequestDrawRenderpass(
            framebuffer,
            NoAttachmentDrawArea(device, *maxwell3d, texture_cache.IsRescaling(),
                                 std::ranges::any_of(stage_infos, writes_viewport), vertex_only),
            VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
    } else {
        scheduler.RequestRenderpass(framebuffer, VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
    }
    if (pass_draw) {
        buffer_cache.runtime.NotePassDraw(*pass_draw, writes_image);
    }
    // Only a draw recorded before the build finished can find it failed on the command side.
    configure_waited = !IsBuilt();
    if (!configure_waited && !pipeline) [[unlikely]] {
        // The build failed since ConfigureImpl looked: the draw is not recorded.
        return false;
    }
    if (configure_waited) {
        // The draw waits for the build: ahead of the background builds, and the scheduler thread
        // builds it itself when it gets there before a worker did.
        PromoteWaitedBuild();
        scheduler.Record([this](vk::CommandBuffer) { WaitForBuild(); });
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const bool update_rescaling{scheduler.UpdateRescaling(is_rescaling)};
    const bool bind_pipeline{scheduler.UpdateGraphicsPipeline(this)};
    const bool bind_descriptor_buffer{
        descriptor_set_layout && uses_descriptor_buffer &&
        scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk)};

    // Log graphics pipeline binding
    if (bind_pipeline && GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string pipeline_info = fmt::format("hash={:#016x}", key.Hash());
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(false, pipeline_info);
    }

    bool update_descriptors = true;
    if (descriptor_set_layout && !uses_push_descriptor && !uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        update_descriptors =
            bind_pipeline || last_descriptor_payload.size() != num_descriptor_entries ||
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) != 0;
        if (update_descriptors) {
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }
    if (scheduler.DepCensusCapture()) [[unlikely]] { // EDEN_NX2_DEP_CENSUS: this draw's capture
        scheduler.EndDepCapture(num_descriptor_entries);
        scheduler.DepSetSites(CohSites()); // EDEN_NX2_COH_CENSUS
        scheduler.DepAttach(false);
    }
    // EDEN_NX2_DEP_EDGES: the worker takes the draw's accesses from the payload below
    const u8 dep_flags = !scheduler.DepEdges() ? u8{0}
                         : dep_payload_valid   ? scheduler.EndDepFastDraw()
                                               : VideoCommon::DepCensus::DRAW_CAPTURED;
    scheduler.Record([this, waited = configure_waited, descriptor_data, bind_pipeline,
                      update_descriptors, dep_flags,
                      descriptor_buffer_offset, descriptor_buffer_chunk, bind_descriptor_buffer,
                      rescaling_data = rescaling.Data(), is_rescaling, update_rescaling,
                      storage_bases = rescaling.storage_bases,
                      storage_bases_end = rescaling.storage_bases_end,
                      uses_render_area = render_area.uses_render_area,
                      render_area_data = render_area.words](vk::CommandBuffer cmdbuf) {
        if (dep_flags != 0) {
            VideoCommon::DepCensus::WorkerDrawPayload(
                dep_payload_kinds.data(), descriptor_data, num_descriptor_entries,
                sizeof(DescriptorUpdateEntry), dep_flags);
        }
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        // Built by now (a draw recorded before the build finished waits above). Without a
        // pipeline the host still has the one bound before, also when bind_pipeline is false:
        // the draws of this configure skip themselves (SkipFailedDraw in the rasterizer; only
        // draws whose configure waited check the flag, and only such configures set it).
        if (waited) [[unlikely]] {
            scheduler.worker_failed_graphics = {.failed = !pipeline,
                                                .hash = pipeline ? 0 : key.Hash()};
        }
        if (!pipeline) [[unlikely]] {
            return;
        }
        if (bind_pipeline) {
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
        }
        cmdbuf.PushConstants(*pipeline_layout, push_constant_stages,
                             RESCALING_LAYOUT_WORDS_OFFSET, sizeof(rescaling_data),
                             rescaling_data.data());
        if (update_rescaling) {
            const f32 config_down_factor{Settings::values.resolution_info.down_factor};
            const f32 scale_down_factor{is_rescaling ? config_down_factor : 1.0f};
            cmdbuf.PushConstants(*pipeline_layout, push_constant_stages,
                                 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, sizeof(scale_down_factor),
                                 &scale_down_factor);
        }
        if (uses_render_area) {
            cmdbuf.PushConstants(*pipeline_layout, push_constant_stages,
                                 RENDERAREA_LAYOUT_OFFSET, sizeof(render_area_data),
                                 &render_area_data);
        }
        if (storage_bases_end != 0) {
            cmdbuf.PushConstants(*pipeline_layout, push_constant_stages,
                                 Shader::Backend::SPIRV::STORAGE_BASES_OFFSET,
                                 storage_bases_end * sizeof(u32), storage_bases.data());
        }
        if (!descriptor_set_layout) {
            return;
        }
        if (uses_descriptor_buffer) {
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout,
                                                    0, descriptor_data);
        } else if (update_descriptors) {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set, *descriptor_update_template, descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout, 0,
                                      descriptor_set, nullptr);
        }
    });
    return true;
}

void GraphicsPipeline::OnBuilt(std::function<void()> callback) {
    {
        std::scoped_lock lock{build_mutex};
        if (!is_built.load(std::memory_order::relaxed)) {
            on_built = std::move(callback);
            return;
        }
    }
    callback();
}

void GraphicsPipeline::WaitForBuild() {
    {
        std::scoped_lock lock{build_mutex};
        if (is_built.load(std::memory_order::relaxed)) {
            return;
        }
        if (build_log && build_log->sched_wait_begin_ns == 0) {
            build_log->sched_wait_begin_ns = VideoCommon::PipelineLog::NowNs();
        }
    }
    const Common::SoundHold::BuildWait build_wait;
    // Unlocked: the build marks the pipeline built under build_mutex. A copy of the job: once
    // built, the pipeline may go away.
    if (const std::shared_ptr<PipelineBuildJob> job{build_job}; job && job->TrySteal()) {
        return;
    }
    std::unique_lock lock{build_mutex};
    build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
}

void GraphicsPipeline::MakePipeline(VkRenderPass render_pass) {
    // Without VK_EXT_mesh_shader their draws are skipped and no pipeline is created: there is no
    // vertex input state to create it with.
    const bool is_mesh{IsMeshPipeline()};
    if (is_mesh && !device.IsExtMeshShaderSupported()) {
        return;
    }
    FixedPipelineState::DynamicState dynamic{};
    if (!key.state.extended_dynamic_state) {
        dynamic = key.state.dynamic_state;
    } else {
        dynamic.raw1 = key.state.dynamic_state.raw1;
    }
    static_vector<VkVertexInputBindingDescription, 32> vertex_bindings;
    static_vector<VkVertexInputBindingDivisorDescriptionEXT, 32> vertex_binding_divisors;
    static_vector<VkVertexInputAttributeDescription, 32> vertex_attributes;
    if (!key.state.dynamic_vertex_input) {
        const size_t num_vertex_arrays = (std::min)(
            Maxwell::NumVertexArrays, static_cast<size_t>(device.GetMaxVertexInputBindings()));
        for (size_t index = 0; index < num_vertex_arrays; ++index) {
            const bool instanced = key.state.binding_divisors[index] != 0;
            const auto rate =
                instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            vertex_bindings.push_back({
                .binding = static_cast<u32>(index),
                .stride = key.state.vertex_strides[index],
                .inputRate = rate,
            });
            if (instanced) {
                vertex_binding_divisors.push_back({
                    .binding = static_cast<u32>(index),
                    .divisor = key.state.binding_divisors[index],
                });
            }
        }
        for (size_t index = 0; index < key.state.attributes.size(); ++index) {
            const auto& attribute = key.state.attributes[index];
            if (!attribute.enabled || !stage_infos[0].loads.Generic(index)) {
                continue;
            }
            vertex_attributes.push_back({
                .location = static_cast<u32>(index),
                .binding = attribute.buffer,
                .format = MaxwellToVK::VertexFormat(device, attribute.Type(), attribute.Size()),
                .offset = attribute.offset,
            });
        }
    }
    ASSERT(vertex_attributes.size() <= device.GetMaxVertexInputAttributes());

    VkPipelineVertexInputStateCreateInfo vertex_input_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = static_cast<u32>(vertex_bindings.size()),
        .pVertexBindingDescriptions = vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(vertex_attributes.size()),
        .pVertexAttributeDescriptions = vertex_attributes.data(),
    };
    const VkPipelineVertexInputDivisorStateCreateInfoEXT input_divisor_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .vertexBindingDivisorCount = static_cast<u32>(vertex_binding_divisors.size()),
        .pVertexBindingDivisors = vertex_binding_divisors.data(),
    };
    if (!vertex_binding_divisors.empty()) {
        vertex_input_ci.pNext = &input_divisor_ci;
    }
    const bool has_tess_stages = (stage_mask & 0b110) != 0;
    auto input_assembly_topology = MaxwellToVK::PrimitiveTopology(device, key.state.topology);
    if (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
        if (!has_tess_stages) {
            LOG_WARNING(Render_Vulkan, "Patch topology used without tessellation, using points");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        }
    } else {
        if (has_tess_stages) {
            // The Vulkan spec requires patch list IA topology be used with tessellation
            // shader stages. Forcing it fixes a crash on some drivers
            LOG_WARNING(Render_Vulkan,
                        "Patch topology not used with tessellation, using patch list");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        }
    }
    const VkPipelineInputAssemblyStateCreateInfo input_assembly_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = input_assembly_topology,
        .primitiveRestartEnable =
            dynamic.primitive_restart_enable != 0 &&
                    ((input_assembly_topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                      device.IsTopologyListPrimitiveRestartSupported()) ||
                     SupportsPrimitiveRestart(input_assembly_topology) ||
                     (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                      device.IsPatchListPrimitiveRestartSupported()))
                ? VK_TRUE
                : VK_FALSE,
    };
    const VkPipelineTessellationStateCreateInfo tessellation_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .patchControlPoints = key.state.patch_control_points_minus_one.Value() + 1,
    };
    std::array<VkViewportSwizzleNV, Maxwell::NumViewports> swizzles;
    std::ranges::transform(key.state.viewport_swizzles, swizzles.begin(), UnpackViewportSwizzle);
    VkPipelineViewportSwizzleStateCreateInfoNV swizzle_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = Maxwell::NumViewports,
        .pViewportSwizzles = swizzles.data(),
    };
    VkPipelineViewportDepthClipControlCreateInfoEXT ndc_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
        .pNext = nullptr,
        .negativeOneToOne = key.state.ndc_minus_one_to_one.Value() != 0 ? VK_TRUE : VK_FALSE,
    };
    const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
    VkPipelineViewportStateCreateInfo viewport_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = num_viewports,
        .pViewports = nullptr,
        .scissorCount = num_viewports,
        .pScissors = nullptr,
    };
    if (device.IsNvViewportSwizzleSupported()) {
        swizzle_ci.pNext = std::exchange(viewport_ci.pNext, &swizzle_ci);
    }
    if (device.IsExtDepthClipControlSupported()) {
        ndc_info.pNext = std::exchange(viewport_ci.pNext, &ndc_info);
    }
    VkPipelineRasterizationStateCreateInfo rasterization_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable =
        static_cast<VkBool32>(dynamic.depth_clamp_disabled == 0 ? VK_TRUE : VK_FALSE),
        .rasterizerDiscardEnable =
        static_cast<VkBool32>(dynamic.rasterize_enable == 0 ? VK_TRUE : VK_FALSE),
        // Without fillModeNonSolid (KosmicKrisp) line/point polygon modes are invalid.
        .polygonMode = device.SupportsFillModeNonSolid()
                           ? MaxwellToVK::PolygonMode(
                                 FixedPipelineState::UnpackPolygonMode(key.state.polygon_mode))
                           : VK_POLYGON_MODE_FILL,
        .cullMode = static_cast<VkCullModeFlags>(
            dynamic.cull_enable ? MaxwellToVK::CullFace(dynamic.CullFace()) : VK_CULL_MODE_NONE),
        .frontFace = MaxwellToVK::FrontFace(dynamic.FrontFace()),
        .depthBiasEnable = (dynamic.depth_bias_enable != 0 ? VK_TRUE : VK_FALSE),
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
        // TODO(alekpop): Transfer from regs
    };
    const bool smooth_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsSmoothLines();
    const bool stippled_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsStippledRectangularLines();
    VkPipelineRasterizationLineStateCreateInfoEXT line_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .lineRasterizationMode = key.state.smooth_lines != 0 && smooth_lines_supported
                                     ? VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT
                                     : VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT,
        .stippledLineEnable =
            (dynamic.line_stipple_enable && stippled_lines_supported) ? VK_TRUE : VK_FALSE,
        .lineStippleFactor = key.state.line_stipple_factor,
        .lineStipplePattern = static_cast<uint16_t>(key.state.line_stipple_pattern),
    };
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative_raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .conservativeRasterizationMode = key.state.conservative_raster_enable != 0
                                             ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                                             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
        .extraPrimitiveOverestimationSize = 0.0f,
    };
    const bool supports_provoking_first_mode = device.SupportsProvokingVertexFirstMode();
    const bool supports_provoking_last_mode = device.SupportsProvokingVertexLastMode();
    const bool requested_provoking_last_mode = key.state.provoking_vertex_last != 0;
    const VkProvokingVertexModeEXT provoking_vertex_mode =
        requested_provoking_last_mode
            ? (supports_provoking_last_mode ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                            : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT)
            : (supports_provoking_first_mode ? VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
                                             : VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .provokingVertexMode = provoking_vertex_mode,
    };

    if (IsLine(input_assembly_topology) && device.IsExtLineRasterizationSupported()) {
        line_state.pNext = std::exchange(rasterization_ci.pNext, &line_state);
    }
    if (device.IsExtConservativeRasterizationSupported()) {
        conservative_raster.pNext = std::exchange(rasterization_ci.pNext, &conservative_raster);
    }
    if (device.IsExtProvokingVertexSupported()) {
        provoking_vertex.pNext = std::exchange(rasterization_ci.pNext, &provoking_vertex);
    }

    const bool supports_alpha_output = fragment_has_color0_output;
    const bool alpha_to_one_supported = device.SupportsAlphaToOne();
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = MaxwellToVK::MsaaMode(key.state.msaa_mode),
        .sampleShadingEnable = Settings::values.sample_shading.GetValue() > 0 ? VK_TRUE : VK_FALSE,
        .minSampleShading = f32(Settings::values.sample_shading.GetValue()) / 100.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable =
            supports_alpha_output && key.state.alpha_to_coverage_enabled != 0 ? VK_TRUE : VK_FALSE,
        .alphaToOneEnable = supports_alpha_output && alpha_to_one_supported &&
                           key.state.alpha_to_one_enabled != 0 ? VK_TRUE : VK_FALSE,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthTestEnable = dynamic.depth_test_enable,
        .depthWriteEnable = dynamic.depth_write_enable,
        .depthCompareOp = dynamic.depth_test_enable
                              ? MaxwellToVK::ComparisonOp(dynamic.DepthTestFunc())
                              : VK_COMPARE_OP_ALWAYS,
        .depthBoundsTestEnable = dynamic.depth_bounds_enable && device.IsDepthBoundsSupported(),
        .stencilTestEnable = dynamic.stencil_enable,
        .front = GetStencilFaceState(dynamic.front),
        .back = GetStencilFaceState(dynamic.back),
        .minDepthBounds = f32(key.state.depth_bounds_min),
        .maxDepthBounds = f32(key.state.depth_bounds_max),
    };
    if (dynamic.depth_bounds_enable && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
    }
    static_vector<VkPipelineColorBlendAttachmentState, Maxwell::NumRenderTargets> cb_attachments;
    const size_t num_attachments{NumAttachments(key.state)};
    for (size_t index = 0; index < num_attachments; ++index) {
        static constexpr std::array mask_table{
            VK_COLOR_COMPONENT_R_BIT,
            VK_COLOR_COMPONENT_G_BIT,
            VK_COLOR_COMPONENT_B_BIT,
            VK_COLOR_COMPONENT_A_BIT,
        };
        const auto& blend{key.state.attachments[index]};
        const std::array mask{blend.Mask()};
        VkColorComponentFlags write_mask{};
        for (size_t i = 0; i < mask_table.size(); ++i) {
            write_mask |= mask[i] ? mask_table[i] : 0;
        }
        write_mask &= ColorOutputMask(index);
        if (cover_into) write_mask &= ~VkColorComponentFlags{cover_left_out[index]};
        cb_attachments.push_back({
            .blendEnable = blend.enable != 0,
            .srcColorBlendFactor = MaxwellToVK::BlendFactor(blend.SourceRGBFactor()),
            .dstColorBlendFactor = MaxwellToVK::BlendFactor(blend.DestRGBFactor()),
            .colorBlendOp = MaxwellToVK::BlendEquation(blend.EquationRGB()),
            .srcAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.SourceAlphaFactor()),
            .dstAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.DestAlphaFactor()),
            .alphaBlendOp = MaxwellToVK::BlendEquation(blend.EquationAlpha()),
            .colorWriteMask = write_mask,
        });
    }
    const VkPipelineColorBlendStateCreateInfo color_blend_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = dynamic.logic_op_enable != 0,
        .logicOp = static_cast<VkLogicOp>(dynamic.logic_op.Value()),
        .attachmentCount = static_cast<u32>(cb_attachments.size()),
        .pAttachments = cb_attachments.data(),
        .blendConstants = {}
    };
    static_vector<VkDynamicState, 34> dynamic_states{
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,       VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_LINE_WIDTH,
    };
    if (key.state.extended_dynamic_state) {
        static constexpr std::array extended{
            VK_DYNAMIC_STATE_CULL_MODE_EXT,
            VK_DYNAMIC_STATE_FRONT_FACE_EXT,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_OP_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended.begin(), extended.end());

        // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT
        if (!key.state.dynamic_vertex_input) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT);
        }
    }

    // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT
    if (key.state.dynamic_vertex_input) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    }

    // EDS2 - Core (3 states)
    if (key.state.extended_dynamic_state_2) {
        static constexpr std::array extended2{
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT,
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended2.begin(), extended2.end());
    }

    // EDS2 - LogicOp (granular)
    if (key.state.extended_dynamic_state_2_logic_op) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_EXT);
    }

    // EDS3 - Blending (composite: 3 states)
    if (key.state.extended_dynamic_state_3_blend) {
        static constexpr std::array extended3{
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended3.begin(), extended3.end());
    }

    // VK_EXT_color_write_enable fallback for fully on/off render targets when EDS3 blending is not available.
    if (!key.state.extended_dynamic_state_3_blend && key.state.color_write_enable_dynamic) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT);
    }

    // EDS3 - Enables (composite: per-feature)
    if (key.state.extended_dynamic_state_3_enables) {
        if (device.SupportsDynamicState3DepthClampEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LogicOpEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LineRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3ConservativeRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3LineStippleEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToCoverageEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToOneEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT);
        }
    }

    if (is_mesh) {
        // Mesh pipelines have no vertex input or input assembly.
        dynamic_states.erase(std::remove_if(dynamic_states.begin(), dynamic_states.end(),
                                            [](VkDynamicState state) {
                                                return state == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT ||
                                                       state == VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT ||
                                                       state == VK_DYNAMIC_STATE_VERTEX_INPUT_EXT ||
                                                       state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT ||
                                                       state == VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT;
                                            }),
                             dynamic_states.end());
    }
    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    [[maybe_unused]] const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = GuestWarpSize,
    };
    static_vector<VkPipelineShaderStageCreateInfo, 5> shader_stages;
    for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
        if (!(*spv_modules)[stage]) {
            continue;
        }
        [[maybe_unused]] auto& stage_ci =
            shader_stages.emplace_back(VkPipelineShaderStageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = StageFlag(stage_infos[stage],
                                   MaxwellToVK::ShaderStage(Shader::StageFromIndex(stage))),
                .module = *(*spv_modules)[stage],
                .pName = "main",
                .pSpecializationInfo = nullptr,
            });
    }
    VkPipelineCreateFlags flags{};
    if (device.IsKhrPipelineExecutablePropertiesEnabled() && Settings::values.renderer_debug.GetValue()) {
        flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    if (uses_descriptor_buffer) {
        flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    }

    const u64 slot_begin_ns = build_log ? VideoCommon::PipelineLog::NowNs() : 0;
    const PipelineCompileSlot compile_slot{device};
    const PipelineStopInfo stop_info{
        .pNext = WarmUpNext(device),
        .stopped_ns = session_stop.Mark(),
    };
    if (build_log) {
        build_log->tid = VideoCommon::PipelineLog::ThreadId();
        build_log->create_begin_ns = VideoCommon::PipelineLog::NowNs();
        build_log->slot_ns = build_log->create_begin_ns - slot_begin_ns;
    }
    // Also when the create throws.
    SCOPE_EXIT {
        if (build_log && build_log->create_end_ns == 0) {
            build_log->create_end_ns = VideoCommon::PipelineLog::NowNs();
        }
    };
    (cover_into ? *cover_into : pipeline) = device.GetLogical().CreateGraphicsPipeline({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &stop_info,
        .flags = flags,
        .stageCount = static_cast<u32>(shader_stages.size()),
        .pStages = shader_stages.data(),
        .pVertexInputState = is_mesh ? nullptr : &vertex_input_ci,
        .pInputAssemblyState = is_mesh ? nullptr : &input_assembly_ci,
        .pTessellationState = is_mesh ? nullptr : &tessellation_ci,
        .pViewportState = &viewport_ci,
        .pRasterizationState = &rasterization_ci,
        .pMultisampleState = &multisample_ci,
        .pDepthStencilState = &depth_stencil_ci,
        .pColorBlendState = &color_blend_ci,
        .pDynamicState = &dynamic_state_ci,
        .layout = *pipeline_layout,
        .renderPass = render_pass,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    }, *pipeline_cache);
    if (build_log) {
        build_log->create_end_ns = VideoCommon::PipelineLog::NowNs();
    }

    // Log graphics pipeline creation
    if (GPU::Logging::IsActive()) {
        const std::string pipeline_info = fmt::format(
            "GraphicsPipeline created: stages={}, attachments={}",
            shader_stages.size(),
            color_blend_ci.attachmentCount
        );
        GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(pipeline_info);
    }
}

vk::Pipeline GraphicsPipeline::CoverVariant(RenderPassCache& render_passes, const std::array<u8, 8>& left_out) {
    vk::Pipeline variant;
    if (!is_built || !pipeline || !spv_modules || key.state.extended_dynamic_state_3_blend) return variant;
    const auto log = std::exchange(build_log, {}); // (not a build of the game's)
    cover_into = &variant;
    cover_left_out = left_out;
    try {
        MakePipeline(render_passes.Get(MakeRenderPassKey(key.state, device)));
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "cover control of pipeline {:016x}: {}", key.Hash(), exception.what());
    }
    cover_into = nullptr;
    build_log = log;
    return variant;
}

void GraphicsPipeline::Validate() {
    size_t num_images{};
    for (const auto& info : stage_infos) {
        num_images += Shader::NumDescriptors(info.texture_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.image_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.texture_descriptors);
        num_images += Shader::NumDescriptors(info.image_descriptors);
    }
    ASSERT(num_images == num_image_elements);
}

} // namespace Vulkan
