// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <array>
#include <functional>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "common/nx2_mem_census.h"
#include "shader_recompiler/exception.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/draw_prep.h"
#include "video_core/shader_handle_program.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_book_op.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "shader_recompiler/backend/nvn_storage_descriptor.h"
#include "shader_recompiler/write_bound.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_prov.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_notify.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/sound_hold.h"
#include "common/scope_exit.h"

namespace Vulkan {
namespace {

/// The pNext of a compute create: KosmicKrisp's KK_STRUCTURE_TYPE_PIPELINE_WARM_UP_INFO
/// (kk_shader.h; compiled and cached, not recorded into its pipeline archive) for a warm-up
/// create on KosmicKrisp, else none. Out of line so the build job keeps its PGO profile.
[[gnu::noinline]] const void* WarmUpNext(const Device& device) noexcept {
    static constexpr VkBaseInStructure warm_up_info{
        .sType = static_cast<VkStructureType>(0x4B4B5701),
        .pNext = nullptr,
    };
    return compute_pipeline_warm_up && device.GetDriverID() == VK_DRIVER_ID_MESA_KOSMICKRISP
               ? &warm_up_info
               : nullptr;
}

} // Anonymous namespace

void ProvNoteStageViews(u32 stage, const Shader::Info& info,
                        const VideoCommon::ImageViewInOut* views, TextureCache& texture_cache,
                        bool images) noexcept {
    if (!VideoCommon::Prov::On()) {
        return;
    }
    try {
        const auto note = [&](u32 count, u32 kind) {
            for (u32 i = 0; i < count; ++i, ++views) {
                VideoCommon::Prov::NoteTexture(stage, texture_cache.GetImageView(views->id).GpuAddr(),
                                               kind);
            }
        };
        note(Shader::NumDescriptors(info.texture_buffer_descriptors), 1);
        note(Shader::NumDescriptors(info.image_buffer_descriptors), 2);
        note(Shader::NumDescriptors(info.texture_descriptors), 0);
        if (images) {
            for (const auto& desc : info.image_descriptors) {
                for (u32 i = 0; i < desc.count; ++i, ++views) {
                    VideoCommon::Prov::NoteImage(texture_cache.GetImageView(views->id).GpuAddr(),
                                                 desc.is_written);
                }
            }
        }
    } catch (...) {
    }
}

using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;

ComputePipeline::ComputePipeline(const SessionStop& session_stop_, const Device& device_, Scheduler& scheduler, vk::PipelineCache& pipeline_cache_,
                                 DescriptorPool& descriptor_pool,
                                 GuestDescriptorQueue& guest_descriptor_queue_,
                                 DescriptorBufferRing& descriptor_buffer_ring_,
                                 Common::ThreadWorker* thread_worker,
                                 PipelineStatistics* pipeline_statistics,
                                 VideoCore::ShaderNotify* shader_notify, const Shader::Info& info_,
                                 vk::ShaderModule spv_module_, u64 shader_hash_,
                                 std::shared_ptr<VideoCommon::PipelineLog::Build> build_log_)
    : session_stop{session_stop_}, device{device_},
      pipeline_cache(pipeline_cache_), guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, info{info_},
      storage_pointer_handles{VideoCommon::HasStoragePointerHandle(info)},
      shader_hash{shader_hash_}, spv_module(std::move(spv_module_)),
      build_log{std::move(build_log_)} {
    for (size_t index = 0; index < info.storage_buffers_descriptors.size() && index < 64; ++index) {
        never_loaded |= u64{info.storage_buffers_descriptors[index].never_loaded} << index;
    }
    stores_only = Shader::FindStoresOnly(info);
    untracked_stores_dropped =
        info.untracked_global_stores != 0 && Shader::Backend::RoutableStorageBuffers(info) == 0;
    const u32 storage_buffers = Shader::NumDescriptors(info.storage_buffers_descriptors) +
                                (info.shared_spill_stride != 0 ? 1U : 0U) +
                                (info.write_bound_check ? 1U : 0U);
    const u32 storage_buffer_limit =
        (std::min)(device.GetMaxPerStageDescriptorStorageBuffers(),
                   device.GetMaxDescriptorSetStorageBuffers());
    if (storage_buffers > storage_buffer_limit) {
        throw Shader::NotImplementedException(
            "Compute shader {:016X} needs {} storage buffers, device supports {}",
            shader_hash, storage_buffers, storage_buffer_limit);
    }
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    std::copy_n(info.constant_buffer_used_sizes.begin(), uniform_buffer_sizes.size(),
                uniform_buffer_sizes.begin());
    num_descriptor_entries = NumDescriptorEntries(info);
    if (info.first_wg_init) {
        // FirstWorkgroupInitPass flagged it: only global invocation 0 initialises what the other
        // workgroups' atomics then use (NVIDIA starts CTA 0 first). The pipeline allows a
        // dispatch base so the rasterizer can run workgroup 0 first.
        // The shared memory spill derives the workgroup slot from NumWorkgroups, which a
        // dispatch base would break. A loop reading memory could wait for workgroups that
        // only start after workgroup 0 finished.
        const bool spill = info.shared_spill_stride != 0;
        const bool spin = info.first_wg_spin_risk;
        split_first_wg = !spill && !spin;
        split_first_wg_axis_masks = info.first_wg_axis_masks;
        LOG_INFO(Render_Vulkan, "Compute shader {:016x}: split first workgroup {} (detected)",
                 shader_hash,
                 split_first_wg ? "enabled"
                 : spill        ? "refused, reads NumWorkgroups"
                                : "refused, a loop reads memory");
    }

    DescriptorLayoutBuilder builder{device};
    builder.Add(info, VK_SHADER_STAGE_COMPUTE_BIT);

    uses_push_descriptor = builder.CanUsePushDescriptor();
    uses_descriptor_buffer = builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_DEBUG(Render_Vulkan,
                        "Compute shader {:016X} needs {} descriptor bytes per dispatch, falling "
                        "back to sets",
                        shader_hash, descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(false);
        }
    }
    pipeline_layout = builder.CreatePipelineLayout(*descriptor_set_layout);
    if (!uses_descriptor_buffer) {
        descriptor_update_template =
            builder.CreateTemplate(*descriptor_set_layout, *pipeline_layout, uses_push_descriptor);
        if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, *descriptor_set_layout, info);
        }
    }

    if (build_log) {
        build_log->kind = "compute";
        if (thread_worker) {
            build_log->thread = "worker";
        }
        build_log->queued_ns = VideoCommon::PipelineLog::NowNs();
    }
    // The build is over: wake the scheduler thread and finish the log record.
    const auto mark_built = [this] {
        // Only the copies may be used after the notify and build_mutex unlock (BuildOver).
        const std::shared_ptr<VideoCommon::PipelineLog::Build> log{build_log};
        std::function<void()> built_callback;
        {
            std::scoped_lock lock{build_mutex};
            if (log && log->sched_wait_begin_ns != 0) {
                log->sched_wait_end_ns = VideoCommon::PipelineLog::NowNs();
                log->sched_wait_ns = log->sched_wait_end_ns - log->sched_wait_begin_ns;
            }
            built_callback = std::move(on_built);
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
    auto func{[this, shader_notify, pipeline_statistics, mark_built] {
        if (build_log) {
            build_log->start_ns = VideoCommon::PipelineLog::NowNs();
        }
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
            .pNext = nullptr,
            .requiredSubgroupSize = GuestWarpSize,
        };
        VkPipelineCreateFlags flags{};
        if (device.IsKhrPipelineExecutablePropertiesEnabled() && Settings::values.renderer_debug.GetValue()) {
            flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        }
        if (uses_descriptor_buffer) {
            flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        if (split_first_wg) {
            flags |= VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        }
        const PipelineStopInfo stop_info{
            .pNext = WarmUpNext(device),
            .stopped_ns = session_stop.Mark(),
        };
        const VkComputePipelineCreateInfo compute_ci{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = &stop_info,
            .flags = flags,
            .stage{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext =
                    device.IsExtSubgroupSizeControlSupported() ? &subgroup_size_ci : nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = *spv_module,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            .layout = *pipeline_layout,
            .basePipelineHandle = 0,
            .basePipelineIndex = 0,
        };
        try {
            if (session_stop.Stopped()) {
                throw vk::Exception(VK_ERROR_UNKNOWN); // As the driver's: dropped, not failed.
            }
            const u64 slot_begin_ns = build_log ? VideoCommon::PipelineLog::NowNs() : 0;
            const PipelineCompileSlot compile_slot{device};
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
            pipeline = device.GetLogical().CreateComputePipeline(compute_ci, *pipeline_cache);
            if (build_log) {
                build_log->create_end_ns = VideoCommon::PipelineLog::NowNs();
            }
        } catch (const vk::Exception& exception) {
            if (!session_stop.Stopped()) {
                LOG_CRITICAL(Render_Vulkan, "Compute pipeline {:016x} build failed: {}", shader_hash,
                             BuildFailureText(exception));
            }
            if (build_log) {
                build_log->failed = true;
            }
            spv_module.reset();
            build_failed.store(true, std::memory_order::release);
            check_dispatch.store(true, std::memory_order::release);
            mark_built();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }

        // Log compute pipeline creation
        if (GPU::Logging::IsActive()) {
            GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(
                "ComputePipeline created"
            );
        }

        if (pipeline_statistics) {
            pipeline_statistics->Collect(device, *pipeline);
        }
        // Only the build reads the module (a rebuild translates again).
        spv_module.reset();
        mark_built();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    if (thread_worker) {
        build_job = PipelineBuildJob::Queue(*thread_worker, std::move(func), build_log);
    } else {
        func();
    }
}

const VideoCommon::CohCensus::SiteTable* ComputePipeline::CohSites() noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on) {
        return nullptr;
    }
    if (coh_sites == nullptr) {
        try {
            Census::SiteTable* const table = Census::NewSiteTable();
            table->shader[5] = shader_hash;
            Census::AppendStageSites(*table, info, 5);
            coh_sites = table;
        } catch (...) {
        }
    }
    return coh_sites;
}

void ComputePipeline::OnBuilt(std::function<void()> callback) {
    {
        std::scoped_lock lock{build_mutex};
        if (!is_built.load(std::memory_order::relaxed)) {
            on_built = std::move(callback);
            return;
        }
    }
    callback();
}

void ProvNoteGraphicsViews(const Shader::Info* stage_infos, u32 stage_mask,
                           const VideoCommon::ImageViewInOut* views,
                           TextureCache& texture_cache) noexcept {
    if (!VideoCommon::Prov::On()) {
        return;
    }
    for (u32 stage = 0; stage < 5; ++stage) {
        if (((stage_mask >> stage) & 1) == 0) {
            continue;
        }
        const Shader::Info& info{stage_infos[stage]};
        ProvNoteStageViews(stage, info, views, texture_cache, true);
        views += Shader::NumDescriptors(info.texture_buffer_descriptors) +
                 Shader::NumDescriptors(info.image_buffer_descriptors) +
                 Shader::NumDescriptors(info.texture_descriptors) +
                 Shader::NumDescriptors(info.image_descriptors);
    }
}

bool ComputePipeline::Configure(Tegra::Engines::KeplerCompute& kepler_compute,
                                Tegra::MemoryManager& gpu_memory, Scheduler& scheduler,
                                BufferCache& buffer_cache, TextureCache& texture_cache) {
    buffer_cache.SetComputeUniformBufferState(info.constant_buffer_mask, &uniform_buffer_sizes);
    buffer_cache.UnbindComputeStorageBuffers();
    buffer_cache.CohNeverLoaded(never_loaded);
    buffer_cache.CohStoresOnly(5, stores_only);
    // (stores the backend drops are not made)
    buffer_cache.BeginReach(untracked_stores_dropped ? nullptr : info.write_reach, info.nvn_storage_slots);
    size_t ssbo_index{};
    for (const auto& desc : info.storage_buffers_descriptors) {
        ASSERT(desc.count == 1);
        buffer_cache.BindComputeStorageBuffer(ssbo_index, desc.cbuf_index, desc.cbuf_offset,
                                              desc.is_written, shader_hash, desc.static_size,
                                              &small_ssbo_reported, desc.indirect_offset,
                                              desc.written_size, &desc.written_bound,
                                              desc.access_size,
                                              info.storage_bases_first != ~0U,
                                              static_cast<u8>(Shader::ClassifyReadBound(desc)),
                                              &desc.read_bound);
        if (desc.is_written) buffer_cache.CohDeclare(5, ssbo_index, shader_hash, desc);
        ++ssbo_index;
    }
    if (info.degraded != 0) [[unlikely]] {
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::ShaderDegraded, shader_hash,
            [&] { return fmt::format("{:016x}:{:x}", shader_hash, info.degraded); },
            [&] { return "compute: " + Shader::Degraded::Names(info.degraded); });
    }
    if (info.untracked_global_stores != 0) [[unlikely]] {
        VideoCommon::Nx2Diag::Note(untracked_stores_dropped
                                       ? VideoCommon::Nx2Diag::Counter::UntrackedStoreDispatches
                                       : VideoCommon::Nx2Diag::Counter::UntrackedRoutedStores,
                                   [&] {
            return fmt::format("compute shader {:016x}: {} stores/atomics through untracked "
                               "pointers",
                               shader_hash, info.untracked_global_stores);
        });
    }

    texture_cache.SynchronizeDescriptors(true);
    buffer_cache.CohUniformReads(5, info.constant_buffer_read_sizes);

    boost::container::small_vector<VideoCommon::ImageViewInOut, 64> views;
    boost::container::small_vector<VideoCommon::SamplerId, 64> samplers;

    const auto& qmd{kepler_compute.launch_description};
    const auto& cbufs{qmd.const_buffer_config};
    const bool via_header_index{qmd.linked_tsc != 0};
    // Linked samplers take the header's index: a header byte offset (Tegra::Texture::
    // TextureHeaderIndex, which FillImageViews applies to the view) names the sampler too.
    const bool switch2_handles{via_header_index && gpu_memory.UsesNativeTiling()};
    const auto read_handle{[&](const auto& desc, u32 index) {
        if (desc.handle_program != ~0U) {
            // Read by the shader from a storage buffer: computed for this dispatch.
            return TexturePair(VideoCommon::EvaluateTextureHandle(
                                   info, desc.handle_program, gpu_memory,
                                   device.GetStorageBufferAlignment(),
                                   [&](u32 cbuf) -> GPUVAddr {
                                       return cbuf < cbufs.size() &&
                                                      ((qmd.const_buffer_enable_mask >> cbuf) &
                                                       1) != 0
                                                  ? cbufs[cbuf].Address()
                                                  : GPUVAddr{};
                                   }),
                               via_header_index);
        }
        ASSERT(((qmd.const_buffer_enable_mask >> desc.cbuf_index) & 1) != 0);
        const u32 index_offset{index << desc.size_shift};
        const u32 offset{desc.cbuf_offset + index_offset};
        const GPUVAddr addr{cbufs[desc.cbuf_index].Address() + offset};
        if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                      std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
            if (desc.has_secondary) {
                ASSERT(((qmd.const_buffer_enable_mask >> desc.secondary_cbuf_index) & 1) != 0);
                const u32 secondary_offset{desc.secondary_cbuf_offset + index_offset};
                const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].Address() +
                                             secondary_offset};
                const u32 lhs_raw{gpu_memory.Read<u32>(addr) << desc.shift_left};
                const u32 rhs_raw{gpu_memory.Read<u32>(separate_addr) << desc.secondary_shift_left};
                return TexturePair(lhs_raw | rhs_raw, via_header_index);
            }
        }
        return TexturePair(gpu_memory.Read<u32>(addr), via_header_index);
    }};
    const auto add_image{[&](const auto& desc, bool blacklist, bool written = false) {
        for (u32 index = 0; index < desc.count; ++index) {
            const auto handle{read_handle(desc, index)};
            views.push_back({
                .index = handle.first,
                .blacklist = blacklist,
                .written = written,
                .id = {},
            });
        }
    }};
    for (const auto& desc : info.texture_buffer_descriptors) {
        add_image(desc, false);
    }
    for (const auto& desc : info.image_buffer_descriptors) {
        add_image(desc, false);
    }
    for (const auto& desc : info.texture_descriptors) {
        for (u32 index = 0; index < desc.count; ++index) {
            const bool pointer_word{storage_pointer_handles &&
                                    VideoCommon::HandleIsStoragePointer(info, desc, index)};
            auto handle{pointer_word ? VideoCommon::NULL_TEXTURE_HANDLE : read_handle(desc, index)};
            if (switch2_handles) {
                handle.second = Tegra::Texture::TextureHeaderIndex(
                    handle.second, kepler_compute.regs.tic.limit, true);
            }
            // (Read by texel or its size asked: a trimmed image is replaced whole.)
            views.push_back(
                {.index = handle.first,
                 .fetched = static_cast<bool>(desc.is_fetched & texture_cache.fetch_whole)});

            VideoCommon::SamplerId sampler = texture_cache.GetSamplerId(handle.second, true);
            samplers.push_back(sampler);
            if (desc.count == 1 && !desc.is_fetched) views.back().only_sampled = sampler;
        }
    }
    for (const auto& desc : info.image_descriptors) {
        // (Storage images: written, or read where the memory profile trims images.)
        add_image(desc, desc.is_written | texture_cache.storage_read, desc.is_written);
    }
    // Before the set-up below, as a draw's: here the look-up may still submit and wait for bytes
    // the images need.
    texture_cache.FillImageViews(std::span(views.data(), views.size()), true);

    // From the descriptor queue on until the dispatch is recorded nothing may submit.
    texture_cache.draw_setup_in_progress = true;
    if (VideoCommon::BookDoor::decide) {
        buffer_cache.book_window_image = [&texture_cache, &views](DAddr addr, u64 size) {
            return texture_cache.WindowImageOutput({views.data(), views.size()}, false, addr, size);
        };
    }
    SCOPE_EXIT {
        if (VideoCommon::BookDoor::decide) buffer_cache.book_window_image = {};
        texture_cache.draw_setup_in_progress = false;
    };
    // Buffer uses and writes are noted from here on; RasterizerVulkan::DispatchCompute closes
    // the window once the dispatch is recorded.
    scheduler.OpenRecordWindow();
    guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    scheduler.BeginDispatchCapture();
    SCOPE_EXIT {
        // Not configured after all: nothing is known (no-op after the regular end below)
        scheduler.EndDispatchCapture(std::numeric_limits<size_t>::max());
    };

    if (VideoCommon::Prov::On()) {
        // Storage images are the last views (provenance dsp record).
        size_t image = views.size();
        for (const auto& desc : info.image_descriptors) {
            image -= desc.count;
        }
        for (const auto& desc : info.image_descriptors) {
            for (u32 index = 0; index < desc.count; ++index, ++image) {
                VideoCommon::Prov::NoteImage(texture_cache.GetImageView(views[image].id).GpuAddr(),
                                             desc.is_written);
            }
        }
    }
    ProvNoteStageViews(5, info, views.data(), texture_cache, false);

    buffer_cache.UnbindComputeTextureBuffers();
    size_t index{};
    const auto add_buffer{[&](const auto& desc) {
        constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
        for (u32 i = 0; i < desc.count; ++i) {
            bool is_written{false};
            if constexpr (is_image) {
                is_written = desc.is_written;
            }
            ImageView& image_view = texture_cache.GetImageView(views[index].id);
            PixelFormat format{image_view.format};
            if constexpr (is_image) {
                if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                    format = *explicit_format;
                }
            }
            buffer_cache.BindComputeTextureBuffer(index, image_view.GpuAddr(),
                                                  image_view.BufferSize(), format,
                                                  is_written, is_image);
            ++index;
        }
    }};
    std::ranges::for_each(info.texture_buffer_descriptors, add_buffer);
    std::ranges::for_each(info.image_buffer_descriptors, add_buffer);

    buffer_cache.UpdateComputeBuffers();
    // The proof of what its images' stores cover can need constants as the chip reads them.
    buffer_cache.compute_image_proof = VideoCommon::BookDoor::decide && info.paper_images && std::ranges::any_of(info.image_descriptors, [](const auto& desc) { return desc.is_written; });
    buffer_cache.BindHostComputeBuffers(pointer_words.words ? pointer_words.bank : ~0U);
    texture_cache.LookAgain(std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()}, false);
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier(VideoCommon::Nx2Perf::BreakReason::Upload);
        buffer_cache.any_buffer_uploaded = false;
    }
    {
        texture_cache.OpenDoorTargets(info.image_descriptors, std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()}.last(Shader::NumDescriptors(info.image_descriptors)));
        SCOPE_EXIT {
            texture_cache.CloseDoorTargets();
        };
        OperateForBook(texture_cache, buffer_cache, std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()}, false, false, true, this);
    }
    if (VideoCommon::g_prep_check_writes) [[unlikely]] {
        // Draw-prep verify: the dispatch's storage and texel buffer writes (storage images stay
        // in the texture cache).
        const auto& channel = buffer_cache.CurrentChannel();
        for (u64 mask = channel.enabled_compute_storage_buffers &
                        channel.written_compute_storage_buffers;
             mask != 0; mask &= mask - 1) {
            const auto& binding = channel.compute_storage_buffers[std::countr_zero(mask)];
            VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Storage, binding.gpu_addr,
                                       binding.written_size != 0 ? binding.written_size
                                                                 : binding.size);
        }
        size_t view = Shader::NumDescriptors(info.texture_buffer_descriptors);
        for (const auto& desc : info.image_buffer_descriptors) {
            for (u32 index = 0; index < desc.count; ++index, ++view) {
                if (desc.is_written && views[view].id) {
                    const auto [addr, size] = texture_cache.ViewGuestRange(views[view].id);
                    VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Image, addr, size);
                }
            }
        }
    }

    RescalingPushConstant rescaling;
    rescaling.PushStorageBases(info, buffer_cache.ComputeStorageHostBases());
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    PushImageDescriptors(texture_cache, guest_descriptor_queue, info, rescaling, samplers_it,
                         views_it);
    // As PushImageDescriptors adds them: textures, then storage images
    size_t view = Shader::NumDescriptors(info.texture_buffer_descriptors) +
                  Shader::NumDescriptors(info.image_buffer_descriptors);
    // EDEN_NX2_DEP_CENSUS also takes the view's mip levels (the host image's) and layers.
    const auto note_image = [&](size_t index, bool write) {
        const ImageView& image_view{texture_cache.GetImageView(views[index].id)};
        const auto& range{image_view.range};
        // A slice view of a 3D image: layer 0, as its attachment range (MakeSubresourceRange)
        const bool slice{True(image_view.flags & VideoCommon::ImageViewFlagBits::Slice)};
        scheduler.NoteDispatchImage(image_view.ImageHandle(), write, image_view.dep_level,
                                    image_view.dep_levels,
                                    slice ? 0U : static_cast<u32>(range.base.layer),
                                    slice ? 1U : static_cast<u32>(range.extent.layers));
    };
    for (const auto& desc : info.texture_descriptors) {
        for (u32 index = 0; index < desc.count; ++index, ++view) {
            note_image(view, false);
        }
    }
    for (const auto& desc : info.image_descriptors) {
        for (u32 index = 0; index < desc.count; ++index, ++view) {
            note_image(view, desc.is_written);
        }
    }
    if (info.shared_spill_stride != 0) {
        // A slot per workgroup of a direct dispatch; an indirect one gets them all. With more
        // workgroups than slots the shader takes the flat workgroup index modulo the slot count:
        // workgroups share a slot and race on it. An indirect grid is checked when the buffer
        // cache has no GPU write over it (the guest CPU's values are then the ones the GPU reads).
        u32 slots{info.shared_spill_slots};
        std::optional<u64> groups;
        const auto indirect = kepler_compute.GetIndirectComputeAddress();
        if (!indirect) {
            groups = u64{qmd.grid_dim_x} * qmd.grid_dim_y * qmd.grid_dim_z;
            slots = static_cast<u32>(std::clamp<u64>(*groups, 1, slots));
        } else if (const auto device_addr = gpu_memory.GpuToCpuAddress(*indirect);
                   device_addr && !buffer_cache.IsRegionGpuModified(*device_addr, 12) &&
                   !buffer_cache.IsDirectWritePending(*device_addr, 12)) {
            std::array<u32, 3> dim{};
            gpu_memory.ReadBlockUnsafe(*indirect, dim.data(), sizeof(dim));
            if (kepler_compute.IsNativeMode()) {
                // As native_dispatch.comp: masked, and a grid over the limits dispatches nothing.
                dim = {dim[0] & 0x7fffffffU, dim[1] & 0xffffU, dim[2] & 0xffffU};
                const std::array<u32, 3> limit{device.GetMaxComputeWorkGroupCount()};
                if (dim[0] > limit[0] || dim[1] > limit[1] || dim[2] > limit[2]) {
                    dim = {};
                }
            }
            groups = u64{dim[0]} * dim[1] * dim[2];
        } else if (!warned_shared_spill_indirect) {
            warned_shared_spill_indirect = true;
            LOG_WARNING(Render_Vulkan, "shared spill: {:016x} indirect grid written by the GPU: "
                        "slot aliasing ({} slots) unchecked", shader_hash, slots);
        }
        if (groups && *groups > info.shared_spill_slots) {
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::SharedSpillSlotAlias, shader_hash,
                [&] { return fmt::format("{:016x}", shader_hash); },
                [&] {
                    return fmt::format("shared spill: {} workgroups{} into {} slots", *groups,
                                       indirect ? " (indirect)" : "", info.shared_spill_slots);
                });
        }
        const u32 spill_bytes = Shader::SHARED_SPILL_HEADER_BYTES + slots * info.shared_spill_stride;
        Common::MemCensus::Add(Common::MemCensus::Gauge::SpillRequests, 1);
        Common::MemCensus::Add(Common::MemCensus::Gauge::SpillFullRequests,
                               u64{slots == info.shared_spill_slots});
        Common::MemCensus::Add(Common::MemCensus::Gauge::SpillBytes, spill_bytes);
        buffer_cache.runtime.BindScratchStorageBuffer(spill_bytes, slots);
    }
    if (info.write_bound_check) [[unlikely]] {
        // After every other descriptor (DescriptorLayoutBuilder::Add).
        WriteBoundCheck::Bind(buffer_cache.runtime, guest_descriptor_queue, scheduler, shader_hash,
                              buffer_cache.compute_marked_sizes,
                              buffer_cache.compute_written_binding_sizes);
    }

    if (!is_built.load(std::memory_order::acquire)) {
        // As GraphicsPipeline::ConfigureDraw: ahead of the background builds, or built by the
        // scheduler thread itself. Ahead of the graphics builds too (BuildAdmission): a dispatch
        // never skips, the GPU thread often cannot go on before its results, and compute
        // pipelines compile the longest.
        if (build_job) {
            build_job->Promote(BuildAdmission());
        }
        scheduler.RecordNoAccess([this](vk::CommandBuffer) {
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
            if (const std::shared_ptr<PipelineBuildJob> job{build_job}; job && job->TrySteal()) {
                return;
            }
            std::unique_lock lock{build_mutex};
            build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
        });
    }

    // Log compute pipeline binding
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(true, "compute pipeline");
    }

    const DescriptorUpdateEntry* const descriptor_data{guest_descriptor_queue.UpdateData()};
    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (uses_descriptor_buffer) {
        const DescriptorBufferRing::Allocation alloc{
            descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
        if (!alloc.host) {
            VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::DescriptorRingFull, [&] {
                return fmt::format("descriptor buffer ring full: compute {:016x} dispatch skipped",
                                   shader_hash);
            });
            return false;
        }
        WriteDescriptorBuffer(device, descriptor_buffer_layout, descriptor_data, alloc.host);
        descriptor_buffer_offset = alloc.offset;
        descriptor_buffer_chunk = alloc.chunk;
    }

    const bool bind_descriptor_buffer{
        uses_descriptor_buffer && scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk)};

    const bool is_rescaling = !info.texture_descriptors.empty() || !info.image_descriptors.empty();
    const size_t descriptor_entries{guest_descriptor_queue.NumEntries()};
    scheduler.RecordNoAccess([this, descriptor_data, is_rescaling, descriptor_buffer_offset,
                      descriptor_buffer_chunk, bind_descriptor_buffer,
                      rescaling_data = rescaling.Data(), storage_bases = rescaling.storage_bases,
                      storage_bases_end = rescaling.storage_bases_end](vk::CommandBuffer cmdbuf) {
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        if (!pipeline) {
            return;
        }
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
        if (storage_bases_end != 0) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                 Shader::Backend::SPIRV::STORAGE_BASES_OFFSET,
                                 storage_bases_end * sizeof(u32), storage_bases.data());
        }
        if (!descriptor_set_layout) {
            return;
        }
        if (is_rescaling) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                 RESCALING_LAYOUT_WORDS_OFFSET, sizeof(rescaling_data),
                                 rescaling_data.data());
        }
        if (uses_descriptor_buffer) {
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout,
                                                    0, descriptor_data);
        } else {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set, *descriptor_update_template, descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0,
                                      descriptor_set, nullptr);
        }
    });
    scheduler.EndDispatchCapture(descriptor_entries);
    return true;
}

} // namespace Vulkan
