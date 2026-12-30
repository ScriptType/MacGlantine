// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <semaphore>
#include <span>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/scope_exit.h"
#include "common/thread_worker.h"
#include "common/unique_function.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_pipeline_log.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_handle_program.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

using Shader::Backend::SPIRV::NUM_TEXTURE_AND_IMAGE_SCALING_WORDS;

[[nodiscard]] inline std::optional<PixelFormat> PixelFormatFromImageFormat(
    Shader::ImageFormat format) {
    switch (format) {
    case Shader::ImageFormat::Typeless:
        return std::nullopt;
    case Shader::ImageFormat::R8_UINT:
        return PixelFormat::R8_UINT;
    case Shader::ImageFormat::R8_SINT:
        return PixelFormat::R8_SINT;
    case Shader::ImageFormat::R16_UINT:
        return PixelFormat::R16_UINT;
    case Shader::ImageFormat::R16_SINT:
        return PixelFormat::R16_SINT;
    case Shader::ImageFormat::R32_UINT:
        return PixelFormat::R32_UINT;
    case Shader::ImageFormat::R32G32_UINT:
        return PixelFormat::R32G32_UINT;
    case Shader::ImageFormat::R32G32B32A32_UINT:
        return PixelFormat::R32G32B32A32_UINT;
    }
    return std::nullopt;
}

[[nodiscard]] inline VkDeviceSize DescriptorSizeForType(const Device& device,
                                                        VkDescriptorType type) {
    const auto& props = device.DescriptorBufferProperties();
    const bool robust = device.IsRobustBufferAccessEnabled();
    switch (type) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        return robust ? props.robustUniformBufferDescriptorSize : props.uniformBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        return robust ? props.robustStorageBufferDescriptorSize : props.storageBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        return robust ? props.robustUniformTexelBufferDescriptorSize
                      : props.uniformTexelBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        return robust ? props.robustStorageTexelBufferDescriptorSize
                      : props.storageTexelBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return props.combinedImageSamplerDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return props.storageImageDescriptorSize;
    default:
        return 0;
    }
}

struct DescriptorBufferBinding {
    VkDescriptorType type;
    u32 count;
    VkDeviceSize offset;
    VkDeviceSize stride;
};

struct DescriptorBufferLayout {
    VkDeviceSize size{};
    boost::container::small_vector<DescriptorBufferBinding, 32> bindings;

    [[nodiscard]] bool Empty() const noexcept {
        return bindings.empty();
    }
};

inline void WriteDescriptorBuffer(const Device& device, const DescriptorBufferLayout& layout,
                                  const DescriptorUpdateEntry* payload, u8* host) {
    const vk::Device& dev = device.GetLogical();
    for (const DescriptorBufferBinding& binding : layout.bindings) {
        for (u32 index = 0; index < binding.count; ++index) {
            const DescriptorUpdateEntry& entry = *(payload++);
            const VkDescriptorAddressInfoEXT address_info{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
                .pNext = nullptr,
                .address = entry.address.address,
                .range = entry.address.range,
                .format = entry.address.format,
            };
            VkDescriptorGetInfoEXT get_info{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
                .pNext = nullptr,
                .type = binding.type,
                .data{},
            };
            switch (binding.type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                get_info.data.pUniformBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                get_info.data.pStorageBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                get_info.data.pUniformTexelBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                get_info.data.pStorageTexelBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                get_info.data.pCombinedImageSampler = &entry.image;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                get_info.data.pStorageImage = &entry.image;
                break;
            default:
                continue;
            }
            dev.GetDescriptorEXT(get_info, binding.stride,
                                 host + binding.offset + index * binding.stride);
        }
    }
}

[[nodiscard]] inline u32 NumDescriptorEntries(const Shader::Info& info) {
    return Shader::NumDescriptors(info.constant_buffer_descriptors) +
           Shader::NumDescriptors(info.storage_buffers_descriptors) +
           Shader::NumDescriptors(info.texture_buffer_descriptors) +
           Shader::NumDescriptors(info.image_buffer_descriptors) +
           Shader::NumDescriptors(info.texture_descriptors) +
           Shader::NumDescriptors(info.image_descriptors) +
           (info.shared_spill_stride != 0 ? 1U : 0U) + (info.mesh_trace ? 1U : 0U) +
           (info.write_bound_check ? 1U : 0U);
}

class DescriptorLayoutBuilder {
public:
    DescriptorLayoutBuilder(const Device& device_) : device{&device_} {}

    /// The descriptor type of every entry of the update payload (DescriptorUpdateEntry), in
    /// payload order.
    [[nodiscard]] std::vector<VkDescriptorType> PayloadTypes() const {
        std::vector<VkDescriptorType> types;
        for (const VkDescriptorUpdateTemplateEntry& entry : entries) {
            const size_t first{entry.offset / sizeof(DescriptorUpdateEntry)};
            if (types.size() < first + entry.descriptorCount) {
                types.resize(first + entry.descriptorCount, VK_DESCRIPTOR_TYPE_MAX_ENUM);
            }
            std::fill_n(types.begin() + first, entry.descriptorCount, entry.descriptorType);
        }
        return types;
    }

    bool CanUsePushDescriptor() const noexcept {
        if (!device->IsKhrPushDescriptorSupported() ||
            num_descriptors > device->MaxPushDescriptors()) {
            return false;
        }
        return !device->IsExtDescriptorBufferSupported() ||
               device->DescriptorBufferProperties().bufferlessPushDescriptors;
    }

    bool CanUseDescriptorBuffer() const noexcept {
        const auto& props = device->DescriptorBufferProperties();
        if (!device->IsExtDescriptorBufferSupported() || bindings.empty() ||
            !props.combinedImageSamplerDescriptorSingleArray) {
            return false;
        }
        return !props.bufferlessPushDescriptors || !CanUsePushDescriptor();
    }

    DescriptorBufferLayout MakeDescriptorBufferLayout(VkDescriptorSetLayout layout) const {
        DescriptorBufferLayout result;
        if (!layout) {
            return result;
        }
        const vk::Device& dev = device->GetLogical();
        result.size = dev.GetDescriptorSetLayoutSizeEXT(layout);
        result.bindings.reserve(bindings.size());
        for (const VkDescriptorSetLayoutBinding& entry : bindings) {
            result.bindings.push_back(DescriptorBufferBinding{
                .type = entry.descriptorType,
                .count = entry.descriptorCount,
                .offset = dev.GetDescriptorSetLayoutBindingOffsetEXT(layout, entry.binding),
                .stride = DescriptorSizeForType(*device, entry.descriptorType),
            });
        }
        return result;
    }

    vk::DescriptorSetLayout CreateDescriptorSetLayout(bool use_push_descriptor,
                                                      bool use_descriptor_buffer = false) const {
        if (bindings.empty()) {
            return nullptr;
        }
        VkDescriptorSetLayoutCreateFlags flags = 0;
        if (use_push_descriptor) {
            flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        }
        if (use_descriptor_buffer) {
            flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        boost::container::small_vector<VkDescriptorBindingFlags, 32> binding_flags;
        VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags_ci{};
        const void* pnext = nullptr;
        if (!use_push_descriptor && device->IsDescriptorBindingPartiallyBoundSupported()) {
            binding_flags.assign(bindings.size(), VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
            binding_flags_ci = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
                .pNext = nullptr,
                .bindingCount = static_cast<u32>(binding_flags.size()),
                .pBindingFlags = binding_flags.data(),
            };
            pnext = &binding_flags_ci;
        }
        return device->GetLogical().CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = pnext,
            .flags = flags,
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        });
    }

    vk::DescriptorUpdateTemplate CreateTemplate(VkDescriptorSetLayout descriptor_set_layout,
                                                VkPipelineLayout pipeline_layout,
                                                bool use_push_descriptor) const {
        if (entries.empty()) {
            return nullptr;
        }
        const VkDescriptorUpdateTemplateType type =
            use_push_descriptor ? VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR
                                : VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        return device->GetLogical().CreateDescriptorUpdateTemplate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .descriptorUpdateEntryCount = static_cast<u32>(entries.size()),
            .pDescriptorUpdateEntries = entries.data(),
            .templateType = type,
            .descriptorSetLayout = descriptor_set_layout,
            .pipelineBindPoint =
                is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS,
            .pipelineLayout = pipeline_layout,
            .set = 0,
        });
    }

    vk::PipelineLayout CreatePipelineLayout(VkDescriptorSetLayout descriptor_set_layout) const {
        using Shader::Backend::SPIRV::RenderAreaLayout;
        using Shader::Backend::SPIRV::RescalingLayout;
        const u32 size_offset = is_compute ? sizeof(RescalingLayout::down_factor) : 0u;
        u32 size = static_cast<u32>(sizeof(RescalingLayout)) - size_offset +
                   static_cast<u32>(sizeof(RenderAreaLayout));
        if (storage_bases_end != 0) {
            size = Shader::Backend::SPIRV::STORAGE_BASES_OFFSET + storage_bases_end * 4;
        }
        const VkPushConstantRange range{
            .stageFlags = PushConstantStages(),
            .offset = 0,
            .size = size,
        };
        return device->GetLogical().CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = descriptor_set_layout ? 1U : 0U,
            .pSetLayouts = bindings.empty() ? nullptr : &descriptor_set_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range,
        });
    }

    /// The stages the push constant range covers (ALL_GRAPHICS lacks task and mesh).
    VkShaderStageFlags PushConstantStages() const {
        return is_compute ? VK_SHADER_STAGE_COMPUTE_BIT
                          : VK_SHADER_STAGE_ALL_GRAPHICS | mesh_stages;
    }

    void Add(const Shader::Info& info, VkShaderStageFlags stage) {
        is_compute |= (stage & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        mesh_stages |= stage & (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT);
        if (info.storage_bases_first != ~0U) {
            storage_bases_end = (std::max)(storage_bases_end,
                                           info.storage_bases_first + info.StorageBaseWords());
        }

        Add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, stage, info.constant_buffer_descriptors);
        if (info.storage_buffers_arrayed) {
            // Profile::route_loop: one binding, an array of the storage buffers in order (the
            // same payload entries); the bindings after it keep their numbers.
            AddArray(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage,
                     static_cast<u32>(info.storage_buffers_descriptors.size()));
        } else {
            Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage, info.storage_buffers_descriptors);
        }
        Add(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, stage, info.texture_buffer_descriptors);
        Add(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, stage, info.image_buffer_descriptors);
        Add(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, stage, info.texture_descriptors);
        Add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, stage, info.image_descriptors);
        if (info.shared_spill_stride != 0) {
            // The shared memory spill buffer, after every guest descriptor.
            Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage,
                std::array<Shader::StorageBufferDescriptor, 1>{{{.count = 1}}});
        }
        if (info.mesh_trace) {
            // The task/mesh trace buffer (nx2_prov_mesh.h), after every other descriptor.
            Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage,
                std::array<Shader::StorageBufferDescriptor, 1>{{{.count = 1}}});
        }
        if (info.write_bound_check) {
            // EDEN_NX2_WRITE_BOUND_CHECK (nx2_write_bound_check.h), after every other one.
            Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage,
                std::array<Shader::StorageBufferDescriptor, 1>{{{.count = 1}}});
        }
    }

private:
    void AddArray(VkDescriptorType type, VkShaderStageFlags stage, u32 count) {
        bindings.push_back({
            .binding = binding,
            .descriptorType = type,
            .descriptorCount = count,
            .stageFlags = stage,
            .pImmutableSamplers = nullptr,
        });
        entries.push_back({
            .dstBinding = binding,
            .dstArrayElement = 0,
            .descriptorCount = count,
            .descriptorType = type,
            .offset = offset,
            .stride = sizeof(DescriptorUpdateEntry),
        });
        binding += count;
        num_descriptors += count;
        offset += sizeof(DescriptorUpdateEntry) * count;
    }

    template <typename Descriptors>
    void Add(VkDescriptorType type, VkShaderStageFlags stage, const Descriptors& descriptors) {
        const size_t num{descriptors.size()};
        for (size_t i = 0; i < num; ++i) {
            bindings.push_back({
                .binding = binding,
                .descriptorType = type,
                .descriptorCount = descriptors[i].count,
                .stageFlags = stage,
                .pImmutableSamplers = nullptr,
            });
            entries.push_back({
                .dstBinding = binding,
                .dstArrayElement = 0,
                .descriptorCount = descriptors[i].count,
                .descriptorType = type,
                .offset = offset,
                .stride = sizeof(DescriptorUpdateEntry),
            });
            ++binding;
            num_descriptors += descriptors[i].count;
            offset += sizeof(DescriptorUpdateEntry) * descriptors[i].count;
        }
    }

    const Device* device{};
    bool is_compute{};
    u32 storage_bases_end{}; ///< Push constant words of storage buffer host bases in use
    VkShaderStageFlags mesh_stages{};
    boost::container::small_vector<VkDescriptorSetLayoutBinding, 32> bindings;
    boost::container::small_vector<VkDescriptorUpdateTemplateEntry, 32> entries;
    u32 binding{};
    u32 num_descriptors{};
    size_t offset{};
};

class RescalingPushConstant {
public:
    explicit RescalingPushConstant() noexcept {}

    void PushTexture(bool is_rescaled) noexcept {
        *texture_ptr |= is_rescaled ? texture_bit : 0u;
        texture_bit <<= 1u;
        if (texture_bit == 0u) {
            texture_bit = 1u;
            ++texture_ptr;
        }
    }

    void PushImage(bool is_rescaled) noexcept {
        *image_ptr |= is_rescaled ? image_bit : 0u;
        image_bit <<= 1u;
        if (image_bit == 0u) {
            image_bit = 1u;
            ++image_ptr;
        }
    }

    const std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS>& Data() const noexcept {
        return words;
    }

    /// A stage's storage buffer host bases (Shader::Info::storage_bases_first), in the same push
    /// constant block at STORAGE_BASES_OFFSET.
    void PushStorageBases(const Shader::Info& info, std::span<const u32> bases) noexcept {
        if (info.storage_bases_first == ~0U) {
            return;
        }
        const size_t count = info.storage_buffers_descriptors.size();
        std::copy_n(bases.begin(), count, storage_bases.begin() + info.storage_bases_first);
        if (info.storage_route_trip_word) {
            // The routing loops' trip count offset (Info::StorageBaseWords): must be 0.
            storage_bases[info.storage_bases_first + count] = 0;
        }
        storage_bases_end =
            (std::max)(storage_bases_end, info.storage_bases_first + info.StorageBaseWords());
    }

    std::array<u32, Shader::Backend::SPIRV::MAX_STORAGE_BASES> storage_bases{};
    u32 storage_bases_end{};

private:
    std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS> words{};
    u32* texture_ptr{words.data()};
    u32* image_ptr{words.data() + Shader::Backend::SPIRV::NUM_TEXTURE_SCALING_WORDS};
    u32 texture_bit{1u};
    u32 image_bit{1u};
};

class RenderAreaPushConstant {
public:
    bool uses_render_area{};
    std::array<f32, 4> words{};
};

static inline void PushImageDescriptors(TextureCache& texture_cache,
                                        GuestDescriptorQueue& guest_descriptor_queue,
                                        const Shader::Info& info, RescalingPushConstant& rescaling,
                                        const VideoCommon::SamplerId*& samplers,
                                        const VideoCommon::ImageViewInOut*& views) {
    const u32 num_texture_buffers = Shader::NumDescriptors(info.texture_buffer_descriptors);
    const u32 num_image_buffers = Shader::NumDescriptors(info.image_buffer_descriptors);
    views += num_texture_buffers;
    views += num_image_buffers;
    for (const auto& desc : info.texture_descriptors) {
        bool is_rescaled{};
        // A handle table (light tables): what each element binds, for the notes.
        const bool table{VideoCommon::IsHandleTable(desc)};
        const bool notes{table && VideoCommon::HandleTableNotes::Wanted()};
        std::vector<VideoCommon::HandleTableNotes::Element> noted; // filled only with notes
        for (u32 index = 0; index < desc.count; ++index) {
            const VideoCommon::ImageViewInOut& view{*(views++)};
            const VideoCommon::SamplerId sampler_id{*(samplers++)};
            VideoCommon::ImageViewId image_view_id{view.id};
            if (table) [[unlikely]] {
                // A depth-compare sample of a view that can't compare is undefined (a garbage value
                // can survive the shader multiplying the shadow by zero): an element read from
                // memory, such as an unused table entry, binds the null image unless its view has
                // a depth aspect of a comparable format and the type the shader samples.
                const char* what{"null"};
                if (image_view_id != VideoCommon::NULL_IMAGE_VIEW_ID) {
                    ImageView& bound{texture_cache.GetImageView(image_view_id)};
                    const bool typed{bound.Handle(desc.type) != VK_NULL_HANDLE};
                    const bool comparable{bound.SupportsDepthComparison() && bound.HasDepthAspect()};
                    const bool bindable{bound.TableBindable(desc.type, desc.is_depth)};
                    if (!bindable) {
                        what = !typed ? "NULLED-type" : "NULLED-cmp";
                        image_view_id = VideoCommon::NULL_IMAGE_VIEW_ID;
                    } else {
                        what = comparable ? "cmp" : "nocmp";
                    }
                    if (notes) {
                        noted.push_back({view.index, fmt::format("{} {}x{} {}",
                                                                 static_cast<u32>(bound.format),
                                                                 bound.size.width,
                                                                 bound.size.height, what)});
                    }
                } else if (notes) {
                    noted.push_back({view.index, what});
                }
            }
            ImageView& image_view{texture_cache.GetImageView(image_view_id)};
            VkImageView vk_image_view{image_view.Handle(desc.type)};
            if (vk_image_view == VK_NULL_HANDLE) {
                const VkImageView null_image_view{texture_cache.GetImageView(VideoCommon::NULL_IMAGE_VIEW_ID).Handle(desc.type)};
                if (null_image_view != VK_NULL_HANDLE) vk_image_view = null_image_view;
            }
            Sampler& sampler{texture_cache.GetSampler(sampler_id)};
            guest_descriptor_queue.AddSampledImage(
                vk_image_view, sampler.HandleFor(image_view, desc.is_depth, view.tic_min_lod_clamp,
                                                 view.tic_mip_lod_bias));
            const bool element_rescaled{texture_cache.IsRescaling(image_view)};
            is_rescaled |= element_rescaled;
        }
        if (notes) [[unlikely]] {
            VideoCommon::HandleTableNotes::Note(
                reinterpret_cast<uintptr_t>(&info) ^ (u64{desc.handle_program} << 48),
                std::span{noted.data(), noted.size()});
        }
        rescaling.PushTexture(is_rescaled);
    }
    for (const auto& desc : info.image_descriptors) {
        bool is_rescaled{};
        for (u32 index = 0; index < desc.count; ++index) {
            ImageView& image_view{texture_cache.GetImageView((views++)->id)};
            if (desc.is_written) {
                // Its layers of a sparse layered image get memory first.
                texture_cache.MarkModification(image_view);
            }
            const VkImageView vk_image_view{image_view.StorageView(desc.type, desc.format)};
            guest_descriptor_queue.AddImage(vk_image_view);
            const bool element_rescaled{texture_cache.IsRescaling(image_view)};
            is_rescaled |= element_rescaled;
        }
        rescaling.PushImage(is_rescaled);
    }
}

/// KosmicKrisp's own cap of compiles in flight, as bridge/mtl_compiler.m compile_slots_init sets
/// it: min(memory cap 2/4/8 for <= 8/16/32 GB, none above; hw.physicalcpu - 2, at least 1), 4
/// without either, MESA_KK_COMPILE_SLOTS=<n> overriding. 0 = no limit.
inline unsigned KosmicKrispCompileSlots() {
    static const unsigned slots = [] {
        constexpr unsigned none = std::numeric_limits<unsigned>::max();
        u64 mem{};
        int cores{};
#if defined(__APPLE__)
        size_t size = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &size, nullptr, 0) != 0) {
            mem = 0;
        }
        size = sizeof(cores);
        if (sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) != 0) {
            cores = 0;
        }
#endif
        constexpr u64 gib = 1ULL << 30;
        const unsigned mem_cap = mem == 0          ? 4
                                 : mem <= 8 * gib  ? 2
                                 : mem <= 16 * gib ? 4
                                 : mem <= 32 * gib ? 8
                                                   : none;
        const unsigned cpu_cap = cores > 0 ? static_cast<unsigned>(std::max(cores - 2, 1)) : none;
        unsigned result = std::min(mem_cap, cpu_cap);
        if (result == none) {
            result = 4;
        }
        // Digits only, else (or out of range) the automatic value stays, as in KK.
        const char* const env = std::getenv("MESA_KK_COMPILE_SLOTS");
        if (env && *env &&
            std::all_of(env, env + std::strlen(env), [](char c) { return c >= '0' && c <= '9'; })) {
            errno = 0;
            const unsigned long n = std::strtoul(env, nullptr, 10);
            if (errno == 0) {
                result = n == 0 || n > none ? 0 : static_cast<unsigned>(n);
            }
        }
        return result;
    }();
    return slots;
}

/// The end of a game session for its pipeline builds: goes from 0 to the time of the stop
/// (CLOCK_MONOTONIC_RAW, ns) once and dies with the session's PipelineCache. Every game pipeline
/// create carries it (PipelineNext): KosmicKrisp ends the ones still running at the next border
/// between two of its steps. The emulator's own pipelines (blits, presentation) carry none:
/// recorded commands still need them.
class SessionStop {
public:
    /// False (diagnosis, EDEN_NX2_TEST_QUIT_PLAIN=1): a stop marks and raises nothing.
    static bool Enabled() {
        static const bool on = [] {
            const char* const value = std::getenv("EDEN_NX2_TEST_QUIT_PLAIN");
            return value == nullptr || std::string_view{value} != "1";
        }();
        return on;
    }

    /// Any thread.
    void Set() noexcept {
        if (Enabled()) {
            u64 running{};
            stopped_ns.compare_exchange_strong(running, VideoCommon::PipelineLog::NowNs(),
                                               std::memory_order_acq_rel);
        }
    }

    [[nodiscard]] bool Stopped() const noexcept {
        return stopped_ns.load(std::memory_order_acquire) != 0;
    }

    /// For the driver, which only reads it.
    [[nodiscard]] const u64* Mark() const noexcept {
        static_assert(sizeof(std::atomic<u64>) == sizeof(u64) &&
                      std::atomic<u64>::is_always_lock_free);
        return reinterpret_cast<const u64*>(&stopped_ns);
    }

private:
    std::atomic<u64> stopped_ns{};
};

/// kk_pipeline_stop_info (KosmicKrisp, kk_shader.h)
struct PipelineStopInfo {
    VkStructureType sType{static_cast<VkStructureType>(0x4B4B5702)};
    const void* pNext{};
    const u64* stopped_ns{};
};

/// Counts a pipeline the driver failed and says why, for the log. KosmicKrisp has one result per
/// reason (kk_shader.c, kk_compile_failure); its draws stay skipped for the session either way.
inline std::string BuildFailureText(const vk::Exception& exception) {
    static std::atomic<u32> rejected{0}, given_up{0}, service_lost{0};
    const char* reason = "rejected by the Metal compiler";
    std::atomic<u32>* count = &rejected;
    if (exception.GetResult() == VK_ERROR_UNKNOWN) {
        reason = "compile given up at its time limit";
        count = &given_up;
    } else if (exception.GetResult() == VK_ERROR_INITIALIZATION_FAILED) {
        reason = "Metal compiler service lost";
        count = &service_lost;
    }
    count->fetch_add(1, std::memory_order_relaxed);
    return fmt::format("{}: {} (so far rejected {}, given up {}, service lost {})",
                       exception.what(), reason, rejected.load(std::memory_order_relaxed),
                       given_up.load(std::memory_order_relaxed),
                       service_lost.load(std::memory_order_relaxed));
}

/// Before the Vulkan device: KosmicKrisp takes its compile slot count from the emulator
/// (MESA_KK_COMPILE_SLOTS, unless the user set it), so both use the same number.
inline void PublishKosmicKrispCompileSlots() {
    const std::string slots = std::to_string(KosmicKrispCompileSlots());
    setenv("MESA_KK_COMPILE_SLOTS", slots.c_str(), 0);
}

/// Caps driver pipeline compiles in flight. With a cold Metal cache, 16+ concurrent compiles of
/// MKW's largest shaders exhaust MTLCompilerService (~8-9 GB, bad_alloc in LLVM SROA) and every
/// compile in flight fails; 4 at a time completes. KosmicKrisp caps its own compiles (its gate
/// is unordered: the pipeline workers cap their background compiles below its slots instead,
/// PipelineCache), so it gets no cap here.
class PipelineCompileSlot {
public:
    explicit PipelineCompileSlot(const Device& device) : semaphore{Semaphore(device)} {
        if (semaphore) {
            semaphore->acquire();
        }
    }
    ~PipelineCompileSlot() {
        if (semaphore) {
            semaphore->release();
        }
    }
    PipelineCompileSlot(const PipelineCompileSlot&) = delete;
    PipelineCompileSlot& operator=(const PipelineCompileSlot&) = delete;

private:
    static std::counting_semaphore<64>* Semaphore(const Device& device) {
        if (device.GetDriverID() == VK_DRIVER_ID_MESA_KOSMICKRISP) {
            return nullptr;
        }
        static std::counting_semaphore<64> semaphore{4};
        return &semaphore;
    }

    std::counting_semaphore<64>* const semaphore;
};

/// A pipeline's driver compile, queued on the pipeline workers at background priority. It runs
/// once, on the first of: that background entry, the demand entry Promote() queues when a draw
/// needs the pipeline, or TrySteal() on the thread that waits for the pipeline. Each entry holds
/// the job, so the entries that come later find it claimed and do nothing.
class PipelineBuildJob : public std::enable_shared_from_this<PipelineBuildJob> {
public:
    using Log = std::shared_ptr<VideoCommon::PipelineLog::Build>;

    static std::shared_ptr<PipelineBuildJob> Queue(Common::ThreadWorker& worker,
                                                   Common::UniqueFunction<void> build, Log log) {
        auto job{std::make_shared<PipelineBuildJob>(worker, std::move(build), std::move(log))};
        worker.QueueWork(
            [job] {
                if (!job->LeftToDemand()) {
                    job->Run("bg");
                }
            },
            Common::QueuePriority::Background);
        return job;
    }

    PipelineBuildJob(Common::ThreadWorker& worker_, Common::UniqueFunction<void> build_, Log log_)
        : worker{worker_}, build{std::move(build_)}, log{std::move(log_)} {}

    /// A draw waits for the pipeline (GPU thread): run the build ahead of the background work,
    /// `urgent` also ahead of the queued builds draws wait for.
    void Promote(bool urgent = false) {
        namespace Perf = VideoCommon::Nx2Perf;
        if (Perf::enabled && promote_ns.load(std::memory_order_relaxed) == 0) {
            promote_ns.store(VideoCommon::PipelineLog::NowNs(), std::memory_order_release);
        }
        // User-interactive, also for a build not started yet.
        if (claimed.load(std::memory_order_relaxed)) {
            boost.Raise(true);
            return;
        }
        if (promoted.load(std::memory_order_relaxed) ||
            promoted.exchange(true, std::memory_order_relaxed)) {
            return;
        }
        boost.Raise(true);
        if (log) {
            log->promote_ns.store(VideoCommon::PipelineLog::NowNs(), std::memory_order_relaxed);
            log->promoted.store(true, std::memory_order_relaxed);
        }
        // Urgent is 0, Demand 1: no select (callers this is inlined into keep their control flow).
        static_assert(static_cast<int>(Common::QueuePriority::Urgent) == 0 &&
                      static_cast<int>(Common::QueuePriority::Demand) == 1);
        static_cast<void>(worker.QueueWork([job = shared_from_this()] { job->Run("demand"); },
                              static_cast<Common::QueuePriority>(1 - static_cast<int>(urgent))));
    }

    /// On the thread that waits for the pipeline: builds it here unless a worker took it. True
    /// when it did (the pipeline is built then).
    bool TrySteal() {
        return Run(nullptr);
    }

private:
    /// A build is queued just before the draw that made it decides whether to wait for it (about
    /// 50 us). A worker with nothing to do would take it at background priority first, and a
    /// raise then does not make up for that start. So the background entry gives the draw a
    /// moment and leaves a promoted build to the demand entry, which runs at high priority.
    bool LeftToDemand() const {
        const auto decided = queued_at + std::chrono::milliseconds{1};
        if (std::chrono::steady_clock::now() < decided) {
            std::this_thread::sleep_until(decided);
        }
        return promoted.load(std::memory_order_relaxed);
    }

    bool Run(const char* queue) {
        if (claimed.exchange(true, std::memory_order_acq_rel)) {
            // A worker took the job before this demand entry: it is needed now.
            if (queue && std::strcmp(queue, "demand") == 0) {
                boost.Raise();
            }
            return false;
        }
        if (log) {
            log->queue = queue ? queue : "-";
            log->stolen = queue == nullptr;
        }
        boost.Begin();
        SCOPE_EXIT {
            boost.End();
        };
        namespace Perf = VideoCommon::Nx2Perf;
        const u64 start_ns = Perf::enabled ? VideoCommon::PipelineLog::NowNs() : 0;
        build();
        build = Common::UniqueFunction<void>{};
        if (Perf::enabled) {
            // A draw waited for it: promoted before or while it ran.
            if (const u64 promoted_at = promote_ns.load(std::memory_order_acquire)) {
                Perf::Add(Perf::Counter::DemandBuildWaits);
                Perf::Add(Perf::Counter::DemandBuildQueueNs,
                          start_ns > promoted_at ? start_ns - promoted_at : 0);
                Perf::Add(Perf::Counter::DemandBuildRunNs,
                          VideoCommon::PipelineLog::NowNs() - start_ns);
            }
        }
        return true;
    }

    Common::ThreadWorker& worker;
    Common::UniqueFunction<void> build; ///< Only the thread that claimed the job touches it.
    const Log log;
    const std::chrono::steady_clock::time_point queued_at{std::chrono::steady_clock::now()};
    std::atomic_bool claimed{};
    std::atomic_bool promoted{};
    /// The first Promote, with the perf trigger (GPU thread), 0 before.
    std::atomic<u64> promote_ns{};
    Common::TaskBoost boost;
};

} // namespace Vulkan
