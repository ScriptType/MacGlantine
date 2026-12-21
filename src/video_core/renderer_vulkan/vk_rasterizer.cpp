#include <optional>
#include <string_view>
#include <filesystem>
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/core.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <deque>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <tuple>
#include <set>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <utility>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "video_core/renderer_vulkan/renderer_vulkan.h"

#include "common/assert.h"
#include "shader_recompiler/exception.h"
#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/invalidation_accumulator.h"
#include "video_core/control/channel_state.h"
#include "video_core/native_query_trace.h"
#include "video_core/readback_diagnostics.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/nx2_prov_mesh.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/nx2_coh_witness_gfx.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/cache_tracking_diagnostics.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_coh_hold.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/draw_prep.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/accelerated_swizzle.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "common/bit_util.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_page_census.h"
#include "video_core/nx2_prov.h"
#include "video_core/nx2_upcensus.h"

namespace Vulkan {

using Maxwell = Tegra::Engines::Maxwell3D::Regs;
using VideoCommon::ImageViewId;
using VideoCommon::ImageViewType;

struct NativeIndirectPoolLifetime;

struct NativeIndirectBufferVulkan final : VideoCore::NativeIndirectBuffer {
    std::weak_ptr<NativeIndirectPoolLifetime> owner;
    StagingBufferRef staging;
    u32 byte_size{};
    u64 sequence{};
    u64 completion_tick{};
    ~NativeIndirectBufferVulkan() override;
};

struct NativeIndirectPoolLifetime {
    StagingBufferPool* pool;
    Scheduler* scheduler;
    /// Snapshots of up to 4 KiB released with their staging buffers, by log2 of the staging
    /// size, in release order. One is reused once its release tick is free, as the staging
    /// pool reuses a released buffer (FreeDeferred), without searching that pool every draw.
    struct Released {
        std::unique_ptr<NativeIndirectBufferVulkan> snapshot;
        u64 tick;
    };
    std::array<std::deque<Released>, 13> released;
};

NativeIndirectBufferVulkan::~NativeIndirectBufferVulkan() {
    if (const auto lifetime = owner.lock()) {
        lifetime->pool->FreeDeferred(staging);
    }
}

namespace {
// EDEN_NX2_COH_R1: the bytes a clear to colour `c` gives a texel of `format` (a float or unorm
// format the encoder knows), as the u32 a fill repeats when they repeat with period <= 4 bytes.
u16 R1Half(f32 value) {
    // float -> IEEE half, round to nearest even
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = (bits >> 16) & 0x8000;
    const u32 exponent = (bits >> 23) & 0xff;
    u32 mantissa = bits & 0x7fffff;
    if (exponent == 0xff) {
        return static_cast<u16>(sign | 0x7c00 | (mantissa != 0 ? 0x200 : 0));
    }
    const s32 e = static_cast<s32>(exponent) - 127 + 15;
    if (e >= 0x1f) {
        return static_cast<u16>(sign | 0x7c00);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<u16>(sign);
        }
        mantissa |= 0x800000;
        const u32 shift = static_cast<u32>(14 - e);
        u32 half = mantissa >> shift;
        const u32 rest = mantissa & ((1u << shift) - 1);
        const u32 halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (half & 1) != 0)) {
            ++half;
        }
        return static_cast<u16>(sign | half);
    }
    u32 half = (static_cast<u32>(e) << 10) | (mantissa >> 13);
    const u32 rest = mantissa & 0x1fff;
    if (rest > 0x1000 || (rest == 0x1000 && (half & 1) != 0)) {
        ++half; // (a carry into the exponent is right, up to infinity)
    }
    return static_cast<u16>(sign | half);
}

u32 R1Unorm(f32 value, u32 bits) {
    if (!(value > 0.0f)) {
        return 0; // (NaN, negative)
    }
    if (value >= 1.0f) {
        return (1u << bits) - 1;
    }
    return static_cast<u32>(std::lround(value * static_cast<f32>((1u << bits) - 1)));
}

// The VkClearColorValue Clear records for `format` (the same conversion, kept identical to
// Clear's: a change there must be made here too).
VkClearColorValue R1ClearValue(VideoCore::Surface::PixelFormat format,
                               const std::array<f32, 4>& clear_color) {
    VkClearColorValue value{};
    if (!VideoCore::Surface::IsPixelFormatInteger(format)) {
        std::memcpy(value.float32, clear_color.data(), sizeof(value.float32));
    } else if (!VideoCore::Surface::IsPixelFormatSignedInteger(format)) {
        const size_t int_size = VideoCore::Surface::PixelComponentSizeBitsInteger(format);
        for (size_t i = 0; i < 4; i++) {
            value.uint32[i] = u32(f32(u64(int_size) << 1U) * clear_color[i]);
        }
    } else {
        const size_t int_size = VideoCore::Surface::PixelComponentSizeBitsInteger(format);
        for (size_t i = 0; i < 4; i++) {
            value.int32[i] = s32(f32(s64(int_size - 1) << 1) * (clear_color[i] - 0.5f));
        }
    }
    return value;
}

// The texel bytes a clear to `v` gives `format`, as the u32 a fill repeats when their period
// divides 4 (1, 2 or 4 bytes). nullopt: a format the encoder does not know, an integer the
// format cannot represent (undefined in Vulkan), or a longer period.
std::optional<u32> R1Pattern(VideoCore::Surface::PixelFormat format, const VkClearColorValue& v) {
    using PF = VideoCore::Surface::PixelFormat;
    std::array<u8, 16> texel{};
    u32 size = 0;
    bool representable = true;
    const auto put = [&](u64 value, u32 bytes) {
        for (u32 i = 0; i < bytes; ++i) {
            texel[size++] = static_cast<u8>(value >> (8 * i));
        }
    };
    const auto uint = [&](u32 i, u32 bits) {
        if (bits < 32 && v.uint32[i] >= (u32{1} << bits)) {
            representable = false;
        }
        return u64{v.uint32[i]};
    };
    const std::array<f32, 4> c{v.float32[0], v.float32[1], v.float32[2], v.float32[3]};
    switch (format) {
    case PF::R32G32B32A32_FLOAT:
        for (u32 i = 0; i < 4; ++i) {
            put(std::bit_cast<u32>(c[i]), 4);
        }
        break;
    case PF::R32G32_FLOAT:
        put(std::bit_cast<u32>(c[0]), 4);
        put(std::bit_cast<u32>(c[1]), 4);
        break;
    case PF::R32_FLOAT:
        put(std::bit_cast<u32>(c[0]), 4);
        break;
    case PF::R16G16B16A16_FLOAT:
        for (u32 i = 0; i < 4; ++i) {
            put(R1Half(c[i]), 2);
        }
        break;
    case PF::R16G16_FLOAT:
        put(R1Half(c[0]), 2);
        put(R1Half(c[1]), 2);
        break;
    case PF::R16_FLOAT:
        put(R1Half(c[0]), 2);
        break;
    case PF::A8B8G8R8_UNORM:
        for (u32 i = 0; i < 4; ++i) {
            put(R1Unorm(c[i], 8), 1);
        }
        break;
    case PF::B8G8R8A8_UNORM:
        put(R1Unorm(c[2], 8), 1);
        put(R1Unorm(c[1], 8), 1);
        put(R1Unorm(c[0], 8), 1);
        put(R1Unorm(c[3], 8), 1);
        break;
    case PF::R8G8_UNORM:
        put(R1Unorm(c[0], 8), 1);
        put(R1Unorm(c[1], 8), 1);
        break;
    case PF::R8_UNORM:
        put(R1Unorm(c[0], 8), 1);
        break;
    case PF::R16G16B16A16_UNORM:
        for (u32 i = 0; i < 4; ++i) {
            put(R1Unorm(c[i], 16), 2);
        }
        break;
    case PF::R16G16_UNORM:
        put(R1Unorm(c[0], 16), 2);
        put(R1Unorm(c[1], 16), 2);
        break;
    case PF::R16_UNORM:
        put(R1Unorm(c[0], 16), 2);
        break;
    case PF::A2B10G10R10_UNORM:
        put(R1Unorm(c[0], 10) | (R1Unorm(c[1], 10) << 10) | (R1Unorm(c[2], 10) << 20) |
                (R1Unorm(c[3], 2) << 30),
            4);
        break;
    case PF::R32G32B32A32_UINT:
        for (u32 i = 0; i < 4; ++i) {
            put(uint(i, 32), 4);
        }
        break;
    case PF::R32G32_UINT:
        put(uint(0, 32), 4);
        put(uint(1, 32), 4);
        break;
    case PF::R32_UINT:
        put(uint(0, 32), 4);
        break;
    case PF::R16G16B16A16_UINT:
        for (u32 i = 0; i < 4; ++i) {
            put(uint(i, 16), 2);
        }
        break;
    case PF::R16G16_UINT:
        put(uint(0, 16), 2);
        put(uint(1, 16), 2);
        break;
    case PF::R16_UINT:
        put(uint(0, 16), 2);
        break;
    case PF::A8B8G8R8_UINT:
        for (u32 i = 0; i < 4; ++i) {
            put(uint(i, 8), 1);
        }
        break;
    case PF::R8G8_UINT:
        put(uint(0, 8), 1);
        put(uint(1, 8), 1);
        break;
    case PF::R8_UINT:
        put(uint(0, 8), 1);
        break;
    default:
        return std::nullopt;
    }
    if (!representable) {
        return std::nullopt;
    }
    // Period dividing 4: every byte equals the one at its offset mod 4 in the first word, which
    // repeats the texel when it is shorter than 4 bytes (1, 2 bytes; 4 divides by them)
    std::array<u8, 4> word{};
    for (u32 i = 0; i < 4; ++i) {
        word[i] = texel[i % size];
    }
    for (u32 i = 4; i < size; ++i) {
        if (texel[i] != word[i % 4]) {
            return std::nullopt;
        }
    }
    return std::bit_cast<u32>(word);
}
} // Anonymous namespace

namespace {
struct DrawParams {
    u32 base_instance;
    u32 num_instances;
    u32 base_vertex;
    u32 num_vertices;
    u32 first_index;
    bool is_indexed;
};

VkViewport GetViewportState(const Device& device, const Maxwell& regs, size_t index, float scale) {
    const auto& src = regs.viewport_transform[index];
    const auto conv = [scale](float value) {
        float new_value = value * scale;
        if (scale < 1.0f) {
            const bool sign = std::signbit(value);
            new_value = std::round(std::abs(new_value));
            new_value = sign ? -new_value : new_value;
        }
        return new_value;
    };
    const float x = conv(src.translate_x - src.scale_x);
    const float width = conv(src.scale_x * 2.0f);
    float y = conv(src.translate_y - src.scale_y);
    float height = conv(src.scale_y * 2.0f);

    const bool lower_left = regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft;
    const bool y_negate = !device.IsNvViewportSwizzleSupported() &&
                          src.swizzle.y == Maxwell::ViewportSwizzle::NegativeY;

    if (lower_left) {
        // Flip by surface clip height
        y += conv(static_cast<f32>(regs.surface_clip.height));
        height = -height;
    }

    if (y_negate) {
        // Flip by viewport height
        y += height;
        height = -height;
    }

    const float reduce_z = regs.depth_mode == Maxwell::DepthMode::MinusOneToOne ? 1.0f : 0.0f;
    VkViewport viewport{
        .x = x,
        .y = y,
        .width = width != 0.0f ? width : 1.0f,
        .height = height != 0.0f ? height : 1.0f,
        .minDepth = src.translate_z - src.scale_z * reduce_z,
        .maxDepth = src.translate_z + src.scale_z,
    };
    if (!device.IsExtDepthRangeUnrestrictedSupported()) {
        viewport.minDepth = std::clamp(viewport.minDepth, 0.0f, 1.0f);
        viewport.maxDepth = std::clamp(viewport.maxDepth, 0.0f, 1.0f);
    }
    return viewport;
}

VkRect2D GetScissorState(const Maxwell& regs, size_t index, u32 up_scale = 1, u32 down_shift = 0) {
    const auto& src = regs.scissor_test[index];
    VkRect2D scissor{};
    const auto scale_up = [&](s32 value) -> s32 {
        if (value == 0) {
            return 0U;
        }
        const s32 upset = value * up_scale;
        s32 acumm = 0;
        if ((up_scale >> down_shift) == 0) {
            acumm = upset % 2;
        }
        const s32 converted_value = (value * up_scale) >> down_shift;
        return value < 0 ? std::min<s32>(converted_value - acumm, -1)
                         : std::max<s32>(converted_value + acumm, 1);
    };

    const bool lower_left = regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft;
    const s32 clip_height = regs.surface_clip.height;

    // Flip coordinates if lower left
    s32 min_y = lower_left ? (clip_height - src.max_y) : src.min_y.Value();
    s32 max_y = lower_left ? (clip_height - src.min_y) : src.max_y.Value();

    // Bound to render area
    min_y = (std::max)(min_y, 0);
    max_y = (std::max)(max_y, 0);

    if (src.enable) {
        scissor.offset.x = scale_up(src.min_x);
        scissor.offset.y = scale_up(min_y);
        scissor.extent.width = scale_up(src.max_x - src.min_x);
        scissor.extent.height = scale_up(max_y - min_y);
    } else {
        scissor.offset.x = 0;
        scissor.offset.y = 0;
        scissor.extent.width = (std::numeric_limits<s32>::max)();
        scissor.extent.height = (std::numeric_limits<s32>::max)();
    }
    return scissor;
}

DrawParams MakeDrawParams(const Tegra::Engines::Maxwell3D::DrawManager::State& draw_state, u32 num_instances, bool is_indexed) {
    DrawParams params{
        .base_instance = draw_state.base_instance,
        .num_instances = num_instances,
        .base_vertex = is_indexed ? draw_state.base_index : draw_state.vertex_buffer.first,
        .num_vertices = is_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count,
        .first_index = is_indexed ? draw_state.index_buffer.first : 0,
        .is_indexed = is_indexed,
    };
    // 6 triangle vertices per quad, base vertex is part of the index
    // See BindQuadIndexBuffer for more details
    if (draw_state.topology == Maxwell::PrimitiveTopology::Quads) {
        params.num_vertices = (params.num_vertices / 4) * 6;
        params.base_vertex = 0;
        params.is_indexed = true;
    } else if (draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
        params.num_vertices = (params.num_vertices - 2) / 2 * 6;
        params.base_vertex = 0;
        params.is_indexed = true;
    }
    return params;
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
        return false;
    default:
        return true;
    }
}

bool IsPrimitiveRestartSupported(const Device& device, VkPrimitiveTopology topology) {
    return ((topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
             device.IsTopologyListPrimitiveRestartSupported()) ||
            SupportsPrimitiveRestart(topology) ||
            (topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
             device.IsPatchListPrimitiveRestartSupported()));
}

/// Draw prep tripwire: an info that writes memory as the write signatures see it.
bool InfoWritesMemory(const Shader::Info& info) {
    const auto written = [](const auto& desc) { return desc.is_written; };
    return info.untracked_global_writes != 0 ||
           std::ranges::any_of(info.storage_buffers_descriptors, written) ||
           std::ranges::any_of(info.image_buffer_descriptors, written) ||
           std::ranges::any_of(info.image_descriptors, written); // stricter than the signature
}
} // Anonymous namespace

VkExtent2D NoAttachmentDrawArea(const Device& device, const Tegra::Engines::Maxwell3D& maxwell3d,
                                bool is_rescaling, bool multi_viewport, bool vertex_only) {
    constexpr u32 unbounded = (std::numeric_limits<u32>::max)();
    const auto& regs = maxwell3d.regs;
    if (regs.rasterize_enable == 0) {
        // Rasterizer discard: no fragments.
        return {1, 1};
    }
    if (!regs.viewport_scale_offset_enabled) {
        // UpdateViewportsState: the surface clip rectangle (not bounded here).
        return {unbounded, unbounded};
    }
    using Topology = Maxwell::PrimitiveTopology;
    bool triangles = false;
    switch (maxwell3d.draw_manager.draw_state.topology) {
    case Topology::Triangles:
    case Topology::TriangleStrip:
    case Topology::TriangleFan:
    case Topology::Quads:
    case Topology::QuadStrip:
    case Topology::Polygon:
    case Topology::TrianglesAdjacency:
    case Topology::TriangleStripAdjacency:
        triangles = true;
        break;
    default:
        break;
    }
    // Filled triangles are clipped to their viewport. Points and lines may reach past it (their
    // width), tessellation, geometry and mesh shaders may emit those, conservative rasterization
    // covers pixels a triangle only touches: only the scissor bounds them.
    const bool clipped = vertex_only && triangles && regs.conservative_raster_enable == 0 &&
                         regs.polygon_mode_front == Maxwell::PolygonMode::Fill &&
                         regs.polygon_mode_back == Maxwell::PolygonMode::Fill;
    u32 up_scale = 1;
    u32 down_shift = 0;
    float scale = 1.0f;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
        scale = Settings::values.resolution_info.up_factor;
    }
    // Past the end in pixels, rounded up; NaN or huge is unbounded.
    const auto end_of = [](float value) -> s64 {
        if (!(value < 1.0e9f)) {
            return s64{unbounded};
        }
        return value <= 0.0f ? 0 : static_cast<s64>(std::ceil(value));
    };
    const size_t count = multi_viewport ? (std::min<size_t>)(device.GetMaxViewports(),
                                                             Maxwell::NumViewports)
                                        : 1;
    s64 end_x = 0;
    s64 end_y = 0;
    for (size_t index = 0; index < count; ++index) {
        const VkRect2D scissor = GetScissorState(regs, index, up_scale, down_shift);
        s64 x = s64{scissor.offset.x} + s64{scissor.extent.width};
        s64 y = s64{scissor.offset.y} + s64{scissor.extent.height};
        if (clipped) {
            const VkViewport viewport = GetViewportState(device, regs, index, scale);
            x = (std::min)(x, end_of((std::max)(viewport.x, viewport.x + viewport.width)));
            y = (std::min)(y, end_of((std::max)(viewport.y, viewport.y + viewport.height)));
        }
        end_x = (std::max)(end_x, x);
        end_y = (std::max)(end_y, y);
    }
    return {static_cast<u32>(std::clamp<s64>(end_x, 0, unbounded)),
            static_cast<u32>(std::clamp<s64>(end_y, 0, unbounded))};
}

RasterizerVulkan::RasterizerVulkan(Core::Frontend::EmuWindow& emu_window_, Tegra::GPU& gpu_,
                                   Tegra::MaxwellDeviceMemoryManager& device_memory_,
                                   const Device& device_, MemoryAllocator& memory_allocator_,
                                   StateTracker& state_tracker_, Scheduler& scheduler_)
    : gpu{gpu_}, device_memory{device_memory_}, device{device_},
      memory_allocator{memory_allocator_}, state_tracker{state_tracker_}, scheduler{scheduler_},
      staging_pool(device, memory_allocator, scheduler), descriptor_pool(device, scheduler),
      guest_descriptor_queue(device, UpdateDescriptorQueue::GUEST_FRAME_PAYLOAD_SIZE,
                             device.IsExtDescriptorBufferSupported()),
      compute_pass_descriptor_queue(device, UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE),
      descriptor_buffer_ring(device, memory_allocator),
      blit_image(device, scheduler, state_tracker, descriptor_pool), render_pass_cache(device),
      texture_cache_runtime{
          device,     scheduler,         memory_allocator, staging_pool,
          blit_image, render_pass_cache, descriptor_pool,  compute_pass_descriptor_queue},
      texture_cache(texture_cache_runtime, device_memory),
      buffer_cache_runtime(device, memory_allocator, scheduler, staging_pool,
                           guest_descriptor_queue, compute_pass_descriptor_queue, descriptor_pool),
      buffer_cache(device_memory, buffer_cache_runtime),
      query_cache_runtime(this, device_memory, buffer_cache, device, memory_allocator, scheduler,
                          staging_pool, compute_pass_descriptor_queue, descriptor_pool, texture_cache),
      query_cache(gpu, *this, device_memory, query_cache_runtime),
      pipeline_cache(device_memory, device, scheduler, descriptor_pool, guest_descriptor_queue,
                     descriptor_buffer_ring, render_pass_cache, buffer_cache, texture_cache,
                     gpu.ShaderNotify()),
      accelerate_dma(buffer_cache, texture_cache, scheduler),
      fence_manager(*this, gpu, texture_cache, buffer_cache, query_cache, device, scheduler) {
    scheduler.SetQueryCache(query_cache);
    // A guest CPU thread waiting for direct memory an unsubmitted tick owns: submit it in order,
    // never blocking the asking thread (it may hold a lock the GPU thread waits for).
    buffer_cache_runtime.Direct().SetSubmitRequester(
        [this] { return gpu.TryRunInOrder([this] { scheduler.Flush(); }); });
    // Leases installed for the work in a submission are acknowledged once, before it is
    // submitted (not per binding stage).
    scheduler.RegisterBeforeSubmit([this] { buffer_cache_runtime.Direct().AcknowledgeProtection(); });
    buffer_cache.SetPendingCpuChunks(
        [this](DAddr page, u64& mask, bool page_locked) {
            gpu.CollectedCpuChunks(page, mask, page_locked);
        });
    // Bindings are resolved with the texture cache locked (pipeline Configure).
    buffer_cache.direct_image_conflict = [this](DAddr addr, u64 size) {
        return texture_cache.AnyGpuModifiedIn(addr, size);
    };
    // EDEN_NX2_COH (plan amendment 6): the texture cache's part of a guessed write bind's reach
    VideoCommon::Coh::image_end_query = {
        [](void* self, u64 device_addr) noexcept -> u64 {
            return static_cast<RasterizerVulkan*>(self)->CohImageEnd(device_addr);
        },
        this,
        [](void* self) noexcept -> bool {
            return static_cast<RasterizerVulkan*>(self)->texture_cache.mutex.HeldByThisThread();
        },
    };
    buffer_cache.texture_fence_write_pending = [this](DAddr addr, u64 size) {
        return texture_cache.FenceWritePendingIn(addr, size);
    };
    native_indirect_lifetime = std::make_shared<NativeIndirectPoolLifetime>(&staging_pool, &scheduler);
    scheduler.RegisterOnRenderPassEnd([this] {
        FlushNativeIndirectCaptures();
        ProvMesh::OnRenderPassEnd(scheduler);
    });
    if (VideoCommon::PageCensus::On()) {
        VideoCommon::PageCensus::SetHooks(
            [this](u64 page, VideoCommon::PageCensus::Probe& out) {
                std::scoped_lock lock{buffer_cache.mutex};
                buffer_cache.CensusProbe(page, out);
            },
            [this] { return scheduler.CurrentTick(); },
            [this](u64 tick) { return scheduler.IsFree(tick); });
    }
    if (VideoCommon::CohCensus::on) [[unlikely]] {
        // EDEN_NX2_COH_CENSUS: the oracle maps device addresses onto the DRAM backing itself
        VideoCommon::CohCensus::SetMemory(
            device_memory.PhysicalBase(), device_memory.PhysicalSize(),
            [](void* memory, u64 addr) -> const u8* {
                return static_cast<Tegra::MaxwellDeviceMemoryManager*>(memory)->GetPointer<u8>(
                    addr);
            },
            &device_memory);
    }
    if (VideoCommon::CohDir::on) {
        VideoCommon::CohDir::SetChunks([](void* context, u64 page, u64& mask) {
            static_cast<Tegra::GPU*>(context)->CollectedCpuChunks(page, mask, true);
        }, &gpu, [](void* context, u64 page) {
            return static_cast<Tegra::GPU*>(context)->TryNoCpuChunks(page);
        });
        // EDEN_NX2_COH_DIR: the same page walk, for the direct windows' accesses
        VideoCommon::CohDir::SetMemory(
            [](void* memory, u64 addr) -> const u8* {
                return static_cast<Tegra::MaxwellDeviceMemoryManager*>(memory)->GetPointer<u8>(
                    addr);
            },
            &device_memory);
    }
    VideoCommon::Coh::SelfTest(); // EDEN_NX2_COH with the census or a fault class: once
    VideoCommon::Coh::ExactSelfTest(); // EDEN_NX2_EXACT_STORES: once
    R1SelfTest(); // EDEN_NX2_COH_R1: once
    VideoCommon::Coh::R1ListSelfTest();
    VideoCommon::CohDir::SelfTest(); // EDEN_NX2_COH_DIR: once
    VideoCommon::CohHold::SelfTest(); // 2C-c point 3 (the certification rules, on fakes): once
    // EDEN_NX2_COH_WITNESS: the graphics stages' row set and its boot self-test, once
    graphics_witness = WitnessGfx::Init(device, scheduler, memory_allocator, buffer_cache_runtime);
    if (VideoCommon::Coh::r1_on) {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.R1SelfTest();
    }
    if (VideoCommon::CohCensus::on || VideoCommon::Coh::mode != VideoCommon::Coh::Mode::Off)
        [[unlikely]] {
        // The direct conflict question with its diagnostics: the same answer; a yes is
        // classified by reach for the fabric (EDEN_NX2_COH) and written down with its images
        // for the census (TryDirectStorage itself stays as it is)
        buffer_cache.direct_image_conflict = [this](DAddr addr, u64 size) {
            const bool conflict = texture_cache.AnyGpuModifiedIn(addr, size);
            if (conflict) {
                if (VideoCommon::Coh::mode != VideoCommon::Coh::Mode::Off) {
                    const auto [inside, covered] = texture_cache.CohConflictReach(addr, size);
                    VideoCommon::Coh::NoteConflictReach(addr, size, inside, covered);
                }
                if (VideoCommon::CohCensus::on) {
                    VideoCommon::CohCensus::NoteDirectConflict(
                        addr, size, true, texture_cache.CohGpuModifiedIn(addr, size));
                }
            }
            return conflict;
        };
    }
    if (VideoCommon::CohCensus::on) [[unlikely]] {
        VideoCommon::CohCensus::SetRecorder(
            [](void* recorder) { static_cast<Scheduler*>(recorder)->CohDrain(); }, &scheduler);
    }
}

RasterizerVulkan::~RasterizerVulkan() {
    VideoCommon::Coh::image_end_query = {};
    if (VideoCommon::PageCensus::On()) {
        VideoCommon::PageCensus::SetHooks({}, {}, {});
    }
    scheduler.WaitWorker();
    (void)scheduler.Finish(); // renderer teardown only, no further CPU reads of the assets
    // EDEN_NX2_DEP_EDGES: the last statistics line (and the coherence census's end line), on
    // the worker, whose counters they are, in order with what it still runs
    scheduler.Record([](vk::CommandBuffer) {
        VideoCommon::DepCensus::FinalStats();
        VideoCommon::Coh::WriteAudit();
        VideoCommon::CohCensus::WorkerEnd();
        // EDEN_NX2_COH_DIR: its counters since boot and its entries (after the worker's last
        // comparison)
        VideoCommon::CohDir::Dump();
    });
    scheduler.WaitWorker();
    R1LogRefusals(); // EDEN_NX2_COH_R1: coh_r1_unsupported by reason
    query_cache_runtime.DrainHoistChecks(true);
    scheduler.RegisterOnRenderPassEnd({});
    native_indirect_lifetime.reset();
    VideoCommon::Nx2Diag::Report(true);
}

namespace {
bool Nx2DrawTraceActive();

/// Command side: whether this draw follows a configure whose graphics pipeline failed to build
/// (GraphicsPipeline::ConfigureDraw). Such a draw is skipped and counted: run, it would use the
/// pipeline bound before. `guard` is null for draws whose pipeline was built when recorded.
bool SkipFailedDraw(const Scheduler* guard) {
    if (!guard) [[likely]] {
        return false;
    }
    const auto& failed = guard->worker_failed_graphics;
    if (!failed.failed) [[likely]] {
        return false;
    }
    Core::g_nx2_skipped_draws.fetch_add(1, std::memory_order_relaxed);
    static constexpr std::string_view reason{"pipeline build failed"};
    VideoCommon::Nx2Diag::NoteKey(VideoCommon::Nx2Diag::Counter::SkippedDraws,
                                  std::hash<std::string_view>{}(reason),
                                  [] { return std::string{reason}; });
    VideoCommon::Nx2Diag::NoteKey(
        VideoCommon::Nx2Diag::Counter::PipelineFailedDraws, failed.hash,
        [&] { return fmt::format("{:016x}", failed.hash); },
        [] { return std::string{"graphics pipeline build failed; draw skipped"}; });
    return true;
}

/// A dispatch of a compute pipeline whose build failed: skipped (at record time, or by the
/// command when the build was still running then).
void NoteFailedDispatch(u64 shader_hash) {
    VideoCommon::Nx2Diag::NoteKey(
        VideoCommon::Nx2Diag::Counter::PipelineFailedDispatches, shader_hash,
        [&] { return fmt::format("{:016x}", shader_hash); },
        [] { return std::string{"compute pipeline build failed; dispatch skipped"}; });
}

/// Donkey Kong Bananza's indirect draw record reset program (PrepareDraw does its stores): whether
/// the native vertex program is it.
bool IndirectResetProgram(const Tegra::Engines::Maxwell3D& maxwell3d,
                          Tegra::MemoryManager& gpu_memory) {
    // The program's 11 native instructions.
    static constexpr std::array<u32, 44> NX2_INDIRECT_RESET_PROGRAM{
        0xff007321, 0x0002fcff, 0x00000000, 0x000e2400, 0x00007a11, 0x00004400, 0x078018ff,
        0x001fca00, 0xff017624, 0x00004500, 0x000e06ff, 0x000fcc00, 0x00007381, 0x00000000,
        0x001eab00, 0x000ea200, 0x00037802, 0x00000001, 0x00000f00, 0x000fca00, 0x00007386,
        0x00000403, 0x0010a900, 0x004fe800, 0x00007386, 0x000000ff, 0x0010a900, 0x000fe800,
        0x00007386, 0x000008ff, 0x0010a900, 0x000fe800, 0x00007386, 0x00000cff, 0x0010a900,
        0x000fe800, 0x00007386, 0x000010ff, 0x0010a900, 0x000fe200, 0x0000794d, 0x00000000,
        0x03800000, 0x000fea00,
    };
    const auto& reset_regs = maxwell3d.regs;
    const GPUVAddr program =
        (u64{reset_regs.pipelines[1].reserved[0] & 0xff} << 32) | reset_regs.pipelines[1].reserved[1];
    static std::unordered_map<GPUVAddr, bool> reset_programs;
    static GPUVAddr last_program = ~GPUVAddr{0};
    static bool last_is_reset = false;
    if (program != last_program) {
        auto [entry, inserted] = reset_programs.try_emplace(program, false);
        if (inserted) {
            std::array<u32, 44> code{};
            const GPUVAddr code_address = program + 128;
            if (gpu_memory.IsFullyMappedRange(code_address, sizeof(code))) {
                gpu_memory.ReadBlockUnsafe(code_address, code.data(), sizeof(code));
                entry->second = code == NX2_INDIRECT_RESET_PROGRAM;
            }
            if (entry->second) {
                LOG_INFO(HW_GPU, "Indirect draw reset program at {:#x}: its stores are done here",
                         program);
            }
        }
        last_program = program;
        last_is_reset = entry->second;
    }
    return last_is_reset;
}
} // namespace

template <typename Func>
void RasterizerVulkan::PrepareDraw(bool is_indexed, Func&& draw_func) {

    SCOPE_EXIT {
        gpu.TickWork();
    };
    bool submitted = false;
    SCOPE_EXIT {
        auto& native = maxwell3d->GetNativeMacroEngine();
        if (native.native_turing && !submitted) {
            native.native_execution_failed = true;
            LOG_DEBUG(HW_GPU, "Native graphics draw failed; refusing submission completion");
        }
    };
    // Provenance (nx2_prov.h): one drw record per attempt, whatever the outcome. The trace gate
    // runs first: it opens the window at the first draw of a present.
    static const bool prov_enabled = VideoCommon::Prov::Enabled();
    if (prov_enabled) {
        Nx2DrawTraceActive();
    }
    const bool prov = VideoCommon::Prov::On();
    if (prov) {
        prov_draw_seq = VideoCommon::Prov::NextSeq();
        prov_draw_pipeline = nullptr;
        prov_draw_type = {};
        prov_draw_why = {};
        prov_draw_recorded = false;
        prov_draw_depth_override = ~0U;
        prov_draw_host.clear();
        VideoCommon::Prov::SetCurrentDrawSeq(prov_draw_seq);
        VideoCommon::Prov::CurrentWriter() = prov_draw_seq;
        VideoCommon::Prov::ClearBindings();
    }
    SCOPE_EXIT {
        if (prov) {
            ProvRecordDraw(is_indexed);
        }
    };
    namespace Profile = VideoCommon::Nx2Profile;
    {
        Profile::Scope scope{Profile::Zone::FlushWork};
        FlushWork();
        gpu_memory->FlushCaching();
    }

    const auto report_failure = [&](std::string_view reason) {
        prov_draw_why = reason;
        Core::g_nx2_skipped_draws.fetch_add(1, std::memory_order_relaxed);
        VideoCommon::Nx2Diag::NoteKey(VideoCommon::Nx2Diag::Counter::SkippedDraws,
                                      std::hash<std::string_view>{}(reason),
                                      [&] { return std::string{reason}; });
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DrawsSkipped);
        if (Nx2DrawTraceActive()) {
            const auto& r = maxwell3d->regs;
            const u64 tvs = (u64{r.pipelines[1].reserved[0] & 0xff} << 32) | r.pipelines[1].reserved[1];
            const u64 tps = (u64{r.pipelines[5].reserved[0] & 0xff} << 32) | r.pipelines[5].reserved[1];
            LOG_INFO(HW_GPU, "DT p={} SKIP({}) vs={:#x} ps={:#x} rt={:#x} {}x{} fmt={:#x} zeta={:#x} zfmt={:#x} rtcount={}",
                     Core::g_nx2_present_count.load(), reason, tvs, tps, r.rt[0].Address(), r.rt[0].width,
                     r.rt[0].height, static_cast<u32>(r.rt[0].format), r.zeta.Address(),
                     static_cast<u32>(r.zeta.format), r.rt_control.count.Value());
        }
        static std::set<std::tuple<u64, u64, std::string_view>> seen;
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        if (seen.size() < 64 && seen.emplace(vs, ps, reason).second) {
            LOG_WARNING(HW_GPU, "Draw skipped ({}): vs={:#x} ps={:#x} rt0={:#x} {}x{}", reason, vs, ps,
                        regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height);
        }
    };
    GraphicsPipeline* pipeline{[&] {
        Profile::Scope scope{Profile::Zone::PipelineLookup};
        return pipeline_cache.CurrentGraphicsPipeline();
    }()};
    prov_draw_pipeline = pipeline;
    // EDEN_NX2_RELAX_DEPTH_VSHASH=<vs hash>:<always|lequal|gequal>: draws of that vertex shader
    // with an EQUAL depth test use the given compare op instead (diagnostic; pipeline variant).
    using CmpOp = Tegra::Engines::Maxwell3D::Regs::ComparisonOp;
    const auto parse_op = [](std::string_view op, CmpOp fallback) {
        return op == "lequal"   ? CmpOp::LessEqual_GL
               : op == "gequal" ? CmpOp::GreaterEqual_GL
               : op == "always" ? CmpOp::Always_GL
                                : fallback;
    };
    static const std::pair<u64, CmpOp> relax = [&] {
        const char* value = std::getenv("EDEN_NX2_RELAX_DEPTH_VSHASH");
        if (!value) return std::pair<u64, CmpOp>{0, CmpOp::Always_GL};
        char* end = nullptr;
        const u64 hash = std::strtoull(value, &end, 16);
        const std::string_view op = (end && *end == ':') ? std::string_view{end + 1} : "always";
        return std::pair<u64, CmpOp>{hash, parse_op(op, CmpOp::Always_GL)};
    }();
    // EDEN_NX2_RELAX_DEPTH_FILE=<path>: while that file exists (checked every 1024 draws), every
    // draw with an EQUAL depth test uses EDEN_NX2_RELAX_DEPTH_OP (lequal, the default, gequal or
    // always) instead, whatever its shaders (diagnostic for depth pre-pass + EQUAL colour passes).
    static const char* const relax_file{std::getenv("EDEN_NX2_RELAX_DEPTH_FILE")};
    static const CmpOp relax_file_op = [&] {
        const char* value = std::getenv("EDEN_NX2_RELAX_DEPTH_OP");
        return parse_op(value ? value : "", CmpOp::LessEqual_GL);
    }();
    static bool relax_all{};
    static u32 relax_check{};
    if (relax_file && (relax_check++ % 1024) == 0) {
        relax_all = std::filesystem::exists(relax_file);
    }
    std::optional<CmpOp> restore_depth_func;
    SCOPE_EXIT {
        if (restore_depth_func) {
            maxwell3d->regs.depth_test_func = *restore_depth_func;
            maxwell3d->dirty.flags[Dirty::DepthCompareOp] = true;
        }
    };
    const bool depth_equal{maxwell3d->regs.depth_test_func == CmpOp::Equal_GL ||
                           maxwell3d->regs.depth_test_func == CmpOp::Equal_D3D};
    const bool relax_hash{pipeline && relax.first != 0 &&
                          pipeline->CacheKey().unique_hashes[1] == relax.first};
    if (pipeline && depth_equal && (relax_all || relax_hash)) {
        restore_depth_func = maxwell3d->regs.depth_test_func;
        maxwell3d->regs.depth_test_func = relax_all ? relax_file_op : relax.second;
        // Pipelines without dynamic depth compare take it from the key, the others from the
        // dynamic state, which must be recorded again both now and after the restore.
        maxwell3d->dirty.flags[Dirty::DepthCompareOp] = true;
        pipeline = pipeline_cache.CurrentGraphicsPipeline();
    }
    // EDEN_NX2_PROXY_FILE=<path>: while that file exists (checked every 1024 draws), draws of the
    // vertex shaders in EDEN_NX2_PROXY_VSHASH (comma list, default the MKW occlusion box proxy
    // 7c3f66e9c21a41ae) use EDEN_NX2_PROXY_OP: always (default) or never as depth compare,
    // whatever it was, or skip (not drawn). Diagnostic for game-side occlusion culling.
    static const char* const proxy_file{std::getenv("EDEN_NX2_PROXY_FILE")};
    if (proxy_file && pipeline) {
        static const std::vector<u64> proxy_hashes = [] {
            std::vector<u64> list;
            const char* value = std::getenv("EDEN_NX2_PROXY_VSHASH");
            if (!value) value = "7c3f66e9c21a41ae";
            for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                list.push_back(std::strtoull(value, &end, 16));
                if (end == value) break;
            }
            return list;
        }();
        static const std::string_view proxy_op = [] {
            const char* value = std::getenv("EDEN_NX2_PROXY_OP");
            return std::string_view{value ? value : "always"};
        }();
        static bool proxy_on{};
        static u32 proxy_check{};
        if ((proxy_check++ % 1024) == 0) {
            std::error_code ec;
            proxy_on = std::filesystem::exists(proxy_file, ec);
        }
        if (proxy_on && std::find(proxy_hashes.begin(), proxy_hashes.end(),
                                  pipeline->CacheKey().unique_hashes[1]) != proxy_hashes.end()) {
            if (proxy_op == "skip") {
                report_failure("proxy skip");
                // A deliberate skip, not a failure: native batches must not see one.
                submitted = true;
                return;
            }
            if (!restore_depth_func) {
                restore_depth_func = maxwell3d->regs.depth_test_func;
            }
            maxwell3d->regs.depth_test_func = proxy_op == "never" ? CmpOp::Never_GL : CmpOp::Always_GL;
            maxwell3d->dirty.flags[Dirty::DepthCompareOp] = true;
            pipeline = pipeline_cache.CurrentGraphicsPipeline();
        }
    }
    if (!pipeline) {
        report_failure("no pipeline");
        if (VideoCommon::g_prep_publish.load(std::memory_order_relaxed)) [[unlikely]] {
            VideoCommon::PrepGraphicsMissed(*maxwell3d, VideoCommon::PrepSigMiss::NoPipeline);
        }
        return;
    }
    prov_draw_pipeline = pipeline;
    // Task/mesh pipelines: the draw's vertex count is the number of task workgroups. Indirect
    // ones are checked first, so their count shows without VK_EXT_mesh_shader too.
    mesh_draw = pipeline->IsMeshPipeline();
    mesh_pipeline = mesh_draw ? pipeline : nullptr;
    if (mesh_draw && nx2_current_indirect != nullptr && !nx2_current_indirect->host_command) {
        // Would need vkCmdDrawMeshTasksIndirectEXT's layout.
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshSkippedIndirect);
        report_failure("indirect task/mesh draw");
        return;
    }
    // EDEN_NX2_NO_MESH=1: skip task/mesh draws as before they were supported (A/B comparisons).
    // EDEN_NX2_NO_MESH_FILE=<path>: skip them while that file exists (checked every 1024 draws),
    // to compare the same scene with and without them in one run.
    static const bool no_mesh_always{std::getenv("EDEN_NX2_NO_MESH") != nullptr};
    static const char* const no_mesh_file{std::getenv("EDEN_NX2_NO_MESH_FILE")};
    static bool no_mesh{no_mesh_always};
    static u32 no_mesh_check{};
    if (no_mesh_file && (no_mesh_check++ % 1024) == 0) {
        no_mesh = no_mesh_always || std::filesystem::exists(no_mesh_file);
    }
    if (mesh_draw && (no_mesh || !device.IsExtMeshShaderSupported())) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshSkippedNoExt);
        report_failure(no_mesh ? "EDEN_NX2_NO_MESH" : "no VK_EXT_mesh_shader");
        return;
    }
    if (!mesh_draw && nx2_current_indirect == nullptr) {
        // A direct draw's count can come from memory a skipped (rejected) compute program should
        // have written. Past 16M vertices or indices it is garbage: building the quad index
        // buffer for one threw out of the GPU thread and ended the process (upstream: Hyrule
        // Warriors: Age of Imprisonment entering a new area), and indexed ones read far out of
        // bounds. Only the count: a large first is a legit offset into a shared buffer. A mesh
        // draw's count is its task group count.
        const auto& state = maxwell3d->draw_manager.draw_state;
        const u32 count = is_indexed ? state.index_buffer.count : state.vertex_buffer.count;
        if (count > (1U << 24)) {
            report_failure("vertex/index count past 16M");
            return;
        }
    }
    // Metal provokes from the first vertex only. Drivers without provoking-vertex-last take the
    // wrong vertex, so indexed triangle draws whose indices the CPU holds are rotated so every
    // triangle starts at its last vertex and drawn first-vertex. Our KosmicKrisp reads flat
    // inputs per vertex on Apple10 and handles lists and points natively; only strips (Metal
    // reorders odd triangles) still unroll there, so it rotates strips only. Indirect and
    // GPU-written ones keep the driver.
    using ProvokingVertex = Tegra::Engines::Maxwell3D::Regs::ProvokingVertex;
    using Topology = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    auto& flat_regs = maxwell3d->regs;
    auto& flat_draw = maxwell3d->draw_manager.draw_state;
    const Topology guest_topology = flat_draw.topology;
    const u32 guest_restart = flat_regs.primitive_restart.enabled;
    std::optional<std::span<const u8>> flat_indices;
    bool flat_first = false;
    const auto restore_flat = [&] {
        flat_regs.provoking_vertex = ProvokingVertex::Last;
        flat_draw.topology = guest_topology;
        flat_regs.primitive_restart.enabled = guest_restart;
        maxwell3d->dirty.flags[Dirty::PrimitiveRestartEnable] = true;
    };
    SCOPE_EXIT {
        if (flat_first) {
            restore_flat();
        }
        flat_rotated_count.reset();
    };
    const auto& flat_hashes = pipeline->CacheKey().unique_hashes;
    if (!mesh_draw && flat_regs.provoking_vertex == ProvokingVertex::Last &&
        pipeline->FragmentReadsFlatInputs() &&
        (device.IsKosmicKrisp() || !device.SupportsProvokingVertexLastMode()) &&
        flat_regs.transform_feedback_enabled == 0 && flat_hashes[2] == 0 && flat_hashes[3] == 0 &&
        flat_hashes[4] == 0) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ProvokingLastDraws);
        const auto& ib = flat_draw.index_buffer;
        const bool rotate_lists = !device.IsKosmicKrisp();
        if (((rotate_lists && guest_topology == Topology::Triangles) ||
             guest_topology == Topology::TriangleStrip) &&
            is_indexed && nx2_current_indirect == nullptr &&
            flat_draw.inline_index_draw_indexes.empty() && ib.count >= 3) {
            const size_t size = size_t{ib.count} * ib.FormatSizeInBytes();
            const GPUVAddr address = ib.IndexStart();
            const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(address);
            std::scoped_lock buffer_lock{buffer_cache.mutex};
            // Indices a direct GPU write may still change are not read (that would wait for it).
            const u8* const data =
                device_addr && !buffer_cache.IsDirectWritePending(*device_addr, size)
                    ? gpu_memory->GetSpan(address, size)
                    : nullptr;
            if (data && device_addr && !buffer_cache.IsRegionGpuModified(*device_addr, size) &&
                !buffer_cache.R1OwesInline(*device_addr, size)) {
                flat_indices = std::span<const u8>{data, size};
                flat_first = true;
            }
        }
        if (flat_first) {
            flat_regs.provoking_vertex = ProvokingVertex::First;
            // The rotated indices are a restart-free list.
            flat_draw.topology = Topology::Triangles;
            flat_regs.primitive_restart.enabled = 0;
            maxwell3d->dirty.flags[Dirty::PrimitiveRestartEnable] = true;
            if (GraphicsPipeline* const first_pipeline = pipeline_cache.CurrentGraphicsPipeline()) {
                pipeline = first_pipeline;
            } else {
                // Not built yet: draw last-vertex through the driver meanwhile.
                restore_flat();
                flat_first = false;
                flat_indices.reset();
            }
        }
    }
    {
        // EDEN_NX2_SKIP_VSHASH=<hex>[,<hex>...]: drop draws whose vertex shader has that hash
        // (stable across runs, unlike guest addresses). Debug aid for finding a draw.
        static const std::vector<u64> skip_hashes = [] {
            std::vector<u64> list;
            if (const char* value = std::getenv("EDEN_NX2_SKIP_VSHASH")) {
                for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                    list.push_back(std::strtoull(value, &end, 16));
                    if (end == value) break;
                }
            }
            return list;
        }();
        const auto& hashes = pipeline->CacheKey().unique_hashes;
        if (Nx2DrawTraceActive()) {
            const auto& r = maxwell3d->regs;
            LOG_INFO(HW_GPU, "DT p={} H idx={} vh={:016x} ph={:016x} rt={:#x}",
                     Core::g_nx2_present_count.load(), is_indexed, hashes[1], hashes[5], r.rt[0].Address());
        }
        if (!skip_hashes.empty() &&
            std::find(skip_hashes.begin(), skip_hashes.end(), hashes[1]) != skip_hashes.end()) {
            prov_draw_why = "EDEN_NX2_SKIP_VSHASH";
            return;
        }
    }
    // Pair ledger: a draw of an object whose other pass was dropped takes the decision below
    // although its pipeline is built. (prov_draw_instances: Draw's instance count; an indirect
    // draw never pairs.) An unconditional call that cannot throw: this function keeps the
    // control flow its PGO profile matches (pgochk).
    ProbePairDrop(*pipeline, *maxwell3d, is_indexed, prov_draw_instances, nx2_current_indirect);
    if (!pipeline->IsBuilt() && maxwell3d->GetNativeMacroEngine().native_turing &&
        (SkipsUnbuiltDraws() || pipeline->HasBuildLog())) {
        // Async shader building (lossy), decided on the final pipeline (after the first-vertex
        // variant choice) before the draw changes any cache state, on the targets
        // UpdateRenderTargets will bind (TextureCache::TargetDrawnRejects). With it off only the
        // pipeline log notes whether the draw could have been dropped.
        u32 written = 0;
        // A counted draw under a GPU predicate (in place or hoisted) waits: the predicate may
        // resolve to "not drawn", and the phantom sample a skip adds would then count a draw
        // that never ran (a predicate set before the guest's reset can outlive it). Skip level
        // 2 accepts that.
        // (CountedDrawWaitsForPredicate: false at skip level 2. Skip level and build admission
        // come in through calls that stand where calls stood or add no branch; nothing else may
        // change here without a check that this function's control flow is still the one its
        // PGO profile matches: an added by-reference local or call argument was enough to lose
        // it.)
        const bool counted_predicated = maxwell3d->regs.zpass_pixel_count_enable != 0 &&
                                        query_cache_runtime.CountedDrawWaitsForPredicate();
        const bool skippable =
            !counted_predicated &&
            CanSkipUnbuiltNativeDraw(maxwell3d->regs, *pipeline, texture_cache,
                                     nx2_current_indirect != nullptr,
                                     maxwell3d->dirty.flags[VideoCommon::Dirty::RenderTargets],
                                     zpass_reported_since_reset, written) &&
            !pipeline->IsBuilt();
        pipeline->NoteUnbuiltDraw(skippable, SkipsUnbuiltDraws() && skippable,
                                  Core::g_nx2_present_count.load(std::memory_order_relaxed));
        if (skippable && SkipsUnbuiltDraws()) {
            // A deliberate skip, not a failure (as the proxy skip): native batches must not
            // see one.
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::UnbuiltDrawsSkipped);
            texture_cache.NoteSkipped(written);
            if (maxwell3d->regs.zpass_pixel_count_enable != 0) {
                // The game may count this draw's samples, and has not reported the count since
                // its reset: the epoch carries one sample in its place, so a report over it reads
                // visible, never 0 for it (an occlusion test on it would cull). Skip level 2
                // also drops draws between two reports: each adds a sample, so the difference
                // of the reports around it is not 0 either.
                query_cache.CounterAddPhantom(VideoCommon::QueryType::ZPassPixelCount64, 1,
                                              AsyncSkipLevel() >= 2);
            }
            NoteDroppedUnbuiltDraw(*pipeline);
            report_failure("pipeline compiling (async shader building)");
            // As a dropped draw's: the front's footprint for its programs is settled.
            PublishPrepSignature(is_indexed);
            submitted = true;
            return;
        }
    }
    CohBeforeOp(pipeline, 0); // EDEN_NX2_COH_CENSUS
    std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
    // Donkey Kong Bananza's terrain: a GPU program run over points resets each rock/dirt piece's
    // 5-word indirect draw record ({triangles 0, copies 1, 0, 0, 0}) through the pointers in a list
    // (c0[0x110]). Stores through addresses loaded from memory can't be mapped onto a storage
    // buffer, so the recompiler loses them and every record keeps 0 copies -- and a draw of 0
    // copies draws nothing. Do that program's stores here instead.
    if (!is_indexed && maxwell3d->GetNativeMacroEngine().native_turing) {
        if (IndirectResetProgram(*maxwell3d, *gpu_memory)) {
            if (nx2_reset_words_unread) {
                report_failure("native array draw: reset program words unread");
                // As a dropped draw's: the front's footprint for its programs is settled.
                PublishPrepSignature(is_indexed);
                return;
            }
            VideoCommon::Nx2Inline::SourceScope inline_source{VideoCommon::Nx2Inline::Source::Reset};
            const auto& reset_draw = maxwell3d->draw_manager.draw_state;
            const auto& cbuf0 = maxwell3d->state.shader_stages[0].const_buffers[0];
            const GPUVAddr list = gpu_memory->Read<u64>(cbuf0.address + 0x110);
            const u32 count = (std::min)(reset_draw.vertex_buffer.count, 1u << 20);
            const GPUVAddr list_begin = list + u64{reset_draw.vertex_buffer.first} * sizeof(u64);
            const size_t list_bytes = size_t{count} * sizeof(u64);
            if (count != 0 && gpu_memory->IsFullyMappedRange(list_begin, list_bytes)) {
                if (gpu_memory->IsMemoryDirty(list_begin, list_bytes,
                                              VideoCommon::CacheType::BufferCache)) {
                    gpu_memory->FlushRegion(list_begin, list_bytes,
                                            VideoCommon::CacheType::BufferCache);
                }
                std::vector<u64> pointers(count);
                gpu_memory->ReadBlockUnsafe(list_begin, pointers.data(), list_bytes);
                static constexpr std::array<u32, 5> record{0, 1, 0, 0, 0};
                const std::span<const u8> bytes{reinterpret_cast<const u8*>(record.data()),
                                                sizeof(record)};
                u32 written = 0;
                // Records next to each other in memory (pointers going up by one record) are
                // checked and written as one range instead of one by one, when that range maps
                // onto one run of device memory (the inline write needs that).
                static std::vector<u8> run_bytes;
                for (size_t i = 0; i < pointers.size();) {
                    const u64 pointer = pointers[i];
                    size_t run = 1;
                    while (pointer != 0 && i + run < pointers.size() &&
                           pointers[i + run] == pointer + run * sizeof(record)) {
                        ++run;
                    }
                    if (run > 1 && gpu_memory->IsContinuousRange(pointer, run * sizeof(record))) {
                        if (run_bytes.size() < run * sizeof(record)) {
                            run_bytes.resize(run * sizeof(record));
                            for (size_t offset = 0; offset < run_bytes.size();
                                 offset += sizeof(record)) {
                                std::memcpy(run_bytes.data() + offset, record.data(),
                                            sizeof(record));
                            }
                        }
                        AccelerateInlineToMemory(pointer, run * sizeof(record),
                                                 std::span<const u8>{run_bytes.data(),
                                                                     run * sizeof(record)});
                        written += static_cast<u32>(run);
                        i += run;
                        continue;
                    }
                    for (const size_t end = i + run; i < end; ++i) {
                        if (pointers[i] == 0 ||
                            !gpu_memory->IsFullyMappedRange(pointers[i], sizeof(record))) {
                            continue;
                        }
                        AccelerateInlineToMemory(pointers[i], sizeof(record), bytes);
                        ++written;
                    }
                }
                static u32 reset_logs{};
                if (reset_logs < 5) {
                    ++reset_logs;
                    LOG_INFO(HW_GPU, "Indirect draw reset: list {:#x}, {} records ({} written)",
                             list_begin, count, written);
                }
            }
            prov_draw_type = "emulated";
            prov_draw_why = "indirect record reset program";
            // Draw prep: its stores are not a storage buffer's (for every draw of the address:
            // IndirectResetProgram keeps its answer, whatever the code becomes). No program deps
            // (never stale): sound only while its reset_programs memo is never dropped or
            // invalidated (a draw of the address takes this path whatever is written there).
            VideoCommon::PrepPublishGraphics(*maxwell3d, {}, true, 0, 0, {}, 0);
            submitted = true;
            return;
        }
    }
    prov_draw_pipeline = pipeline;
    // update engine as channel may be different.
    pipeline->SetEngine(maxwell3d, gpu_memory);
    if (VideoCommon::g_prep_publish.load(std::memory_order_relaxed)) [[unlikely]] {
        u64 mapping_gen{};
        const auto deps{pipeline_cache.PrepStageDeps(mapping_gen)};
        // The pipeline's own infos: never freed or changed (the cache keeps its pipelines).
        VideoCommon::PrepPublishGraphics(*maxwell3d, pipeline->StageInfos(), false,
                                         pipeline->ConfiguredStages(),
                                         GraphicsPipeline::ReplacedStages(), deps, mapping_gen,
                                         true);
        if (pipeline_cache.StagesStoreFree() &&
            std::ranges::any_of(pipeline->StageInfos(), InfoWritesMemory)) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepNostoreContradict);
        }
    }
    // EDEN_NX2_TRACE_VSHASH=<hex>[,...]: log buffer bindings of those draws while the draw trace runs.
    static const std::vector<u64> trace_hashes = [] {
        std::vector<u64> list;
        if (const char* value = std::getenv("EDEN_NX2_TRACE_VSHASH")) {
            for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                list.push_back(std::strtoull(value, &end, 16));
                if (end == value) break;
            }
        }
        return list;
    }();
    const bool trace_this = !trace_hashes.empty() && Nx2DrawTraceActive() &&
                            std::find(trace_hashes.begin(), trace_hashes.end(),
                                      pipeline->CacheKey().unique_hashes[1]) != trace_hashes.end();
    Core::g_nx2_trace_draw.store(trace_this, std::memory_order_relaxed);
    if (trace_this && nx2_current_indirect != nullptr) {
        const u64 va = nx2_current_indirect->indirect_start_address;
        bool known = false;
        for (size_t i = 0; i < Core::g_nx2_watch_va.size(); ++i) {
            if (Core::g_nx2_watch_va[i].load() == va) { known = true; break; }
        }
        for (size_t i = 0; !known && i < Core::g_nx2_watch_va.size(); ++i) {
            if (Core::g_nx2_watch_va[i].load() == 0) {
                Core::g_nx2_watch_va_size[i].store(20);
                Core::g_nx2_watch_va[i].store(va);
                LOG_INFO(HW_GPU, "DT p={} ARGS watch slot={} va={:#x}", Core::g_nx2_present_count.load(), i, va);
                break;
            }
        }
    }
    SCOPE_EXIT {
        Core::g_nx2_trace_draw.store(false, std::memory_order_relaxed);
    };
    // Shader or transform feedback writes outside the attachments may change parameters a
    // pending native indirect snapshot must hold as captured: record the snapshots first.
    const bool shader_writes_memory = !pipeline->WritesOnlyAttachments();
    const bool writes_memory =
        shader_writes_memory || maxwell3d->regs.transform_feedback_enabled != 0;
    if (writes_memory && !pending_native_captures.empty()) {
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
    }
    if (writes_memory) {
        scheduler.BumpPassWindow();
    }
    // List restart proof (perf-v031 P1). KosmicKrisp unrolls every list draw with restart on in a
    // compute encoder that ends the render pass, whatever its indices. An indexed direct list draw
    // whose CPU-current indices (read as the flat path above reads them, under the buffer cache
    // lock taken above) hold no index-type maximum, the host's restart index, draws the same with
    // restart off; restart is dynamic state under EDS2, outside the pipeline key. Unprovable
    // draws keep it. EDEN_NX2_LIST_RESTART_PROOF=1|0|alt:<presents> (default 1); alt:N proves in
    // the blocks of N presents where present / N is even and leaves the others exact.
    struct ListRestartProof {
        bool on;
        u64 alt;
    };
    static const ListRestartProof lr_switch = [] {
        const char* const value = std::getenv("EDEN_NX2_LIST_RESTART_PROOF");
        ListRestartProof parsed{value == nullptr || value[0] != '0', 0};
        if (value != nullptr && std::string_view{value}.starts_with("alt:")) {
            parsed.alt = std::strtoull(value + 4, nullptr, 10);
            parsed.on = parsed.alt != 0;
        }
        LOG_INFO(HW_GPU, "EDEN_NX2_LIST_RESTART_PROOF: {} (alt {})", parsed.on ? "on" : "off",
                 parsed.alt);
        return parsed;
    }();
    std::optional<u32> lr_restore;
    SCOPE_EXIT {
        if (lr_restore) {
            flat_regs.primitive_restart.enabled = *lr_restore;
            maxwell3d->dirty.flags[Dirty::PrimitiveRestartEnable] = true;
        }
    };
    if (lr_switch.on && !flat_first && is_indexed && !mesh_draw && guest_restart != 0 &&
        (guest_topology == Topology::Points || guest_topology == Topology::Lines ||
         guest_topology == Topology::Triangles) &&
        device.IsKosmicKrisp() && device.IsExtExtendedDynamicState2Supported() &&
        device.IsTopologyListPrimitiveRestartSupported()) {
        using VideoCommon::Nx2Perf::Counter;
        if (lr_switch.alt != 0 &&
            (Core::g_nx2_present_count.load(std::memory_order_relaxed) / lr_switch.alt) % 2 != 0) {
            VideoCommon::Nx2Perf::Add(Counter::LrExact);
        } else {
            VideoCommon::Nx2Perf::Add(Counter::LrDraws);
            // The proof's whole time: gate lookups and scan.
            const VideoCommon::Nx2Perf::ScopedNs proof_ns{Counter::LrScanNs,
                                                          VideoCommon::Nx2Perf::enabled};
            const auto& ib = flat_draw.index_buffer;
            const size_t size = size_t{ib.count} * ib.FormatSizeInBytes();
            const GPUVAddr address = ib.IndexStart();
            // The host binding as BufferCache::UpdateIndexBuffer cuts it at the index limit: the
            // GPU reads no guest bytes past it, so a cut binding is not proven by them.
            const u32 draw_size = (ib.count + ib.first) * u32(ib.FormatSizeInBytes());
            const bool binding_cut =
                static_cast<u32>(ib.EndAddress() - ib.StartAddress()) < draw_size;
            // No indices (size 0) hold no marker.
            Counter verdict = Counter::LrClean;
            if (nx2_current_indirect != nullptr) {
                verdict = Counter::LrUnprovIndirect;
            } else if (!flat_draw.inline_index_draw_indexes.empty()) {
                verdict = Counter::LrUnprovInline;
            } else if (size != 0 && binding_cut) {
                verdict = Counter::LrUnprovShort;
            } else if (size != 0) {
                // P1b (perf-v031): the bytes every index bind path reads, the device range from
                // the buffer's start as BufferCache::UpdateIndexBuffer binds it, not the GPU-VA
                // view of the indices (which may map onto several device ranges).
                const std::optional<DAddr> base = gpu_memory->GpuToCpuAddress(ib.StartAddress());
                const DAddr device_addr =
                    base ? *base + DAddr{ib.first} * ib.FormatSizeInBytes() : DAddr{};
                if (!base) {
                    verdict = Counter::LrUnprovNoSpan;
                    VideoCommon::Nx2Perf::Add(Counter::LrNospanUnmapped);
                } else if (buffer_cache.IsDirectWritePending(device_addr, size)) {
                    // As the flat path: not read while a direct GPU write may still change them.
                    verdict = Counter::LrUnprovDirectPending;
                } else if (buffer_cache.IsRegionGpuModified(device_addr, size)) {
                    verdict = Counter::LrUnprovGpuModified;
                } else if (buffer_cache.R1OwesInline(device_addr, size)) {
                    verdict = Counter::LrUnprovR1;
                } else if (device_addr % ib.FormatSizeInBytes() != 0) {
                    // Page pieces would split an index.
                    verdict = Counter::LrUnprovNoSpan;
                    VideoCommon::Nx2Perf::Add(Counter::LrNospanMisaligned);
                } else {
                    if (VideoCommon::Nx2Perf::enabled && !gpu_memory->IsContinuousRange(address, size)) {
                        VideoCommon::Nx2Perf::Add(Counter::LrNospanGpuSplit); // informational
                    }
                    buffer_cache.R1NoteBypass(device_addr, size); // EDEN_NX2_COH_R1: reads RAM
                    VideoCommon::Nx2Perf::Add(Counter::LrScanBytes, size);
                    if (const u8* const data = device_memory.GetSpan(device_addr, size)) {
                        if (HasListRestartMarker(std::span<const u8>{data, size}, ib.format)) {
                            verdict = Counter::LrMarker;
                        }
                    } else {
                        // Host backing not contiguous: device page by page (4 KiB, a multiple of
                        // every index size, so pieces of an aligned range split between indices).
                        VideoCommon::Nx2Perf::Add(Counter::LrNospanHostSplit);
                        constexpr DAddr page = DAddr{1} << 12;
                        const DAddr end = device_addr + size;
                        for (DAddr at = device_addr; at < end;) {
                            const size_t len = static_cast<size_t>(
                                (std::min)(end, (at & ~(page - 1)) + page) - at);
                            const u8* const piece = device_memory.GetPointer<u8>(at);
                            VideoCommon::Nx2Perf::Add(Counter::LrSplitPieces);
                            if (piece == nullptr) {
                                verdict = Counter::LrUnprovNoSpan;
                                VideoCommon::Nx2Perf::Add(Counter::LrNospanUnmapped);
                                break;
                            }
                            if (HasListRestartMarker(std::span<const u8>{piece, len}, ib.format)) {
                                verdict = Counter::LrMarker;
                                break;
                            }
                            at += len;
                        }
                        if (verdict == Counter::LrClean) {
                            VideoCommon::Nx2Perf::Add(Counter::LrSplitClean);
                        }
                    }
                }
            }
            VideoCommon::Nx2Perf::Add(verdict);
            if (verdict == Counter::LrClean) {
                lr_restore = guest_restart;
                flat_regs.primitive_restart.enabled = 0;
                maxwell3d->dirty.flags[Dirty::PrimitiveRestartEnable] = true;
            }
        }
    }
    buffer_cache.SetSkipIndexBinding(flat_indices.has_value());
    if (VideoCommon::PageCensus::On()) [[unlikely]] {
        VideoCommon::PageCensus::SetGraphicsShaders(pipeline->CacheKey().unique_hashes);
    }
    // Configure opens the record window (buffer uses and writes noted before the draw is
    // recorded); closed right after the draw is, or on any way out.
    const u32 record_window_depth = scheduler.RecordWindowDepth();
    SCOPE_EXIT {
        scheduler.CloseRecordWindowsTo(record_window_depth);
    };
    const bool configured = [&] {
        Profile::Scope scope{Profile::Zone::Configure};
        return pipeline->Configure(is_indexed);
    }();
    buffer_cache.SetSkipIndexBinding(false);
    if (!configured) {
        // Configure fails a pipeline whose build is known to have failed (on the failure path
        // only: healthy draws pay nothing for this).
        if (pipeline->BuildFailed()) {
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::PipelineFailedDraws, pipeline->CacheKey().Hash(),
                [&] { return fmt::format("{:016x}", pipeline->CacheKey().Hash()); },
                [] { return std::string{"graphics pipeline build failed; draw skipped"}; });
            report_failure("pipeline build failed");
        } else {
            report_failure("configure failed");
        }
        return;
    }
    // The draw commands check the command-side build result only after a configure that waited.
    draw_guard = pipeline->ConfigureWaitedForBuild() ? &scheduler : nullptr;
    draw_pipeline = pipeline;
    draw_emitted = false;
    coh_draw_possible = true; // EDEN_NX2_COH: until a CPU-known count says otherwise
    if (flat_indices) {
        flat_rotated_count = buffer_cache_runtime.BindFlatRotatedIndexBuffer(
            flat_draw.index_buffer.format, guest_topology == Topology::TriangleStrip,
            guest_restart != 0, *flat_indices);
    }

    {
        Profile::Scope scope{Profile::Zone::DynamicState};
        UpdateDynamicStates();
    }

    // A hoisted predicate idle: a plain draw takes it as its instance count (not begun).
    hoist_args = hoist_args_candidate && !mesh_draw &&
                 query_cache_runtime.HoistedPredicateIdle();
    if (!hoist_args) {
        query_cache.NotifySegment(true);
    }
    HandleTransformFeedback();
    UpdateOcclusionCounter();
    {
        Profile::Scope scope{Profile::Zone::DrawRecord};
        if (prov && restore_depth_func) {
            prov_draw_depth_override = static_cast<u32>(maxwell3d->regs.depth_test_func);
        }
        if (texture_cache.GetFramebuffer()->NumImages() == 0) {
            scheduler.CheckNoattDraw();
        }
        draw_func();
        CommitDrawWrites();
        if (buffer_cache.HasWriteBacks()) [[unlikely]] {
            // D3.3 S5: shadow writers' written bytes into guest memory, in this record window (a
            // render pass break: the draw's pass flags first, so its pass-end barriers run).
            const auto& regs = maxwell3d->regs;
            scheduler.MarkRenderPassWritten(regs.depth_write_enabled != 0 ||
                                            regs.stencil_enable != 0);
            if (shader_writes_memory) {
                scheduler.MarkRenderPassMemoryWritten();
            }
            buffer_cache.FlushWriteBacks(true);
        }
        scheduler.CloseRecordWindowsTo(record_window_depth);
        prov_draw_recorded = true;
    }
    {
        const auto& regs = maxwell3d->regs;
        scheduler.MarkRenderPassWritten(regs.depth_write_enabled != 0 || regs.stencil_enable != 0);
    }
    if (writes_memory) {
        // A later native indirect draw may read what this draw wrote.
        scheduler.RequestIndirectReadBarrier();
        // Its pass window bump came before the pass it is recorded in may have begun.
        scheduler.ClosePassSlotWindow();
    }
    if (shader_writes_memory) {
        scheduler.MarkRenderPassMemoryWritten();
    }
    submitted = true;
    // An early submit the draw's writes asked for (BufferCache::NoteGpuMark): only now, after
    // the state the submit's EndRenderPass consumes (memory written by the pass: its shader-write
    // barrier) is noted for this draw.
    scheduler.SubmitIfRequested();
    static u32 native_capture_count{};
    if (maxwell3d->GetNativeMacroEngine().native_turing &&
        native_capture_count < 16 && [] {
            static const bool capture = std::getenv("EDEN_NATIVE_DRAW_CAPTURE") != nullptr;
            return capture;
        }()) {
        const u32 capture = native_capture_count++;
        const auto prefix = fmt::format("native-draw-{}", capture);
        const auto dump = [&](const std::string& name, GPUVAddr address, size_t size) {
            if (!size || !gpu_memory->IsFullyMappedRange(address, size)) return;
            std::vector<u8> bytes(size);
            gpu_memory->ReadBlockUnsafe(address, bytes.data(), bytes.size());
            std::ofstream file(prefix + name + ".bin", std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            LOG_INFO(HW_GPU, "Native draw capture {}{}: address={:#x}, bytes={}, nonzero={}",
                     capture, name, address, size,
                     std::count_if(bytes.begin(), bytes.end(), [](u8 byte) { return byte != 0; }));
        };
        const auto& regs = maxwell3d->regs;
        const auto& rt = regs.rt[0];
        const size_t size = static_cast<size_t>(rt.array_pitch) * 4;
        if (size && size <= 16 * 1024 * 1024) {
            if (const auto address = gpu_memory->GpuToCpuAddress(rt.Address(), size)) {
                LOG_INFO(HW_GPU, "Native draw {} render target physical address={:#x}", capture, *address);
                texture_cache.DownloadMemory(*address, size);
                dump("-rt0", rt.Address(), size);
            }
        }
        std::ofstream registers(prefix + "-registers.bin", std::ios::binary);
        registers.write(reinterpret_cast<const char*>(&regs), sizeof(regs));
        for (size_t stream = 0; stream < 4; ++stream) {
            if (regs.vertex_streams[stream].IsEnabled())
                dump(fmt::format("-vertex-{}", stream), regs.vertex_streams[stream].Address(), 128);
        }
        for (size_t stage : {0U, 4U}) {
            for (size_t bank : {2U, 3U}) {
                const auto& cb = maxwell3d->state.shader_stages[stage].const_buffers[bank];
                if (cb.enabled) dump(fmt::format("-cbuf-{}-{}", stage, bank), cb.address, std::min<size_t>(cb.size, 128));
            }
        }
    }
}


namespace {
// EDEN_NX2_WINDOW_TRACE: describe clears and draws into screen-sized colour targets (debug aid).
void TraceWindowTarget(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& memory,
                       const char* kind, u32 count) {
    static const bool trace = std::getenv("EDEN_NX2_WINDOW_TRACE") != nullptr;
    static u32 traced{};
    const auto& regs = maxwell3d.regs;
    static const u64 skip = [] {
        const char* value = std::getenv("EDEN_NX2_WINDOW_TRACE_SKIP");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
    }();
    static u64 seen_events{};
    static const u64 only_ps = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_PS");
        return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ULL;
    }();
    const u64 pixel_shader =
        (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
    if (!trace || regs.rt[0].width != 3840 || traced >= 400 || seen_events++ < skip ||
        (only_ps != 0 && pixel_shader != only_ps)) {
        return;
    }
    ++traced;
    const auto& vp = regs.viewport_transform[0];
    const auto& sc = regs.scissor_test[0];
    LOG_INFO(HW_GPU,
             "nx2 window {} rt0={:#x} count={} clear={:#x} color=({},{},{},{}) mask_common={} "
             "mask0={:#x} rt_count={} vp scale=({},{}) translate=({},{}) scissor en={} x={}..{} "
             "y={}..{} blend0={} vs={:#x} ps={:#x} rasterize={}",
             kind, regs.rt[0].Address(), count, regs.clear_surface.raw, regs.clear_color[0],
             regs.clear_color[1], regs.clear_color[2], regs.clear_color[3], regs.color_mask_common,
             regs.color_mask[0].raw, regs.rt_control.count.Value(), vp.scale_x, vp.scale_y,
             vp.translate_x, vp.translate_y, sc.enable, sc.min_x.Value(), sc.max_x.Value(),
             sc.min_y.Value(), sc.max_y.Value(), regs.blend.enable[0],
             (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1],
             (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1],
             regs.rasterize_enable);
    if (kind[0] != 'd') {
        return;
    }
    // Pixel-stage constant buffer 3: colour constants of the loading-screen passes.
    if (const auto& cb3 = maxwell3d.state.shader_stages[4].const_buffers[3]; cb3.enabled) {
        std::array<f32, 8> values{};
        memory.ReadBlockUnsafe(cb3.address, values.data(), sizeof(values));
        LOG_INFO(HW_GPU, "nx2 window ps c[3]@{:#x} size={}: {}", cb3.address, cb3.size,
                 fmt::join(values, " "));
    }
    static u32 texture_traces{};
    if (texture_traces++ > 200) {
        return;
    }
    // Texture used by the pixel shader's first bound TEX (handle in c[2][0x20]) and its TIC.
    const auto& cb = maxwell3d.state.shader_stages[4].const_buffers[2];
    const u32 handle = cb.enabled ? memory.Read<u32>(cb.address + 0x20) : 0;
    const u32 tic_index = handle & 0xfffff;
    const GPUVAddr tic_address = regs.tex_header.Address() + u64{tic_index} * 32;
    std::array<u32, 8> tic{};
    memory.ReadBlockUnsafe(tic_address, tic.data(), sizeof(tic));
    LOG_INFO(HW_GPU,
             "nx2 window texture: cb2={:#x} en={} handle={:#x} tic pool={:#x} limit={} "
             "sampler pool={:#x} tic[{}]={:08x}",
             cb.address, cb.enabled, handle, regs.tex_header.Address(), regs.tex_header.limit,
             regs.tex_sampler.Address(), tic_index, fmt::join(tic, " "));
    // First bytes of the texture's memory (block-linear, so just a sample).
    const GPUVAddr texture = (GPUVAddr{tic[2] & 0xffff} << 32) | tic[1];
    std::array<u32, 16> texels{};
    memory.ReadBlockUnsafe(texture, texels.data(), sizeof(texels));
    LOG_INFO(HW_GPU, "nx2 window texture {:#x} {}x{}: {:08x}", texture, (tic[4] & 0xffff) + 1,
             (tic[5] & 0xffff) + 1, fmt::join(texels, " "));
    // EDEN_NX2_TEXTURE_DUMP=<file>: save the first 4 MiB of the last traced texture's memory.
    if (const char* path = std::getenv("EDEN_NX2_TEXTURE_DUMP"); path != nullptr) {
        std::vector<u8> bytes(2048u * 10240u);
        memory.ReadBlockUnsafe(texture, bytes.data(), bytes.size());
        if (std::FILE* file = std::fopen(path, "wb")) {
            std::fwrite(bytes.data(), 1, bytes.size(), file);
            std::fclose(file);
        }
    }
}
} // Anonymous namespace


namespace {
// EDEN_NX2_DRAW_TRACE=<first present>:<last present>: log every draw in that present range
// (quads and indirect draws) with its instance parameters, to compare frames.
bool Nx2DrawTraceActive() {
    // EDEN_NX2_DRAW_TRACE=<file>: active while that file exists (checked once per present).
    static const char* const path = std::getenv("EDEN_NX2_DRAW_TRACE");
    if (path == nullptr) return false;
    static u64 checked_present = ~0ULL;
    static bool active = false;
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    if (present != checked_present) {
        checked_present = present;
        active = std::filesystem::exists(path);
        Core::g_nx2_trace_active.store(active, std::memory_order_relaxed);
        VideoCommon::Prov::OnPresent(present, active);
    }
    return active;
}

/// EDEN_NX2_UPCENSUS: the draw's range and enabled vertex strides (a call, so Draw keeps its
/// PGO profile).
[[gnu::noinline]] void CensusDraw(const Tegra::Engines::Maxwell3D& maxwell3d,
                                  bool is_indexed) noexcept {
    if (!Tegra::UpCensus::on) {
        return;
    }
    const auto& state = maxwell3d.draw_manager.draw_state;
    const auto& regs = maxwell3d.regs;
    std::array<u32, Maxwell::NumVertexArrays> strides;
    size_t count = 0;
    for (const auto& stream : regs.vertex_streams) {
        if (stream.enable != 0) {
            strides[count++] = stream.stride;
        }
    }
    Tegra::UpCensus::Draw(is_indexed ? state.index_buffer.first : state.vertex_buffer.first,
                          is_indexed ? state.index_buffer.count : state.vertex_buffer.count,
                          std::span<const u32>{strides.data(), count});
}
} // namespace

void RasterizerVulkan::Draw(bool is_indexed, u32 instance_count) {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Draw};
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Draws);
    CensusDraw(*maxwell3d, is_indexed);
    TraceWindowTarget(*maxwell3d, *gpu_memory, is_indexed ? "draw-indexed" : "draw",
                      is_indexed ? maxwell3d->draw_manager.draw_state.index_buffer.count
                                 : maxwell3d->draw_manager.draw_state.vertex_buffer.count);
    // EDEN_NX2_CB24_TRACE: for draws whose vertex shader reads bank 24, show the inline
    // constant buffer upload target (CB_ADDRESS) and its first words.
    if (static const bool trace = std::getenv("EDEN_NX2_CB24_TRACE") != nullptr; trace) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        static u32 logged{};
        if ((vs == 0x11471c9a00 || vs == 0x11471ca600 || vs == 0x11471cd300) && logged++ < 3) {
            std::array<u32, 24> words{};
            gpu_memory->ReadBlockUnsafe(regs.const_buffer.Address(), words.data(), sizeof(words));
            LOG_INFO(HW_GPU, "bank24 draw vs={:#x}: CB_ADDRESS {:#x} size {:#x} offset {:#x}: {:08x}", vs,
                     regs.const_buffer.Address(), regs.const_buffer.size, regs.const_buffer.offset,
                     fmt::join(words, " "));
            // Search every bound vertex-stage buffer for render-target-size values.
            const auto& stage = maxwell3d->state.shader_stages[0];
            for (u32 slot = 0; slot < Tegra::Engines::Maxwell3D::Regs::MaxConstBuffers; ++slot) {
                const auto& buffer = stage.const_buffers[slot];
                if (!buffer.enabled || buffer.size == 0) continue;
                std::vector<u32> data(std::min<u32>(buffer.size, 0x10000) / 4);
                gpu_memory->ReadBlockUnsafe(buffer.address, data.data(), data.size() * 4);
                for (size_t i = 0; i < data.size(); ++i) {
                    const u32 w = data[i];
                    if (w == 0x45200000 || w == 0x44b40000 || w == 0x39cccccd || w == 0x3a360b61 ||
                        w == 0x44a00000 || w == 0x44340000 || w == 2559 || w == 1439) {
                        LOG_INFO(HW_GPU, "  slot {} +{:#x} = {:#x}", slot, i * 4, w);
                    }
                }
            }
        }
    }
    // EDEN_NX2_TRACE_VS=<address>: describe the next few draws using that vertex shader like the
    // after-upscale trace does (render target, blend, fragment textures).
    static const u64 trace_vs = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_VS");
        return value ? std::strtoull(value, nullptr, 16) : 0ULL;
    }();
    if (trace_vs != 0) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        static u32 traced{};
        if (vs == trace_vs && traced++ % 200 == 0 && traced < 1000) {
            Tegra::Engines::g_nx2_trace_draws_after_upscale = 1;
        }
    }
    if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
        --Tegra::Engines::g_nx2_trace_draws_after_upscale;
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        LOG_INFO(HW_GPU, "after upscale: draw rt0 {:#x} {}x{} fmt {:#x} block {}/{}/{} pitch_linear {} depth {} array_pitch {:#x} ctrl {:#x} vs {:#x} ps {:#x}",
                 regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height,
                 static_cast<u32>(regs.rt[0].format), regs.rt[0].tile_mode.block_width.Value(),
                 regs.rt[0].tile_mode.block_height.Value(), regs.rt[0].tile_mode.block_depth.Value(),
                 regs.rt[0].tile_mode.is_pitch_linear.Value(), regs.rt[0].depth.Value(),
                 regs.rt[0].array_pitch, regs.rt_control.count.Value(), vs, ps);
        // Fragment-stage texture handles (bound buffer 2) and the images they name.
        const auto& handles = maxwell3d->state.shader_stages[4].const_buffers[2];
        if (handles.enabled) {
            for (u32 i = 0; i < 24; ++i) {
                const u32 handle = gpu_memory->Read<u32>(handles.address + i * 4);
                if (handle == 0 || handle == 0xffffffff) continue;
                Tegra::Texture::TICEntry tic{};
                gpu_memory->ReadBlockUnsafe(regs.tex_header.Address() + u64{handle & 0xfffff} * sizeof(tic),
                                            &tic, sizeof(tic));
                LOG_INFO(HW_GPU, "  fs handle[{}] = {:#x}: {:#x} {}x{} format {:#x}", i, handle,
                         tic.Address(), tic.Width(), tic.Height(), static_cast<u32>(tic.format.Value()));
            }
        }
        const auto& bt = regs.blend_per_target[0];
        LOG_INFO(HW_GPU, "  blend enable {} per-target {} global op {} src {:#x} dst {:#x} | rt0 op {} src {:#x} dst {:#x} alpha {:#x}/{:#x} mask {:#x}",
                 regs.blend.enable[0], regs.blend_per_target_enabled,
                 static_cast<u32>(regs.blend.color_op), static_cast<u32>(regs.blend.color_source),
                 static_cast<u32>(regs.blend.color_dest), static_cast<u32>(bt.color_op),
                 static_cast<u32>(bt.color_source), static_cast<u32>(bt.color_dest),
                 static_cast<u32>(bt.alpha_source), static_cast<u32>(bt.alpha_dest),
                 regs.color_mask[0].raw);
    }
    // EDEN_NX2_SKIP_VS=<address>[,<address>...]: drop draws using those vertex shaders (debug aid).
    static const std::vector<u64> skip_list = [] {
        std::vector<u64> list;
        if (const char* value = std::getenv("EDEN_NX2_SKIP_VS")) {
            for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                list.push_back(std::strtoull(value, &end, 16));
                if (end == value) break;
            }
        }
        return list;
    }();
    if (!skip_list.empty()) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        if (std::find(skip_list.begin(), skip_list.end(), vs) != skip_list.end()) {
            VideoCommon::Prov::Rec("drw", R"("t":"skip","req":"direct","why":"EDEN_NX2_SKIP_VS","vs":"{:x}")",
                                   vs);
            return;
        }
    }
    prov_draw_instances = instance_count;
    // EDEN_NX2_RT_TRACE: log the first draw to every distinct colour target (debug aid).
    if (static const bool trace = std::getenv("EDEN_NX2_RT_TRACE") != nullptr; trace) {
        static std::set<std::tuple<GPUVAddr, u32, u32, u64, u64>> seen;
        const auto& regs = maxwell3d->regs;
        const auto& rt = regs.rt[0];
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        const auto key = std::make_tuple(rt.Address(), rt.width, static_cast<u32>(rt.format), vs, ps);
        if (rt.width >= 640 && seen.size() < 600 && seen.insert(key).second) {
            LOG_INFO(HW_GPU, "nx2 draw target {:#x} {}x{} format={:#x} vs={:#x} ps={:#x} blend={} (pairs so far {})",
                     rt.Address(), rt.width, rt.height, static_cast<u32>(rt.format), vs, ps,
                     regs.blend.enable[0], seen.size());
        }
    }
    hoist_args_candidate = instance_count == 1;
    SCOPE_EXIT {
        hoist_args_candidate = false;
    };
    PrepareDraw(is_indexed, [this, is_indexed, instance_count] {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        const u32 num_instances{instance_count};
        DrawParams draw_params{MakeDrawParams(draw_state, num_instances, is_indexed)};
        using HcrUse = QueryCacheRuntime::HcrUse;
        if (VideoCommon::Nx2Perf::enabled) {
            query_cache_runtime.NoteHostConditionalUse(mesh_draw            ? HcrUse::Mesh
                                                       : num_instances == 1 ? HcrUse::Draw
                                                                            : HcrUse::Instanced);
        }
        if (mesh_draw) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshDraws);
            // Only the group count reaches the host draw: count what it drops.
            const u32 first{is_indexed ? draw_state.index_buffer.first
                                       : draw_state.vertex_buffer.first};
            if (first != 0) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshFirstNonzero);
            }
            if (num_instances > 1) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshInstancesGt1);
            }
            if (Nx2DrawTraceActive()) {
                const auto& hashes = mesh_pipeline->CacheKey().unique_hashes;
                const auto& r = maxwell3d->regs;
                const auto& vp = r.viewport_transform[0];
                const auto& sc = r.scissor_test[0];
                LOG_INFO(HW_GPU,
                         "DT p={} mesh groups={} first={} inst={} binst={} idx={} h1={:016x} "
                         "h2={:016x} h3={:016x} ph={:016x} rt={:#x} {}x{} fmt={:#x} rts={} "
                         "zt={:#x} ztest={} vp=({},{} {}x{}) sc={}({},{}-{},{})",
                         Core::g_nx2_present_count.load(), draw_params.num_vertices, first,
                         num_instances, draw_state.base_instance, is_indexed, hashes[1], hashes[2],
                         hashes[3], hashes[5], r.rt[0].Address(), r.rt[0].width, r.rt[0].height,
                         static_cast<u32>(r.rt[0].format), r.rt_control.count.Value(),
                         r.zeta.Address(), r.depth_test_enable, vp.translate_x - vp.scale_x,
                         vp.translate_y - vp.scale_y, 2.0f * vp.scale_x, 2.0f * vp.scale_y,
                         sc.enable, static_cast<u32>(sc.min_x), static_cast<u32>(sc.min_y),
                         static_cast<u32>(sc.max_x), static_cast<u32>(sc.max_y));
            }
            if (VideoCommon::Prov::On()) {
                prov_draw_host = fmt::format(R"({{"groups":{}}})", draw_params.num_vertices);
            }
            ProvMesh::OnDraw(mesh_pipeline->CacheKey().unique_hashes, draw_params.num_vertices);
            draw_emitted = draw_params.num_vertices != 0;
            coh_draw_possible = false; // EDEN_NX2_COH: a CPU-known count
            scheduler.Record([guard = draw_guard, groups = draw_params.num_vertices](
                                 vk::CommandBuffer cmdbuf) {
                if (SkipFailedDraw(guard)) {
                    return;
                }
                cmdbuf.DrawMeshTasksEXT(groups, 1, 1);
            });
            return;
        }
        if (flat_rotated_count) {
            if (*flat_rotated_count == 0) {
                prov_draw_type = "skip";
                prov_draw_why = "flat rotation left no triangles";
                coh_draw_possible = false; // EDEN_NX2_COH: a CPU-known zero, it writes nothing
                return;
            }
            draw_params.num_vertices = *flat_rotated_count;
            draw_params.first_index = 0;
        }
        if (VideoCommon::Prov::On()) {
            prov_draw_host = fmt::format(
                R"({{"idx":{},"n":{},"inst":{},"first":{},"bv":{},"bi":{}}})",
                draw_params.is_indexed ? 1 : 0, draw_params.num_vertices, draw_params.num_instances,
                draw_params.first_index, draw_params.base_vertex, draw_params.base_instance);
        }
        if (Nx2DrawTraceActive()) {
            const auto& regs = maxwell3d->regs;
            const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
            const auto& cb0 = maxwell3d->state.shader_stages[0].const_buffers[0];
            const u32 c644 = cb0.enabled && cb0.size > 0x648 ? gpu_memory->Read<u32>(cb0.address + 0x644) : ~0U;
            LOG_INFO(HW_GPU, "DT p={} direct vs={:#x} rt={:#x} n={} inst={} first={} bvtx={} binst={} c644={}",
                     Core::g_nx2_present_count.load(), vs, regs.rt[0].Address(), draw_params.num_vertices,
                     draw_params.num_instances, draw_params.first_index, draw_params.base_vertex,
                     draw_params.base_instance, c644);
        }

        if (hoist_args) {
            const auto args = query_cache_runtime.HoistedDrawArgs(
                draw_params.is_indexed, draw_params.num_vertices,
                draw_params.is_indexed ? draw_params.first_index : draw_params.base_vertex,
                draw_params.base_vertex, draw_params.base_instance);
            if (args) {
                scheduler.Record([guard = draw_guard, indexed = draw_params.is_indexed,
                                  buffer = args->first,
                                  offset = args->second](vk::CommandBuffer cmdbuf) {
                    if (SkipFailedDraw(guard)) {
                        return;
                    }
                    if (indexed) {
                        cmdbuf.DrawIndexedIndirect(buffer, offset, 1,
                                                   sizeof(VkDrawIndexedIndirectCommand));
                    } else {
                        cmdbuf.DrawIndirect(buffer, offset, 1, sizeof(VkDrawIndirectCommand));
                    }
                });
                return;
            }
            query_cache.NotifySegment(true); // no free slot: the predicate
        }
        // (Bitwise: no branch is added to PrepareDraw, which this is inlined into.)
        draw_emitted = (draw_params.num_vertices != 0) & (draw_params.num_instances != 0);
        coh_draw_possible = false;
        scheduler.Record([guard = draw_guard, draw_params](vk::CommandBuffer cmdbuf) {
            if (SkipFailedDraw(guard)) {
                return;
            }
            if (draw_params.is_indexed) {
                cmdbuf.DrawIndexed(draw_params.num_vertices, draw_params.num_instances,
                                   draw_params.first_index, draw_params.base_vertex,
                                   draw_params.base_instance);
            } else {
                cmdbuf.Draw(draw_params.num_vertices, draw_params.num_instances,
                            draw_params.base_vertex, draw_params.base_instance);
            }
        });

        // Log draw call
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            const std::string params = is_indexed ?
                fmt::format("vertices={}, instances={}, firstIndex={}, baseVertex={}, baseInstance={}",
                    draw_params.num_vertices, draw_params.num_instances,
                    draw_params.first_index, draw_params.base_vertex, draw_params.base_instance) :
                fmt::format("vertices={}, instances={}, firstVertex={}, firstInstance={}",
                    draw_params.num_vertices, draw_params.num_instances,
                    draw_params.base_vertex, draw_params.base_instance);
            GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                is_indexed ? "vkCmdDrawIndexed" : "vkCmdDraw", params, VK_SUCCESS);
        }
    });
}

void RasterizerVulkan::DrawIndirect() {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Draw};
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Draws);
    const auto& params = maxwell3d->draw_manager.indirect_state;
    // A native array draw draws from its command (CaptureNativeArrayDraw), no guest buffer.
    if (!params.host_command) {
        buffer_cache.SetDrawIndirect(&params);
    } else if (maxwell3d->GetNativeMacroEngine().native_turing &&
               IndirectResetProgram(*maxwell3d, *gpu_memory)) {
        // That program's stores are done on the CPU for the draw's vertices (PrepareDraw); without
        // the words the draw is skipped.
        std::array<u32, 4> command{};
        if (Tegra::Engines::NativeArrayDraw().direct && params.host_words) {
            command = *params.host_words;
        } else if (!ReadNativeIndirectParameters(params.host_command, command)) {
            nx2_reset_words_unread = true;
        }
        if (!nx2_reset_words_unread) {
            maxwell3d->draw_manager.draw_state.vertex_buffer = {command[2], command[0]};
        }
    }
    nx2_current_indirect = &params;
    SCOPE_EXIT {
        nx2_current_indirect = nullptr;
        nx2_reset_words_unread = false;
    };
    if (Nx2DrawTraceActive()) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        std::array<u32, 5> rec{};
        gpu_memory->ReadBlockUnsafe(params.indirect_start_address, rec.data(), sizeof(rec));
        const u32 cnt = params.include_count ? gpu_memory->Read<u32>(params.count_start_address) : 0;
        LOG_INFO(HW_GPU, "DT p={} indirect vs={:#x} rt={:#x} idx={} incl={} max={} stride={} guest_rec={} {} {} {} {} guest_cnt={}",
                 Core::g_nx2_present_count.load(), vs, regs.rt[0].Address(), params.is_indexed,
                 params.include_count, params.max_draw_counts, params.stride, rec[0], rec[1], rec[2],
                 rec[3], rec[4], cnt);
    }
    PrepareDraw(params.is_indexed, [this, &params] {
        if (VideoCommon::Nx2Perf::enabled) {
            query_cache_runtime.NoteHostConditionalUse(QueryCacheRuntime::HcrUse::Indirect);
        }
        if (params.host_command) {
            const auto command =
                std::static_pointer_cast<NativeIndirectBufferVulkan>(params.host_command);
            const auto& words = params.host_words;
            const bool from_words = Tegra::Engines::NativeArrayDraw().direct && words.has_value();
            // The CPU-read words (pre, direct, verify); `unknown` where only the GPU has them.
            const auto word = [&words](size_t index, std::string_view unknown) {
                return words ? fmt::format("{}", (*words)[index]) : std::string{unknown};
            };
            const u32 base_instance =
                words ? (*words)[3] : maxwell3d->draw_manager.draw_state.base_instance;
            const std::string_view issue = from_words ? "direct" : "indirect";
            if (mesh_draw) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshDraws);
            }
            if (Nx2DrawTraceActive()) {
                const auto& r = maxwell3d->regs;
                const auto& vp = r.viewport_transform[0];
                const auto& sc = r.scissor_test[0];
                const auto& hashes = prov_draw_pipeline->CacheKey().unique_hashes;
                LOG_INFO(HW_GPU,
                         "DT p={} {} groups={} first={} inst=1 binst={} idx=0 h1={:016x} "
                         "h2={:016x} h3={:016x} ph={:016x} rt={:#x} {}x{} fmt={:#x} rts={} "
                         "zt={:#x} ztest={} vp=({},{} {}x{}) sc={}({},{}-{},{}) hostcmd={} snap={} "
                         "src={:#x}",
                         Core::g_nx2_present_count.load(), mesh_draw ? "mesh" : "array",
                         word(0, "?"), word(2, "?"), base_instance, hashes[1], hashes[2], hashes[3], hashes[5],
                         r.rt[0].Address(), r.rt[0].width, r.rt[0].height,
                         static_cast<u32>(r.rt[0].format), r.rt_control.count.Value(),
                         r.zeta.Address(), r.depth_test_enable, vp.translate_x - vp.scale_x,
                         vp.translate_y - vp.scale_y, 2.0f * vp.scale_x, 2.0f * vp.scale_y,
                         sc.enable, static_cast<u32>(sc.min_x), static_cast<u32>(sc.min_y),
                         static_cast<u32>(sc.max_x), static_cast<u32>(sc.max_y), issue,
                         command->id, params.indirect_start_address);
            }
            if (VideoCommon::Prov::On()) {
                prov_draw_host = mesh_draw
                    ? fmt::format(R"({{"groups":{},"hostcmd":"{}","snap":{}}})", word(0, "null"),
                                  issue, command->id)
                    : fmt::format(R"({{"n":{},"first":{},"bi":{},"hostcmd":"{}","snap":{}}})",
                                  word(0, "null"), word(2, "null"), base_instance, issue,
                                  command->id);
            }
            if (mesh_draw) {
                ProvMesh::OnDraw(mesh_pipeline->CacheKey().unique_hashes,
                                 words ? std::optional{(*words)[0]} : std::nullopt);
            }
            if (from_words) {
                if ((*words)[0] == 0) {
                    prov_draw_type = "skip";
                    prov_draw_why = "native array draw: zero count";
                    coh_draw_possible = false; // EDEN_NX2_COH: a CPU-known zero
                    return;
                }
                // (The other indirect draws below: counts only the GPU has, no evidence.)
                draw_emitted = mesh_draw | ((*words)[1] != 0);
                coh_draw_possible = false; // EDEN_NX2_COH: a CPU-known count
                scheduler.Record([guard = draw_guard, command = *words,
                                  mesh = mesh_draw](vk::CommandBuffer cmdbuf) {
                    if (SkipFailedDraw(guard)) {
                        return;
                    }
                    if (mesh) {
                        cmdbuf.DrawMeshTasksEXT(command[0], 1, 1);
                    } else {
                        cmdbuf.Draw(command[0], command[1], command[2], command[3]);
                    }
                });
                return;
            }
            scheduler.Record([guard = draw_guard, buffer = command->staging.buffer,
                              offset = command->staging.offset,
                              mesh = mesh_draw](vk::CommandBuffer cmdbuf) {
                if (SkipFailedDraw(guard)) {
                    return;
                }
                if (mesh) {
                    cmdbuf.DrawMeshTasksIndirectEXT(buffer, offset + 4 * sizeof(u32), 1,
                                                    3 * sizeof(u32));
                } else {
                    cmdbuf.DrawIndirect(buffer, offset, 1, 4 * sizeof(u32));
                }
            });
            return;
        }
        const auto indirect_buffer = buffer_cache.GetDrawIndirectBuffer();
        const auto& buffer = indirect_buffer.first;
        const auto& offset = indirect_buffer.second;
        if (params.is_byte_count) {
            scheduler.Record([guard = draw_guard, buffer_obj = buffer->Handle(), offset,
                              stride = params.stride](vk::CommandBuffer cmdbuf) {
                if (SkipFailedDraw(guard)) {
                    return;
                }
                cmdbuf.DrawIndirectByteCountEXT(1, 0, buffer_obj, offset, 0,
                                                static_cast<u32>(stride));
            });
            return;
        }
        if (params.include_count) {
            const auto count = buffer_cache.GetDrawIndirectCount();
            const auto& draw_buffer = count.first;
            const auto& offset_base = count.second;
            scheduler.Record([guard = draw_guard, draw_buffer_obj = draw_buffer->Handle(),
                              buffer_obj = buffer->Handle(), offset_base, offset,
                              params](vk::CommandBuffer cmdbuf) {
                if (SkipFailedDraw(guard)) {
                    return;
                }
                if (params.is_indexed) {
                    cmdbuf.DrawIndexedIndirectCount(
                        buffer_obj, offset, draw_buffer_obj, offset_base,
                        static_cast<u32>(params.max_draw_counts), static_cast<u32>(params.stride));
                } else {
                    cmdbuf.DrawIndirectCount(buffer_obj, offset, draw_buffer_obj, offset_base,
                                             static_cast<u32>(params.max_draw_counts),
                                             static_cast<u32>(params.stride));
                }
            });
            return;
        }
        scheduler.Record([guard = draw_guard, buffer_obj = buffer->Handle(), offset,
                          params](vk::CommandBuffer cmdbuf) {
            if (SkipFailedDraw(guard)) {
                return;
            }
            if (params.is_indexed) {
                cmdbuf.DrawIndexedIndirect(buffer_obj, offset,
                                           static_cast<u32>(params.max_draw_counts),
                                           static_cast<u32>(params.stride));
            } else {
                cmdbuf.DrawIndirect(buffer_obj, offset, static_cast<u32>(params.max_draw_counts),
                                    static_cast<u32>(params.stride));
            }
        });

        // Log indirect draw call
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            const std::string log_params = fmt::format("drawCount={}, stride={}",
                params.max_draw_counts, params.stride);
            GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                params.is_indexed ? "vkCmdDrawIndexedIndirect" : "vkCmdDrawIndirect",
                log_params, VK_SUCCESS);
        }
    });
    buffer_cache.SetDrawIndirect(nullptr);
}

void RasterizerVulkan::DrawTexture() {
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: a guest operation of its own
    // Render enable decided on the CPU (operand not in stream): no host predicate covers the
    // blit. The bound Maxwell is the back's mirror under draw prep. Host predication keeps it true.
    if (!maxwell3d->ShouldExecute()) {
        return;
    }
    SCOPE_EXIT {
        gpu.TickWork();
    };
    FlushWork();

    std::scoped_lock l{texture_cache.mutex};
    texture_cache.SynchronizeDescriptors(false);
    texture_cache.UpdateRenderTargets(false);

    UpdateDynamicStates();

    const auto& draw_texture_state = maxwell3d->draw_manager.draw_texture_state;
    const auto& sampler = texture_cache.GetSampler(draw_texture_state.src_sampler, false);
    const auto& texture = texture_cache.GetImageView(draw_texture_state.src_texture);
    const auto* framebuffer = texture_cache.GetFramebuffer();
    // The blit is recorded in the pass a GPU predicate and the occlusion counter resume in (as
    // a draw's), after its source transition outside a pass.
    blit_image.PrepareBlitColorSource(texture.ImageHandle());
    scheduler.RequestRenderpass(framebuffer, VideoCommon::Nx2Perf::BreakReason::HelperBlit);
    scheduler.MarkRenderPassWritten(false);
    if (VideoCommon::Nx2Perf::enabled) {
        query_cache_runtime.NoteHostConditionalUse(QueryCacheRuntime::HcrUse::Texture);
    }
    query_cache.NotifySegment(true);
    UpdateOcclusionCounter();

    const bool src_rescaling = texture_cache.IsRescaling() && texture.IsRescaled();
    const bool dst_rescaling = texture_cache.IsRescaling() && framebuffer->IsRescaled();

    const auto ScaleSrc = [&](auto dim_f) -> s32 {
        auto dim = static_cast<s32>(dim_f);
        return src_rescaling ? Settings::values.resolution_info.ScaleUp(dim) : dim;
    };

    const auto ScaleDst = [&](auto dim_f) -> s32 {
        auto dim = static_cast<s32>(dim_f);
        return dst_rescaling ? Settings::values.resolution_info.ScaleUp(dim) : dim;
    };

    Region2D dst_region = {Offset2D{.x = ScaleDst(draw_texture_state.dst_x0),
                                    .y = ScaleDst(draw_texture_state.dst_y0)},
                           Offset2D{.x = ScaleDst(draw_texture_state.dst_x1),
                                    .y = ScaleDst(draw_texture_state.dst_y1)}};
    Region2D src_region = {Offset2D{.x = ScaleSrc(draw_texture_state.src_x0),
                                    .y = ScaleSrc(draw_texture_state.src_y0)},
                           Offset2D{.x = ScaleSrc(draw_texture_state.src_x1),
                                    .y = ScaleSrc(draw_texture_state.src_y1)}};
    Extent3D src_size = {static_cast<u32>(ScaleSrc(texture.size.width)),
                         static_cast<u32>(ScaleSrc(texture.size.height)), texture.size.depth};
    blit_image.BlitColor(framebuffer, texture.RenderTarget(), sampler->Handle(), dst_region,
                         src_region, src_size);
    CohDrawTexture(); // EDEN_NX2_COH: the recorded blit wrote the bound colour target
}

void RasterizerVulkan::Clear(u32 layer_count) {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Clear};
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Clears);
    if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
        const auto& regs = maxwell3d->regs;
        LOG_INFO(HW_GPU, "after upscale: clear rt0 {:#x} {}x{} fmt {:#x} surface {:#x} colour {} {} {} {}",
                 regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height,
                 static_cast<u32>(regs.rt[0].format), regs.clear_surface.raw, regs.clear_color[0],
                 regs.clear_color[1], regs.clear_color[2], regs.clear_color[3]);
    }
    TraceWindowTarget(*maxwell3d, *gpu_memory, "clear", layer_count);
    ProvRecordClear(layer_count);
    FlushWork();
    gpu_memory->FlushCaching();
    CohBeforeClear(); // EDEN_NX2_COH, EDEN_NX2_COH_CENSUS

    auto& regs = maxwell3d->regs;
    const bool use_color = regs.clear_surface.R || regs.clear_surface.G || regs.clear_surface.B ||
                           regs.clear_surface.A;
    const bool use_depth = regs.clear_surface.Z;
    const bool use_stencil = regs.clear_surface.S;
    if (!use_color && !use_depth && !use_stencil) {
        return;
    }

    std::scoped_lock lock{texture_cache.mutex};
    texture_cache.UpdateRenderTargets(true);
    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    const VkExtent2D render_area = framebuffer->RenderArea();
    const u32 base_array_layer = regs.clear_surface.layer;
    // EDEN_NX2_FB_MIN_LAYERS: the clear's layers within the framebuffer's (vkCmdClearAttachments
    // must stay inside them); only a clear of all of them can become a load op.
    const bool clip_layers = VideoCommon::Nx2Perf::FbMinLayers();
    const u32 framebuffer_layers = framebuffer->Layers();
    if (clip_layers) {
        if (base_array_layer >= framebuffer_layers || layer_count == 0) {
            return;
        }
        layer_count = (std::min)(layer_count, framebuffer_layers - base_array_layer);
    }
    const bool clear_covers_layers =
        clip_layers ? base_array_layer == 0 && layer_count == framebuffer_layers
                    : base_array_layer == 0;

    constexpr bool ENABLE_DEFERRED_CLEAR = true;
    const bool color_full_channels = regs.clear_surface.R && regs.clear_surface.G &&
                                     regs.clear_surface.B && regs.clear_surface.A;
    const bool stencil_partial = use_stencil && framebuffer->HasAspectStencilBit() &&
                                 regs.stencil_front_mask != 0xFF && regs.stencil_front_mask != 0;
    const bool ds_used = use_depth || use_stencil;
    const bool ds_deferrable =
        !ds_used || ((!framebuffer->HasAspectDepthBit() || use_depth) &&
                     (!framebuffer->HasAspectStencilBit() || use_stencil) && !stencil_partial);
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (texture_cache.IsRescaling()) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    VkRect2D default_scissor{};
    default_scissor.offset.x = 0;
    default_scissor.offset.y = 0;
    default_scissor.extent.width = (std::numeric_limits<s32>::max)();
    default_scissor.extent.height = (std::numeric_limits<s32>::max)();

    VkClearRect clear_rect{
        .rect = regs.clear_control.use_scissor ? GetScissorState(regs, 0, up_scale, down_shift)
                                               : default_scissor,
        .baseArrayLayer = base_array_layer,
        .layerCount = layer_count,
    };
    const auto clamp_rect_to_render_area = [render_area](VkRect2D& rect) -> bool {
        const auto clamp_axis = [](s32& offset, u32& extent, u32 limit) {
            auto clamp_offset = [&offset, limit]() {
                if (limit == 0) {
                    offset = 0;
                    return;
                }
                offset = std::clamp(offset, 0, static_cast<s32>(limit));
            };

            if (extent == 0) {
                clamp_offset();
                return;
            }
            if (offset < 0) {
                const u32 shrink = (std::min)(extent, static_cast<u32>(-offset));
                extent -= shrink;
                offset = 0;
            }
            if (limit == 0) {
                extent = 0;
                offset = 0;
                return;
            }
            if (offset >= s32(limit)) {
                offset = s32(limit);
                extent = 0;
                return;
            }
            const u64 end_coord = u64(offset) + extent;
            if (end_coord > limit) {
                extent = limit - u32(offset);
            }
        };

        clamp_axis(rect.offset.x, rect.extent.width, render_area.width);
        clamp_axis(rect.offset.y, rect.extent.height, render_area.height);
        return rect.extent.width != 0 && rect.extent.height != 0;
    };
    if (!clamp_rect_to_render_area(clear_rect.rect)) {
        return;
    }

    const bool clear_covers_render_area =
        clear_rect.rect.offset.x == 0 && clear_rect.rect.offset.y == 0 &&
        clear_rect.rect.extent.width >= render_area.width &&
        clear_rect.rect.extent.height >= render_area.height;
    if (TracksDrawnTargets() && clear_covers_render_area && base_array_layer == 0 &&
        !query_cache_runtime.HostConditionalRenderingSet()) {
        // Async shader building: a target fully cleared this frame is rewritten every frame.
        if (use_color && color_full_channels) {
            texture_cache.NoteCleared(regs.clear_surface.RT, render_area.width,
                                      render_area.height, layer_count);
        }
        if (use_depth) {
            texture_cache.NoteCleared(Maxwell::NumRenderTargets, render_area.width,
                                      render_area.height, layer_count);
        }
    }
    // A clear under a GPU predicate is recorded in its pass (vkCmdClearAttachments and the
    // helper blits are predicated); a deferred clear becomes a load op, which is not.
    const bool can_defer_clear = ENABLE_DEFERRED_CLEAR && (!regs.clear_control.use_scissor || clear_covers_render_area) &&
                                 clear_covers_layers &&
                                 !scheduler.IsRenderPassActive() &&
                                 (!use_color || color_full_channels) && ds_deferrable &&
                                 !query_cache_runtime.HostConditionalRenderingSet();
    if (!can_defer_clear) {
        scheduler.RequestRenderpass(framebuffer, VideoCommon::Nx2Perf::BreakReason::Clear);
        scheduler.MarkRenderPassWritten(use_depth || use_stencil);
    }
    // The clear is recorded (or deferred to its pass's load op) below: write evidence for the
    // targets it reaches (UpdateRenderTargets(true) marked every bound one). Only one that
    // writes all of them: not a scissored one, one of some layers, a channel-masked colour
    // clear or a depth/stencil clear with a partial stencil mask. (Bitwise, and the conditions
    // out of line: no branch is added here.)
    // EDEN_NX2_COH: what the clear was accepted for (the arguments below are its evidence of
    // full coverage)
    coh_clear_accepted = static_cast<u8>(use_color | (use_depth << 1) | (use_stencil << 2));
    // EDEN_NX2_COH_R1: the installing interval opens before the clear's number is taken
    const auto plan = R1Qualify(regs.clear_surface.RT, use_color & color_full_channels,
                                clear_covers_render_area & (base_array_layer == 0) &
                                    (layer_count >= framebuffer_layers));
    R1ClearReserve(plan);
    CommitClearWrites(*framebuffer, regs.clear_surface.RT, use_color & color_full_channels,
                      use_depth & !stencil_partial, use_stencil & !stencil_partial,
                      clear_covers_render_area & (base_array_layer == 0) &
                          (layer_count >= framebuffer_layers));
    // EDEN_NX2_COH_R1: the accepted colour attachment, as CommitClearWrites'
    ConstantClear(plan);
    VideoCommon::Coh::R1ReserveEnd(); // (installed by now, or not recorded)
    if (plan.size) VideoCommon::CohDir::EndClear();

    if (VideoCommon::Nx2Perf::enabled) {
        query_cache_runtime.NoteHostConditionalUse(QueryCacheRuntime::HcrUse::Clear);
    }
    query_cache.NotifySegment(true);
    UpdateOcclusionCounter();
    UpdateViewportsState(regs);

    const u32 color_attachment = regs.clear_surface.RT;
    if (use_color && framebuffer->HasAspectColorBit(color_attachment)) {
        const auto format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(regs.rt[color_attachment].format);
        bool is_integer = IsPixelFormatInteger(format);
        bool is_signed = IsPixelFormatSignedInteger(format);
        size_t int_size = PixelComponentSizeBitsInteger(format);
        VkClearValue clear_value{};
        if (!is_integer) {
            std::memcpy(clear_value.color.float32, regs.clear_color.data(), regs.clear_color.size() * sizeof(f32));
        } else if (!is_signed) {
            for (size_t i = 0; i < 4; i++)
                clear_value.color.uint32[i] = u32(f32(u64(int_size) << 1U) * regs.clear_color[i]);
        } else {
            for (size_t i = 0; i < 4; i++)
                clear_value.color.int32[i] = s32(f32(s64(int_size - 1) << 1) * (regs.clear_color[i] - 0.5f));
        }

        if (color_full_channels) {
            if (can_defer_clear) {
                scheduler.DeferColorClear(framebuffer, color_attachment, clear_value);
            } else {
                scheduler.Record([color_attachment, clear_value, clear_rect](vk::CommandBuffer cmdbuf) {
                    const VkClearAttachment attachment{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .colorAttachment = color_attachment,
                        .clearValue = clear_value,
                    };
                    cmdbuf.ClearAttachments(attachment, clear_rect);
                });
            }
        } else {
            u8 color_mask = u8(regs.clear_surface.R | regs.clear_surface.G << 1 | regs.clear_surface.B << 2 | regs.clear_surface.A << 3);
            Region2D dst_region = {
                Offset2D{.x = clear_rect.rect.offset.x, .y = clear_rect.rect.offset.y},
                Offset2D{.x = clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                         .y = clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height)}};
            blit_image.ClearColor(framebuffer, color_mask, regs.clear_color, dst_region);
        }
    }

    if (!use_depth && !use_stencil) {
        return;
    }
    VkImageAspectFlags aspect_flags = 0;
    if (use_depth && framebuffer->HasAspectDepthBit()) {
        aspect_flags |= VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (use_stencil && framebuffer->HasAspectStencilBit()) {
        aspect_flags |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (aspect_flags == 0) {
        return;
    }

    if (use_stencil && framebuffer->HasAspectStencilBit() && regs.stencil_front_mask != 0xFF &&
        regs.stencil_front_mask != 0) {
        Region2D dst_region = {
            Offset2D{.x = clear_rect.rect.offset.x, .y = clear_rect.rect.offset.y},
            Offset2D{.x = clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                     .y = clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height)}};
        blit_image.ClearDepthStencil(framebuffer, use_depth, regs.clear_depth,
                                     u8(regs.stencil_front_mask), regs.clear_stencil,
                                     regs.stencil_front_func_mask, dst_region);
    } else if (can_defer_clear) {
        VkClearValue ds_value{};
        ds_value.depthStencil.depth = regs.clear_depth;
        ds_value.depthStencil.stencil = regs.clear_stencil;
        scheduler.DeferDepthStencilClear(framebuffer, ds_value);
    } else {
        scheduler.Record([clear_depth = regs.clear_depth, clear_stencil = regs.clear_stencil,
                          clear_rect, aspect_flags](vk::CommandBuffer cmdbuf) {
            VkClearAttachment attachment;
            attachment.aspectMask = aspect_flags;
            attachment.colorAttachment = 0;
            attachment.clearValue.depthStencil.depth = clear_depth;
            attachment.clearValue.depthStencil.stencil = clear_stencil;
            cmdbuf.ClearAttachments(attachment, clear_rect);
        });
    }
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> RasterizerVulkan::CaptureNativeIndirectDimensions(
    GPUVAddr source) {
    return CaptureNativeIndirectParameters(source, 12);
}

bool RasterizerVulkan::CanUseNativeDrawIndirect(u32 draw_count) {
    if (!draw_count || draw_count > device.GetMaxIndirectDrawCount())
        return false;
    gpu_memory->FlushCaching();
    auto* pipeline = pipeline_cache.CurrentGraphicsPipeline();
    return pipeline && pipeline->SupportsNativeIndirectParameters(*maxwell3d, *gpu_memory);
}

bool RasterizerVulkan::CanUseNativeDrawIndirectProven(u32 draw_count,
                                                      VideoCore::NativeIndirectProof& proof) {
    proof = {};
    if (!draw_count || draw_count > device.GetMaxIndirectDrawCount())
        return false;
    gpu_memory->FlushCaching();
    auto* pipeline = pipeline_cache.CurrentGraphicsPipeline();
    proof.max_draw_count = device.GetMaxIndirectDrawCount();
    return pipeline && pipeline->SupportsNativeIndirectParameters(*maxwell3d, *gpu_memory, &proof);
}

bool RasterizerVulkan::DirectWritesQuiet(DAddr addr, u64 size) {
    return !VideoCommon::Nx2Direct::Enabled() ||
           buffer_cache_runtime.Direct().WritesQuiet(addr, size);
}

std::optional<bool> RasterizerVulkan::FrontBufferGpuModified(DAddr addr, u64 size) {
    // A range found GPU-modified stays so until the buffer cache removes GPU-modified bytes
    // somewhere (GpuModifiedClears): the same queries (native parameters, every draw) skip the
    // lock meanwhile. A removal not seen yet only makes the answer dirty, never clean.
    struct DirtyRange {
        DAddr begin;
        DAddr end;
        u64 clears;
    };
    static thread_local std::array<DirtyRange, 8> dirty_ranges{};
    static thread_local size_t dirty_next{};
    const u64 clears = buffer_cache.GpuModifiedClears();
    for (const DirtyRange& range : dirty_ranges) {
        if (range.clears == clears && range.end != 0 && addr <= range.begin &&
            range.end <= addr + size) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepMfDirtyKept);
            return true;
        }
    }
    // The back holds the lock across a draw's buffer work: waiting up to ~20 us for its end here
    // is cheaper than a call between two of its packets (no handoff, no wake-up when it sleeps).
    if (!buffer_cache.mutex.try_lock()) {
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::microseconds{20};
        for (;;) {
            for (u32 spin = 0; spin < 32; ++spin) {
#if defined(__aarch64__)
                asm volatile("yield");
#else
                std::this_thread::yield();
#endif
            }
            if (buffer_cache.mutex.try_lock()) {
                break;
            }
            if (std::chrono::steady_clock::now() >= give_up) {
                return std::nullopt;
            }
        }
    }
    const u64 locked_clears = buffer_cache.GpuModifiedClears();
    // (EDEN_NX2_COH_R1: a recorded constant owed there too; a bitwise or, no branch)
    const bool modified =
        buffer_cache.IsRegionGpuModified(addr, size) | buffer_cache.R1Owes(addr, size);
    buffer_cache.mutex.unlock();
    if (modified) {
        dirty_ranges[dirty_next] = {addr, addr + size, locked_clears};
        dirty_next = (dirty_next + 1) % dirty_ranges.size();
    }
    return modified;
}

std::optional<bool> RasterizerVulkan::FrontDirectWritePending(DAddr addr, u64 size, u32& why) {
    if (!VideoCommon::Nx2Direct::Enabled()) {
        return false;
    }
    return buffer_cache_runtime.Direct().FrontWritePending(addr, size, why);
}

bool RasterizerVulkan::GetNativeIndirectHostView(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& handle,
    VideoCore::NativeIndirectHostView& view) {
    if (!handle) {
        return false;
    }
    const auto snapshot = std::static_pointer_cast<NativeIndirectBufferVulkan>(handle);
    if (snapshot->owner.lock() != native_indirect_lifetime) {
        return false;
    }
    view.data = snapshot->staging.mapped_span.data();
    view.bytes = snapshot->byte_size;
    view.tick = snapshot->completion_tick;
    view.context = &scheduler.GetMasterSemaphore();
    view.is_free = [](const void* context, u64 tick) {
        return static_cast<const MasterSemaphore*>(context)->IsFree(tick);
    };
    return true;
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> RasterizerVulkan::CaptureNativeIndirectParameters(
    GPUVAddr source, u32 byte_size) {
    return CaptureNative(source, byte_size, nullptr);
}

namespace {
/// Array captures are made in one pass break (RasterizerVulkan::CaptureNativeArrayGrouped).
/// EDEN_NX2_ARRAY_CAPTURE_GROUP=verify (diagnostic): every hit is compared with an ungrouped copy
/// of its source (RecordArrayGroupCheck).
bool ArrayCaptureGroupVerify() {
    static const bool verify = [] {
        const char* const env = std::getenv("EDEN_NX2_ARRAY_CAPTURE_GROUP");
        return env != nullptr && std::string_view{env} == "verify";
    }();
    return verify;
}

/// A grouped array capture's miss inside an active render pass records its copies in the upload
/// command buffer, which runs before the current one, instead of ending the pass, when no source
/// may have been written by work of the current command buffer and none has a CPU write to sync
/// (else it breaks the pass; CaptureNativeArrayGrouped).
/// EDEN_NX2_ARRAY_CAPTURE_HOIST=verify (diagnostic): each hoisted snapshot is compared with the
/// pass-breaking copy into a second one (capture_hoist_verify_*).
bool ArrayCaptureHoistVerify() {
    static const bool verify = [] {
        const char* const env = std::getenv("EDEN_NX2_ARRAY_CAPTURE_HOIST");
        return env != nullptr && std::string_view{env} == "verify";
    }();
    return verify;
}
} // Anonymous namespace

std::shared_ptr<VideoCore::NativeIndirectBuffer> RasterizerVulkan::CaptureNativeArrayDraw(
    GPUVAddr source, u32 instances, u32 base_instance) {
    const std::array constants{instances, base_instance};
    return CaptureNativeArrayGrouped(source, constants);
}

std::shared_ptr<NativeIndirectBufferVulkan> RasterizerVulkan::AcquireNativeSnapshot(
    u32 staging_size) {
    // One snapshot per native draw: reuse released ones with their staging buffers.
    std::shared_ptr<NativeIndirectBufferVulkan> snapshot;
    const size_t level = Common::Log2Ceil<u64>(u64{staging_size});
    if (level < native_indirect_lifetime->released.size()) {
        auto& released = native_indirect_lifetime->released[level];
        std::unique_ptr<NativeIndirectBufferVulkan> reused;
        if (!released.empty() && scheduler.IsFree(released.front().tick)) {
            reused = std::move(released.front().snapshot);
            released.pop_front();
        } else {
            reused = std::make_unique<NativeIndirectBufferVulkan>();
            reused->staging = staging_pool.Request(staging_size, MemoryUsage::Download, true);
        }
        snapshot = std::shared_ptr<NativeIndirectBufferVulkan>(
            reused.release(), [lifetime = std::weak_ptr{native_indirect_lifetime},
                               level](NativeIndirectBufferVulkan* released_snapshot) {
                std::unique_ptr<NativeIndirectBufferVulkan> owned{released_snapshot};
                if (const auto pool = lifetime.lock()) {
                    pool->released[level].push_back({std::move(owned), pool->scheduler->CurrentTick()});
                }
            });
    } else {
        snapshot = std::make_shared<NativeIndirectBufferVulkan>();
        snapshot->staging = staging_pool.Request(staging_size, MemoryUsage::Download, true);
    }
    snapshot->byte_size = staging_size;
    snapshot->owner = native_indirect_lifetime;
    return snapshot;
}

void RasterizerVulkan::ReleaseArrayGroup() {
    for (const ArrayGroupSnapshot& entry : array_group.snapshots) {
        if (!entry.prefetched) {
            continue;
        }
        if (!entry.used) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ArrayGroupWasted);
        }
        // Wasted prefetches of a follower in a row, in the first source's history: two drop it
        // (also from the followers this window recorded).
        if (array_group.history == nullptr) {
            continue;
        }
        ArrayGroupHistory& history = *array_group.history;
        using Waste = ArrayGroupHistory::Waste;
        const auto it = std::ranges::find(history.waste, entry.source, &Waste::source);
        if (entry.used) {
            if (it != history.waste.end()) {
                history.waste.erase(it);
            }
        } else if (it == history.waste.end()) {
            if (history.waste.size() >= 128) {
                history.waste.erase(history.waste.begin()); // the oldest: the rule keeps working
            }
            history.waste.push_back({entry.source, 1});
        } else if (++it->streak >= 2) {
            std::erase(history.followers, entry.source);
        }
    }
    // Their deleters return them to the pool at the current tick, which their copies are in:
    // a slot is reused only once those ran.
    array_group.snapshots.clear();
    array_group.serial = ~u64{0};
    array_group.memory = nullptr;
    array_group.history = nullptr;
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> RasterizerVulkan::CaptureNativeArrayGrouped(
    GPUVAddr source, const std::array<u32, 2>& constants) {
    namespace Perf = VideoCommon::Nx2Perf;
    using Perf::Counter;
    static constexpr u32 SOURCE_SIZE = 2 * sizeof(u32);
    static constexpr u32 STAGING_SIZE = 8 * sizeof(u32);
    static constexpr size_t MAX_FOLLOWERS = 64;
    // As CaptureNative: one device range from the first page's address.
    if (!gpu_memory->IsContinuousRange(source, SOURCE_SIZE)) {
        return {};
    }
    const bool verify = ArrayCaptureGroupVerify();
    const bool hoist_verify = ArrayCaptureHoistVerify();
    if (verify || hoist_verify) {
        PollArrayGroupChecks();
    }
    gpu_memory->FlushCaching();
    // A query report still to land in the 8 bytes (its fence writes guest memory later, with no
    // pass-window bump, and a direct window shows that write at once): a snapshot copied ahead
    // may miss it, so none is taken for such a source or copied ahead for it.
    // FindPendingReportWrites' lock is a leaf (only report bookkeeping under it).
    const auto report_pending = [this](GPUVAddr addr) {
        return query_cache.FindPendingReportWrites(*gpu_memory, addr, SOURCE_SIZE).overlap;
    };
    std::scoped_lock lock{buffer_cache.mutex};
    // Whether ObtainDirectRead takes the range's direct window (if it gets one), as it decides.
    const auto direct_route = [this](DAddr device) {
        using VideoCommon::Nx2Direct::Pages;
        return Pages::Any() && Pages::AllIn(device, SOURCE_SIZE) &&
               !Pages::DemotedIn(device, SOURCE_SIZE) &&
               !buffer_cache_runtime.Direct().CpuHotIn(device, SOURCE_SIZE);
    };
    // VkDrawIndirectCommand {count, instances, first, base instance}, then
    // VkDrawMeshTasksIndirectCommandEXT {count, 1, 1}: the host's words (the copy's are 0, 2, 4).
    const auto write_constants = [&constants](NativeIndirectBufferVulkan& snapshot) {
        u32* const words = reinterpret_cast<u32*>(snapshot.staging.mapped_span.data());
        words[1] = constants[0];
        words[3] = constants[1];
        words[5] = 1;
        words[6] = 1;
        words[7] = 0;
    };
    const std::optional<DAddr> device = gpu_memory->GpuToCpuAddress(source);
    const bool in_window =
        array_group.serial == scheduler.PassWindowSerial() && array_group.memory == gpu_memory;
    if (!in_window && array_group.serial != ~u64{0}) {
        // The work that ended the group's window: the first serial bump since it began.
        if (const std::optional<u32> cause = scheduler.PassWindowEnd()) {
            Perf::Add(static_cast<Counter>(static_cast<u32>(Counter::ArrayGroupEndUpload) + *cause));
        }
    }
    if (in_window) {
        // Still in the window of the group's first source: this one followed it.
        if (ArrayGroupHistory* const history = array_group.history;
            history != nullptr && history->followers.size() < MAX_FOLLOWERS &&
            std::ranges::find(history->followers, source) == history->followers.end() &&
            !history->Dropped(source)) {
            history->followers.push_back(source);
        }
        for (ArrayGroupSnapshot& entry : array_group.snapshots) {
            if (entry.source != source) {
                continue;
            }
            // Nothing that may write guest memory ran since its copy was recorded (the serial).
            // It holds what a copy now would read if that reads the same device bytes by the
            // same route, with no CPU write the capture's sync would upload first and no query
            // report still to land there. A used one serves again only the same command.
            const bool same = device && *device == entry.device &&
                              direct_route(*device) == entry.direct &&
                              (entry.direct ||
                               !buffer_cache.IsRegionCpuModified(*device, SOURCE_SIZE)) &&
                              (!entry.used || entry.constants == constants) &&
                              !report_pending(source);
            if (!same) {
                break;
            }
            if (!entry.used) {
                write_constants(*entry.snapshot);
                entry.used = true;
                entry.constants = constants;
            }
            Perf::Add(Counter::ArrayGroupHits);
            if (verify) {
                RecordArrayGroupCheck(entry.snapshot, source, *device);
            }
            return entry.snapshot;
        }
    }
    Perf::Add(Counter::ArrayGroupMisses);
    // Before the history is read: the window's wastes may drop followers from it.
    ReleaseArrayGroup();
    // A report still to land in the first source at capture time: its snapshot is not kept for
    // a later hit (the report may land after the copy, with no pass-window bump).
    bool first_report_pending = report_pending(source);
    // The sources that followed this one in its windows (each once there).
    const ArrayGroupKey key{gpu_memory, source};
    boost::container::small_vector<GPUVAddr, 32> ahead;
    if (const auto it = array_group_history.find(key); it != array_group_history.end()) {
        for (const GPUVAddr follower : it->second.followers) {
            if (follower != source && !report_pending(follower)) {
                ahead.push_back(follower);
            }
        }
    }
    if (array_group_history.size() >= 4096 && !array_group_history.contains(key)) {
        array_group_history.clear();
    }
    // The followers stay across windows (a deduped union, bounded by MAX_FOLLOWERS): one short
    // window does not shorten the next prediction. Two wasted prefetches in a row drop one.
    ArrayGroupHistory& history = array_group_history[key];

    // Each source as CaptureNative obtains it: its direct window, else the cache's buffer (its
    // CPU writes synced, the range marked used: no upload may go around the copy).
    struct Source {
        GPUVAddr gpu;
        DAddr device;
        bool direct;
        VkBuffer buffer;
        u64 offset;
        bool cpu_synced{}; ///< Hoisting: an obtain had a CPU write to sync
    };
    const auto obtain_cached = [this](Source& item) {
        item.cpu_synced |= buffer_cache.IsRegionCpuModified(item.device, SOURCE_SIZE);
        const auto [buffer, buffer_offset] = buffer_cache.ObtainBuffer(
            item.gpu, SOURCE_SIZE, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
            VideoCommon::ObtainBufferOperation::DoNothing);
        // Hoisting: the copy only reads the range, so its use is not one that may write it
        // (else the write-tick check would find the earlier captures of this command buffer).
        buffer->MarkUsage(buffer_offset, SOURCE_SIZE, false);
        item.buffer = buffer->Handle();
        item.offset = buffer_offset;
    };
    // The obtains note their uses at CurrentTick() (direct read leases and window ticks, cache
    // buffer uses); a cache source's sync may wait and submit (ReadBlockUnsafe, BeforeGuestRead,
    // DirectMemory::WaitWriteTick), moving the copies to a later command buffer. The record
    // window spans the obtains to the recording: closing it after a submit inside lifts every
    // tick noted since it opened to the one the copies are in (Scheduler::RecordedTick, which
    // every lease and use completion check goes through). It closes on every exit, then an
    // early submit asked for meanwhile is made (the copies recorded).
    const u32 record_window_depth = scheduler.RecordWindowDepth();
    SCOPE_EXIT {
        scheduler.SubmitIfRequested(); // after the window closes (scope exits run in reverse)
    };
    scheduler.OpenRecordWindow();
    SCOPE_EXIT {
        scheduler.CloseRecordWindowsTo(record_window_depth);
    };
    const u64 obtain_tick = scheduler.CurrentTick();
    boost::container::small_vector<Source, 32> sources;
    {
        Source& first = sources.emplace_back(Source{source, device.value_or(0), false, {}, 0});
        if (const auto direct = buffer_cache.ObtainDirectRead(source, SOURCE_SIZE)) {
            first.direct = true;
            first.buffer = direct->first;
            first.offset = direct->second;
        } else {
            obtain_cached(first);
        }
    }
    bool cached_ahead = false;
    for (const GPUVAddr follower : ahead) {
        const std::optional<DAddr> follower_device = gpu_memory->GpuToCpuAddress(follower);
        if (!follower_device || !gpu_memory->IsContinuousRange(follower, SOURCE_SIZE)) {
            continue;
        }
        Source item{follower, *follower_device, false, {}, 0};
        if (const auto direct = buffer_cache.ObtainDirectRead(follower, SOURCE_SIZE)) {
            item.direct = true;
            item.buffer = direct->first;
            item.offset = direct->second;
        } else if (direct_route(*follower_device)) {
            continue; // its window was refused: not known which route its capture takes
        } else {
            obtain_cached(item);
            cached_ahead = true;
        }
        sources.push_back(item);
    }
    // Until the tick stays put: the cached handles again after a cache obtain (a later
    // source's buffer may have joined an earlier one's), the direct windows again after a submit.
    bool reobtain_cached = cached_ahead;
    u64 settled_tick = obtain_tick;
    // Re-obtain passes are capped: past MAX_REOBTAINS, this draw takes one ungrouped capture.
    static constexpr u32 MAX_REOBTAINS = 4;
    u32 reobtains = 0;
    while (true) {
        if (std::exchange(reobtain_cached, false)) {
            for (Source& item : sources) {
                if (!item.direct) {
                    obtain_cached(item);
                }
            }
        }
        if (scheduler.CurrentTick() == settled_tick) {
            break;
        }
        settled_tick = scheduler.CurrentTick();
        if (++reobtains > MAX_REOBTAINS) {
            // The window closes and an early submit is made on return (the scope exits).
            Perf::Add(Counter::ArrayGroupReobtainCap);
            return CaptureNative(source, SOURCE_SIZE, &constants);
        }
        // A submit came in between: the direct windows (handles, leases) again in the final
        // tick. One refused now is not copied ahead; the capture's own takes the cache route,
        // as CaptureNative would now (once: it stays there, so this ends).
        Perf::Add(Counter::ArrayGroupReobtain);
        for (auto it = sources.begin(); it != sources.end();) {
            if (!it->direct) {
                ++it;
            } else if (const auto direct = buffer_cache.ObtainDirectRead(it->gpu, SOURCE_SIZE)) {
                it->buffer = direct->first;
                it->offset = direct->second;
                ++it;
            } else if (it == sources.begin()) {
                it->direct = false;
                obtain_cached(*it);
                reobtain_cached = sources.size() > 1;
                ++it;
            } else {
                it = sources.erase(it);
            }
        }
    }
    struct GroupCopy {
        VkBuffer src;
        u64 src_offset;
        VkBuffer dst;
        u64 dst_offset;
    };
    first_report_pending |= report_pending(source);
    // Hoisting: inside an active pass the copies may go to the upload command
    // buffer instead of ending the pass. It runs first in the submission, before every command
    // already recorded in the current command buffer, so the hoisted copies hold what copies
    // recorded here would hold when:
    // - no command recorded in the current command buffer writes a source. A source's latest
    //   noted GPU write (cache: GPU-modified marks, uses that may write, pending transfers, which
    //   cover this tick's uploads in either command buffer; direct: the window's pending writes)
    //   is in an earlier command buffer, as RecordedTick places it: earlier in queue order, made
    //   visible by the copies' pre-barrier. Later work that writes a source runs after them, as
    //   after the in-place copies: an upload can't go to the upload buffer while the copy's use
    //   is live (IsRangeBusy), and the main command buffer's leading barrier orders the rest.
    // - no source has a CPU write to sync: its upload is recorded now, in this command buffer.
    // - no command recorded before uses a destination: each is a snapshot slot taken from the
    //   pool only once its last user's tick is done (AcquireNativeSnapshot, the staging pool),
    //   and the host's constant words are disjoint from the copied ones. Its readers (the draw
    //   reading the first, later hits, the host after the tick) are in the main command buffer,
    //   after its leading barrier (Scheduler::AllocateWorkerCommandBuffer), or past the submit.
    // The group's window then starts here as after a break: nothing that may write guest memory
    // was recorded in this command buffer up to here (above) nor since, while the serial keeps
    // its value, so a hit's snapshot holds what a copy at the hit would read. The serial is not
    // bumped: no work outside the pass is recorded in the main command buffer.
    bool hoist = false;
    // EDEN_NX2_RP_KEEP_CAPTURE: refused that, the copies may still go to the active pass's slot,
    // before its begin: nothing that may write guest memory was recorded since (the pass window
    // is the one at the begin), so a copy there reads what one here would. A source's CPU write
    // synced now is refused as above.
    bool slot = false;
    if (scheduler.IsRenderPassActive()) {
        const u64 current = scheduler.CurrentTick();
        const auto written_before = [&](const Source& item) {
            const u64 write_tick =
                item.direct
                    ? buffer_cache_runtime.Direct().PendingWriteTick(item.device, SOURCE_SIZE)
                    : buffer_cache.PendingGpuWriteTick(item.device, SOURCE_SIZE);
            return write_tick == 0 || scheduler.RecordedTick(write_tick) < current;
        };
        if (std::ranges::any_of(sources, &Source::cpu_synced)) {
            Perf::Add(Counter::CaptureHoistRefusedCpu);
        } else if (!device || !std::ranges::all_of(sources, written_before)) {
            Perf::Add(Counter::CaptureHoistRefusedTick);
            if (device && Perf::AbOn(Perf::rp_keep_capture)) {
                // A closed slot is counted by TryPassSlotCopy (rpk_slot_gone_*).
                slot = !scheduler.PassSlotOpen() || scheduler.PassSlotWindowOpen();
                if (!slot) {
                    Perf::Add(Counter::RpkCapWindow);
                }
            }
        } else {
            hoist = true;
            Perf::Add(Counter::CaptureHoisted);
        }
    }
    std::vector<GroupCopy> copies;
    copies.reserve(sources.size());
    boost::container::small_vector<std::shared_ptr<NativeIndirectBufferVulkan>, 32> snapshots;
    // verify: the in-place copies of the hoisted ones, into second snapshots.
    std::vector<GroupCopy> check_copies;
    boost::container::small_vector<std::shared_ptr<NativeIndirectBufferVulkan>, 32> checks;
    for (const Source& item : sources) {
        const auto& snapshot = snapshots.emplace_back(AcquireNativeSnapshot(STAGING_SIZE));
        copies.push_back({item.buffer, item.offset, snapshot->staging.buffer,
                          snapshot->staging.offset});
        if (hoist && hoist_verify) {
            const auto& check = checks.emplace_back(AcquireNativeSnapshot(STAGING_SIZE));
            check_copies.push_back(
                {item.buffer, item.offset, check->staging.buffer, check->staging.offset});
        }
    }
    VideoCommon::Nx2Perf::BreakSite nx2_site{Counter::SiteRbIndirectCapture};
    // The draw reading the first follows at once: the copies run before it, not at the pass's
    // end. The host writes the constants (a later one's when it is taken); the GPU copies count
    // and first into place.
    write_constants(*snapshots.front());
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    const auto record_copies = [](vk::CommandBuffer cmdbuf, const std::vector<GroupCopy>& list) {
        for (const GroupCopy& copy : list) {
            const std::array<VkBufferCopy, 3> regions{{
                {.srcOffset = copy.src_offset, .dstOffset = copy.dst_offset, .size = 4},
                {.srcOffset = copy.src_offset + 4, .dstOffset = copy.dst_offset + 8, .size = 4},
                {.srcOffset = copy.src_offset, .dstOffset = copy.dst_offset + 16, .size = 4},
            }};
            cmdbuf.CopyBuffer(copy.src, copy.dst, regions);
        }
    };
    const auto record_in_pass = [&](std::vector<GroupCopy>&& list) {
        scheduler.RequestOutsideRenderPassOperationContext(Perf::BreakReason::Other);
        scheduler.Record([record_copies, list = std::move(list)](vk::CommandBuffer cmdbuf) {
            static constexpr VkMemoryBarrier COMMAND_BARRIER{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT,
            };
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
            record_copies(cmdbuf, list);
            // Later shader writes to the sources wait for the copies (write-after-read).
            cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_HOST_BIT |
                    vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                0, COMMAND_BARRIER);
        });
    };
    if (hoist) {
        // As a reordered upload (BufferCacheRuntime::CopyBuffer). The pre-barrier's first scope
        // takes in the earlier submissions' writes and this upload buffer's earlier copies.
        scheduler.RecordWithUploadBuffer(
            [sched = &scheduler, record_copies, copies = std::move(copies)](vk::CommandBuffer) {
                const vk::CommandBuffer upload = sched->EnsureUploadCmdbuf();
                upload.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
                record_copies(upload, copies);
            });
        if (hoist_verify) {
            record_in_pass(std::move(check_copies));
        }
    } else if (slot) {
        // A copy the slot refuses (closed, or conflicting with its other copies) ends the pass.
        std::vector<GroupCopy> refused;
        for (const GroupCopy& copy : copies) {
            const std::array<VkBufferCopy, 3> regions{{
                {.srcOffset = copy.src_offset, .dstOffset = copy.dst_offset, .size = 4},
                {.srcOffset = copy.src_offset + 4, .dstOffset = copy.dst_offset + 8, .size = 4},
                {.srcOffset = copy.src_offset, .dstOffset = copy.dst_offset + 16, .size = 4},
            }};
            if (scheduler.TryPassSlotCopy(copy.src, copy.dst, regions, false)) {
                Perf::Add(Counter::RpkCapSlot);
            } else {
                refused.push_back(copy);
            }
        }
        if (!refused.empty()) {
            record_in_pass(std::move(refused));
        }
    } else {
        record_in_pass(std::move(copies));
    }
    const u64 tick = scheduler.CurrentTick();
    for (const auto& snapshot : snapshots) {
        snapshot->completion_tick = tick;
        snapshot->sequence = ++native_capture_sequence;
        snapshot->id = snapshot->sequence;
    }
    for (size_t i = 0; i < checks.size(); ++i) {
        checks[i]->completion_tick = tick;
        checks[i]->sequence = ++native_capture_sequence;
        checks[i]->id = checks[i]->sequence;
        if (array_group_checks.size() >= 4096) {
            array_group_checks.erase(array_group_checks.begin());
            Perf::Add(Counter::ArrayGroupVerifyDropped);
        }
        array_group_checks.push_back(
            {snapshots[i], std::move(checks[i]), sources[i].gpu, sources[i].device, true});
    }
    Perf::Add(Counter::ArrayGroupPrefetch, sources.size() - 1);
    array_group.serial = scheduler.PassWindowSerial();
    array_group.memory = gpu_memory;
    array_group.history = &history;
    scheduler.ArmPassWindowEnd();
    for (size_t i = 0; i < sources.size(); ++i) {
        // The first is in use (a repeat of the same command may take it); one without a device
        // address, or with a report still to land at capture time, is not kept.
        if (i == 0 && (!device || first_report_pending)) {
            continue;
        }
        array_group.snapshots.push_back({
            .source = sources[i].gpu,
            .device = sources[i].device,
            .direct = sources[i].direct,
            .prefetched = i != 0,
            .used = i == 0,
            .constants = i == 0 ? constants : std::array<u32, 2>{},
            .snapshot = snapshots[i],
        });
    }
    return snapshots.front();
}

void RasterizerVulkan::RecordArrayGroupCheck(
    const std::shared_ptr<NativeIndirectBufferVulkan>& grouped, GPUVAddr source, DAddr device) {
    static constexpr u32 SOURCE_SIZE = 2 * sizeof(u32);
    static constexpr size_t MAX_CHECKS = 4096;
    // The copy CaptureNative would make now, deferred to the pass's end with the other captures
    // made in a pass (FlushNativeIndirectCaptures): nothing breaks the pass for it, so the pass
    // window it checks stays open. Until that end no recorded work writes the source: a draw that
    // may write memory ends the pass first (PrepareDraw), and any other such work is outside a
    // pass. Its obtain changes nothing a hit did not already rule out: a hit's cache bytes have no
    // CPU write to sync and lie in a buffer (no join), its direct window is open.
    const u64 serial = scheduler.PassWindowSerial();
    VkBuffer source_buffer;
    u64 offset;
    if (const auto direct = buffer_cache.ObtainDirectRead(source, SOURCE_SIZE)) {
        source_buffer = direct->first;
        offset = direct->second;
    } else {
        const auto [buffer, buffer_offset] = buffer_cache.ObtainBuffer(
            source, SOURCE_SIZE, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
            VideoCommon::ObtainBufferOperation::DoNothing);
        buffer->MarkUsage(buffer_offset, SOURCE_SIZE);
        source_buffer = buffer->Handle();
        offset = buffer_offset;
    }
    std::shared_ptr<NativeIndirectBufferVulkan> check = AcquireNativeSnapshot(8 * sizeof(u32));
    // The grouped copy's layout: count to words 0 and 4, first to word 2.
    for (const auto [from, to] : {std::pair<u64, u64>{0, 0}, {4, 8}, {0, 16}}) {
        pending_native_captures.push_back({
            .src = source_buffer,
            .dst = check->staging.buffer,
            .copy = {.srcOffset = offset + from, .dstOffset = check->staging.offset + to, .size = 4},
        });
    }
    if (!scheduler.IsRenderPassActive()) {
        FlushNativeIndirectCaptures();
    }
    check->completion_tick = scheduler.CurrentTick();
    check->sequence = ++native_capture_sequence;
    check->id = check->sequence;
    if (scheduler.PassWindowSerial() != serial) {
        static bool logged{};
        if (!std::exchange(logged, true)) {
            LOG_WARNING(Render_Vulkan, "Array capture group verify: the check's obtain at {:#x} "
                        "moved the pass window", source);
        }
    }
    if (array_group_checks.size() >= MAX_CHECKS) {
        array_group_checks.erase(array_group_checks.begin());
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::ArrayGroupVerifyDropped);
    }
    array_group_checks.push_back({grouped, std::move(check), source, device});
}

void RasterizerVulkan::PollArrayGroupChecks() {
    namespace Perf = VideoCommon::Nx2Perf;
    // In capture order; the first check not done stops the poll (a later one is not either).
    size_t done = 0;
    for (; done < array_group_checks.size(); ++done) {
        const ArrayGroupCheck& pending = array_group_checks[done];
        std::array<u32, 8> check{};
        std::array<u32, 8> grouped{};
        if (!TryReadNativeIndirectParameters(pending.check, check) ||
            !TryReadNativeIndirectParameters(pending.grouped, grouped)) {
            break;
        }
        Perf::Add(pending.hoist ? Perf::Counter::CaptureHoistVerifyChecks
                                : Perf::Counter::ArrayGroupVerified);
        if (grouped[0] == check[0] && grouped[2] == check[2] && grouped[4] == check[4]) {
            continue;
        }
        if (pending.hoist) {
            Perf::Add(Perf::Counter::CaptureHoistVerifyMismatch);
            static u32 hoist_logged{};
            if (hoist_logged++ < 16) {
                LOG_ERROR(Render_Vulkan,
                          "Array capture hoist mismatch at {:#x} (device {:#x}): hoisted words "
                          "[{:#x},{:#x},{:#x}] in-place [{:#x},{:#x},{:#x}]",
                          pending.source, pending.device, grouped[0], grouped[2], grouped[4],
                          check[0], check[2], check[4]);
            }
            continue;
        }
        Perf::Add(Perf::Counter::ArrayGroupMismatch);
        static u32 logged{};
        if (logged++ < 16) {
            LOG_ERROR(Render_Vulkan,
                      "Array capture group mismatch at {:#x} (device {:#x}): grouped words "
                      "[{:#x},{:#x},{:#x}] ungrouped [{:#x},{:#x},{:#x}]",
                      pending.source, pending.device, grouped[0], grouped[2], grouped[4],
                      check[0], check[2], check[4]);
        }
    }
    array_group_checks.erase(array_group_checks.begin(),
                             array_group_checks.begin() + static_cast<std::ptrdiff_t>(done));
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> RasterizerVulkan::CaptureNative(
    GPUVAddr source, u32 byte_size, const std::array<u32, 2>* array) {
    // The copy reads one device range from the first page's address: the source must map to
    // device pages contiguous with it (else the caller takes the CPU read).
    if (!byte_size || byte_size > 1024 * 1024 || byte_size % sizeof(u32) ||
        !gpu_memory->IsContinuousRange(source, byte_size))
        return {};
    gpu_memory->FlushCaching();
    std::scoped_lock lock{buffer_cache.mutex};
    // Parameters a direct shader writes are copied from their window (in order on the GPU).
    VkBuffer source_buffer;
    u64 offset;
    if (const auto direct = buffer_cache.ObtainDirectRead(source, byte_size)) {
        source_buffer = direct->first;
        offset = direct->second;
    } else {
        const auto [buffer, buffer_offset] = buffer_cache.ObtainBuffer(
            source, byte_size, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
            VideoCommon::ObtainBufferOperation::DoNothing);
        buffer->MarkUsage(buffer_offset, byte_size);
        source_buffer = buffer->Handle();
        offset = buffer_offset;
    }
    // An array draw's command: VkDrawIndirectCommand {count, instances, first, base instance},
    // then VkDrawMeshTasksIndirectCommandEXT {count, 1, 1} for a mesh pipeline.
    const u32 staging_size = array ? 8 * sizeof(u32) : byte_size;
    const auto snapshot = AcquireNativeSnapshot(staging_size);
    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteRbIndirectCapture};
    if (array) {
        // The draw reading it follows at once: the copy must run before it, not at the pass's
        // end. The host writes the constants; the GPU copies count and first into place.
        u32* const words = reinterpret_cast<u32*>(snapshot->staging.mapped_span.data());
        words[1] = (*array)[0];
        words[3] = (*array)[1];
        words[5] = 1;
        words[6] = 1;
        words[7] = 0;
        const std::array<VkBufferCopy, 3> regions{{
            {.srcOffset = offset, .dstOffset = snapshot->staging.offset, .size = 4},
            {.srcOffset = offset + 4, .dstOffset = snapshot->staging.offset + 8, .size = 4},
            {.srcOffset = offset, .dstOffset = snapshot->staging.offset + 16, .size = 4},
        }};
        // EDEN_NX2_RP_KEEP_CAPTURE: in the active pass's slot when nothing that may write guest
        // memory was recorded since its begin (a CPU write the obtain synced into the source is
        // either in the upload command buffer, in the slot, where this copy then conflicts, or
        // ended the pass).
        if (VideoCommon::Nx2Perf::AbOn(VideoCommon::Nx2Perf::rp_keep_capture) &&
            scheduler.IsRenderPassActive()) {
            if (scheduler.PassSlotOpen() && !scheduler.PassSlotWindowOpen()) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpkCapWindow);
            } else if (scheduler.TryPassSlotCopy(source_buffer, snapshot->staging.buffer, regions,
                                                 false)) {
                VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpkCapSlot);
                snapshot->completion_tick = scheduler.CurrentTick();
                snapshot->sequence = ++native_capture_sequence;
                snapshot->id = snapshot->sequence;
                return snapshot;
            }
        }
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
        scheduler.Record([src = source_buffer, dst = snapshot->staging.buffer, src_offset = offset,
                          dst_offset = snapshot->staging.offset](vk::CommandBuffer cmdbuf) {
            static constexpr VkMemoryBarrier READ_BARRIER{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            };
            static constexpr VkMemoryBarrier COMMAND_BARRIER{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT,
            };
            const std::array<VkBufferCopy, 3> copies{{
                {.srcOffset = src_offset, .dstOffset = dst_offset, .size = 4},
                {.srcOffset = src_offset + 4, .dstOffset = dst_offset + 8, .size = 4},
                {.srcOffset = src_offset, .dstOffset = dst_offset + 16, .size = 4},
            }};
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
            cmdbuf.CopyBuffer(src, dst, copies);
            // Later shader writes to the source wait for the copies (write-after-read).
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_HOST_BIT |
                                       vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                   0, COMMAND_BARRIER);
        });
    } else {
        // Inside a render pass the copy waits for the pass to end (FlushNativeIndirectCaptures):
        // every operation that could change the parameters ends the pass first, and the end
        // always precedes the submit that completion_tick names.
        pending_native_captures.push_back({
            .src = source_buffer,
            .dst = snapshot->staging.buffer,
            .copy = {.srcOffset = offset, .dstOffset = snapshot->staging.offset, .size = byte_size},
        });
        if (!scheduler.IsRenderPassActive()) {
            FlushNativeIndirectCaptures();
        }
    }
    snapshot->completion_tick = scheduler.CurrentTick();
    snapshot->sequence = ++native_capture_sequence;
    snapshot->id = snapshot->sequence;
    return snapshot;
}

void RasterizerVulkan::FlushNativeIndirectCaptures() {
    if (pending_native_captures.empty()) {
        return;
    }
    scheduler.Record([captures = std::move(pending_native_captures)](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        static constexpr VkMemoryBarrier HOST_READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
        for (const PendingNativeCapture& capture : captures) {
            cmdbuf.CopyBuffer(capture.src, capture.dst, capture.copy);
        }
        // Later shader writes to the sources wait for the copies (write-after-read).
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT | vk::PIPELINE_STAGE_GRAPHICS_COMPUTE, 0,
                               HOST_READ_BARRIER);
    });
    pending_native_captures.clear();
}

bool RasterizerVulkan::ReadNativeIndirectDimensions(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& handle, std::span<u32, 3> output) {
    return ReadNativeIndirectParameters(handle, output);
}

bool RasterizerVulkan::TryReadNativeIndirectParameters(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& handle, std::span<u32> output) {
    if (!handle)
        return false;
    const auto snapshot = std::static_pointer_cast<NativeIndirectBufferVulkan>(handle);
    if (snapshot->owner.lock() != native_indirect_lifetime ||
        output.size_bytes() > snapshot->byte_size)
        return false;
    if (snapshot->sequence > native_host_visible_sequence) {
        if (!scheduler.IsFree(snapshot->completion_tick)) {
            // An unsubmitted command buffer cannot have completed. Polling never submits
            // or waits: the recording thread may still be constructing this same batch.
            if (snapshot->completion_tick >= scheduler.CurrentTick())
                return false;
            scheduler.GetMasterSemaphore().Refresh();
            if (!scheduler.IsFree(snapshot->completion_tick))
                return false;
        }
        // Capture records host visibility before its completion tick is signaled.
        native_host_visible_sequence = snapshot->sequence;
    }
    std::memcpy(output.data(), snapshot->staging.mapped_span.data(), output.size_bytes());
    return true;
}

bool RasterizerVulkan::ReadNativeIndirectParameters(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& handle, std::span<u32> output) {
    if (!handle)
        return false;
    const auto snapshot = std::static_pointer_cast<NativeIndirectBufferVulkan>(handle);
    if (snapshot->owner.lock() != native_indirect_lifetime ||
        output.size_bytes() > snapshot->byte_size)
        return false;
    if (snapshot->sequence > native_host_visible_sequence) {
        using namespace VideoCommon::Nx2Perf;
        ReadbackSiteScope readback_site{ReadbackSite::Indirect};
        const u64 tick = snapshot->completion_tick;
        const u64 current = scheduler.CurrentTick();
        if (TryReadNativeIndirectParameters(handle, output)) {
            Readback(ReadbackSite::Indirect, ReadbackWait::Free);
            buffer_cache_runtime.TraceReadback("indirect", ReadbackWait::Free, 0,
                                               output.size_bytes(), tick, current, 0);
            return true;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto elapsed_us = [&start] {
            return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count());
        };
        if (tick < current) {
            // Submitted: its render pass ended (and the capture was recorded, with its HOST
            // barrier) before that submit, and every command buffer ends with a host barrier.
            if (!scheduler.Wait(tick)) [[unlikely]] {
                return false;
            }
            const u64 us = elapsed_us();
            Readback(ReadbackSite::Indirect, ReadbackWait::Wait);
            Add(Counter::RbWaitUs, us);
            Add(Counter::RbWaitLag, current - tick);
            buffer_cache_runtime.TraceReadback("indirect", ReadbackWait::Wait, 0,
                                               output.size_bytes(), tick, current, us);
            // Captures are numbered in recording order: all up to this one are in command
            // buffers up to its tick.
            native_host_visible_sequence = snapshot->sequence;
        } else {
            BreakSite nx2_site{Counter::SiteRbIndirectRead};
            scheduler.RequestOutsideRenderPassOperationContext(BreakReason::Readback);
            scheduler.Record([](vk::CommandBuffer cmdbuf) {
                static constexpr VkMemoryBarrier host_read{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       VK_PIPELINE_STAGE_HOST_BIT, 0, host_read);
            });
            if (!scheduler.Finish()) [[unlikely]] {
                return false;
            }
            const u64 us = elapsed_us();
            Readback(ReadbackSite::Indirect, ReadbackWait::Flush);
            Add(Counter::RbFlushUs, us);
            buffer_cache_runtime.TraceReadback("indirect", ReadbackWait::Flush, 0,
                                               output.size_bytes(), tick, current, us);
            native_host_visible_sequence = native_capture_sequence;
        }
    }
    std::memcpy(output.data(), snapshot->staging.mapped_span.data(), output.size_bytes());
    return true;
}

bool RasterizerVulkan::CopyNativeIndirectDimensions(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& handle, GPUVAddr destination,
    bool* direct_guest) {
    // EDEN_NX2_COH_CENSUS: a guest operation of its own; its copy out of the snapshot is the
    // guest's write of those 12 bytes (to the oracle a copy from a staging buffer is an upload)
    CohSnapshotCopy(handle, destination);
    // The copy writes one device range from the first page's address: a destination that is not
    // device-contiguous takes the caller's inline write.
    if (!handle || !gpu_memory->IsContinuousRange(destination, 12))
        return false;
    const auto snapshot = std::static_pointer_cast<NativeIndirectBufferVulkan>(handle);
    if (snapshot->owner.lock() != native_indirect_lifetime)
        return false;
    gpu_memory->FlushCaching();
    std::scoped_lock lock{buffer_cache.mutex};
    // The destination is marked written before the copy is recorded.
    SCOPE_EXIT {
        scheduler.SubmitIfRequested(); // after the window closes, the copy recorded
    };
    scheduler.OpenRecordWindow();
    SCOPE_EXIT {
        scheduler.CloseRecordWindow();
    };
    // D3.2: over direct pages, onto the GPU timeline into guest memory (not their pages made
    // direct here: command data the DMA pusher reads lives near these words).
    if (const std::optional<DAddr> dst = gpu_memory->GpuToCpuAddress(destination);
        dst && gpu_memory->MaxContinuousRange(destination, 12) >= 12 &&
        VideoCommon::Nx2Direct::Pages::AllIn(*dst, 12) &&
        buffer_cache.WriteGuest(*dst, 12, [&](const auto& slice) {
            buffer_cache_runtime.Direct().RecordCopyToSlice(snapshot->staging.buffer,
                                                           snapshot->staging.offset, slice, 12);
        }, false, BufferCache::GuestWriteKind::Snapshot)) {
        VideoCommon::Coh::EmitRange(VideoCommon::Coh::ViewDirect, VideoCommon::Coh::KindDma, true,
                                    *dst, 12); // EDEN_NX2_COH
        if (direct_guest != nullptr) {
            *direct_guest = true;
        }
        return true;
    }
    if (direct_guest != nullptr) {
        *direct_guest = false;
    }
    const auto [buffer, offset] = buffer_cache.ObtainBuffer(
        destination, 12, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
        VideoCommon::ObtainBufferOperation::MarkAsWritten);
    buffer->MarkUsage(offset, 12);
    if (VideoCommon::Nx2Perf::enabled) {
        VideoCommon::Nx2Inline::NoteDimsCopy(
            gpu_memory->GpuToCpuAddress(destination).value_or(0),
            VideoCommon::Nx2Inline::source == VideoCommon::Nx2Inline::Source::Qmd);
    }
    VideoCommon::Nx2Perf::UploadSiteScope site{VideoCommon::Nx2Perf::UploadSite::IndirectCopy};
    const std::array copies{VideoCommon::BufferCopy{
        .src_offset = snapshot->staging.offset,
        .dst_offset = offset,
        .size = 12,
    }};
    buffer_cache_runtime.CopyBuffer(buffer->Handle(), snapshot->staging.buffer, copies, true,
                                    VideoCommon::Nx2Perf::BreakReason::Upload);
    return true;
}

void RasterizerVulkan::DispatchCompute() {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Compute};
    using CsPhaseScope = VideoCommon::Nx2Perf::CsPhaseScope;
    using CsPhase = VideoCommon::Nx2Perf::CsPhase;
    VideoCommon::Nx2Perf::CsDispatchTimer cs_timer; // EDEN_NX2_DRAWPREP_STATS: cs_*
    // Provenance (nx2_prov.h): one dsp record per attempt, whatever the outcome.
    static const bool prov_enabled = VideoCommon::Prov::Enabled();
    if (prov_enabled) {
        Nx2DrawTraceActive();
    }
    const bool prov = VideoCommon::Prov::On();
    const ComputePipeline* prov_pipeline{};
    std::string prov_reason;
    std::string_view prov_why;
    bool prov_dispatched{};
    bool prov_split{};
    if (prov) {
        VideoCommon::Prov::CurrentWriter() = VideoCommon::Prov::NextSeq();
        VideoCommon::Prov::ClearBindings();
    }
    SCOPE_EXIT {
        if (prov) {
            ProvRecordDispatch(prov_pipeline, prov_why, prov_dispatched, prov_split);
        }
    };
    {
        CsPhaseScope cs_phase{CsPhase::Flush};
        FlushWork();
        gpu_memory->FlushCaching();
    }

    ComputePipeline* pipeline{};
    try {
        pipeline = pipeline_cache.CurrentComputePipeline();
    } catch (const Shader::Exception&) {
        // A program that fails to translate: the engine drops the dispatch.
        if (prov) {
            prov_reason = fmt::format("rejected {:#x}", kepler_compute->regs.code_loc.Address());
            prov_why = prov_reason;
        }
        throw;
    }
    if (!pipeline) {
        prov_why = "no pipeline";
        if (kepler_compute->IsNativeMode()) throw Shader::RuntimeError("Native compute pipeline unavailable");
        return;
    }
    prov_pipeline = pipeline;
    if (VideoCommon::g_prep_publish.load(std::memory_order_relaxed)) [[unlikely]] {
        u64 mapping_gen{};
        const auto deps{pipeline_cache.PrepComputeDeps(mapping_gen)};
        VideoCommon::PrepPublishCompute(*kepler_compute, *gpu_memory, pipeline->Info(), deps,
                                        mapping_gen);
        if (pipeline_cache.ComputeStoreFree() && InfoWritesMemory(pipeline->Info())) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepNostoreContradict);
        }
    }
    {
        // EDEN_NX2_SKIP_CSHASH=<hex>[,<hex>...]: drop dispatches of those compute shaders (debug aid).
        static const std::vector<u64> skip_cs = [] {
            std::vector<u64> list;
            if (const char* value = std::getenv("EDEN_NX2_SKIP_CSHASH")) {
                for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                    list.push_back(std::strtoull(value, &end, 16));
                    if (end == value) break;
                }
            }
            return list;
        }();
        if (Nx2DrawTraceActive()) {
            LOG_INFO(HW_GPU, "DT p={} CS ch={:016x} native={}", Core::g_nx2_present_count.load(),
                     pipeline->ShaderHash(), kepler_compute->IsNativeMode());
        }
        Core::g_nx2_current_cs_hash.store(pipeline->ShaderHash(), std::memory_order_relaxed);

        if (!skip_cs.empty() &&
            std::find(skip_cs.begin(), skip_cs.end(), pipeline->ShaderHash()) != skip_cs.end()) {
            prov_why = "EDEN_NX2_SKIP_CSHASH";
            return;
        }
    }
    // EDEN_NX2_READBACK_CSHASH=<hex>[,...]: inside the draw trace window, after a dispatch of
    // those compute shaders wait for the GPU and log the storage buffers they bound (diagnostic).
    static const std::string readback_list = [] {
        const char* value = std::getenv("EDEN_NX2_READBACK_CSHASH");
        return std::string{value ? value : ""};
    }();
    const bool nx2_readback = !readback_list.empty() && Nx2DrawTraceActive() &&
        readback_list.find(fmt::format("{:016x}", pipeline->ShaderHash())) != std::string::npos;
    Core::g_nx2_cs_rb_count.store(0);
    Core::g_nx2_cs_readback_on.store(nx2_readback);
    const u64 nx2_rb_hash = pipeline->ShaderHash();
    SCOPE_EXIT {
        Core::g_nx2_cs_readback_on.store(false);
        if (!nx2_readback) return;
        if (!scheduler.Finish()) return;
        const u32 count = Core::g_nx2_cs_rb_count.load();
        const u64 present = Core::g_nx2_present_count.load();
        LOG_INFO(HW_GPU, "DT p={} RB cs={:016x} buffers={}", present, nx2_rb_hash, count);
        for (u32 i = 0; i < count; ++i) {
            const u64 va = Core::g_nx2_cs_rb_va[i].load();
            const u64 size = (std::min<u64>)(Core::g_nx2_cs_rb_size[i].load(), 0x2000);
            gpu_memory->FlushRegion(va, size, VideoCommon::CacheType::BufferCache);
            std::vector<u32> words(size / 4);
            gpu_memory->ReadBlockUnsafe(va, words.data(), words.size() * 4);
            LOG_INFO(HW_GPU, "DT p={} RB cs={:016x} buf={} va={:#x} size={:#x} w={}", present,
                     nx2_rb_hash, i, va, Core::g_nx2_cs_rb_size[i].load(), Core::g_nx2_cs_rb_written[i].load());
            // EDEN_NX2_READBACK_STATS=1: also the whole binding (up to 64 MiB) as fp16 values in
            // 16 bands: NaN/Inf, zeros, largest finite magnitude.
            if (static const bool stats = std::getenv("EDEN_NX2_READBACK_STATS") != nullptr; stats) {
                const u64 full = (std::min<u64>)(Core::g_nx2_cs_rb_size[i].load(), 64ULL << 20) & ~3ULL;
                gpu_memory->FlushRegion(va, full, VideoCommon::CacheType::BufferCache);
                std::vector<u16> halves(full / 2);
                gpu_memory->ReadBlockUnsafe(va, halves.data(), full);
                std::string bands;
                for (u32 band = 0; band < 16; ++band) {
                    const size_t begin = halves.size() * band / 16, end = halves.size() * (band + 1) / 16;
                    size_t bad = 0, zero = 0;
                    u16 largest = 0;
                    for (size_t h = begin; h < end; ++h) {
                        const u16 value = halves[h] & 0x7fff;
                        if (value >= 0x7c00) ++bad;
                        else if (value == 0) ++zero;
                        else largest = (std::max)(largest, value);
                    }
                    bands += fmt::format(" [{} bad={} zero={}% max={:04x}]", band, bad,
                                         end > begin ? zero * 100 / (end - begin) : 0, largest);
                }
                LOG_INFO(HW_GPU, "DT p={} RBS cs={:016x} buf={} va={:#x} bytes={:#x}{}", present,
                         nx2_rb_hash, i, va, full, bands);
            }
            u32 lines = 0;
            for (size_t off = 0; off + 8 <= words.size() && lines < 96; off += 8) {
                bool nonzero = false;
                for (size_t k = 0; k < 8; ++k) nonzero |= words[off + k] != 0;
                if (!nonzero) continue;
                ++lines;
                LOG_INFO(HW_GPU, "DT p={} RBD cs={:016x} buf={} +{:#06x}: {:08x}", present, nx2_rb_hash, i,
                         off * 4, fmt::join(words.begin() + off, words.begin() + off + 8, " "));
            }
        }
    };
    HostDumpDispatch(pipeline->ShaderHash(), false); // EDEN_NX2_HOSTDUMP
    CohBeforeOp(nullptr, pipeline->ShaderHash());    // EDEN_NX2_COH_CENSUS
    std::scoped_lock lock{texture_cache.mutex, buffer_cache.mutex};
    const auto indirect_address = kepler_compute->GetIndirectComputeAddress();
    std::optional<StagingBufferRef> native_dimensions;
    if (indirect_address && kepler_compute->IsNativeMode()) {
        VkBuffer source_buffer;
        u64 offset;
        if (const auto direct = buffer_cache.ObtainDirectRead(*indirect_address, 12)) {
            source_buffer = direct->first;
            offset = direct->second;
        } else {
            const auto [buffer, buffer_offset] = buffer_cache.ObtainBuffer(
                *indirect_address, 12, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
                VideoCommon::ObtainBufferOperation::DoNothing);
            buffer->MarkUsage(buffer_offset, 12);
            source_buffer = buffer->Handle();
            offset = buffer_offset;
        }
        native_dimensions = staging_pool.Request(12, MemoryUsage::DeviceLocal);
        if (!native_dispatch_pass) {
            native_dispatch_pass.emplace(device, scheduler, descriptor_pool,
                                          compute_pass_descriptor_queue);
        }
        native_dispatch_pass->Normalize(source_buffer, static_cast<u32>(offset),
                                        native_dimensions->buffer,
                                        device.GetMaxComputeWorkGroupCount());
    }
    if (VideoCommon::PageCensus::On()) [[unlikely]] {
        VideoCommon::PageCensus::SetComputeShader(pipeline->ShaderHash());
    }
    // Configure opens the record window (buffer uses and writes noted before the dispatch is
    // recorded); closed when this returns, after the dispatch is recorded.
    const u32 record_window_depth = scheduler.RecordWindowDepth();
    SCOPE_EXIT {
        // After the window closes (scope exits run in reverse): an early submit its writes asked
        // for (BufferCache::NoteGpuMark), now that the dispatch is recorded.
        scheduler.SubmitIfRequested();
    };
    SCOPE_EXIT {
        scheduler.CloseRecordWindowsTo(record_window_depth);
    };
    if (pipeline->BuildFailed()) {
        NoteFailedDispatch(pipeline->ShaderHash());
        prov_why = "pipeline build failed";
        return;
    }
    if (!pipeline->Configure(*kepler_compute, *gpu_memory, scheduler, buffer_cache,
                             texture_cache)) {
        prov_why = "configure failed";
        if (kepler_compute->IsNativeMode()) throw Shader::RuntimeError("Native compute resources unavailable");
        return;
    }

    const auto& qmd{kepler_compute->launch_description};
    if (indirect_address) {
        VkBuffer indirect_buffer;
        VkDeviceSize indirect_offset;
        if (native_dimensions) {
            indirect_buffer = native_dimensions->buffer;
            indirect_offset = native_dimensions->offset;
        } else if (const auto direct = buffer_cache.ObtainDirectRead(*indirect_address, 12)) {
            indirect_buffer = direct->first;
            indirect_offset = direct->second;
        } else {
            const auto [buffer, offset] = buffer_cache.ObtainBuffer(
                *indirect_address, 12, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
                VideoCommon::ObtainBufferOperation::DoNothing);
            buffer->MarkUsage(offset, 12);
            indirect_buffer = buffer->Handle();
            indirect_offset = offset;
        }
        if (pipeline->SplitFirstWorkgroup()) {
            // The grid is unknown here: workgroup 0 runs together with the others.
            const u64 hash = pipeline->ShaderHash();
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::FirstWgUnsplitIndirect, hash,
                [&] { return fmt::format("{:016x}", hash); },
                [] { return std::string{"indirect dispatch: first workgroup not split"}; });
        }
        // The pre-barrier below orders earlier dispatches; later non-dispatch work gets the
        // scheduler's post-dispatch barrier.
        {
            CsPhaseScope cs_phase{CsPhase::Barrier};
            scheduler.SkipComputeWritesBarrier();
            scheduler.RequestOutsideRenderPassOperationContext(
                VideoCommon::Nx2Perf::BreakReason::GuestCompute);
            (void)scheduler.PrepareGuestDispatch(true);
        }
        if (scheduler.DepRecording()) [[unlikely]] {
            scheduler.DepSetSites(pipeline->CohSites()); // EDEN_NX2_COH_CENSUS
            scheduler.DepAttach(true); // EDEN_NX2_DEP_CENSUS
        }
        scheduler.Record([pipeline, indirect_buffer, indirect_offset](vk::CommandBuffer cmdbuf) {
            // EDEN_NX2_DEP_EDGES: the attached accesses are this dispatch's only, also if skipped
            SCOPE_EXIT {
                VideoCommon::DepCensus::WorkerDispatchDone();
            };
            if (!pipeline->IsBound()) [[unlikely]] {
                NoteFailedDispatch(pipeline->ShaderHash());
                return;
            }
            static constexpr VkMemoryBarrier indirect_read{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_SHADER_WRITE_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, indirect_read);
            cmdbuf.DispatchIndirect(indirect_buffer, indirect_offset);
        });
        {
            CsPhaseScope cs_phase{CsPhase::Barrier};
            scheduler.MarkComputeWrites();
        }
        {
            CsPhaseScope cs_phase{CsPhase::Sync};
            buffer_cache.FlushWriteBacks(false); // D3.3 S5: shadow writers' written bytes
        }
        if (WriteBoundCheck::Enabled()) [[unlikely]] {
            WriteBoundCheck::OnDispatch(scheduler);
        }
        CohCommitDispatch(nullptr, nullptr); // EDEN_NX2_COH: the grid is the GPU's: it may write
        HostDumpDispatch(pipeline->ShaderHash(), true); // EDEN_NX2_HOSTDUMP
        prov_dispatched = true;
        return;
    }
    const std::array<u32, 3> dim{qmd.grid_dim_x, qmd.grid_dim_y, qmd.grid_dim_z};
    const std::array<u32, 3> max_dim{device.GetMaxComputeWorkGroupCount()};
    if (dim[0] > max_dim[0] || dim[1] > max_dim[1] || dim[2] > max_dim[2]) {
        const u64 hash = pipeline->ShaderHash();
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::ComputeGridLimitDrop, hash,
            [&] { return fmt::format("{:016x}", hash); },
            [&] {
                return fmt::format("grid {}x{}x{} above the device limit {}x{}x{}: dispatch "
                                   "dropped",
                                   dim[0], dim[1], dim[2], max_dim[0], max_dim[1], max_dim[2]);
            });
        prov_why = "grid above the device limit";
        return;
    }
    // The dispatch is recorded below: its storage image writes are real, unless it still waits
    // for its build. (Not an indirect one above, whose grid only the GPU has.)
    CommitDispatchWrites(*pipeline, dim);
    {
        CsPhaseScope cs_phase{CsPhase::Barrier};
        scheduler.SkipComputeWritesBarrier();
        scheduler.RequestOutsideRenderPassOperationContext(
            VideoCommon::Nx2Perf::BreakReason::GuestCompute);
        // Also classifies the barrier (nx2perf hz_*); the windows end at any other recorded work.
        const bool pre_barrier = scheduler.PrepareGuestDispatch(false);
        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            // WRITE too: back-to-back dispatches writing the same resource need a WAW dependency.
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        if (pre_barrier) {
            scheduler.RecordNoAccess([](vk::CommandBuffer cmdbuf) {
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, READ_BARRIER);
            });
        }
    }
    // First-workgroup split (vk_compute_pipeline.cpp): those shaders initialise memory from
    // workgroup 0 only that the other workgroups' atomics then use; NVIDIA runs CTA 0 first,
    // other GPUs need not. Run workgroup 0 alone, then the rest as up to three disjoint
    // dispatch-base regions. Only when one matched write's guard is proven for the axes the
    // grid spans.
    bool split{};
    if (pipeline->SplitFirstWorkgroup() && u64{dim[0]} * dim[1] * dim[2] > 1) {
        const u8 masks = pipeline->SplitFirstWorkgroupAxisMasks();
        u32 spanned = 0;
        for (u32 axis = 0; axis < 3; ++axis) {
            spanned |= dim[axis] > 1 ? 1U << axis : 0U;
        }
        const bool covered = ((masks >> spanned) & 1) != 0;
        const auto log_once = [hash = pipeline->ShaderHash()](std::vector<u64>& logged) {
            if (std::find(logged.begin(), logged.end(), hash) != logged.end()) {
                return false;
            }
            logged.push_back(hash);
            return true;
        };
        if (!covered) {
            const u64 hash = pipeline->ShaderHash();
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::FirstWgUnsplitAxis, hash,
                [&] { return fmt::format("{:016x}", hash); },
                [&] {
                    return fmt::format("first workgroup not split, axis unconstrained (grid "
                                       "{}x{}x{}, proven axis masks {:#x})",
                                       dim[0], dim[1], dim[2], masks);
                });
        } else {
            split = true;
            static std::vector<u64> split_logged;
            if (log_once(split_logged)) {
                LOG_INFO(Render_Vulkan, "Compute shader {:016x}: splitting first workgroup "
                         "(grid {}x{}x{})", pipeline->ShaderHash(), dim[0], dim[1], dim[2]);
            }
        }
    }
    if (split) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FirstWgSplits);
    }
    if (scheduler.DepRecording()) [[unlikely]] {
        scheduler.DepSetSites(pipeline->CohSites()); // EDEN_NX2_COH_CENSUS
        scheduler.DepAttach(true, split); // EDEN_NX2_DEP_CENSUS
    }
    // Its accesses are in the scheduler's windows (PrepareGuestDispatch)
    scheduler.RecordNoAccess([pipeline, dim, split](vk::CommandBuffer cmdbuf) {
        // EDEN_NX2_DEP_EDGES: the attached accesses are this dispatch's (all its calls), also if
        // skipped
        SCOPE_EXIT {
            VideoCommon::DepCensus::WorkerDispatchDone();
        };
        if (!pipeline->IsBound()) [[unlikely]] {
            NoteFailedDispatch(pipeline->ShaderHash());
            return;
        }
        if (!split) {
            cmdbuf.Dispatch(dim[0], dim[1], dim[2]);
            return;
        }
        static constexpr VkMemoryBarrier FIRST_WG_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        cmdbuf.Dispatch(1, 1, 1);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, FIRST_WG_BARRIER);
        // The rest of row 0, the rest of slice 0, then the other slices.
        if (dim[0] > 1) {
            cmdbuf.DispatchBase(1, 0, 0, dim[0] - 1, 1, 1);
        }
        if (dim[1] > 1) {
            cmdbuf.DispatchBase(0, 1, 0, dim[0], dim[1] - 1, 1);
        }
        if (dim[2] > 1) {
            cmdbuf.DispatchBase(0, 0, 1, dim[0], dim[1], dim[2] - 1);
        }
    });
    {
        CsPhaseScope cs_phase{CsPhase::Barrier};
        scheduler.MarkComputeWrites();
    }
    {
        CsPhaseScope cs_phase{CsPhase::Sync};
        buffer_cache.FlushWriteBacks(false); // D3.3 S5: shadow writers' written bytes
    }
    if (WriteBoundCheck::Enabled()) [[unlikely]] {
        WriteBoundCheck::OnDispatch(scheduler);
    }
    HostDumpDispatch(pipeline->ShaderHash(), true); // EDEN_NX2_HOSTDUMP
    prov_dispatched = true;
    prov_split = split;

    // Log compute dispatch
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string params = fmt::format("groupCountX={}, groupCountY={}, groupCountZ={}",
            dim[0], dim[1], dim[2]);
        GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
            "vkCmdDispatch", params, VK_SUCCESS);
    }
}

void RasterizerVulkan::ResetCounter(VideoCommon::QueryType type) {
    switch (type) {
    case VideoCommon::QueryType::ZPassPixelCount64:
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclResets);
        if (std::exchange(occlusion_epoch_open, false) && !occlusion_epoch_reported) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclResetBeforeObserve);
        }
        zpass_reported_since_reset = false;
        query_cache.CounterReset(type);
        return;
    case VideoCommon::QueryType::StreamingByteCount:
    case VideoCommon::QueryType::StreamingPrimitivesSucceeded:
    case VideoCommon::QueryType::VtgPrimitivesOut:
        query_cache.CounterReset(type);
        return;
    default:
        LOG_DEBUG(Render_Vulkan, "Unimplemented counter reset={}", type);
        return;
    }
}

void RasterizerVulkan::Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
                             VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) {
    VideoCommon::GpuCensus::Scope census_scope{VideoCommon::GpuCensus::Key::QueryReports,
                                               VideoCommon::GpuCensus::Key::QueryReportNs};
    VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Query, gpu_addr,
                               True(flags & VideoCommon::QueryPropertiesFlags::HasTimeout) ? 16 : 4);
    if (type == VideoCommon::QueryType::ZPassPixelCount64) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclReports);
        occlusion_epoch_reported = true;
        zpass_reported_since_reset = true;
    }
    query_cache.CounterReport(gpu_addr, type, flags, payload, subreport);
}

std::optional<u32> RasterizerVulkan::PendingSemaphoreRelease(DAddr addr) {
    return query_cache.PendingRelease(addr);
}

void RasterizerVulkan::PublishPrepSignature(bool is_indexed) {
    if (!VideoCommon::g_prep_publish.load(std::memory_order_relaxed) ||
        VideoCommon::PrepGraphicsPublished(*maxwell3d)) {
        return;
    }
    // As PrepareDraw before its lookup: CPU writes into programs are applied (a rewritten
    // program is looked up again, not taken from the cache).
    gpu_memory->FlushCaching();
    if (!is_indexed && maxwell3d->GetNativeMacroEngine().native_turing &&
        IndirectResetProgram(*maxwell3d, *gpu_memory)) {
        // As PrepareDraw publishes it: its stores are not a storage buffer's.
        VideoCommon::PrepPublishGraphics(*maxwell3d, {}, true, 0, 0, {}, 0);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepSigPublishedDropped);
        return;
    }
    // Looked up only: a draw that is not made binds no pipeline (and blocks on none).
    const auto stages = pipeline_cache.FindPrepStageInfos();
    if (!stages) {
        // No signature from nothing: the program set stays unknown (wildcards) until its infos
        // are known; the next dropped draw of the set looks again.
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepSigDroppedLookupMiss);
        VideoCommon::PrepGraphicsMissed(*maxwell3d, VideoCommon::PrepSigMiss::Dropped);
        return;
    }
    VideoCommon::PrepPublishGraphics(*maxwell3d, stages->infos, false, stages->configured_stages,
                                     stages->replaced_stages, stages->deps, stages->mapping_gen);
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepSigPublishedDropped);
}

void RasterizerVulkan::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                                 u32 size) {
    buffer_cache.BindGraphicsUniformBuffer(stage, index, gpu_addr, size);
}

void Vulkan::RasterizerVulkan::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    buffer_cache.DisableGraphicsUniformBuffer(stage, index);
}

void RasterizerVulkan::FlushAll() {}

void RasterizerVulkan::FlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (addr == 0 || size == 0) {
        return;
    }
    // Downloads must not land over CPU writes whose invalidation is still queued. Callers may hold
    // one cache lock: only when both are free.
    ApplyDeferredCpuWrites(false);
    VideoCommon::CohCensus::NoteFlush(); // EDEN_NX2_COH_CENSUS: the landings below are one flush
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        VideoCommon::ReadbackDiagnostics::Scope diagnostic{
            VideoCommon::ReadbackDiagnostics::Event::TextureReadback, size};
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.DownloadMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::BufferCache))) {
        VideoCommon::ReadbackDiagnostics::Scope diagnostic{
            VideoCommon::ReadbackDiagnostics::Event::BufferReadback, size};
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.DownloadMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::QueryCache))) {
        VideoCommon::ReadbackDiagnostics::Scope diagnostic{
            VideoCommon::ReadbackDiagnostics::Event::QueryReadback, size};
        query_cache.FlushRegion(addr, size);
    }
}

bool RasterizerVulkan::R1Owes(DAddr addr, u64 size) {
    if (!VideoCommon::Coh::r1_on) {
        return false;
    }
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.R1Owes(addr, size);
}

bool RasterizerVulkan::MustFlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if ((True(which & VideoCommon::CacheType::BufferCache))) {
        std::scoped_lock lock{buffer_cache.mutex};
        // (EDEN_NX2_COH_R1: a page owing a recorded constant is flushed too: the flush fills
        // the buffer copy first, DownloadMemory)
        if (buffer_cache.IsRegionGpuModified(addr, size) ||
            buffer_cache.R1OwesInline(addr, size)) {
            return true;
        }
        // Direct GPU writes not run yet (known to the recording thread only).
        if (Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder &&
            buffer_cache.IsDirectWritePending(addr, size)) {
            return true;
        }
    }
    if (!Settings::IsGPULevelHigh()) {
        return false;
    }
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        std::scoped_lock lock{texture_cache.mutex};
        return texture_cache.IsRegionGpuModified(addr, size);
    }
    return false;
}

u32 RasterizerVulkan::GuestProfCacheOwner(DAddr addr, u64 size) {
    u32 owner = 0;
    {
        std::scoped_lock lock{buffer_cache.mutex};
        owner |= buffer_cache.IsRegionRegistered(addr, size) ? 1U : 0U;
        owner |= buffer_cache.IsRegionGpuModified(addr, size) ? 2U : 0U;
    }
    {
        std::scoped_lock lock{texture_cache.mutex};
        owner |= texture_cache.HasImageInRegion(addr, size) ? 4U : 0U;
        owner |= texture_cache.IsRegionGpuModified(addr, size) ? 8U : 0U;
    }
    return owner;
}

VideoCore::RasterizerDownloadArea RasterizerVulkan::GetFlushArea(DAddr addr, u64 size) {
    if (device_memory.preserves.Held({addr, size}) &&
        (texture_cache.mutex.HeldByThisThread() || buffer_cache.mutex.HeldByThisThread() ||
         !device_memory.preserves.Join({addr, size}))) {
        VideoCommon::Preserve::LegacyFallback(VideoCommon::Preserve::Admission::Dependency);
        return {};
    }
    VideoCommon::ReadbackDiagnostics::Scope diagnostic{
        VideoCommon::ReadbackDiagnostics::Event::FlushArea, size};
    VideoCore::RasterizerDownloadArea result{
        .start_address = Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
        .end_address = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE),
        .preemtive = true,
    };
    {
        // Guest CPU reads of buffer memory decide which GPU-written buffer data is copied back.
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.NoteCpuRead(Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
                                 Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE) -
                                     Common::AlignDown(addr, Core::DEVICE_PAGESIZE));
    }
    {
        std::scoped_lock lock{texture_cache.mutex};
        auto area = texture_cache.GetFlushArea(addr, size);
        if (area) {
            result.start_address = (std::min)(result.start_address, area->start_address);
            result.end_address = (std::max)(result.end_address, area->end_address);
            result.preemtive = area->preemtive;
        }
    }
    if (buffer_cache.FlushesOnCpuRead()) {
        std::scoped_lock lock{buffer_cache.mutex};
        auto area = buffer_cache.GetFlushArea(result.start_address,
                                              result.end_address - result.start_address);
        if (area) {
            result.start_address = (std::min)(result.start_address, area->start_address);
            result.end_address = (std::max)(result.end_address, area->end_address);
            result.preemtive &= area->preemtive;
        }
    }
    return result;
}

void RasterizerVulkan::InvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (addr == 0 || size == 0) {
        return;
    }
    VideoCommon::Coh::NotifyInvalidation(addr, size, static_cast<u32>(which));
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::BufferCache))) {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::QueryCache))) {
        query_cache.InvalidateRegion(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::ShaderCache))) {
        pipeline_cache.InvalidateRegion(addr, size);
    }
}

size_t RasterizerVulkan::DropNoOpInvalidations(std::span<std::pair<DAddr, std::size_t>> ranges) {
    namespace Perf = VideoCommon::Nx2Perf;
    namespace Skip = VideoCommon::InvalSkip;
    using Perf::Counter;
    const size_t count = ranges.size();
    auto& counters = Skip::t_counters;
    counters.Add(Counter::InvalSkipRanges, count);
    // EDEN_NX2_COH_CENSUS: every guest write, before any is dropped
    VideoCommon::CohCensus::NoteCpuStores(ranges, VideoCommon::CohCensus::StoreFlush);
    [[maybe_unused]] const auto batch = VideoCommon::Coh::EmitStores(ranges);
    // Off: a diagnostic that hooks WriteMemory (it would miss the dropped ranges), or the
    // GPU-modified pages are not published (draw prep off).
    static const bool diagnostics =
        VideoCommon::CacheTrackingDiagnostics::Enabled() || Perf::sync_fast_verify ||
        VideoCommon::PageCensus::On() || VideoCommon::Prov::Enabled() ||
        !Tegra::Nx2PublishGpuModified();
    if (diagnostics || ::Nx2Watch::Enabled()) {
        VideoCommon::CohDir::ProdStores(ranges);
        counters.Add(Counter::InvalSkipKeptOff, count);
        return count;
    }
    // Why each range is kept (0: dropped), from one byte per page the caches publish (its bits
    // name the cache; TrackerBit: the buffer tracker page is not a no-op) and the GPU-modified
    // and direct pages: no lock. The tracker bits are written under the buffer cache's lock;
    // read without it only while no thread but the back (this one) ever cleared a tracker page
    // (InvalSkip::g_other_tracker_clear), else the candidates' tracker is read under the lock.
    // Checked: dropped and run through the old path with change detection.
    enum Reason : u8 { Drop, Direct, GpuMod, Image, Query, Report, Shader, Tracker, Trap, Checked };
    static thread_local std::vector<u8> reasons;
    reasons.resize(count);
    const bool verify = Skip::verify_mode;
    bool lock_free = VideoCommon::GpuSplit::IsBackThread() &&
                           !Skip::g_other_tracker_clear.load(std::memory_order_relaxed);
    static thread_local u32 sample_tick{};
    size_t candidates = 0;
    size_t checks = 0;
#ifdef NX2_COH_LEGACY_BATCH
    static thread_local std::vector<std::pair<DAddr, std::size_t>> interested;
    interested.clear();
#endif
    const auto classify = [&](size_t i, u8 all_flags) __attribute__((always_inline)) {
        const auto [addr, size] = ranges[i];
        u8 reason = Drop;
#ifdef NX2_COH_LEGACY_BATCH
#ifdef NX2_COH_DIAG
        if (!(all_flags & Skip::CohBit)) VideoCommon::CohDir::VerifySkipped(addr, size);
#endif
#ifdef NX2_COH_MEASURE
        if (!(all_flags & Skip::CohBit)) VideoCommon::CohDir::SignalSkipped(addr, size);
#endif
        if (all_flags & Skip::CohBit) [[unlikely]] interested.emplace_back(addr, size);
        const u8 flags = all_flags & ~Skip::CohBit;
#else
        const u8 flags = buffer_cache.ReceiveBatchStore(ranges, i, batch.seq, all_flags);
#endif
        if ((flags & ~Skip::TrackerBit) != 0) [[unlikely]] {
            reason = (flags & Skip::ImageBit)                       ? Image
                     : (flags & Skip::QueryBit)                     ? Query
                     : (flags & Skip::ReportBit)                    ? Report
                     : (flags & (Skip::ShaderBit | Skip::RejectedBit)) ? Shader
                                                                    : Trap;
        } else if (Tegra::Nx2IsRangeGpuModified(addr, size)) [[unlikely]] {
            reason = GpuMod;
        } else if (VideoCommon::Nx2Direct::Pages::AnyIn(addr, size)) [[unlikely]] {
            reason = Direct;
        } else if (flags != 0) [[unlikely]] {
            reason = Tracker;
        } else if (verify || (++sample_tick & 4095) == 0) [[unlikely]] {
            // verify: every range that would be dropped runs the old path with change
            // detection; else one in 4096 (DrawPrep's oracle pattern).
            reason = Checked;
            ++checks;
        }
        reasons[i] = reason;
        candidates += reason == Drop || reason == Checked ? 1 : 0;
    };
    for (size_t i = 0; i < count; ++i) {
        const u8 flags = Skip::FlagsIn(ranges[i].first, ranges[i].second);
#ifndef NX2_COH_LEGACY_BATCH
        if (flags & Skip::CohBit) [[unlikely]] {
            // A cut may resolve the last announce on its page. Snapshot the suffix
            // before the first cut, so even identical later occurrences keep their
            // original gate. No extra storage or second scan on tracker-only batches.
            reasons[i] = flags;
            for (size_t j = i + 1; j < count; ++j) {
                reasons[j] = Skip::FlagsIn(ranges[j].first, ranges[j].second);
            }
            for (; i < count; ++i) {
                classify(i, reasons[i]);
            }
            break;
        }
#endif
        classify(i, flags);
    }
#ifdef NX2_COH_LEGACY_BATCH
    if (!interested.empty()) VideoCommon::CohDir::ProdStores(interested, true);
#endif
    // The ranges the old path gives the buffer and shader caches: rounded out to 32-byte blocks
    // (InnerInvalidation; a checked range's pages hold no GPU-modified data, so both ends round),
    // which stay in the range's pages.
    const bool blocks = Tegra::Nx2PublishGpuModified();
    const auto as_old = [blocks](DAddr addr, size_t size) -> std::pair<DAddr, size_t> {
        if (!blocks || size == 0) {
            return {addr, size};
        }
        const DAddr begin = addr & ~DAddr{31};
        return {begin, ((addr + size + 31) & ~DAddr{31}) - begin};
    };
    // A failure is counted per cache, the first ones logged, and latched (inval_skip_failed).
    const auto fail = [](Counter counter, const char* cache, const char* what, DAddr addr,
                         size_t size) {
        Perf::Add(counter);
        Perf::counters.values[static_cast<size_t>(Counter::InvalSkipFailed)].store(
            1, std::memory_order_relaxed);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_ERROR(Render_Vulkan,
                      "Inval skip FAILED ({} cache, inval_skip_failed=1 from now on): {} at "
                      "{:#x}+{:#x}",
                      cache, what, addr, size);
        }
    };
    if (lock_free && candidates != 0) {
        // The scan's tracker bits were read without the lock: a thread that began clearing
        // tracker pages meanwhile set the flag first (NoteTrackerClear; the fences pair up).
        std::atomic_thread_fence(std::memory_order_seq_cst);
        lock_free = !Skip::g_other_tracker_clear.load(std::memory_order_relaxed);
    }
    if (checks != 0 || (!lock_free && candidates != 0)) {
        std::scoped_lock lock{buffer_cache.mutex};
        for (size_t i = 0; i < count; ++i) {
            if (reasons[i] != Drop && reasons[i] != Checked) {
                continue;
            }
            const auto [addr, size] = ranges[i];
            if (!lock_free) {
                if (const u8 blocked = buffer_cache.InvalSkipBlocked(addr, size); blocked != 0) {
                    checks -= reasons[i] == Checked ? 1 : 0;
                    reasons[i] = blocked == 1 ? Tracker : Trap;
                    continue;
                }
            }
            if (reasons[i] != Checked) {
                continue;
            }
            // Under the lock: the old path's tracker change detection.
            const auto [old_addr, old_size] = as_old(addr, size);
            if (const char* what = buffer_cache.InvalSkipCheckedWrite(old_addr, old_size)) {
                fail(Counter::InvalSkipFailBuffer, "buffer", what, addr, size);
            }
        }
    }
    if (checks != 0) {
        Perf::Add(Counter::InvalSkipChecks, checks);
        for (size_t i = 0; i < count; ++i) {
            if (reasons[i] != Checked) {
                continue;
            }
            const auto [addr, size] = ranges[i];
            {
                std::scoped_lock lock{texture_cache.mutex};
                const bool image = texture_cache.HasImageInRegion(addr, size);
                texture_cache.WriteMemory(addr, size);
                if (image) {
                    fail(Counter::InvalSkipFailTexture, "texture", "image in the range", addr,
                         size);
                }
            }
            if (query_cache.InvalidateRegionCounted(addr, size) != 0) {
                fail(Counter::InvalSkipFailQuery, "query", "cached query in the range", addr,
                     size);
            }
            if (const auto [old_addr, old_size] = as_old(addr, size);
                pipeline_cache.InvalidateRegionCounted(old_addr, old_size) != 0) {
                fail(Counter::InvalSkipFailShader, "shader",
                     "program entry, rejected or prep-failed program in the range", addr, size);
            }
        }
    }
    // The kept ranges, in order, to the front (the checked ones ran the old path already: verify
    // drops nothing unchecked), counted by reason.
    std::array<u64, Checked + 1> by_reason{};
    u64 dropped_bytes = 0;
    u64 kept_bytes = 0;
    size_t out = 0;
    for (size_t i = 0; i < count; ++i) {
        const u8 reason = reasons[i];
        ++by_reason[reason];
        if (reason == Drop || reason == Checked) {
            dropped_bytes += ranges[i].second;
        } else {
            kept_bytes += ranges[i].second;
            ranges[out++] = ranges[i];
        }
    }
    counters.Add(Counter::InvalSkipDropped, by_reason[Drop] + by_reason[Checked]);
    counters.Add(Counter::InvalSkipDroppedBytes, dropped_bytes);
    counters.Add(Counter::InvalSkipKeptBytes, kept_bytes);
    if (out != 0) {
        counters.Add(Counter::InvalSkipKeptDirect, by_reason[Direct]);
        counters.Add(Counter::InvalSkipKeptGpuMod, by_reason[GpuMod]);
        counters.Add(Counter::InvalSkipKeptImage, by_reason[Image]);
        counters.Add(Counter::InvalSkipKeptQuery, by_reason[Query]);
        counters.Add(Counter::InvalSkipKeptReport, by_reason[Report]);
        counters.Add(Counter::InvalSkipKeptShader, by_reason[Shader]);
        counters.Add(Counter::InvalSkipKeptTracker, by_reason[Tracker]);
        counters.Add(Counter::InvalSkipKeptTrap, by_reason[Trap]);
    }
#ifndef NX2_COH_LEGACY_BATCH
    if (out == 0) batch.Dropped();
#endif
    if (out == 0 && checks == 0) {
        // InnerInvalidation's InvalidateRegions removes the programs other threads marked for
        // removal (OnCacheInvalidation, unmaps) even when its ranges hit nothing, after waiting
        // for a marking that holds the shader lock: it is not called now, so drain the same way
        // (a lock-free "pending" flag could be read just before a marking thread sets it).
        pipeline_cache.SyncGuestHost();
    }
    return out;
}

void RasterizerVulkan::InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) {
    VideoCommon::Coh::EmitStoresKept(sequences); // EDEN_NX2_COH: unless emitted before the drop
    namespace Perf = VideoCommon::Nx2Perf;
    // EDEN_NX2_DRAWPREP_STATS (gw_*): per range what its pages hold before the invalidation (bit
    // 0 cached buffers, 1 cached images, 2 direct pages; read-only checks under the locks the
    // invalidation takes anyway) and its texture and buffer cache WriteMemory ns.
    const bool stats = Perf::DrawPrepStats();
    struct GwRange {
        u8 interest;
        u64 ns;
    };
    static thread_local std::vector<GwRange> gw_ranges;
    u64 gw_start = 0;
    u64 gw_classify_ns = 0;
    if (stats) [[unlikely]] {
        gw_ranges.assign(sequences.size(), GwRange{0, 0});
        for (size_t i = 0; i < sequences.size(); ++i) {
            const auto& [addr, size] = sequences[i];
            gw_ranges[i].interest = VideoCommon::Nx2Direct::Pages::AnyIn(addr, size) ? 4 : 0;
        }
        gw_start = Perf::CsNowNs();
    }
    using Ranges = std::span<const std::pair<DAddr, std::size_t>>;
    // `ranges`: `sequences`, or the buffer pass's 32-byte blocks, whose ns
    // count in gw_ns only (classified by `sequences`, not attributed per range).
    const auto timed_writes = [&](Ranges ranges, auto&& write_memory, auto&& classify) {
        if (!stats) [[likely]] {
            for (const auto& [addr, size] : ranges) {
                write_memory(addr, size);
            }
            return;
        }
        const u64 classify_start = Perf::CsNowNs();
        for (size_t i = 0; i < sequences.size(); ++i) {
            gw_ranges[i].interest |= classify(sequences[i].first, sequences[i].second);
        }
        u64 at = Perf::CsNowNs();
        gw_classify_ns += at - classify_start;
        if (ranges.data() != sequences.data()) {
            for (const auto& [addr, size] : ranges) {
                write_memory(addr, size);
            }
            return;
        }
        for (size_t i = 0; i < sequences.size(); ++i) {
            write_memory(sequences[i].first, sequences[i].second);
            const u64 now = Perf::CsNowNs();
            gw_ranges[i].ns += now - at;
            at = now;
        }
    };
    {
        std::scoped_lock lock{texture_cache.mutex};
        timed_writes(sequences,
                     [&](DAddr addr, size_t size) { texture_cache.WriteMemory(addr, size); },
                     [&](DAddr addr, size_t size) -> u8 {
                         return texture_cache.HasImageInRegion(addr, size) ? 2 : 0;
                     });
    }
    static thread_local std::vector<std::pair<DAddr, std::size_t>> blocks;
    Ranges buffer_ranges = sequences;
    {
        std::scoped_lock lock{buffer_cache.mutex};
        // EDEN_NX2_FLUSH_STATS=1: how many of the ranges the buffer cache has buffers in.
        static const bool flush_stats = [] {
            const char* value = std::getenv("EDEN_NX2_FLUSH_STATS");
            return value && value[0] == '1';
        }();
        if (flush_stats) [[unlikely]] {
            static std::array<u64, 3> counts{}; // flushes, ranges, registered ranges
            ++counts[0];
            for (const auto& [addr, size] : sequences) {
                ++counts[1];
                counts[2] += buffer_cache.IsRegionRegistered(addr, size) ? 1 : 0;
            }
            if ((counts[0] & ((u64{1} << 16) - 1)) == 0) {
                LOG_INFO(Render_Vulkan, "Flush stats: {} flushes, {} ranges, {} with buffers",
                         counts[0], counts[1], counts[2]);
            }
        }
        // The buffer cache (and the shader cache) get each range's
        // ends rounded out to 32-byte blocks (upstream 821ccd570a) where that block's page holds
        // no GPU-modified buffer data (Tegra::Nx2IsRangeGpuModified, decided here under the
        // buffer cache lock, as WriteMemory subtracts), joined: fewer WriteMemory calls, and no
        // GPU-written byte beside a write is claimed. The texture and query caches keep the exact
        // ranges: their GPU-held data (an image beside the write, a pending query report in its
        // block) is not in those pages, and a rounded range would mark the image CPU-modified or
        // cancel the report. Shaders are re-read from guest memory, so a wider range only
        // invalidates more. The ranges come sorted and joined (MemoryManager::FlushCaching), and
        // rounding keeps their order: one pass.
        if (Tegra::Nx2PublishGpuModified()) {
            constexpr DAddr block_mask = 31;
            blocks.clear();
            u64 kept_exact = 0;
            for (const auto& [addr, size] : sequences) {
                if (size == 0) {
                    continue;
                }
                const DAddr end = addr + size;
                const DAddr first_block = addr & ~block_mask;
                const DAddr last_block = (end - 1) & ~block_mask;
                const bool round_begin = !Tegra::Nx2IsRangeGpuModified(first_block, 32);
                const bool round_end = !Tegra::Nx2IsRangeGpuModified(last_block, 32);
                kept_exact += (round_begin && round_end) ? 0 : 1;
                const DAddr begin = round_begin ? first_block : addr;
                const DAddr stop = round_end ? last_block + 32 : end;
                if (!blocks.empty() && begin <= blocks.back().first + blocks.back().second) {
                    blocks.back().second = (std::max)(blocks.back().first + blocks.back().second,
                                                      stop) -
                                           blocks.back().first;
                } else {
                    blocks.emplace_back(begin, stop - begin);
                }
            }
            buffer_ranges = blocks;
            if (stats) [[unlikely]] {
                Perf::Add(Perf::Counter::InvalExactAdds, kept_exact);
                Perf::Add(Perf::Counter::InvalBlockJoins,
                          sequences.size() - (std::min)(sequences.size(), blocks.size()));
            }
        }
        timed_writes(buffer_ranges,
                     [&](DAddr addr, size_t size) { buffer_cache.WriteMemory(addr, size); },
                     [&](DAddr addr, size_t size) -> u8 {
                         return buffer_cache.IsRegionRegistered(addr, size) ? 1 : 0;
                     });
    }
    // Each under one lock: MemoryManager::FlushCaching joined the ranges already.
    query_cache.InvalidateRegions(sequences);
    pipeline_cache.InvalidateRegions(buffer_ranges);
    if (stats) [[unlikely]] {
        u64 no_interest = 0;
        u64 no_interest_ns = 0;
        std::array<u64, 4> only{}; // buffer, image, direct, more than one
        for (const GwRange& range : gw_ranges) {
            switch (range.interest) {
            case 0:
                ++no_interest;
                no_interest_ns += range.ns;
                break;
            case 1:
                ++only[0];
                break;
            case 2:
                ++only[1];
                break;
            case 4:
                ++only[2];
                break;
            default:
                ++only[3];
                break;
            }
        }
        Perf::Add(Perf::Counter::GwRanges, gw_ranges.size());
        Perf::Add(Perf::Counter::GwNoInterest, no_interest);
        Perf::Add(Perf::Counter::GwBufferOnly, only[0]);
        Perf::Add(Perf::Counter::GwImageOnly, only[1]);
        Perf::Add(Perf::Counter::GwDirectOnly, only[2]);
        Perf::Add(Perf::Counter::GwMulti, only[3]);
        Perf::Add(Perf::Counter::GwNs, Perf::CsNowNs() - gw_start - gw_classify_ns);
        Perf::Add(Perf::Counter::GwNoInterestNs, no_interest_ns);
    }
}

bool RasterizerVulkan::OnCPUWrite(DAddr addr, u64 size) {
    DEBUG_ASSERT(addr != 0 || size != 0);
    // EDEN_NX2_COH: announced (and noted for the census), published later
    VideoCommon::Coh::OnCpuWrite(addr, size);
    {
        std::scoped_lock lock{buffer_cache.mutex};
        if (buffer_cache.OnCPUWrite(addr, size)) {
            return true;
        }
    }
    VideoCommon::Coh::StoreMarked(addr, size); // not collected: published after the store
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
    return false;
}

bool RasterizerVulkan::TryTransferGpuOwnership(DAddr addr, u64 size,
                                               const std::function<bool(u64&)>& cpu_chunks,
                                               u8* predicted, bool cpu_read) {
    // Only an actual change counts as a guest write (readback caches): not a refused attempt.
    bool writing = false;
    SCOPE_EXIT {
        if (writing) {
            gpu.EndAsyncGuestWrite();
        }
    };
    const auto commit = [&] {
        gpu.BeginAsyncGuestWrite();
        writing = true;
    };
    using VideoCommon::Nx2Perf::XferRefusal;
    VideoCommon::Nx2Perf::t_xfer_refusal = XferRefusal::None;
    VideoCommon::Nx2Perf::t_xfer_lock_retried = false;
    VideoCommon::Nx2Perf::t_xfer_lock_spin_ns = 0;
    VideoCommon::Nx2Perf::t_xfer_lock_timed_out = false;
    // xfer_retry_*: the outcome of a call whose first try of the cache locks failed, with the ns
    // it spent retrying them; with EDEN_NX2_FRAME_TIMELINE also its XferRetryEnd record.
    bool contended = false;
    const auto count_retry = [&contended](VideoCommon::Nx2Perf::Counter count,
                                          VideoCommon::Nx2Perf::Counter ns) {
        namespace Perf = VideoCommon::Nx2Perf;
        if (!contended) {
            return;
        }
        if (Perf::enabled) {
            Perf::Add(count);
            Perf::Add(ns, Perf::t_xfer_lock_spin_ns);
        }
        Common::FrameTimeline::Record(
            Common::FrameTimeline::Ev::XferRetryEnd,
            static_cast<u64>(count) - static_cast<u64>(Perf::Counter::XferRetryOk),
            Perf::t_xfer_lock_spin_ns);
    };
    using RetryCounter = VideoCommon::Nx2Perf::Counter;
    std::unique_lock buffer_lock{buffer_cache.mutex, std::defer_lock};
    std::unique_lock texture_lock{texture_cache.mutex, std::defer_lock};
    if (std::try_lock(buffer_lock, texture_lock) != -1) {
        contended = true;
        Common::FrameTimeline::Record(Common::FrameTimeline::Ev::XferRetryBegin, addr, size,
                                      cpu_read ? 1 : 0);
        // The worker's back thread holds both locks across a draw's recording (a few us) and lets
        // go in between: try again for up to ~20 us (a read: 100 us, below). Never wait on them:
        // the download path takes a cache lock, then the page's CachedWriteLock, which the
        // caller holds; while a thread waits there (CachedWriteLockWaiters) a retry is futile,
        // so give up at once. While a retry ran out lately (any page) the locks are held for
        // longer: refuse at once then.
        using Clock = std::chrono::steady_clock;
        static std::atomic<Clock::rep> retry_failed_until{};
        constexpr auto RetryTime = std::chrono::microseconds{20};
        constexpr auto FailedTime = std::chrono::microseconds{50}; // > RetryTime: bounds the spin
        // EDEN_NX2_HV_READ_LOCK_RETRY_US=<us>|0|ab (unset: 100 us; at most 1000; 0: as stores;
        // `ab`: 100 us in A/B phase 1, as stores in phase 0): a read fault retries this long, and
        // neither skips the retry for nor sets retry_failed_until. A refused read takes the flush
        // through the GPU thread, which queues behind its command lists (median ~2 ms), so even
        // a long spin is cheaper; and one read's timeout no longer makes the other cores' reads
        // refuse at once (ordinary contention with the back thread left ~12 Lock refusals a
        // frame that way).
        static const std::pair<VideoCommon::Nx2Perf::AbMode, std::chrono::microseconds>
            read_retry = [] {
                namespace Perf = VideoCommon::Nx2Perf;
                constexpr long long DefaultUs = 100;
                constexpr long long MaxUs = 1000;
                const char* value = std::getenv("EDEN_NX2_HV_READ_LOCK_RETRY_US");
                if (value != nullptr && std::string_view{value} == "ab") {
                    return std::pair{Perf::AbMode::Ab, std::chrono::microseconds{DefaultUs}};
                }
                const long long us = std::clamp(
                    value != nullptr ? std::strtoll(value, nullptr, 10) : DefaultUs, 0LL, MaxUs);
                return std::pair{us > 0 ? Perf::AbMode::On : Perf::AbMode::Off,
                                 std::chrono::microseconds{us}};
            }();
        const bool long_read_retry = cpu_read && VideoCommon::Nx2Perf::AbOn(read_retry.first);
        const std::atomic<u32>& waiters = Core::Memory::CachedWriteLockWaiters();
        const Clock::time_point start = Clock::now();
        Clock::time_point now = start;
        bool locked = false;
        const Clock::rep failed_until = retry_failed_until.load(std::memory_order_relaxed);
        if (long_read_retry || start.time_since_epoch().count() >= failed_until) {
            const Clock::time_point give_up =
                start + (long_read_retry ? read_retry.second : RetryTime);
            bool timed_out = false;
            for (u32 attempt = 1; waiters.load(std::memory_order_relaxed) == 0; ++attempt) {
                // A few hundred ns between attempts: isb stalls for a pipeline refill (tens of ns
                // on Apple cores), where yield is close to a nop, so the holder's cache line is
                // not taken from it all the time.
                for (u32 spin = 0; spin < 16; ++spin) {
#if defined(__aarch64__)
                    asm volatile("isb" ::: "memory");
#else
                    std::this_thread::yield();
#endif
                }
                if (std::try_lock(buffer_lock, texture_lock) == -1) {
                    locked = true;
                    break;
                }
                if (attempt % 4 == 0 && Clock::now() >= give_up) {
                    timed_out = true;
                    break;
                }
            }
            now = Clock::now();
            if (timed_out) {
                if (!long_read_retry) {
                    retry_failed_until.store((now + FailedTime).time_since_epoch().count(),
                                             std::memory_order_relaxed);
                }
                VideoCommon::Nx2Perf::t_xfer_lock_timed_out = true;
            }
        }
        VideoCommon::Nx2Perf::t_xfer_lock_spin_ns = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
        if (!locked) {
            VideoCommon::Nx2Perf::t_xfer_refusal = XferRefusal::Lock;
            count_retry(RetryCounter::XferRetryTimeout, RetryCounter::XferRetryNsTimeout);
            return false;
        }
        VideoCommon::Nx2Perf::t_xfer_lock_retried = true;
    }
    // EDEN_NX2_HANDOFF_STATS: this hold of both cache locks by kind (the waits it causes count
    // for it), its time, and whether it transferred. Ended before the locks are let go.
    using Holder = Common::SpinRecursiveMutex::Holder;
    Holder hold_kind = Holder::HolderVcpu;
    u64 hold_start = 0;
    bool transferred = false;
    const auto end_hold = [&] {
        if (hold_start == 0) [[likely]] {
            return;
        }
        namespace Perf = VideoCommon::Nx2Perf;
        using Counter = Perf::Counter;
        const u64 ns = Perf::CsNowNs() - hold_start;
        hold_start = 0;
        buffer_cache.mutex.SetHolder(Holder::HolderVcpu);
        texture_cache.mutex.SetHolder(Holder::HolderVcpu);
        const bool read = hold_kind == Holder::HolderRead;
        const bool gpu = hold_kind == Holder::HolderXferGpu;
        Perf::Add(read  ? Counter::HsHoldRead
                  : gpu ? Counter::HsHoldXferGpu
                        : Counter::HsHoldXferNoGpu);
        Perf::Add(read  ? Counter::HsHoldReadNs
                  : gpu ? Counter::HsHoldXferGpuNs
                        : Counter::HsHoldXferNoGpuNs,
                  ns);
        if (transferred) {
            Perf::Add(read  ? Counter::HsXferOkRead
                      : gpu ? Counter::HsXferOkGpu
                            : Counter::HsXferOkNoGpu);
        }
    };
    SCOPE_EXIT {
        end_hold();
    };
    if (VideoCommon::Nx2Perf::HandoffStats()) [[unlikely]] {
        hold_kind = cpu_read ? Holder::HolderRead
                    : buffer_cache.IsRegionGpuModified(addr, size) ? Holder::HolderXferGpu
                                                                  : Holder::HolderXferNoGpu;
        buffer_cache.mutex.SetHolder(hold_kind);
        texture_cache.mutex.SetHolder(hold_kind);
        hold_start = VideoCommon::Nx2Perf::CsNowNs();
    }
    // Query results the GPU has not written back yet stay with the slow path, which flushes them.
    // Early query read (EarlyQueryRead said Pass): a read goes on past them, unless one
    // has its final value on the CPU already (the ordered flush writes it), a report is in no
    // fence yet (only the ordered flush makes one) or a fence of the page is due soon: looked at
    // again here, under the cache locks, right before the change.
    const bool image_modified = texture_cache.IsRegionGpuModified(addr, size);
    const bool pass_queries = [&] {
        if (image_modified || !cpu_read || !VideoCommon::Nx2Perf::t_xfer_pass_queries) {
            return false;
        }
        // As EarlyQueryRead classified the page, on its state now: also a report recorded since
        // (no fence, an unknown tick, a final value, or a fence due soon it did not wait for).
        const QueryPageState state = ClassifyQueryPage(addr, size);
        return state.kind == QueryPageState::Kind::Pass && !state.wait_seq;
    }();
    if (image_modified || (!pass_queries && query_cache.IsRegionGpuModified(addr, size))) {
        namespace Perf = VideoCommon::Nx2Perf;
        if (Perf::enabled) {
            if (image_modified) {
                Perf::Add(Perf::Counter::XferRefImage);
            } else {
                Perf::Add(Perf::Counter::XferRefQuery);
                Perf::Add(query_cache.UnsyncedQueriesFinal(addr, size)
                              ? Perf::Counter::XferRefQueryFinal
                              : Perf::Counter::XferRefQueryHost);
            }
        }
        Perf::t_xfer_refusal = XferRefusal::TexQuery;
        Perf::t_xfer_query_only = !image_modified;
        if (image_modified) {
            count_retry(RetryCounter::XferRetryImage, RetryCounter::XferRetryNsImage);
        } else {
            count_retry(RetryCounter::XferRetryQuery, RetryCounter::XferRetryNsQuery);
        }
        return false;
    }
    // (EDEN_NX2_COH_R1, with the counters on: the cuts the transfer makes from here are tallied
    // as its own)
    const VideoCommon::Coh::R1FunnelScope funnel_scope{
        VideoCommon::Nx2Perf::enabled,
        static_cast<u8>(VideoCommon::Coh::R1FunnelTransferWrite + cpu_read)};
    if (!buffer_cache.TransferGpuOwnership(addr, size, cpu_chunks, predicted, commit)) {
        count_retry(RetryCounter::XferRetryOther, RetryCounter::XferRetryNsOther);
        return false;
    }
    count_retry(RetryCounter::XferRetryOk, RetryCounter::XferRetryNsOk);
    transferred = true;
    if (predicted != nullptr) {
        return true;
    }
    if (cpu_read) {
        // As GetFlushArea notes a flushed read: later GPU writes to the page are copied back at
        // fences (BufferCache::QueueDownload).
        buffer_cache.NoteCpuRead(Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
                                 Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE) -
                                     Common::AlignDown(addr, Core::DEVICE_PAGESIZE));
    }
    // EDEN_NX2_COH: the page is the CPU's now and the faulting access is retried natively (a
    // store is announced, a read unprotects). Its write epoch opened where the buffer cache
    // gave the page up (Coh::EdgeOpen).
    CohOwnershipTransfer(addr, size, cpu_read);
    // What TryCacheInvalidation does for a page the GPU did not write.
    texture_cache.WriteMemory(addr, size);
    end_hold();
    buffer_lock.unlock();
    texture_lock.unlock();
    pipeline_cache.InvalidateRegion(addr, size);
    return true;
}

namespace {
/// EDEN_NX2_READ_QUERY_EARLY_AHEAD=<n> (unset: 1, at most 8): a report fence is due soon when its
/// host GPU work is at most n submissions past the GPU's known tick (1: the one it runs now).
u64 QueryEarlyAhead() {
    static const u64 ahead = [] {
        const char* value = std::getenv("EDEN_NX2_READ_QUERY_EARLY_AHEAD");
        return static_cast<u64>(
            std::clamp(value != nullptr ? std::strtoll(value, nullptr, 10) : 1LL, 0LL, 8LL));
    }();
    return ahead;
}
} // Anonymous namespace

RasterizerVulkan::QueryPageState RasterizerVulkan::ClassifyQueryPage(DAddr addr, u64 size) {
    using VideoCommon::Nx2Perf::Counter;
    QueryPageState result;
    // Delayed fences (High accuracy, balanced or accurate fence behaviour): there the ordered
    // flush waits for the host GPU (RequestGuestHostSync) and gives final values.
    if (Settings::IsGPUFenceBehaviorDefault()
            ? Settings::IsGPULevelHigh()
            : Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate()) {
        return result;
    }
    const auto fences = query_cache.FindReportFences(addr, size);
    if (fences.unfenced) {
        // Only the ordered flush makes the fence for it (RequestGuestHostSync): a guest polling
        // the value would wait for the next fence the stream makes.
        result.reason = Counter::HvReadQeUnfenced;
        return result;
    }
    if (fences.count == 0) {
        result.reason = Counter::HvReadQeUnknown;
        return result;
    }
    if (query_cache.AnyQueryFinalUnwritten(addr, size)) {
        // Only the ordered flush writes it now.
        result.reason = Counter::HvReadQeFinal;
        return result;
    }
    // The ordered read takes ~250 us and does not wait for the host GPU: it sees what the
    // fencing thread released by then. The page's fences whose host GPU work is done or due soon
    // are waited for (fences release in order, a stubbed one, tick 0, right after the one before
    // it): the newest of them. Those further away land later, after the ordered read as well.
    const u32 released = query_cache.FencesReleased();
    u32 newest = fences.seqs[0];
    for (u32 i = 1; i < fences.count; ++i) {
        if (static_cast<s32>(fences.seqs[i] - newest) > 0) {
            newest = fences.seqs[i];
        }
    }
    if (fences.older_upto && static_cast<s32>(*fences.older_upto - newest) > 0) {
        newest = *fences.older_upto;
    }
    if (static_cast<s32>(newest - released) < 0) {
        result.kind = QueryPageState::Kind::Pass;
        result.reason = Counter::HvReadQeLanded;
        return result;
    }
    // Every fence from the oldest pending one to the page's newest is looked at, with a tick
    // known for each: more than the tick ring remembers, or a fence made but not queued yet
    // (FenceTickUnknown), is unsure.
    if (newest - released >= 256) {
        result.reason = Counter::HvReadQeTickUnknown;
        return result;
    }
    // A fence of the page: one of the newest reports' per slot, or any up to older_upto (older
    // reports to a slot, their fences not kept).
    const auto page_fence = [&fences](u32 seq) {
        return (fences.older_upto && static_cast<s32>(seq - *fences.older_upto) <= 0) ||
               std::find(fences.seqs.begin(), fences.seqs.begin() + fences.count, seq) !=
                   fences.seqs.begin() + fences.count;
    };
    auto& master_semaphore = scheduler.GetMasterSemaphore();
    master_semaphore.Refresh();
    const u64 due_tick = master_semaphore.KnownGpuTick() + QueryEarlyAhead();
    u64 tick = 0;
    for (u32 seq = released; static_cast<s32>(newest - seq) >= 0; ++seq) {
        const u64 fence_tick = query_cache.FenceTick(seq);
        if (fence_tick == QueryCache::FenceTickUnknown) {
            result.reason = Counter::HvReadQeTickUnknown;
            return result;
        }
        tick = (std::max)(tick, fence_tick);
        if (tick > due_tick) {
            break;
        }
        if (page_fence(seq)) {
            result.wait_seq = seq;
        }
    }
    result.kind = QueryPageState::Kind::Pass;
    result.reason = result.wait_seq ? Counter::HvReadQeWait : Counter::HvReadQeFar;
    return result;
}

VideoCore::QueryReadEarly RasterizerVulkan::EarlyQueryRead(DAddr addr, u64 size) {
    using VideoCommon::Nx2Perf::Add;
    using VideoCommon::Nx2Perf::Counter;
    using VideoCore::QueryReadEarly;
    // EDEN_NX2_READ_QUERY_EARLY_WAIT_US=<us> (unset: 300, at most 2000): how long a read waits
    // for the page's report fences due soon, about the ordered read's mean time; then the
    // ordered read.
    static const auto wait_time = std::chrono::microseconds{[] {
        const char* value = std::getenv("EDEN_NX2_READ_QUERY_EARLY_WAIT_US");
        return std::clamp(value != nullptr ? std::strtoll(value, nullptr, 10) : 300LL, 0LL,
                          2000LL);
    }()};
    const QueryPageState state = ClassifyQueryPage(addr, size);
    if (state.reason != Counter::Count) {
        Add(state.reason);
    }
    if (state.kind != QueryPageState::Kind::Pass) {
        return QueryReadEarly::Ordered;
    }
    if (!state.wait_seq) {
        return QueryReadEarly::Pass;
    }
    const auto begin = std::chrono::steady_clock::now();
    const bool done = query_cache.WaitFenceReleased(*state.wait_seq, begin + wait_time);
    Add(Counter::HvReadQeWaitUs,
        static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count()));
    if (!done) {
        Add(Counter::HvReadQeWaitTimeout);
        return QueryReadEarly::Ordered;
    }
    return QueryReadEarly::Pass;
}

bool RasterizerVulkan::WaitReadTick(u64 tick) {
    using VideoCommon::Nx2Perf::Add;
    using VideoCommon::Nx2Perf::Counter;
    // EDEN_NX2_READ_BUFFER_WAIT_US=<us> (unset: 6000, at most 10000): the bound of the wait; the
    // ordered read follows either way, and its download waits on the GPU back thread for what is
    // left (at 2 ms, 0.14 waits a frame at the balcony ran out).
    static const auto bound = std::chrono::microseconds{[] {
        const char* value = std::getenv("EDEN_NX2_READ_BUFFER_WAIT_US");
        return std::clamp(value != nullptr ? std::strtoll(value, nullptr, 10) : 6000LL, 0LL,
                          10000LL);
    }()};
    const auto deadline = std::chrono::steady_clock::now() + bound;
    auto& master = scheduler.GetMasterSemaphore();
    namespace Perf = VideoCommon::Nx2Perf;
    const auto read_check = [&] {
        if (Perf::enabled) {
            const u64 gpu = master.KnownGpuTick();
            Perf::WakeReadCheck(scheduler.RecordedTick(tick), gpu, tick, "read");
        }
        return true;
    };
    bool requested = false;
    for (u32 rounds = 0;; ++rounds) {
        // As DirectMemory::WaitTickFromGuest: GPU tick, then current tick, then RecordedTick (a
        // submit between the reads lifts `recorded` past both, so a stale value falls to the
        // request-a-submit path instead of passing as done or submitted).
        const u64 gpu_tick = master.KnownGpuTick();
        const u64 current = master.CurrentTick();
        const u64 recorded = scheduler.RecordedTick(tick);
        if (rounds != 0 && recorded < current && Perf::enabled) {
            Perf::WakeLagSince(Perf::WakeSite::Read, Perf::submit_stamps, recorded);
        }
        if (recorded <= gpu_tick) {
            return read_check();
        }
        if (recorded < current) {
            return master.WaitGpuTick(recorded, deadline, true) && read_check();
        }
        if (master.Cancelled()) [[unlikely]] {
            return false;
        }
        // Not submitted: in order on the GPU thread, never blocking here.
        if (!requested) {
            requested = true;
            Add(Counter::HvReadBwSubmit);
        }
        buffer_cache_runtime.Direct().RequestSubmitFromGuest(recorded);
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        Perf::WakeRound(Perf::WakeSite::Read, rounds);
        master.WaitSubmit(current, std::chrono::microseconds{20});
    }
}

u64 RasterizerVulkan::PendingReadbackTick(DAddr addr, u64 size) {
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.PendingReadbackTick(addr, size);
}

std::string RasterizerVulkan::DescribeGpuOwnership(DAddr addr, u64 size) {
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.DescribeGpuOwnership(addr, size);
}

void RasterizerVulkan::OnCacheInvalidation(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) {
        return;
    }
    // (a CPU read fault's call is a store of unproven extent for the census and an unprotect
    // for the fabric: Coh::t_read_fault. The flag holds the call's address and is not cleared
    // on the return above: a store there would give this function a new block, and only a
    // later call for the same address could take it)
    VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreTrap);
    VideoCommon::Coh::EmitTrap(addr, size);

    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size);
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
}

void RasterizerVulkan::OnCachedWrite(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) {
        return;
    }
    VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreCached);
    // The gather: the collected store is published (not certain over the range: it is the
    // collector's 64-byte chunks until stores are exact, plan stage 2A)
    VideoCommon::Coh::EmitRange(VideoCommon::Coh::ViewRam, VideoCommon::Coh::KindCpu, false, addr,
                                size);
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size);
    }
    {
        // Copies just these bytes in: marking the pages CPU-modified instead re-uploads them
        // whole from guest memory, over what the GPU wrote there and never copied back.
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.CachedWriteMemory(addr, size);
        buffer_cache.CachedWriteConsumeRest(addr, size); // EDEN_NX2_EXACT_STORES
    }
    pipeline_cache.InvalidateRegion(addr, size);
}

bool RasterizerVulkan::TryCacheInvalidation(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) return true;
    // A vCPU store fault (Nx2DeferCpuWrites): while another thread holds a cache lock, unprotect
    // the page and queue the invalidation for the GPU thread instead of waiting.
    if (Tegra::Nx2CpuWriteFault* const fault = Tegra::Nx2CurrentCpuWriteFault();
        fault != nullptr && Tegra::Nx2DeferCpuWrites() &&
        Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        std::unique_lock buffer_lock{buffer_cache.mutex, std::defer_lock};
        std::unique_lock texture_lock{texture_cache.mutex, std::defer_lock};
        if (std::try_lock(buffer_lock, texture_lock) == -1) {
            if (buffer_cache.IsRegionGpuModified(addr, size)) return false;
            VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreTrap);
            VideoCommon::Coh::Invalidate(addr, size);
            texture_cache.WriteMemory(addr, size);
            buffer_cache.WriteMemory(addr, size);
            buffer_lock.unlock();
            texture_lock.unlock();
            pipeline_cache.InvalidateRegion(addr, size);
            return true;
        }
        if (!Tegra::Nx2IsRangeGpuWritten(addr, size)) {
            // Writable before it is queued: a drain that already ran re-protects pages it caches
            // again only after this.
            if (!fault->deferred) {
                fault->unprotect(fault->user);
                fault->deferred = true;
            }
            std::scoped_lock lock{deferred_cpu_write_mutex};
            if (deferred_cpu_writes.empty() || deferred_cpu_writes.back().first != addr ||
                deferred_cpu_writes.back().second != size) {
                deferred_cpu_writes.emplace_back(addr, size);
            }
            has_deferred_cpu_writes.store(true, std::memory_order_release);
            return true;
        }
    }
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        if (buffer_cache.IsRegionGpuModified(addr, size)) return false;
        VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreTrap);
        VideoCommon::Coh::Invalidate(addr, size);
        texture_cache.WriteMemory(addr, size);
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
    return true;
}

bool RasterizerVulkan::TryReadInvalidation(DAddr addr, u64 size,
                                           const std::function<bool()>& fresh) {
    if (addr == 0 || size == 0) return true;
    {
        // Checked under the locks the GPU thread marks GPU writes under: a concurrent submission
        // either published first (fresh fails) or marks its writes after this.
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        if (!fresh() || buffer_cache.IsRegionGpuModified(addr, size) ||
            texture_cache.IsRegionGpuModified(addr, size) ||
            query_cache.IsRegionGpuModified(addr, size)) {
            return false;
        }
        // As the full path's GetFlushArea notes the read: later GPU writes to the page are copied
        // back at fences (BufferCache::QueueDownload).
        buffer_cache.NoteCpuRead(Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
                                 Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE) -
                                     Common::AlignDown(addr, Core::DEVICE_PAGESIZE));
        VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreRead);
        VideoCommon::Coh::EmitRange(VideoCommon::Coh::ViewRam, VideoCommon::Coh::KindUnprotect,
                                    false, addr, size);
        texture_cache.WriteMemory(addr, size);
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
    return true;
}

void RasterizerVulkan::ApplyDeferredCpuWrites(bool wait) {
    if (!has_deferred_cpu_writes.load(std::memory_order_acquire)) {
        return;
    }
    std::unique_lock buffer_lock{buffer_cache.mutex, std::defer_lock};
    std::unique_lock texture_lock{texture_cache.mutex, std::defer_lock};
    if (wait) {
        std::lock(buffer_lock, texture_lock);
    } else if (std::try_lock(buffer_lock, texture_lock) != -1) {
        return;
    }
    std::vector<std::pair<DAddr, u64>> writes;
    {
        std::scoped_lock lock{deferred_cpu_write_mutex};
        writes.swap(deferred_cpu_writes);
        has_deferred_cpu_writes.store(false, std::memory_order_relaxed);
    }
    // What TryCacheInvalidation does for a write that does not wait.
    for (const auto& [addr, size] : writes) {
        VideoCommon::CohCensus::NoteCpuStore(addr, size, VideoCommon::CohCensus::StoreDeferred);
        VideoCommon::Coh::Invalidate(addr, size);
        texture_cache.WriteMemory(addr, size);
        buffer_cache.WriteMemory(addr, size);
    }
    buffer_lock.unlock();
    texture_lock.unlock();
    for (const auto& [addr, size] : writes) {
        pipeline_cache.InvalidateRegion(addr, size);
    }
}

void RasterizerVulkan::InvalidateGPUCache() {
    ApplyDeferredCpuWrites(false);
    gpu.InvalidateGPUCache();
}

void RasterizerVulkan::AcknowledgeDirectLeases() {
    buffer_cache_runtime.Direct().AcknowledgeProtection();
}

void RasterizerVulkan::PreserveImages(const VideoCommon::Preserve::Change& change) {
    using namespace VideoCommon::Preserve;
    using Kind = Change::Kind;
    auto& holds = device_memory.preserves;
    if (holds.Stopped()) return; // external teardown only
    // In-place device replacement cannot keep its old destination after unmap.
    // Join any prior owners *without* the cache lock needed by their pops.
    const auto join = [&] {
        for (auto range : change.ranges) if (!holds.JoinDevice(range)) return false;
        holds.Drain();
        for (auto range : change.ranges) if (holds.Conflicts(range, true)) return false;
        return true;
    };
    if (change.kind == Kind::Device && !join()) {
        LegacyFallback(Admission::Dependency);
        return;
    }
    std::shared_ptr<VideoCommon::Preserve::Batch> batch;
    {
        std::scoped_lock lk{texture_cache.mutex};
        if (!texture_cache.GatherPreserves(change, batch, gpu.Host1x().System())) return;
    }
    if (batch) {
        // Keep the guest store observer installed even if the old cache slot
        // is untracked by the immediately following notification.
        for (const auto& image : batch->images) {
            for (const auto& run : image.runs) {
                device_memory.ObservePreserve(run, true);
            }
        }
        // SyncOperation queues an operation behind the actual texture pop;
        // SignalFence's own callback may instead run at submission time.
        fence_manager.SyncOperation([this, batch] {
            auto& pending = device_memory.preserves;
            if (batch->landed + batch->skipped == batch->images.size()) {
                for (const auto& image : batch->images) {
                    for (const auto& run : image.runs) {
                        device_memory.ObservePreserve(run, false);
                    }
                }
            }
            if (pending.Publish(batch)) {
                gpu.TryRunInOrder([this] { device_memory.preserves.Drain(); });
            }
        });
        fence_manager.SignalReference();
    }
    if (change.kind == Kind::Device && !join()) LegacyFallback(Admission::Dependency);
}

void RasterizerVulkan::UnmapMemory(DAddr addr, u64 size) {
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.UnmapMemory(addr, size);
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.OnCacheInvalidation(addr, size);
}

void RasterizerVulkan::ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) {
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.UnmapGPUMemory(as_id, addr, size);
    }
    buffer_cache.UnmapGPUMemory(as_id, addr, size);
}

std::optional<u32> RasterizerVulkan::SignalFence(std::function<void()>&& func) {
    return fence_manager.SignalFence(std::move(func));
}

std::optional<u32> RasterizerVulkan::SyncOperation(std::function<void()>&& func) {
    return fence_manager.SyncOperation(std::move(func));
}

void RasterizerVulkan::SignalSyncPoint(u32 value) {
    fence_manager.SignalSyncPoint(value);
}

void RasterizerVulkan::SignalReference() {
    fence_manager.SignalReference();
}

VideoCore::QueryReadWait RasterizerVulkan::WaitQueryWrites(Tegra::MemoryManager& memory,
                                                           GPUVAddr addr, u64 size) {
    using VideoCommon::Nx2Perf::Counter;
    namespace Perf = VideoCommon::Nx2Perf;
    namespace Tl = Common::FrameTimeline;
    Perf::HostWaitClassScope wait_class{Perf::HostWaitClass::Query}; // back_wait_query_*
    VideoCore::QueryReadWait result;
    const auto pending = query_cache.FindPendingReportWrites(memory, addr, size);
    if (!pending.overlap) {
        return result;
    }
    result.reports = true;
    result.unfenced = pending.unfenced;
    if (pending.unfenced) {
        Perf::Add(Counter::OcclReadUnfenced);
    }
    if (!pending.wait_seq) {
        return result;
    }
    const u32 seq = *pending.wait_seq;
    // FenceTickUnknown: made but not queued yet (only seen off the thread that makes fences,
    // which this one is): wait for the release alone.
    u64 tick = query_cache.FenceTick(seq);
    if (tick == QueryCache::FenceTickUnknown) {
        tick = 0;
    }
    result.fence_seq = seq;
    result.fence_tick = tick;
    Perf::Add(Counter::OcclReadWaits);
    if (occl_wait_stuck_seq) {
        // A fence timed out: every later one releases after it, so no read waits until it does.
        if (!query_cache.FenceReleased(*occl_wait_stuck_seq)) {
            Perf::Add(Counter::OcclReadTimeouts);
            return result;
        }
        occl_wait_stuck_seq.reset();
    }
    // The fence was submitted when made (InnerFence::Queue), and this thread holds no cache lock,
    // so the fencing thread releases it on its own; direct memory work only this thread submits
    // is handed over first, as the semaphore acquire loops do (ReleaseFences).
    buffer_cache_runtime.Direct().ServiceSubmitRequest();
    const u64 current_tick = scheduler.CurrentTick();
    auto& master_semaphore = scheduler.GetMasterSemaphore();
    const u64 known_tick = master_semaphore.KnownGpuTick();
    Tl::Record(Tl::Ev::OcclReadWaitBegin, seq, tick, current_tick);
    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds{1};
    // (a) The host GPU reaching the fence's tick, observed on the timeline semaphore itself (the
    // cached known tick only ever says yes early). (b) The fencing thread releasing the fence
    // after that (it pops the whole batch's downloads before the query operations). (c) This
    // thread waking after the release.
    bool done = tick == 0 || master_semaphore.WaitGpuTick(tick, deadline);
    const auto gpu_done = std::chrono::steady_clock::now();
    done = done && query_cache.WaitFenceReleased(seq, deadline);
    const auto end = std::chrono::steady_clock::now();
    Tl::Record(Tl::Ev::OcclReadWaitEnd, seq, tick, scheduler.CurrentTick());
    result.waited = true;
    const auto to_ns = [](std::chrono::steady_clock::time_point point) {
        return static_cast<s64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    point.time_since_epoch())
                                    .count());
    };
    const s64 gpu_ns = to_ns(gpu_done) - to_ns(begin);
    const s64 after_gpu_ns = to_ns(end) - to_ns(gpu_done);
    const s64 pub_ns =
        done ? std::clamp(static_cast<s64>(query_cache.FenceReleaseNs(seq)) - to_ns(gpu_done),
                          s64{0}, after_gpu_ns)
             : after_gpu_ns;
    const s64 wake_ns = after_gpu_ns - pub_ns;
    Perf::Add(Counter::OcclReadWaitUs, static_cast<u64>((gpu_ns + after_gpu_ns) / 1000));
    Perf::Add(Counter::OcclWaitGpuUs, static_cast<u64>(gpu_ns / 1000));
    Perf::Add(Counter::OcclWaitPubUs, static_cast<u64>(pub_ns / 1000));
    Perf::Add(Counter::OcclWaitWakeUs, static_cast<u64>(wake_ns / 1000));
    if (!done) [[unlikely]] {
        occl_wait_stuck_seq = seq;
        Perf::Add(Counter::OcclReadTimeouts);
        if (++occl_wait_timeouts <= 8 || std::has_single_bit(occl_wait_timeouts)) {
            LOG_ERROR(HW_GPU,
                      "Report values at gpu {:#x}+{:#x}: fence {} (tick {}, GPU {}) not released "
                      "after 1 s, read as they are; reads wait again once it is ({} times)",
                      addr, size, seq, tick, master_semaphore.KnownGpuTick(), occl_wait_timeouts);
        }
    }
    static u32 wait_logs = 0;
    if (wait_logs < 100) {
        result.log_id = ++wait_logs;
        const u64 report_ns = pending.report_ns;
        const u64 begin_ns = static_cast<u64>(to_ns(begin));
        LOG_INFO(HW_GPU,
                 "Occlusion read wait #{}: gpu {:#x}+{:#x} fence {} (released {}) tick {} "
                 "current {} known {} report age {} us{}: gpu {} us, publish {} us, wake {} us{}",
                 result.log_id, addr, size, seq, query_cache.FencesReleased(), tick, current_tick,
                 known_tick,
                 report_ns != 0 && begin_ns > report_ns ? (begin_ns - report_ns) / 1000 : 0,
                 pending.unfenced ? " (newer report unfenced)" : "", gpu_ns / 1000,
                 pub_ns / 1000, wake_ns / 1000, done ? "" : " TIMED OUT");
    }
    return result;
}

void RasterizerVulkan::ReleaseFences(bool force) {
    // The semaphore acquire loops call this while they wait for the guest, which may itself
    // wait for a submit of direct memory work only this thread can do.
    buffer_cache_runtime.Direct().ServiceSubmitRequest();
    fence_manager.WaitPendingFences(force);
}

void RasterizerVulkan::FlushAndInvalidateRegion(DAddr addr, u64 size,
                                                VideoCommon::CacheType which) {
    if (Settings::IsGPULevelHigh()) {
        FlushRegion(addr, size, which);
    }
    InvalidateRegion(addr, size, which);
}

void RasterizerVulkan::WaitForIdle() {
    // Everything but wait pixel operations. This intentionally includes FRAGMENT_SHADER_BIT because
    // fragment shaders can still write storage buffers.
    VkPipelineStageFlags flags =
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (device.IsExtTransformFeedbackSupported()) {
        flags |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
    }

    query_cache.NotifyWFI();

    // Wait-for-idle is a memory barrier: later draws must see earlier compute writes such as
    // GPU-culled instance lists. The render pass ends first, and its end barrier covers the
    // attachment writes, so the first scope leaves out the pixel stages.
    // This barrier also covers earlier guest dispatch writes.
    scheduler.SkipComputeWritesBarrier();
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Wfi);
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::WfiBarriers);
    scheduler.Record([flags](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(flags, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, barrier);
    });
    fence_manager.SignalOrdering();
}

void RasterizerVulkan::FragmentBarrier() {
    // We already put barriers when a render pass finishes. A pass with nothing drawn yet began
    // after one, so every earlier write is already visible.
    if (scheduler.IsRenderPassActive() && !scheduler.RenderPassWritten()) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FragBarrierSkipped);
        return;
    }
    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexFragBarrier};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
}

void RasterizerVulkan::TiledCacheBarrier() {
    // TODO: Implementing tiled barriers requires rewriting a good chunk of the Vulkan backend
}

void RasterizerVulkan::FlushCommands() {
    if (draw_counter == 0 && !scheduler.SubmitOwed()) {
        return;
    }
    draw_counter = 0;
    scheduler.Flush();
}

bool RasterizerVulkan::EndCommandEpoch() {
    // Where FlushCommands would submit. The draw budget restarts as after that submit (FlushWork
    // would otherwise submit inside the next epoch where the always-submit path does not); the
    // owed submit keeps FlushCommands submitting.
    if (draw_counter == 0) {
        return scheduler.SubmitOwed();
    }
    if (!draws_since_epoch && scheduler.SubmitOwed()) {
        // No draw since the last epoch end, and no submit: FlushCommands would have done
        // nothing here after that one's submit.
        return true;
    }
    draws_since_epoch = false;
    if (scheduler.EndEpoch()) {
        draw_counter = 0;
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepParkOwedPaidOther);
        return false;
    }
    draw_counter = 0;
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PrepParkEpochOnly);
    return true;
}

VideoCore::RasterizerInterface::IdleDebt RasterizerVulkan::IdleDebtState() {
    if (!scheduler.SubmitOwed()) {
        return IdleDebt::None;
    }
    if (std::chrono::steady_clock::now() - scheduler.SubmitOwedSince() >=
            std::chrono::milliseconds{1} ||
        scheduler.GpuCaughtUp()) {
        return IdleDebt::Due;
    }
    return IdleDebt::Wait;
}

VideoCore::EpochPay RasterizerVulkan::PayCommandEpoch() {
    if (!scheduler.SubmitOwed()) {
        return EpochPay::None;
    }
    // Also inside an open ZPass epoch: the submit pauses its sample counter (carry), it does not
    // reset it. draw_counter stays: the draw budget since the epoch end is the always-submit
    // path's (it made no submit here).
    scheduler.Flush();
    return EpochPay::Paid;
}

namespace {
/// A float for a JSON body (NaN/infinity have no JSON form).
std::string ProvFloat(f32 value) {
    return std::isfinite(value) ? fmt::format("{}", value) : std::string{"null"};
}

/// Appends [stage,bank,va,size,hash of the first 256 bytes,device address] to a JSON list. The
/// bytes are the guest memory view (ReadBlockUnsafe), not GPU-current: records say so with
/// "cbv":"guest".
void ProvAppendBank(std::string& list, Tegra::MemoryManager& memory, u32 stage, u32 bank,
                    GPUVAddr address, u32 size) {
    std::array<u8, 256> data{};
    const size_t bytes = std::min<size_t>(size, data.size());
    if (address != 0 && bytes != 0) {
        memory.ReadBlockUnsafe(address, data.data(), bytes);
    }
    list += list.size() > 1 ? "," : "";
    list += fmt::format(R"([{},{},"{:x}",{},"{:x}","{:x}"])", stage, bank, address, size,
                        VideoCommon::Prov::Hash(data.data(), bytes),
                        address != 0 ? memory.GpuToCpuAddress(address).value_or(0) : 0);
}
} // Anonymous namespace

void RasterizerVulkan::ProvRecordDraw(bool is_indexed) {
    namespace Prov = VideoCommon::Prov;
    using Hint = Tegra::Engines::Maxwell3D::EngineHint;
    const u64 seq = prov_draw_seq;
    Prov::SetCurrentDrawSeq(0);
    Prov::CurrentWriter() = 0;
    const auto& regs = maxwell3d->regs;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const bool native = maxwell3d->engine_state == Hint::NativeIndirectSingle ||
                        maxwell3d->engine_state == Hint::NativeIndirectMulti;
    const GraphicsPipeline* const pipeline = prov_draw_pipeline;
    const std::string_view requested =
        pipeline && pipeline->IsMeshPipeline() ? "mesh"
        : nx2_current_indirect != nullptr      ? (native ? "native" : "indirect")
                                               : "direct";
    const std::string_view type = !prov_draw_type.empty() ? prov_draw_type
                                  : !prov_draw_why.empty() ? std::string_view{"skip"}
                                  : prov_draw_recorded     ? requested
                                                           : std::string_view{"skip"};
    const auto last_writer = [&](GPUVAddr address, u64 size) -> u64 {
        const auto daddr = gpu_memory->GpuToCpuAddress(address);
        const auto writer = daddr ? Prov::LastWriter(*daddr, size) : std::nullopt;
        return writer ? writer->seq : 0;
    };
    // Device addresses ("da"): what guest CPU reads (crd) and writer intervals are keyed by.
    const auto device = [&](GPUVAddr address) -> u64 {
        return address != 0 ? gpu_memory->GpuToCpuAddress(address).value_or(0) : 0;
    };
    std::string body = fmt::format(R"("t":"{}","req":"{}","why":{},"idx":{})", type, requested,
                                   Prov::Quote(prov_draw_why), is_indexed ? 1 : 0);
    if (pipeline) {
        const auto& hashes = pipeline->CacheKey().unique_hashes;
        body += fmt::format(R"(,"sh":["{:x}","{:x}","{:x}","{:x}","{:x}","{:x}"])", hashes[0],
                            hashes[1], hashes[2], hashes[3], hashes[4], hashes[5]);
    }
    // Render-target signature, interned per window as an rt record.
    {
        const u32 count = regs.rt_control.count;
        std::string rt = fmt::format(R"("n":{},"c":[)", count);
        for (u32 i = 0; i < count && i < Maxwell::NumRenderTargets; ++i) {
            const auto& target = regs.rt[regs.rt_control.Map(i)];
            rt += fmt::format(R"({}["{:x}",{},{},{},{}])", i ? "," : "", target.Address(),
                              target.width, target.height, static_cast<u32>(target.format),
                              target.depth.Value());
        }
        const auto& vp = regs.viewport_transform[0];
        rt += fmt::format(R"(],"z":["{:x}",{},{}],"vp":[{},{},{},{}],"dt":{},"dw":{},"df":{},"cm":[)",
                          regs.zeta.Address(), static_cast<u32>(regs.zeta.format), regs.zeta_enable,
                          ProvFloat(vp.translate_x - vp.scale_x), ProvFloat(vp.translate_y - vp.scale_y),
                          ProvFloat(2.0f * vp.scale_x), ProvFloat(2.0f * vp.scale_y),
                          regs.depth_test_enable, regs.depth_write_enabled,
                          static_cast<u32>(regs.depth_test_func));
        for (u32 i = 0; i < count && i < Maxwell::NumRenderTargets; ++i) {
            rt += fmt::format("{}{}", i ? "," : "", regs.color_mask[i].raw);
        }
        rt += ']';
        const u64 rt_id = Prov::Hash(rt.data(), rt.size());
        if (Prov::Intern(rt_id)) {
            Prov::Write("rt", fmt::format(R"("id":"{:x}",{})", rt_id, rt));
        }
        body += fmt::format(R"(,"rt":"{:x}")", rt_id);
    }
    if (is_indexed) {
        const auto& ib = draw_state.index_buffer;
        const u64 bytes = u64{ib.count} * ib.FormatSizeInBytes();
        body += fmt::format(
            R"(,"ib":{{"va":"{:x}","fmt":{},"first":{},"count":{},"lw":{},"da":"{:x}"}})",
            ib.StartAddress(), static_cast<u32>(ib.format), ib.first, ib.count,
            last_writer(ib.IndexStart(), bytes), device(ib.IndexStart()));
    }
    body += R"(,"vb":[)";
    bool first_vb = true;
    for (size_t i = 0; i < Maxwell::NumVertexArrays; ++i) {
        const auto& stream = regs.vertex_streams[i];
        if (!stream.IsEnabled()) {
            continue;
        }
        const GPUVAddr start = stream.Address();
        const GPUVAddr limit = regs.vertex_stream_limits[i].Address();
        const u64 size = limit >= start ? limit - start + 1 : 0;
        body += fmt::format(R"({}["{:x}",{},{},{},"{:x}"])", first_vb ? "" : ",", start, size,
                            stream.stride.Value(),
                            regs.vertex_stream_instances.IsInstancingEnabled(i) ? stream.frequency : 0,
                            device(start));
        first_vb = false;
    }
    body += ']';
    if (nx2_current_indirect != nullptr) {
        const auto& params = *nx2_current_indirect;
        const u64 stride = params.stride != 0 ? params.stride : 5 * sizeof(u32);
        // A native array draw's guest words are its two parameters (count, first).
        const u32 bytes = params.host_command
                              ? static_cast<u32>(params.buffer_size)
                              : static_cast<u32>(std::min<u64>(u64{params.max_draw_counts} * stride,
                                                               4096) &
                                                 ~u64{3});
        std::vector<u32> guest(bytes / sizeof(u32));
        if (bytes != 0) {
            gpu_memory->ReadBlockUnsafe(params.indirect_start_address, guest.data(), bytes);
        }
        if (params.host_command && guest.size() == 2) {
            // Compared with its command: {count, 1, first, base instance}.
            guest = {guest[0], 1, guest[1],
                     params.host_words ? (*params.host_words)[3] : draw_state.base_instance};
        }
        const u32 guest_count =
            params.include_count ? gpu_memory->Read<u32>(params.count_start_address) : 0;
        body += fmt::format(R"(,"ind":{{"va":"{:x}","stride":{},"max":{},"incl":{},"cva":"{:x}",)"
                            R"("bytes":{},"lw":{},"da":"{:x}","cda":"{:x}"}},)"
                            R"("guest":{{"view":"guest-unflushed","w":[{}],"cnt":{}}})",
                            params.indirect_start_address, params.stride, params.max_draw_counts,
                            params.include_count ? 1 : 0, params.count_start_address,
                            params.buffer_size, last_writer(params.indirect_start_address, bytes),
                            device(params.indirect_start_address),
                            params.include_count ? device(params.count_start_address) : 0,
                            fmt::join(guest, ","), guest_count);
        // GPU-current arguments: copied after the draw, read when the copy completed.
        static const bool args = [] {
            const char* value = std::getenv("EDEN_NX2_PROV_ARGS");
            return value == nullptr || value[0] != '0';
        }();
        if (args && prov_draw_recorded && bytes != 0 && !params.is_byte_count &&
            prov_args.size() < 4096) {
            // A native array draw's command is its arguments: no capture of its own.
            auto words = params.host_command
                             ? params.host_command
                             : CaptureNativeIndirectParameters(params.indirect_start_address, bytes);
            auto count = params.include_count
                             ? CaptureNativeIndirectParameters(params.count_start_address, 4)
                             : std::shared_ptr<VideoCore::NativeIndirectBuffer>{};
            if (words) {
                prov_args.push_back({seq, Prov::Window(), std::move(words), std::move(count),
                                     std::move(guest), guest_count});
            }
        }
    } else {
        body += fmt::format(R"(,"n":{},"inst":{},"first":{},"bv":{},"bi":{})",
                            is_indexed ? draw_state.index_buffer.count
                                       : draw_state.vertex_buffer.count,
                            prov_draw_instances,
                            is_indexed ? draw_state.index_buffer.first
                                       : draw_state.vertex_buffer.first,
                            is_indexed ? draw_state.base_index : 0, draw_state.base_instance);
    }
    if (prov_draw_depth_override != ~0U) {
        // A diagnostic (EDEN_NX2_RELAX_DEPTH_*, EDEN_NX2_PROXY_*) drew with this depth compare.
        body += fmt::format(R"(,"dfo":{})", prov_draw_depth_override);
    }
    if (!prov_draw_host.empty()) {
        body += R"(,"host":)";
        body += prov_draw_host;
    }
    std::string banks = "[";
    for (u32 stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
        // unique_hashes: VertexA, VertexB, then one per stage from VertexB on.
        if (pipeline && pipeline->CacheKey().unique_hashes[stage + 1] == 0 &&
            (stage != 0 || pipeline->CacheKey().unique_hashes[0] == 0)) {
            continue;
        }
        const auto& stage_banks = maxwell3d->state.shader_stages[stage].const_buffers;
        for (u32 bank = 0; bank < Maxwell::MaxConstBuffers; ++bank) {
            const auto& cb = stage_banks[bank];
            if (cb.enabled && cb.size != 0) {
                ProvAppendBank(banks, *gpu_memory, stage, bank, cb.address, cb.size);
            }
        }
    }
    banks += ']';
    const auto& origin = Prov::CurrentOrigin();
    body += fmt::format(R"(,"cb":{},"cbv":"guest","ssbo":{},"img":{},"tex":{},"seg":"{:x}","sub":{},)"
                        R"("pbe":{},"mac":{})",
                        banks, Prov::TakeSsbos(), Prov::TakeImages(), Prov::TakeTextures(),
                        maxwell3d->current_dma_segment, origin.sub, origin.pbe, origin.mac);
    Prov::WriteReserved(seq, "drw", body);
}

void RasterizerVulkan::ProvRecordDispatch(const ComputePipeline* pipeline, std::string_view why,
                                          bool dispatched, bool split) {
    namespace Prov = VideoCommon::Prov;
    const u64 seq = Prov::CurrentWriter();
    Prov::CurrentWriter() = 0;
    const auto& qmd = kepler_compute->launch_description;
    std::string body = fmt::format(R"("t":"{}","why":{},"native":{})",
                                   dispatched ? "ok" : "skip", Prov::Quote(why),
                                   kepler_compute->IsNativeMode() ? 1 : 0);
    if (pipeline) {
        body += fmt::format(R"(,"cs":"{:x}","ugw":{})", pipeline->ShaderHash(),
                            pipeline->UntrackedGlobalWrites());
    }
    if (const auto indirect = kepler_compute->GetIndirectComputeAddress()) {
        std::array<u32, 3> guest{};
        gpu_memory->ReadBlockUnsafe(*indirect, guest.data(), sizeof(guest));
        const auto daddr = gpu_memory->GpuToCpuAddress(*indirect);
        const auto writer = daddr ? Prov::LastWriter(*daddr, sizeof(guest)) : std::nullopt;
        body += fmt::format(R"(,"ind":{{"va":"{:x}","guest":[{}],"lw":{},"da":"{:x}"}})",
                            *indirect, fmt::join(guest, ","), writer ? writer->seq : 0,
                            daddr.value_or(0));
    } else {
        body += fmt::format(R"(,"grid":[{},{},{}])", qmd.grid_dim_x, qmd.grid_dim_y,
                            qmd.grid_dim_z);
    }
    if (split) {
        body += R"(,"split":1)";
    }
    std::string banks = "[";
    for (u32 bank = 0; bank < Tegra::Engines::KeplerCompute::NumConstBuffers; ++bank) {
        if (((qmd.const_buffer_enable_mask >> bank) & 1) != 0) {
            const auto& cb = qmd.const_buffer_config[bank];
            ProvAppendBank(banks, *gpu_memory, 5, bank, cb.Address(), cb.size.Value());
        }
    }
    banks += ']';
    const auto& origin = Prov::CurrentOrigin();
    body += fmt::format(R"(,"cb":{},"cbv":"guest","ssbo":{},"img":{},"tex":{},"seg":"{:x}",)"
                        R"("sub":{},"pbe":{},"mac":{})",
                        banks, Prov::TakeSsbos(), Prov::TakeImages(), Prov::TakeTextures(),
                        kepler_compute->current_dma_segment, origin.sub, origin.pbe, origin.mac);
    Prov::WriteReserved(seq, "dsp", body);
}

// Qualification reads the accepted attachment under the texture lock. Do not arm any
// pages until every structural, mapping, pattern and direct-access check has passed.
RasterizerVulkan::R1Plan RasterizerVulkan::R1Qualify(u32 slot, bool color, bool covers) noexcept {
    if (!VideoCommon::Coh::r1_on || !color) {
        return {};
    }
    using VideoCommon::Nx2Perf::Counter;
    try {
        const auto& regs = maxwell3d->regs;
        if (slot >= regs.rt_control.count || slot >= Maxwell::NumRenderTargets) {
            return {};
        }
        const auto& rt = regs.rt[slot];
        if (rt.format == Tegra::RenderTargetFormat::NONE || rt.Address() == 0) {
            return {};
        }
        const auto image = texture_cache.ColorTargetImage(slot);
        if (!image.found) {
            return {};
        }
        std::optional<u32> pattern;
        if (r1_formats[static_cast<size_t>(image.format)]) {
            pattern = R1Pattern(image.format, R1ClearValue(image.format, regs.clear_color));
        }
        using VideoCommon::ImageFlagBits;
        constexpr ImageFlagBits unusable = ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
                                           ImageFlagBits::Remapped | ImageFlagBits::Unbacked |
                                           ImageFlagBits::UnwrittenSparse |
                                           ImageFlagBits::SparseLayers | ImageFlagBits::Converted;
        // (A rescaled image is recorded too: the constant and the guest extent, which the
        // checks below read from the image's info and the target's registers, do not depend on
        // the host scale; `covers` is judged on the host render area by Clear)
        const VideoCommon::ImageInfo live(rt, regs.anti_alias_samples_mode);
        const VideoCommon::ImageInfo& held = *image.info;
        // The first reason that holds, the structural ones first: `Format` and `Value` count
        // clears that would be recorded but for the encoder
        const auto refuse = [&](R1Refusal reason) -> R1Plan {
            R1Refuse(reason, image.cpu_addr, image.guest_size, image.width, image.height,
                     static_cast<u32>(image.format), static_cast<u32>(image.flags));
            return {};
        };
        if (query_cache_runtime.HostConditionalRenderingSet()) {
            return refuse(R1Refusal::Predicated);
        }
        if (!covers) {
            return refuse(R1Refusal::Partial);
        }
        if (image.type != VideoCommon::ImageType::e2D || image.levels != 1 || image.layers != 1) {
            return refuse(R1Refusal::Shape);
        }
        if (image.width != rt.width || image.height != rt.height) {
            return refuse(R1Refusal::NotTarget);
        }
        if (True(image.flags & unusable)) {
            return refuse(True(image.flags & ImageFlagBits::Converted) ? R1Refusal::Converted
                                                                       : R1Refusal::Sparse);
        }
        if (live.num_samples != 1 || held.num_samples != 1) {
            return refuse(R1Refusal::Msaa);
        }
        if (live.format != held.format || live.block.height != held.block.height ||
            live.tile_width_spacing != held.tile_width_spacing ||
            VideoCommon::CalculateGuestSizeInBytes(live) != image.guest_size) {
            return refuse(R1Refusal::Layout);
        }
        // gap-free (plan S4): the texels are every guest byte
        if (image.guest_size !=
            u64{image.width} * image.height * VideoCore::Surface::BytesPerBlock(image.format)) {
            return refuse(R1Refusal::Gaps);
        }
        if (!pattern) {
            return refuse(r1_formats[static_cast<size_t>(image.format)] ? R1Refusal::Value
                                                                        : R1Refusal::Format);
        }
        // The game's rect covers the image (not the host render area, which shrinks to the
        // smallest attachment)
        s64 x0 = regs.surface_clip.x, y0 = regs.surface_clip.y;
        s64 x1 = x0 + regs.surface_clip.width, y1 = y0 + regs.surface_clip.height;
        if (regs.clear_control.use_scissor && regs.scissor_test[0].enable) {
            const VkRect2D scissor = GetScissorState(regs, 0);
            x0 = (std::max<s64>)(x0, scissor.offset.x);
            y0 = (std::max<s64>)(y0, scissor.offset.y);
            x1 = (std::min<s64>)(x1, s64{scissor.offset.x} + scissor.extent.width);
            y1 = (std::min<s64>)(y1, s64{scissor.offset.y} + scissor.extent.height);
        }
        x1 = (std::min<s64>)(x1, rt.width);
        y1 = (std::min<s64>)(y1, rt.height);
        if (x0 > 0 || y0 > 0 || x1 < s64{image.width} || y1 < s64{image.height}) {
            return refuse(R1Refusal::Rect);
        }
        if (gpu_memory->GpuToCpuAddress(rt.Address()) != std::optional<DAddr>{image.cpu_addr} ||
            !gpu_memory->IsContinuousRange(rt.Address(), image.guest_size)) {
            return refuse(R1Refusal::Mapping);
        }
        std::scoped_lock lock{buffer_cache.mutex}; // (texture cache -> buffer cache, as elsewhere)
        // (under the buffer cache's lock: direct pages are marked by the binding thread under it)
        if (VideoCommon::Nx2Direct::Pages::AnyIn(image.cpu_addr, image.guest_size)) {
            VideoCommon::Nx2Perf::Add(Counter::CohR1Direct);
            return {};
        }
        const u64 begin = (image.cpu_addr + 4095) & ~u64{4095};
        const u64 end = (image.cpu_addr + image.guest_size) & ~u64{4095};
        if (begin >= end) return {};
        return {image.cpu_addr, image.guest_size, begin, end, *pattern};
    } catch (...) {
        R1Refuse(R1Refusal::Exception, 0, 0, 0, 0, 0, 0);
        return {};
    }
}

void RasterizerVulkan::R1ClearReserve(const R1Plan& plan) noexcept {
    if (!plan.size) return;
    VideoCommon::CohDir::ReserveClear(plan.begin, plan.end);
    if (VideoCommon::Coh::r1_excl) VideoCommon::Coh::R1Reserve(plan.begin, plan.end);
}

void RasterizerVulkan::ConstantClear(const R1Plan& plan) noexcept {
    if (!plan.size) return;
    try {
        std::scoped_lock lock{buffer_cache.mutex};
        if (!VideoCommon::Nx2Direct::Pages::AnyIn(plan.address, plan.size)) {
            const auto [begin, end] = buffer_cache.R1Arm(plan.address, plan.size);
            if (begin < end) {
                VideoCommon::Coh::R1Record(begin, end, plan.pattern, plan.address,
                                           plan.address + plan.size, VideoCommon::Coh::g_op.stamp);
                return;
            }
        }
    } catch (...) {
        R1Refuse(R1Refusal::Exception, 0, 0, 0, 0, 0, 0);
    }
    // Never tear down a pre-existing obligation sharing a refused reservation.
    VideoCommon::CohHold::ReleaseUnused(plan.begin, plan.end);
}

namespace {
constexpr std::array<const char*, 14> R1RefusalNames{
    "predicated", "partial", "shape", "not_target", "sparse", "converted", "msaa",
    "layout",     "gaps",    "format", "value",     "rect",   "mapping",   "exception"};
} // Anonymous namespace

void RasterizerVulkan::R1Refuse(R1Refusal reason, u64 device_addr, u64 guest_size, u32 width,
                                u32 height, u32 format, u32 flags) noexcept {
    // Under Clear's texture cache lock (the tallies are its).
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CohR1Unsupported);
    auto& tally = r1_refusals[static_cast<size_t>(reason)];
    try {
        // With the counters on: whether a buffer copy lies over the image (a consumer of its
        // guest bytes on the buffer side may exist; without one the refusal costs nothing)
        bool buffered = false;
        if (VideoCommon::Nx2Perf::enabled && guest_size != 0) {
            std::scoped_lock lock{buffer_cache.mutex}; // (texture cache -> buffer cache)
            buffered = buffer_cache.IsRegionRegistered(device_addr, guest_size);
        }
        if (tally[0]++ == 0) {
            LOG_INFO(Render_Vulkan,
                     "EDEN_NX2_COH_R1: first clear not recorded for reason {}: image {:#x}+{:#x} "
                     "{}x{} format {} flags {:#x} buffer over it {}",
                     R1RefusalNames[static_cast<size_t>(reason)], device_addr, guest_size, width,
                     height, format, flags, buffered);
        }
        tally[1] += buffered;
    } catch (...) {
    }
}

void RasterizerVulkan::R1LogRefusals() noexcept {
    VideoCommon::Coh::R1LogCuts();
    try {
        std::string line;
        for (size_t i = 0; i < r1_refusals.size(); ++i) {
            if (r1_refusals[i][0] != 0) {
                line += fmt::format(" {}={}/{}", R1RefusalNames[i], r1_refusals[i][0],
                                    r1_refusals[i][1]);
            }
        }
        if (!line.empty()) {
            LOG_INFO(Render_Vulkan,
                     "EDEN_NX2_COH_R1 clears not recorded, by reason (all / with a buffer over "
                     "the image):{}",
                     line);
        }
    } catch (...) {
    }
}

void RasterizerVulkan::XferSelfTest() noexcept {
    // Plan Stage 2C step 1, R0's private legs (no trigger uses them yet): host layout ->
    // SwizzleImageToSpan -> guest layout -> UnswizzleImageFromSpan gives the host layout back,
    // and guest bytes no texel covers keep their sentinel. With this address space's tiling.
    if (xfer_selftest_done || !VideoCommon::Coh::xfer_on || gpu_memory == nullptr) {
        return;
    }
    xfer_selftest_done = true;
    using VideoCommon::ImageInfo;
    using VideoCommon::ImageType;
    using VideoCore::Surface::PixelFormat;
    const bool native = gpu_memory->UsesNativeTiling();
    u32 failed = 0;
    u32 cases = 0;
    std::string detail;
    const auto leg = [&](const char* name, const ImageInfo& info, bool expect_padding) {
        ++cases;
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(info);
        const size_t host_size = VideoCommon::CalculateUnswizzledSizeBytes(info);
        std::vector<u8> guest(guest_size, 0xEE);
        std::vector<u8> host(host_size);
        std::vector<u8> back(host_size, 0);
        for (size_t i = 0; i < host_size; ++i) {
            host[i] = static_cast<u8>((i * 131 + 7) % 251); // (never the sentinel)
        }
        // The copies of this layout, from an unswizzle of the untouched guest bytes
        const auto copies = VideoCommon::UnswizzleImageFromSpan(*gpu_memory, info, guest, back);
        VideoCommon::SwizzleImageToSpan(info, copies, host, guest, native);
        std::ranges::fill(back, u8{0});
        (void)VideoCommon::UnswizzleImageFromSpan(*gpu_memory, info, guest, back);
        // A pitch-linear host layout carries the row padding too: only the texel bytes of each
        // row were written, so compare those
        bool same = true;
        if (info.type == ImageType::Linear) {
            const u32 row = info.size.width * VideoCore::Surface::BytesPerBlock(info.format);
            for (u32 y = 0; y < info.size.height && same; ++y) {
                same = std::memcmp(host.data() + size_t{y} * info.pitch,
                                   back.data() + size_t{y} * info.pitch, row) == 0;
            }
        } else {
            same = host == back;
        }
        const size_t untouched = static_cast<size_t>(std::ranges::count(guest, u8{0xEE}));
        if (!same || (expect_padding && untouched == 0)) {
            ++failed;
            detail += fmt::format("{}{} (round trip {}, untouched guest bytes {} of {})",
                                  detail.empty() ? "" : ", ", name, same ? "ok" : "differs",
                                  untouched, guest_size);
        }
    };
    try {
        ImageInfo rgba;
        rgba.format = PixelFormat::A8B8G8R8_UNORM;
        rgba.type = ImageType::e2D;
        rgba.size = {37, 21, 1};
        rgba.block = {0, 4, 0};
        rgba.layer_stride = VideoCommon::CalculateLayerStride(rgba);
        leg("block-linear 37x21 rgba8", rgba, true);
        ImageInfo mips = rgba;
        mips.size = {64, 64, 1};
        mips.resources.levels = 3;
        mips.resources.layers = 2;
        mips.layer_stride = VideoCommon::CalculateLayerStride(mips); // (as a real image's info)
        leg("block-linear 64x64 rgba8 3 levels 2 layers", mips, false);
        ImageInfo bc;
        bc.format = PixelFormat::BC1_RGBA_UNORM;
        bc.type = ImageType::e2D;
        bc.size = {40, 24, 1};
        bc.block = {0, 3, 0};
        bc.layer_stride = VideoCommon::CalculateLayerStride(bc);
        leg("block-linear 40x24 bc1", bc, false);
        ImageInfo linear;
        linear.format = PixelFormat::A8B8G8R8_UNORM;
        linear.type = ImageType::Linear;
        linear.size = {40, 10, 1};
        linear.pitch = 192;
        leg("pitch-linear 40x10 rgba8 pitch 192", linear, true);
    } catch (...) {
        ++failed;
        detail += "exception";
    }
    VideoCommon::Coh::SelftestFailed(failed);
    xfer_selftest_failures += failed;
    if (failed == 0) {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_XFER span self-test: passed ({} layouts, {} tiling)",
                 cases, native ? "native" : "classic");
    } else {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_XFER span self-test: {} of {} failed: {}", failed,
                  cases, detail);
    }
    XferPassSelfTest(native);
    // The image transfers are judged against the span legs and run the pass: with either one
    // wrong nothing can be shown, and no format becomes eligible
    if (xfer_selftest_failures == 0) {
        XferImageSelfTest(native);
    } else {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_XFER image self-test: not run (its references "
                                 "failed above); no format is eligible");
    }
    // One line for the whole boot (the frame counters do not show a failure made here)
    const size_t eligible = texture_cache_runtime.xfer_formats.count();
    if (xfer_selftest_failures == 0) {
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_XFER self-tests: all passed ({} formats eligible for transfers)",
                 eligible);
    } else {
        LOG_ERROR(Render_Vulkan,
                  "EDEN_NX2_COH_XFER self-tests: {} FAILED ({} formats eligible for transfers)",
                  xfer_selftest_failures, eligible);
    }
}

void RasterizerVulkan::XferPassSelfTest(bool native) noexcept {
    // Plan Stage 2C step 1b: the buffer-to-buffer pass (BlockLinearCopyPass) against the span
    // legs, one level of an odd-sized image per block size, both directions, on staging
    // buffers. Bytes of the guest side no block covers must keep their sentinel.
    if (!texture_cache_runtime.bl_copy_pass) {
        ++xfer_selftest_failures; // (built with the switch: not there, nothing can be shown)
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_XFER pass self-test: the pass is not built");
        return;
    }
    using VideoCommon::ImageInfo;
    using VideoCore::Surface::PixelFormat;
    static constexpr std::array formats{
        PixelFormat::R8_UNORM,           PixelFormat::R8G8_UNORM, PixelFormat::A8B8G8R8_UNORM,
        PixelFormat::R16G16B16A16_FLOAT, PixelFormat::R32G32B32A32_FLOAT,
    };
    u32 failed = 0;
    std::string detail;
    try {
        struct Case {
            std::vector<u8> host;      // linear ramp
            std::vector<u8> guest_cpu; // its swizzle by the span leg, over a sentinel
            StagingBufferRef guest_down;
            StagingBufferRef linear_down;
            VkDeviceSize guest_down_at;
            VkDeviceSize linear_down_at;
            u32 bytes;
        };
        std::vector<Case> cases;
        // (16 spare bytes: the pass wants offsets that are multiples of 16)
        const auto at16 = [](const StagingBufferRef& ref) {
            return Common::AlignUp(ref.offset, VkDeviceSize{16});
        };
        for (const PixelFormat format : formats) {
            ImageInfo info;
            info.format = format;
            info.type = VideoCommon::ImageType::e2D;
            info.size = {37, 21, 1};
            info.block = {0, 4, 0};
            info.native_tiling = native;
            info.layer_stride = VideoCommon::CalculateLayerStride(info);
            const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(info);
            const size_t host_size = VideoCommon::CalculateUnswizzledSizeBytes(info);
            Case test;
            test.bytes = VideoCore::Surface::BytesPerBlock(format);
            test.host.resize(host_size);
            for (size_t i = 0; i < host_size; ++i) {
                test.host[i] = static_cast<u8>((i * 131 + 7) % 251);
            }
            test.guest_cpu.assign(guest_size, 0xEE);
            std::vector<u8> scratch(host_size);
            const auto copies =
                VideoCommon::UnswizzleImageFromSpan(*gpu_memory, info, test.guest_cpu, scratch);
            VideoCommon::SwizzleImageToSpan(info, copies, test.host, test.guest_cpu, native);

            const auto swizzles = VideoCommon::FullUploadSwizzles(info);
            const auto params =
                VideoCommon::Accelerated::MakeBlockLinearSwizzle2DParams(swizzles[0], info);
            const BlockLinearCopyPass::Level level{
                .blocks_x = swizzles[0].num_tiles.width,
                .blocks_y = swizzles[0].num_tiles.height,
                .row_blocks = swizzles[0].num_tiles.width,
                .bytes_per_block_log2 = params.bytes_per_block_log2,
                .block_size = params.block_size,
                .x_shift = params.x_shift,
                .block_height = params.block_height,
                .block_height_mask = params.block_height_mask,
                .native_tiling = native,
            };
            // linear -> guest
            const auto linear_up = staging_pool.Request(host_size + 16, MemoryUsage::Upload);
            const VkDeviceSize linear_up_at = at16(linear_up);
            std::memcpy(linear_up.mapped_span.data() + (linear_up_at - linear_up.offset),
                        test.host.data(), host_size);
            test.guest_down = staging_pool.Request(guest_size + 16, MemoryUsage::Download);
            test.guest_down_at = at16(test.guest_down);
            std::memset(test.guest_down.mapped_span.data(), 0xEE,
                        test.guest_down.mapped_span.size());
            texture_cache_runtime.bl_copy_pass->Copy(linear_up.buffer, linear_up_at, host_size,
                                                     test.guest_down.buffer, test.guest_down_at,
                                                     guest_size, level, true);
            // guest -> linear
            const auto guest_up = staging_pool.Request(guest_size + 16, MemoryUsage::Upload);
            const VkDeviceSize guest_up_at = at16(guest_up);
            std::memcpy(guest_up.mapped_span.data() + (guest_up_at - guest_up.offset),
                        test.guest_cpu.data(), guest_size);
            test.linear_down = staging_pool.Request(host_size + 16, MemoryUsage::Download);
            test.linear_down_at = at16(test.linear_down);
            std::memset(test.linear_down.mapped_span.data(), 0,
                        test.linear_down.mapped_span.size());
            texture_cache_runtime.bl_copy_pass->Copy(test.linear_down.buffer,
                                                     test.linear_down_at, host_size,
                                                     guest_up.buffer, guest_up_at, guest_size,
                                                     level, false);
            cases.push_back(std::move(test));
        }
        if (!scheduler.Finish()) return;
        for (const Case& test : cases) {
            const u8* const guest_gpu = test.guest_down.mapped_span.data() +
                                        (test.guest_down_at - test.guest_down.offset);
            const u8* const linear_gpu = test.linear_down.mapped_span.data() +
                                         (test.linear_down_at - test.linear_down.offset);
            const bool to_guest =
                std::memcmp(guest_gpu, test.guest_cpu.data(), test.guest_cpu.size()) == 0;
            const bool to_linear =
                std::memcmp(linear_gpu, test.host.data(), test.host.size()) == 0;
            if (!to_guest || !to_linear) {
                ++failed;
                detail += fmt::format("{}{} B/block (to guest {}, to linear {})",
                                      detail.empty() ? "" : ", ", test.bytes,
                                      to_guest ? "ok" : "differs", to_linear ? "ok" : "differs");
            }
        }
    } catch (...) {
        ++failed;
        detail += "exception";
    }
    VideoCommon::Coh::SelftestFailed(failed);
    xfer_selftest_failures += failed;
    if (failed == 0) {
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_XFER pass self-test: passed ({} block sizes, both directions, {} "
                 "tiling)",
                 formats.size(), native ? "native" : "classic");
    } else {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_XFER pass self-test: {} failed: {}", failed, detail);
    }
}

void RasterizerVulkan::XferImageSelfTest(bool native) noexcept {
    // Plan Stage 2C step 1c. Per format, small images in each layout:
    //   block-linear: 37 x 35 blocks, block height 4 gobs (32 rows: the level crosses a block
    //                 row), two levels;
    //   tail levels:  37 x 21 texels with six levels down to 1 x 1 (for a compressed format the
    //                 size is no multiple of its block, and the tail is smaller than one);
    //   pitch-linear: row padding, one level and layer, 1x1 colour formats.
    // Two layers; four for depth and stencil formats, whose copies want every level's linear
    // offset a multiple of 4. Per image:
    //   R2: guest bytes -> image by XferGuestToImage, against the upload path (UnswizzleImage's
    //       bytes, Image::UploadMemory): both images are downloaded and must be equal.
    //   R3: image -> guest bytes by XferImageToGuest, against the download path
    //       (Image::DownloadMemory, SwizzleImage's layout): every byte a texel covers equal,
    //       every byte none covers (the padding mask, and the staging bytes around the range)
    //       still the sentinel.
    // Fail closed: a format is used by the transfers only if every layout passes and its guest
    // bytes come back unchanged through the host image. Taken out with a reason, without being a
    // failure: bytes that do not come back; a host download that leaves texel bytes unwritten
    // (two downloads of one image over different fills differ: the CPU path's bytes are not
    // defined either); a guest depth format on a float host image.
    TextureCacheRuntime& runtime = texture_cache_runtime;
    using VideoCommon::ImageInfo;
    using VideoCommon::ImageType;
    using VideoCore::Surface::PixelFormat;
    using VideoCore::Surface::SurfaceType;
    enum class Result { Ok, NotEligible, Refused, Failed };
    // The fills below never hold this byte, so a padding byte that was written shows
    constexpr u8 SENTINEL = 0xFF;
    // A guest range that starts at a multiple of 16 which is no multiple of the pass's
    // binding alignment (256): the remainder goes through its push constants
    constexpr VkDeviceSize GUEST_LEAD = 48;
    constexpr size_t GUEST_SLACK = 256 + GUEST_LEAD + 16;
    const auto guest_at = [](const StagingBufferRef& ref) {
        return Common::AlignUp(ref.offset, VkDeviceSize{256}) + GUEST_LEAD;
    };
    std::string failed;
    std::string refused;
    u32 failures = 0;
    u64 padding_bytes = 0;
    const auto fill = [](std::span<u8> bytes, bool float_depth) {
        if (float_depth) {
            // Legal depth values (VUID-vkCmdCopyBufferToImage-None-07931: within [0, 1]):
            // m / 256 with m in 0..250, whose bytes are 0x00, 0x3B..0x3F or mantissa bits
            // that are never all ones
            for (size_t i = 0; i + sizeof(float) <= bytes.size(); i += sizeof(float)) {
                const float value =
                    static_cast<float>((i / sizeof(float) * 131 + 7) % 251) / 256.0f;
                std::memcpy(bytes.data() + i, &value, sizeof(float));
            }
            return;
        }
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<u8>((i * 131 + 7) % 251);
        }
    };
    const auto run = [&](const ImageInfo& info, const char* layout, bool float_depth) -> Result {
        const auto note = [&](std::string& list, std::string_view reason) {
            list += fmt::format(" {}/{} ({})", info.format, layout, reason);
        };
        Image image_cpu{runtime, info, 0, 0};
        Image image_gpu{runtime, info, 0, 0};
        // Whatever is recorded below has run before the images go, on every way out (a
        // refusal, a failure, an exception from an allocation)
        bool finished = false;
        SCOPE_EXIT {
            try {
                if (!finished) {
                    (void)scheduler.Finish(); // self-test exit only, no result is consumed
                }
            } catch (...) {
            }
        };
        if (!runtime.XferSupports(image_cpu)) {
            return Result::NotEligible;
        }
        const size_t guest_size = image_cpu.guest_size_bytes;
        const size_t host_size = image_cpu.unswizzled_size_bytes;
        std::vector<u8> guest(guest_size);
        fill(guest, float_depth);
        std::vector<u8> host(host_size);
        const auto up_copies = VideoCommon::UnswizzleImageFromSpan(*gpu_memory, info, guest, host);
        const auto cpu_copies = VideoCommon::FullDownloadCopies(info); // (SwizzleImage's)
        const auto down_copies = TextureCacheRuntime::XferCopies(info);
        // All staging first, then the recording
        const StagingBufferRef up_cpu = staging_pool.Request(host_size, MemoryUsage::Upload);
        const StagingBufferRef up_gpu =
            staging_pool.Request(guest_size + GUEST_SLACK, MemoryUsage::Upload);
        const StagingBufferRef down_cpu = staging_pool.Request(host_size, MemoryUsage::Download);
        const StagingBufferRef down_gpu = staging_pool.Request(host_size, MemoryUsage::Download);
        const StagingBufferRef down_again = staging_pool.Request(host_size, MemoryUsage::Download);
        const StagingBufferRef guest_gpu =
            staging_pool.Request(guest_size + GUEST_SLACK, MemoryUsage::Download);
        const VkDeviceSize up_gpu_at = guest_at(up_gpu);
        const VkDeviceSize guest_gpu_at = guest_at(guest_gpu);
        const size_t guest_gpu_lead = static_cast<size_t>(guest_gpu_at - guest_gpu.offset);
        const std::span<u8> guest_gpu_all{guest_gpu.mapped_span.data(),
                                          guest_gpu_lead + guest_size + 16};
        const std::span<const u8> guest_gpu_bytes = guest_gpu_all.subspan(guest_gpu_lead, guest_size);
        std::memcpy(up_cpu.mapped_span.data(), host.data(), host_size);
        std::memcpy(up_gpu.mapped_span.data() + (up_gpu_at - up_gpu.offset), guest.data(),
                    guest_size);
        std::memset(down_cpu.mapped_span.data(), 0, host_size);
        std::memset(down_gpu.mapped_span.data(), 0, host_size);
        std::memset(down_again.mapped_span.data(), 0xFF, host_size);
        std::memset(guest_gpu_all.data(), SENTINEL, guest_gpu_all.size());
        // The upload path's image, and R2's; both by the download path; R3 of the upload
        // path's image
        image_cpu.UploadMemory(up_cpu, up_copies);
        if (!runtime.XferGuestToImage(image_gpu, up_gpu.buffer, up_gpu_at, native)) {
            note(failed, "R2 refused an image XferSupports took");
            return Result::Failed;
        }
        image_cpu.DownloadMemory(down_cpu, down_copies);
        image_gpu.DownloadMemory(down_gpu, down_copies);
        image_cpu.DownloadMemory(down_again, down_copies);
        if (!runtime.XferImageToGuest(image_cpu, guest_gpu.buffer, guest_gpu_at, native)) {
            note(failed, "R3 refused an image XferSupports took");
            return Result::Failed;
        }
        if (!scheduler.Finish()) return Result::Failed;
        finished = true;

        const std::span<const u8> image_bytes{down_cpu.mapped_span.data(), host_size};
        std::vector<u8> guest_cpu(guest_size, SENTINEL);
        VideoCommon::SwizzleImageToSpan(info, cpu_copies, image_bytes, guest_cpu, native);
        std::vector<u8> guest_again(guest_size, SENTINEL);
        VideoCommon::SwizzleImageToSpan(
            info, cpu_copies, std::span<const u8>{down_again.mapped_span.data(), host_size},
            guest_again, native);
        if (guest_again != guest_cpu) {
            note(refused, "the host download leaves texel bytes unwritten");
            return Result::Refused;
        }
        // The padding mask: the bytes a swizzle of this image writes
        std::vector<u8> covered(guest_size, 0);
        const std::vector<u8> ones(host_size, 0xFF);
        VideoCommon::SwizzleImageToSpan(info, cpu_copies, ones, covered, native);
        size_t r3_differs = 0;
        size_t padding_written = 0;
        size_t inexact = 0;
        size_t padding = 0;
        for (size_t i = 0; i < guest_size; ++i) {
            if (covered[i] == 0) {
                ++padding;
                padding_written += guest_gpu_bytes[i] != SENTINEL ? 1 : 0;
            } else {
                r3_differs += guest_gpu_bytes[i] != guest_cpu[i] ? 1 : 0;
                inexact += guest_cpu[i] != guest[i] ? 1 : 0;
            }
        }
        size_t outside_written = 0;
        for (size_t i = 0; i < guest_gpu_all.size(); ++i) {
            if (i < guest_gpu_lead || i >= guest_gpu_lead + guest_size) {
                outside_written += guest_gpu_all[i] != SENTINEL ? 1 : 0;
            }
        }
        const bool r2 =
            std::memcmp(down_gpu.mapped_span.data(), image_bytes.data(), host_size) == 0;
        if (!r2 || r3_differs != 0 || padding_written != 0 || outside_written != 0) {
            note(failed, fmt::format("R2 {}, R3 {} bytes differ, {} of {} padding bytes written, "
                                     "{} bytes written outside the range",
                                     r2 ? "equal" : "differs", r3_differs, padding_written,
                                     padding, outside_written));
            return Result::Failed;
        }
        if (inexact != 0) {
            note(refused, fmt::format("{} guest bytes do not come back through the host image",
                                      inexact));
            return Result::Refused;
        }
        padding_bytes += padding;
        return Result::Ok;
    };
    u32 passed = 0;
    u32 not_eligible = 0;
    u32 refusals = 0;
    u32 layouts = 0;
    for (size_t index = 0; index < VideoCore::Surface::MaxPixelFormat; ++index) {
        const PixelFormat format = static_cast<PixelFormat>(index);
        const VideoCommon::Extent2D tile{VideoCore::Surface::DefaultBlockWidth(format),
                                         VideoCore::Surface::DefaultBlockHeight(format)};
        const SurfaceType type = VideoCore::Surface::GetFormatType(format);
        runtime.xfer_formats[index] = true; // (XferSupports asks it; taken back below)
        Result result = Result::NotEligible;
        try {
            // A format the host cannot make an image of is not tried (as the image's own
            // create info asks: an unsupported format without alternative comes back as it is)
            constexpr VkFormatFeatureFlags image_usage = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                                         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
            const VkFormat host_format =
                MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, format).format;
            const bool float_depth = format == PixelFormat::D32_FLOAT;
            const bool float_host = host_format == VK_FORMAT_D32_SFLOAT ||
                                    host_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
            if (!device.IsFormatSupported(host_format, image_usage, FormatType::Optimal)) {
                result = Result::NotEligible;
            } else if (type == SurfaceType::Depth && float_host && !float_depth) {
                // (its guest bytes are no floats: the copy would hand the host illegal depths)
                refused += fmt::format(" {} (guest depth bytes on a float host image)", format);
                result = Result::Refused;
            } else {
                const s32 layers = type == SurfaceType::ColorTexture ? 2 : 4;
                ImageInfo info;
                info.format = format;
                info.type = ImageType::e2D;
                info.size = {37 * tile.width, 35 * tile.height, 1};
                info.block = {0, 2, 0};
                info.resources.levels = 2;
                info.resources.layers = layers;
                info.native_tiling = native;
                info.layer_stride = VideoCommon::CalculateLayerStride(info);
                result = run(info, "block-linear", float_depth);
                layouts += result == Result::Ok ? 1 : 0;
                if (result == Result::Ok) {
                    ImageInfo tail = info;
                    tail.size = {37, 21, 1};
                    tail.resources.levels = 6;
                    tail.layer_stride = 0;
                    tail.layer_stride = VideoCommon::CalculateLayerStride(tail);
                    result = run(tail, "tail levels", float_depth);
                    layouts += result == Result::Ok ? 1 : 0;
                }
                if (result == Result::Ok && tile.width == 1 && tile.height == 1 &&
                    type == SurfaceType::ColorTexture) {
                    ImageInfo linear;
                    linear.format = format;
                    linear.type = ImageType::Linear;
                    linear.size = {40, 10, 1};
                    linear.pitch = 48 * VideoCore::Surface::BytesPerBlock(format);
                    result = run(linear, "pitch-linear", false);
                    layouts += result == Result::Ok ? 1 : 0;
                }
            }
        } catch (...) {
            result = Result::Failed;
            failed += fmt::format(" {} (exception)", format);
        }
        runtime.xfer_formats[index] = result == Result::Ok;
        passed += result == Result::Ok ? 1 : 0;
        not_eligible += result == Result::NotEligible ? 1 : 0;
        refusals += result == Result::Refused ? 1 : 0;
        failures += result == Result::Failed ? 1 : 0;
    }
    VideoCommon::Coh::SelftestFailed(failures);
    xfer_selftest_failures += failures;
    if (failures == 0) {
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_XFER image self-test: passed ({} formats, {} layouts, {} tiling, "
                 "{} padding bytes kept; {} formats not eligible; {} taken out:{})",
                 passed, layouts, native ? "native" : "classic", padding_bytes, not_eligible,
                 refusals, refused.empty() ? " none" : refused);
    } else {
        LOG_ERROR(Render_Vulkan,
                  "EDEN_NX2_COH_XFER image self-test: {} formats failed:{}; {} passed, {} not "
                  "eligible, {} taken out:{}",
                  failures, failed, passed, not_eligible, refusals,
                  refused.empty() ? " none" : refused);
    }

    // The upload path's 3D BCn pass (BlockLinearUnswizzle3DPass, TextureCacheRuntime::
    // AccelerateImageUpload) with this tiling, against UnswizzleImage's bytes.
    if (!runtime.bl3d_unswizzle_pass) {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_XFER bcn 3d pass self-test: not run (the pass is "
                                "built with the gpu_unswizzle_enabled setting only)");
        return;
    }
    const char* bcn_failure = nullptr;
    try {
        ImageInfo info;
        info.format = PixelFormat::BC1_RGBA_UNORM;
        info.type = ImageType::e3D;
        info.size = {64, 64, 16};
        info.block = {0, 2, 2};
        info.native_tiling = native;
        Image image{runtime, info, 0, 0};
        SCOPE_EXIT {
            try {
                (void)scheduler.Finish(); // self-test exit only, no result is consumed
            } catch (...) {
            }
        };
        if (False(image.flags & VideoCommon::ImageFlagBits::Converted)) {
            const size_t guest_size = image.guest_size_bytes;
            const size_t host_size = image.unswizzled_size_bytes;
            std::vector<u8> guest(guest_size);
            fill(guest, false);
            std::vector<u8> host(host_size);
            (void)VideoCommon::UnswizzleImageFromSpan(*gpu_memory, info, guest, host);
            const StagingBufferRef up = staging_pool.Request(guest_size, MemoryUsage::Upload);
            const StagingBufferRef down = staging_pool.Request(host_size, MemoryUsage::Download);
            std::memcpy(up.mapped_span.data(), guest.data(), guest_size);
            std::memset(down.mapped_span.data(), 0, host_size);
            runtime.AccelerateImageUpload(image, up, VideoCommon::FullUploadSwizzles(info), 0,
                                          info.size.depth);
            image.DownloadMemory(down, VideoCommon::FullDownloadCopies(info));
            if (!scheduler.Finish()) return;
            if (std::memcmp(down.mapped_span.data(), host.data(), host_size) != 0) {
                bcn_failure = "the image differs from UnswizzleImage's bytes";
            }
        }
    } catch (...) {
        bcn_failure = "exception";
    }
    if (bcn_failure == nullptr) {
        LOG_INFO(Render_Vulkan,
                 "EDEN_NX2_COH_XFER bcn 3d pass self-test: passed (64x64x16 bc1, {} tiling)",
                 native ? "native" : "classic");
    } else {
        ++xfer_selftest_failures;
        VideoCommon::Coh::SelftestFailed(1);
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_XFER bcn 3d pass self-test: {} ({} tiling)",
                  bcn_failure, native ? "native" : "classic");
    }
}

void RasterizerVulkan::R1SelfTest() noexcept {
    if (!VideoCommon::Coh::r1_on) {
        return;
    }
    // Each candidate format, as the texture cache creates it (MaxwellToVK, optimal tiling),
    // cleared to a few values and read back: the format is used only if every value's bytes
    // match the encoder's.
    using PF = VideoCore::Surface::PixelFormat;
    static constexpr std::array candidates{
        PF::R32G32B32A32_FLOAT, PF::R32G32_FLOAT,  PF::R32_FLOAT,          PF::R16G16B16A16_FLOAT,
        PF::R16G16_FLOAT,       PF::R16_FLOAT,     PF::A8B8G8R8_UNORM,     PF::B8G8R8A8_UNORM,
        PF::R8G8_UNORM,         PF::R8_UNORM,      PF::R16G16B16A16_UNORM, PF::R16G16_UNORM,
        PF::R16_UNORM,          PF::A2B10G10R10_UNORM,  PF::R32G32B32A32_UINT,
        PF::R32G32_UINT,        PF::R32_UINT,       PF::R16G16B16A16_UINT,  PF::R16G16_UINT,
        PF::R16_UINT,           PF::A8B8G8R8_UINT,  PF::R8G8_UINT,          PF::R8_UINT,
    };
    static constexpr std::array<std::array<f32, 4>, 5> values{{
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {0.5f, 0.5f, 0.5f, 0.5f},
        {0.25f, 0.75f, 0.25f, 0.75f},
        {0.1f, 0.2f, 0.3f, 0.4f},
    }};
    constexpr u32 extent = 4;
    u32 passed = 0;
    std::string failed;
    try {
        for (const PF format : candidates) {
            const auto info = MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, format);
            const u32 bpp = VideoCore::Surface::BytesPerBlock(format);
            const VkImageCreateInfo ci{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = info.format,
                .extent = {extent, extent, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            vk::Image image = memory_allocator.CreateImage(ci);
            const u64 texels = u64{extent} * extent;
            const auto staging =
                staging_pool.Request(values.size() * texels * bpp, MemoryUsage::Download);
            const VkImage handle = *image;
            for (u32 v = 0; v < values.size(); ++v) {
                const VkClearColorValue color = R1ClearValue(format, values[v]);
                const VkDeviceSize offset = staging.offset + v * texels * bpp;
                scheduler.RequestOutsideRenderPassOperationContext(
                    VideoCommon::Nx2Perf::BreakReason::Clear);
                scheduler.Record([handle, color, buffer = staging.buffer, offset](
                                     vk::CommandBuffer cmdbuf) {
                    constexpr VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    const VkImageMemoryBarrier to_dst{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = handle,
                        .subresourceRange = range,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, to_dst);
                    cmdbuf.ClearColorImage(handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, color,
                                           range);
                    VkImageMemoryBarrier to_src = to_dst;
                    to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, to_src);
                    const VkBufferImageCopy copy{
                        .bufferOffset = offset,
                        .bufferRowLength = 0,
                        .bufferImageHeight = 0,
                        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .imageOffset = {0, 0, 0},
                        .imageExtent = {extent, extent, 1},
                    };
                    cmdbuf.CopyImageToBuffer(handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                             copy);
                    const VkMemoryBarrier to_host{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_HOST_BIT, 0, to_host);
                });
            }
            if (!scheduler.Finish()) return;
            bool ok = true;
            for (u32 v = 0; v < values.size() && ok; ++v) {
                const std::optional<u32> pattern = R1Pattern(format, R1ClearValue(format, values[v]));
                const u8* const bytes = staging.mapped_span.data() + v * texels * bpp;
                for (u64 at = 0; at < texels * bpp && ok; ++at) {
                    if (pattern) {
                        ok = bytes[at] == static_cast<u8>(*pattern >> (8 * (at % 4)));
                    }
                }
                // a value with no pattern (period > 4) is not used; the texel bytes of the
                // first texel must still be what the encoder gives for the periodic ones
            }
            // Keep the image alive until the GPU is done with it (Finish above waited)
            image.reset();
            if (ok) {
                r1_formats[static_cast<size_t>(format)] = true;
                ++passed;
            } else {
                failed += fmt::format(" {}", static_cast<u32>(format));
                VideoCommon::Coh::SelftestFailed(1);
            }
        }
    } catch (...) {
        failed += " (exception)";
    }
    if (failed.empty()) {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH_R1 self-test: passed ({} formats)", passed);
    } else {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_R1 self-test: {} formats passed, failed:{}",
                  passed, failed);
    }
}

void RasterizerVulkan::ProvRecordClear(u32 layer_count) noexcept {
    namespace Prov = VideoCommon::Prov;
    if (!Prov::On()) {
        return;
    }
    try {
        const auto& regs = maxwell3d->regs;
        const u32 slot = regs.clear_surface.RT;
        const auto& rt = regs.rt[slot];
        const auto& scissor = regs.scissor_test[0];
        Prov::Rec("clr",
                  R"("rt":"{:x}","slot":{},"rtw":{},"rth":{},"rtfmt":{},"zeta":"{:x}","mask":"{:x}",)"
                  R"("layers":{},"color":[{},{},{},{}],"depth":{},"stencil":{},"use_scissor":{},)"
                  R"("scissor":[{},{},{},{},{}])",
                  rt.Address(), slot, rt.width, rt.height, static_cast<u32>(rt.format),
                  regs.zeta.Address(), regs.clear_surface.raw, layer_count, regs.clear_color[0],
                  regs.clear_color[1], regs.clear_color[2], regs.clear_color[3], regs.clear_depth,
                  regs.clear_stencil, regs.clear_control.use_scissor ? 1 : 0, scissor.enable,
                  scissor.min_x.Value(), scissor.max_x.Value(), scissor.min_y.Value(),
                  scissor.max_y.Value());
    } catch (...) {
    }
}

namespace {
// EDEN_NX2_HOSTDUMP=<dir> (diagnostic, off when unset): copies the HOST image or buffer behind
// GPU addresses to files around chosen compute dispatches, read from the host resource (a
// staging copy after the GPU finished), not from guest memory.
//   EDEN_NX2_HOSTDUMP_PRESENTS=<first>-<last>[,<first>-<last>...]  (required) the guest present
//       counts (Core::g_nx2_present_count when the dispatch is recorded) to dump in.
//   EDEN_NX2_HOSTDUMP_AT=<rule>[;<rule>...], rule = <b|a><trigger>=<target>[,<target>...]
//       b / a      before the dispatch is configured / after it is recorded
//       trigger    <hex>: a compute shader hash (a prefix of its 16 hex digits); #<n>: the n-th
//                  dispatch (0-based) since the present count changed; *: every dispatch
//       target     i<va>: the image starting at va (level 0, linear rows); b<va>:<size>: the
//                  buffer cache copies of the range (guest memory where no buffer covers a
//                  page); g<va>:<size>: guest memory; a<va>:<size>: the image if one starts at
//                  va, else b (hex numbers)
// Every read waits for the GPU before its copy (the dispatch completed) and after it. Files:
// <dir>/p<present>-o<ordinal>-<b|a>-<hash>-<target>.bin, one JSON line per file in
// <dir>/index.jsonl (what was read: image size/format, buffer pieces, overlapping images).
struct HostDumpTarget {
    char kind;
    u64 va;
    u64 size;
};
struct HostDumpRule {
    bool after;
    std::string hash;  ///< hex prefix, or empty
    s64 ordinal = -1;  ///< or -1
    std::vector<HostDumpTarget> targets;
};
struct HostDumpConfig {
    std::string dir;
    std::vector<std::pair<u64, u64>> presents;
    std::vector<HostDumpRule> rules;
};

std::vector<std::string> SplitText(std::string_view text, char separator) {
    std::vector<std::string> parts;
    size_t begin = 0;
    while (begin <= text.size()) {
        const size_t end = std::min(text.find(separator, begin), text.size());
        if (end > begin) {
            parts.emplace_back(text.substr(begin, end - begin));
        }
        begin = end + 1;
    }
    return parts;
}

const HostDumpConfig& GetHostDumpConfig() {
    static const HostDumpConfig config = [] {
        HostDumpConfig c;
        const char* dir = std::getenv("EDEN_NX2_HOSTDUMP");
        const char* presents = std::getenv("EDEN_NX2_HOSTDUMP_PRESENTS");
        const char* at = std::getenv("EDEN_NX2_HOSTDUMP_AT");
        if (dir == nullptr || *dir == '\0') {
            return c;
        }
        if (presents == nullptr || at == nullptr) {
            LOG_ERROR(Render_Vulkan, "EDEN_NX2_HOSTDUMP needs EDEN_NX2_HOSTDUMP_PRESENTS and "
                                     "EDEN_NX2_HOSTDUMP_AT: off");
            return c;
        }
        for (const std::string& range : SplitText(presents, ',')) {
            char* end{};
            const u64 first = std::strtoull(range.c_str(), &end, 10);
            const u64 last = *end == '-' ? std::strtoull(end + 1, nullptr, 10) : first;
            c.presents.emplace_back(first, last);
        }
        for (const std::string& text : SplitText(at, ';')) {
            const size_t equals = text.find('=');
            if (text.size() < 3 || (text[0] != 'a' && text[0] != 'b') ||
                equals == std::string::npos) {
                LOG_ERROR(Render_Vulkan, "EDEN_NX2_HOSTDUMP_AT: bad rule '{}'", text);
                return HostDumpConfig{};
            }
            HostDumpRule rule{.after = text[0] == 'a'};
            const std::string trigger = text.substr(1, equals - 1);
            if (trigger.starts_with('#')) {
                rule.ordinal = std::strtoll(trigger.c_str() + 1, nullptr, 10);
            } else if (trigger != "*") {
                rule.hash = trigger;
            }
            for (const std::string& target : SplitText(text.substr(equals + 1), ',')) {
                char* end{};
                HostDumpTarget t{.kind = target[0]};
                t.va = std::strtoull(target.c_str() + 1, &end, 16);
                t.size = *end == ':' ? std::strtoull(end + 1, nullptr, 16) : 0;
                if (std::string_view{"ibga"}.find(t.kind) == std::string_view::npos ||
                    (t.kind != 'i' && t.size == 0)) {
                    LOG_ERROR(Render_Vulkan, "EDEN_NX2_HOSTDUMP_AT: bad target '{}'", target);
                    return HostDumpConfig{};
                }
                rule.targets.push_back(t);
            }
            c.rules.push_back(std::move(rule));
        }
        std::error_code error;
        std::filesystem::create_directories(dir, error);
        c.dir = dir;
        LOG_INFO(Render_Vulkan, "EDEN_NX2_HOSTDUMP: {} rules, {} present ranges, into {}",
                 c.rules.size(), c.presents.size(), c.dir);
        return c;
    }();
    return config;
}

bool WriteHostDumpFile(const std::string& path, std::span<const u8> bytes) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        return false;
    }
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    return std::fclose(file) == 0 && ok;
}
} // Anonymous namespace

std::string RasterizerVulkan::HostDumpRead(char kind, GPUVAddr va, u64 size,
                                           std::vector<u8>& out) {
    std::scoped_lock lock{texture_cache.mutex, buffer_cache.mutex};
    if (!scheduler.Finish()) return {};
    if (kind == 'i' || kind == 'a') {
        const std::string fields = texture_cache.Nx2HostDumpImage(va, out);
        if (!fields.empty()) {
            return fmt::format(R"("src":"image",{},"overlaps":{})", fields,
                               texture_cache.Nx2HostImages(va, std::max<u64>(size, 1)));
        }
        if (kind == 'i') {
            out.clear();
            return fmt::format(R"("src":"none","overlaps":{})",
                               texture_cache.Nx2HostImages(va, 1));
        }
    }
    const std::string fields = buffer_cache.Nx2HostDumpBuffer(va, size, kind == 'g', out);
    return fmt::format(R"("src":"{}",{},"overlaps":{})", kind == 'g' ? "guest" : "buffer", fields,
                       texture_cache.Nx2HostImages(va, size));
}

void RasterizerVulkan::Nx2HostDump(GPUVAddr va, u64 size, const std::string& path) {
    std::vector<u8> bytes;
    const std::string fields = HostDumpRead('a', va, size, bytes);
    const bool written = WriteHostDumpFile(path, bytes);
    if (std::FILE* file = std::fopen((path + ".txt").c_str(), "w")) {
        fmt::print(file, R"({{"va":"{:x}","size":{},"written":{},{}}})" "\n", va, size,
                   written ? 1 : 0, fields);
        std::fclose(file);
    }
    LOG_INFO(Render_Vulkan, "nx2: host dump {:#x} ({:#x} bytes) to {}: {}", va, bytes.size(), path,
             fields);
}

void RasterizerVulkan::HostDumpDispatch(u64 shader_hash, bool after) noexcept {
    const HostDumpConfig& config = GetHostDumpConfig();
    if (config.dir.empty()) [[likely]] {
        return;
    }
    // The ordinal of the dispatch since the present count changed, taken before it (the after
    // call of the same dispatch reuses it).
    static u64 ordinal_present = ~0ULL;
    static u32 next_ordinal = 0;
    static u32 ordinal = 0;
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    if (!after) {
        if (present != ordinal_present) {
            ordinal_present = present;
            next_ordinal = 0;
        }
        ordinal = next_ordinal++;
    }
    if (std::ranges::none_of(config.presents, [present](const auto& range) {
            return present >= range.first && present <= range.second;
        })) {
        return;
    }
    try {
        const std::string hash = fmt::format("{:016x}", shader_hash);
        for (const HostDumpRule& rule : config.rules) {
            const bool match = rule.after == after &&
                               (rule.ordinal >= 0 ? rule.ordinal == static_cast<s64>(ordinal)
                                                  : hash.starts_with(rule.hash));
            if (!match) {
                continue;
            }
            for (const HostDumpTarget& target : rule.targets) {
                std::vector<u8> bytes;
                const std::string fields = HostDumpRead(target.kind, target.va, target.size, bytes);
                const std::string name = fmt::format("p{:05}-o{:03}-{}-{}-{}{:x}.bin", present,
                                                     ordinal, after ? 'a' : 'b', hash.substr(0, 8),
                                                     target.kind, target.va);
                const bool written =
                    !bytes.empty() && WriteHostDumpFile(config.dir + "/" + name, bytes);
                if (std::FILE* file = std::fopen((config.dir + "/index.jsonl").c_str(), "a")) {
                    fmt::print(file,
                               R"({{"p":{},"o":{},"ph":"{}","cs":"{}","kind":"{}","va":"{:x}",)"
                               R"("size":{},"file":"{}","written":{},{}}})" "\n",
                               present, ordinal, after ? 'a' : 'b', hash, target.kind, target.va,
                               bytes.size(), written ? name : "", written ? 1 : 0, fields);
                    std::fclose(file);
                }
            }
        }
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_HOSTDUMP: {}", e.what());
    } catch (...) {
    }
}

void RasterizerVulkan::CohDrain() noexcept {
    scheduler.CohDrain();
}

void RasterizerVulkan::CohBeforeClear() noexcept {
    VideoCommon::Coh::BeginOp();
    VideoCommon::CohCensus::NoteGuestOp(2); // a guest operation of its own for the oracle
    scheduler.CohDrain();
}

void RasterizerVulkan::CohCommitDraw() noexcept {
    namespace Coh = VideoCommon::Coh;
    constexpr u32 ALL_BOUND = (1U << (Maxwell::NumRenderTargets + 1)) - 1;
    // Plan amendment 6, ruling 3 (every mode): a draw that may write is accepted here and
    // takes the operation's one sequence number
    const bool writes = draw_emitted || coh_draw_possible;
    if (writes) {
        (void)Coh::StampOp();
    }
    if (Coh::mode == Coh::Mode::Off) {
        if ((Coh::r1_on || VideoCommon::CohDir::on) && writes) {
            // EDEN_NX2_COH_R1 alone: the targets this draw may write (CohImageWrite's drops)
            const u32 slots = draw_emitted ? draw_pipeline->CertainWriteSlots()
                                           : GraphicsPipeline::NoCertainWrites;
            texture_cache.CohCommitWrites(
                slots != GraphicsPipeline::NoCertainWrites ? slots : ALL_BOUND, false, true);
            // (as below: a draw whose depth or stencil test never passes can still write the
            // stencil by its fail operations)
            constexpr u32 DEPTH_STENCIL_OFF = 1U << Maxwell::NumRenderTargets;
            if (slots != GraphicsPipeline::NoCertainWrites && (slots & DEPTH_STENCIL_OFF) == 0 &&
                maxwell3d->regs.rasterize_enable != 0 && WritesStencil(maxwell3d->regs)) {
                texture_cache.CohCommitWrites(DEPTH_STENCIL_OFF, false, false);
            }
        }
    } else if (draw_emitted) {
        // The slots this draw writes (all bound ones when it may still be dropped), the
        // written storage images; a predicated draw may not run
        Coh::SetEmitClass(Coh::FaultDraw);
        const u32 slots = draw_pipeline->CertainWriteSlots();
        const bool known = slots != GraphicsPipeline::NoCertainWrites;
        texture_cache.CohCommitWrites(
            known ? slots : ALL_BOUND,
            known && !query_cache_runtime.HostConditionalRenderingSet(), true);
        // The slot mask counts a draw whose depth or stencil test never passes as writing
        // nothing; with the stencil test on, its fail operations can still write the stencil
        // (WritesStencil: the test on with an operation other than keep under a write mask
        // that is not 0)
        constexpr u32 DEPTH_STENCIL = 1U << Maxwell::NumRenderTargets;
        if (known && (slots & DEPTH_STENCIL) == 0 && maxwell3d->regs.rasterize_enable != 0 &&
            WritesStencil(maxwell3d->regs)) {
            texture_cache.CohCommitWrites(DEPTH_STENCIL, false, false);
        }
    } else if (coh_draw_possible) {
        // Recorded with a count only the GPU has (an indirect or hoisted draw): it may write
        // every bound target
        Coh::SetEmitClass(Coh::FaultDrawPossible);
        texture_cache.CohCommitWrites(ALL_BOUND, false, true);
    } else {
        VideoCommon::CohCensus::NoteGuestOpEmpty(); // a count of zero: it writes nothing
    }
    // The binds the operation reserved, after its image writes. Their cut does not go by what
    // is known of the count (the hook was reached: the draw was not dropped); only the mint
    // does
    if (Coh::g_op.reserved != 0) {
        CohResolveReservations(writes);
    }
    Coh::CommitOp();
}

void RasterizerVulkan::CohCommitClear(const Framebuffer& framebuffer, u32 slot, bool color,
                                      bool depth, bool stencil, bool covers) noexcept {
    namespace Coh = VideoCommon::Coh;
    const bool accepted = coh_clear_accepted != 0;
    if (accepted) {
        (void)Coh::StampOp(); // (every mode: the clear's one sequence number)
    }
    // The cleared targets: the clear is accepted here (it may be recorded later, with the next
    // pass: that sends nothing). Accepted: what the guest asked to clear (a masked, scissored
    // or layered clear writes its targets too). The arguments are the evidence that it covers
    // them: `whole` only when it covers the target with every aspect.
    const bool use_color = (coh_clear_accepted & 1) != 0;
    const bool use_depth = (coh_clear_accepted & 2) != 0;
    const bool use_stencil = (coh_clear_accepted & 4) != 0;
    coh_clear_accepted = 0;
    u32 cleared{};
    bool whole = covers;
    if (use_color && slot < Maxwell::NumRenderTargets && framebuffer.HasAspectColorBit(slot)) {
        cleared |= 1U << slot;
        whole = whole && color;
    }
    const bool has_depth = framebuffer.HasAspectDepthBit();
    const bool has_stencil = framebuffer.HasAspectStencilBit();
    if ((has_depth && use_depth) || (has_stencil && use_stencil)) {
        cleared |= 1U << Maxwell::NumRenderTargets;
        whole = whole && (!has_depth || depth) && (!has_stencil || stencil);
    }
    // Certain: it also runs (no host conditional rendering). The image stamps of this clear
    // are an "is" only with that proof (CohImageWrite; an image of several levels or layers
    // stays a "may" there)
    const bool certain = whole && !query_cache_runtime.HostConditionalRenderingSet();
    texture_cache.coh_stamp_may = certain ? 0 : 1;
    if (Coh::mode == Coh::Mode::Off) {
        if (Coh::r1_on || VideoCommon::CohDir::on) {
            // EDEN_NX2_COH_R1 alone: the cleared targets (CohImageWrite's drops; ConstantClear
            // records a constant afterwards)
            texture_cache.CohCommitWrites(cleared, false, false, Coh::KindClear);
        }
    } else {
        VideoCommon::CohCensus::NoteGuestClear(cleared); // (its deferred load ops name it)
        Coh::SetEmitClass(whole ? Coh::FaultClear : Coh::FaultClearPartial);
        texture_cache.CohCommitWrites(cleared, certain, false, Coh::KindClear);
    }
    texture_cache.coh_stamp_may = 1;
    if (Coh::g_op.reserved != 0) [[unlikely]] {
        // (a clear reserves nothing itself; binds found here were reserved under its window
        // by something else: they are cut, not thrown away with the close below)
        CohResolveReservations(accepted);
    }
    Coh::CommitOp();
}

void RasterizerVulkan::CohCommitDispatch(const ComputePipeline* pipeline,
                                         const u32* dim) noexcept {
    namespace Coh = VideoCommon::Coh;
    // No pipeline: an indirect dispatch, whose grid only the GPU has (it may write). Else one
    // that launches no workgroup writes nothing, and one still waiting for its build may be
    // dropped.
    // A direct dispatch's read capture can follow its commit. Its image
    // writes must expose a pending claim until those observations finish.
    texture_cache.coh_reads_after_commit = pipeline != nullptr;
    const bool writes = pipeline == nullptr || (dim[0] != 0 && dim[1] != 0 && dim[2] != 0);
    if (writes) {
        (void)Coh::StampOp(); // (every mode: the dispatch's one sequence number)
    }
    if (Coh::mode == Coh::Mode::Off) {
        if ((Coh::r1_on || VideoCommon::CohDir::on) && writes) {
            texture_cache.CohCommitWrites(0, false, true); // EDEN_NX2_COH_R1 alone (drops)
        }
    } else {
        Coh::SetEmitClass(Coh::FaultDispatch);
        if (pipeline == nullptr) {
            texture_cache.CohCommitWrites(0, false, true);
        } else if (writes) {
            texture_cache.CohCommitWrites(0, pipeline->IsBuiltAndBound(), true);
        } else {
            VideoCommon::CohCensus::NoteGuestOpEmpty(); // no workgroup: it writes nothing
        }
    }
    texture_cache.coh_reads_after_commit = false;
    // The binds it reserved, after its image writes: cut whenever the hook is reached, minted
    // only when it may write
    if (Coh::g_op.reserved != 0) {
        CohResolveReservations(writes, pipeline != nullptr);
    }
    Coh::CommitOp();
}

void RasterizerVulkan::CohOwnershipTransfer(DAddr addr, u64 size, bool cpu_read) noexcept {
    namespace Census = VideoCommon::CohCensus;
    namespace Coh = VideoCommon::Coh;
    // EDEN_NX2_COH_R1: the page goes to the CPU (its access retried natively): its record bytes
    // go (page-granular), as for any CPU write
    Coh::R1CpuTouch(addr, size, static_cast<u8>(Coh::R1FunnelTransferWrite + cpu_read));
    if (!Census::on && Coh::mode == Coh::Mode::Off) {
        return;
    }
    Census::NoteCpuStore(addr, size, cpu_read ? Census::StoreRead : Census::StoreTrap);
    if (cpu_read) {
        Coh::EmitRange(Coh::ViewRam, Coh::KindUnprotect, false, addr, size);
    } else {
        Coh::Invalidate(addr, size);
    }
}

void RasterizerVulkan::CohDrawTexture() noexcept {
    namespace Coh = VideoCommon::Coh;
    Coh::DiscardOp(); // an operation of its own
    (void)Coh::StampStandalone(); // (its number first: the image's stamp and its emit take it)
    if (Coh::mode == Coh::Mode::Off) {
        if (Coh::r1_on || VideoCommon::CohDir::on) {
            texture_cache.CohCommitWrites(1, false, false, Coh::KindDma); // R1 alone (drops)
        }
        return;
    }
    Coh::SetEmitClass(Coh::FaultDrawTexture);
    texture_cache.CohCommitWrites(1, !query_cache_runtime.HostConditionalRenderingSet(), false,
                                  Coh::KindDma);
    Coh::SetEmitClass(Coh::FaultNone);
}

void RasterizerVulkan::CohSnapshotCopy(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
    GPUVAddr destination) noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on) {
        return;
    }
    Census::NoteGuestOp(3);
    // The copy is named by its source, the snapshot's staging range (the destination's sync
    // may upload the same bytes from another staging buffer first)
    if (const std::optional<DAddr> dst = gpu_memory->GpuToCpuAddress(destination);
        dst && snapshot) {
        const auto& staging = static_cast<const NativeIndirectBufferVulkan&>(*snapshot).staging;
        Census::NoteGuestBytes(*dst, 12, reinterpret_cast<u64>(staging.buffer), staging.offset);
    }
}

u64 RasterizerVulkan::CohImageEnd(DAddr device_addr) noexcept {
    // Only under the texture cache's lock (the binds of a draw or dispatch being set up hold
    // both cache locks; lock order texture -> buffer, so it is never taken here). Asked
    // without it, the reach goes by R1's records alone
    if (!texture_cache.mutex.HeldByThisThread()) [[unlikely]] {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CohReachRecordsOnly);
        return 0;
    }
    return texture_cache.CohImageEndAt(device_addr);
}

void RasterizerVulkan::CohResolveReservations(bool mint, bool defer) noexcept {
    // The write binds the operation reserved: each is cut over its reach, and with the fabric
    // on (`mint`: the operation may write) takes the operation's number over the same reach
    namespace Coh = VideoCommon::Coh;
    for (const Coh::Reservation& reservation : Coh::TakeReservations()) {
        Coh::CommitReservation(reservation, mint, defer);
    }
}

bool RasterizerVulkan::CohInlineWrite(GPUVAddr address, DAddr device, size_t copy_size,
                                      std::span<const u8> memory) noexcept {
    const u64 written = VideoCommon::CohDir::LandInline(*gpu_memory, address, copy_size,
                                                        memory.data());
    if (!VideoCommon::CohDir::settle) {
        gpu_memory->WriteBlockUnsafe(address, memory.data(), copy_size);
    }
    return (!VideoCommon::CohDir::settle || written == copy_size) &&
           buffer_cache.InlineMemory(device, copy_size, memory);
}

void RasterizerVulkan::CohInline(const std::optional<DAddr>& cpu_addr, size_t size) noexcept {
    namespace Census = VideoCommon::CohCensus;
    if (!Census::on || !cpu_addr) {
        return;
    }
    Census::NoteGuestOp(3); // a guest operation of its own (with what other threads noted)
    Census::NoteCpuStore(*cpu_addr, size, Census::StoreInline);
}

void RasterizerVulkan::CohInlineEmit(const std::optional<DAddr>& cpu_addr, size_t size,
                                     bool direct) noexcept {
    if (cpu_addr) {
        VideoCommon::Coh::EmitRange(direct ? VideoCommon::Coh::ViewDirect
                                           : VideoCommon::Coh::ViewRam,
                                    VideoCommon::Coh::KindInline, true, *cpu_addr, size);
    }
}

void RasterizerVulkan::CohBeforeOp(const GraphicsPipeline* graphics, u64 compute) noexcept {
    namespace Census = VideoCommon::CohCensus;
    VideoCommon::Coh::BeginOp();
    if (!Census::on) {
        return;
    }
    Census::CurrentOp op;
    if (graphics != nullptr) {
        // Stage n's shader is program n + 1 (vertex A and B share stage 0)
        const std::array<u64, 6>& hashes = graphics->CacheKey().unique_hashes;
        for (size_t stage = 0; stage + 1 < hashes.size(); ++stage) {
            op.shader[stage] = hashes[stage + 1];
        }
        // What the draw writes, by the oracle's own reading of the registers: no target
        // without rasterization, with a depth or stencil test that never passes, or with
        // an empty scissor; a colour target when the draw has that many, its mask is not
        // 0 and the fragment shader stores the output; depth and stencil by their tests
        // and masks.
        const auto& regs = maxwell3d->regs;
        using CmpOp = Maxwell::ComparisonOp;
        const auto never = [](CmpOp func) {
            return func == CmpOp::Never_D3D || func == CmpOp::Never_GL;
        };
        const auto& scissor = regs.scissor_test[0];
        const bool fragments =
            regs.rasterize_enable != 0 &&
            !(regs.depth_test_enable != 0 && never(regs.depth_test_func)) &&
            !(regs.stencil_enable != 0 &&
              (never(regs.stencil_front_op.func) ||
               (regs.stencil_two_side_enable != 0 && never(regs.stencil_back_op.func)))) &&
            !(scissor.enable != 0 &&
              (scissor.max_x <= scissor.min_x || scissor.max_y <= scissor.min_y));
        op.rasterizes = regs.rasterize_enable != 0;
        op.writes_depth = fragments && WritesDepthStencil(regs);
        if (fragments) {
            const u32 outputs = graphics->FragmentColorOutputs();
            const u32 count = (std::min<u32>)(regs.rt_control.count, 8U);
            for (u32 index = 0; index < count; ++index) {
                const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
                if ((mask.raw & 0x1111) != 0 && ((outputs >> index) & 1) != 0) {
                    op.color_slots |= static_cast<u8>(1U << index);
                }
            }
        }
    } else {
        op.shader[5] = compute;
        op.compute = true;
    }
    Census::NoteGuestOp(op.compute ? 1 : 0);
    Census::SetCurrentOp(op);
    scheduler.CohDrain();
    if (const auto request = Census::TakeProbe(op)) {
        CohProbe(*request);
    }
}

void RasterizerVulkan::CohProbe(const VideoCommon::CohCensus::ProbeRequest& request) noexcept {
    namespace Census = VideoCommon::CohCensus;
    try {
        std::vector<u8> host;
        std::vector<u8> buffer;
        std::vector<u8> guest;
        std::string fields;
        {
            std::scoped_lock lock{texture_cache.mutex, buffer_cache.mutex};
            if (!scheduler.Finish()) return;
            u32 image_id = ~u32{0};
            u32 other_id = ~u32{0};
            const std::string image =
                texture_cache.Nx2HostDumpImage(request.gpu_addr, host, request.image_id, &image_id);
            if (image.empty()) {
                fields = R"("cmp":"no image")";
            } else if (request.other_gpu_addr != 0) {
                // Two images of one shape: their host bytes (level 0)
                const std::string other = texture_cache.Nx2HostDumpImage(
                    request.other_gpu_addr, buffer, request.other_image_id, &other_id);
                if (!other.empty() && other_id == image_id) {
                    fields = fmt::format(R"({},"cmp":"same image","other":"{:x}")", image,
                                         request.other_gpu_addr);
                } else if (other.empty() || buffer.size() != host.size()) {
                    fields = fmt::format(R"({},"cmp":"no other image","other":"{:x}")", image,
                                         request.other_gpu_addr);
                } else {
                    u64 differ = 0;
                    u64 nonzero = 0;
                    u64 other_nonzero = 0;
                    for (size_t i = 0; i < host.size(); ++i) {
                        differ += host[i] != buffer[i];
                        nonzero += host[i] != 0;
                        other_nonzero += buffer[i] != 0;
                    }
                    fields = fmt::format(R"({},"cmp":"ii","other":"{:x}","other_id":{},)"
                                         R"("cmp_bytes":{},"img_img":{},"nz_img":{},"nz_other":{})",
                                         image, request.other_gpu_addr, other_id, host.size(),
                                         differ, nonzero, other_nonzero);
                }
            } else {
                const std::string copy =
                    buffer_cache.Nx2HostDumpBuffer(request.gpu_addr, request.guest_size, false,
                                                   buffer);
                (void)buffer_cache.Nx2HostDumpBuffer(request.gpu_addr, request.guest_size, true,
                                                     guest);
                fields = fmt::format("{},{},{}", image, copy,
                                     texture_cache.Nx2CohCompare(request.gpu_addr, image_id, host,
                                                                 buffer, guest));
                // A small image and a small binding: the bytes themselves (the image as the
                // host holds it, the binding's range as the buffer copy and guest memory do)
                const auto hex = [](std::span<const u8> bytes) {
                    std::string text;
                    text.reserve(bytes.size() * 2);
                    for (const u8 byte : bytes) {
                        fmt::format_to(std::back_inserter(text), "{:02x}", byte);
                    }
                    return text;
                };
                constexpr u64 SMALL = 4096;
                if (host.size() <= SMALL) {
                    fields += fmt::format(R"(,"hex_img":"{}")", hex(host));
                }
                if (request.link_bound != 0 && request.link_bound <= SMALL) {
                    const GPUVAddr base = request.gpu_addr + request.link_offset;
                    (void)buffer_cache.Nx2HostDumpBuffer(base, request.link_bound, false, buffer);
                    (void)buffer_cache.Nx2HostDumpBuffer(base, request.link_bound, true, guest);
                    fields += fmt::format(R"(,"bind_off":{},"bind_buf":"{}","bind_ram":"{}")",
                                          request.link_offset, hex(buffer), hex(guest));
                }
            }
        }
        Census::WriteLine(fmt::format(
            R"({{"t":"probe","pair":"{:012x}","i":{},"s":{},"c":{},"p":{},"asked":{},"va":"{:x}",)"
            R"("sh":"{:016x}","at":"pre","want_id":{},{}}})",
            request.pair, request.image, request.site, request.cls,
            Core::g_nx2_present_count.load(std::memory_order_relaxed), request.present,
            request.gpu_addr, request.shader, request.image_id, fields));
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH_CENSUS: probe failed: {}", e.what());
    } catch (...) {
    }
}

void RasterizerVulkan::ProvPollArgs() {
    if (!VideoCommon::Prov::Recording()) {
        prov_args.clear();
        return;
    }
    std::erase_if(prov_args, [this](ProvPendingArgs& pending) {
        if (pending.window != VideoCommon::Prov::Window()) {
            return true;
        }
        std::vector<u32> words(pending.guest.size());
        if (!TryReadNativeIndirectParameters(pending.words, words)) {
            return false;
        }
        std::array<u32, 1> count{};
        const bool has_count = pending.count != nullptr;
        if (has_count && !TryReadNativeIndirectParameters(pending.count, count)) {
            return false;
        }
        std::vector<size_t> diff;
        for (size_t i = 0; i < words.size() && diff.size() < 64; ++i) {
            if (words[i] != pending.guest[i]) {
                diff.push_back(i);
            }
        }
        VideoCommon::Prov::Write(
            "arg", fmt::format(R"("ref":{},"snap":{},"w":[{}],"diff":[{}],"cnt":{},"gcnt":{})",
                               pending.draw_seq, pending.words->id, fmt::join(words, ","),
                               fmt::join(diff, ","), has_count ? fmt::format("{}", count[0]) : "null",
                               pending.guest_count));
        return true;
    });
}

void RasterizerVulkan::TickFrame() {
    VideoCommon::Coh::FlushOpCounters(); // EDEN_NX2_COH: coh_ops, coh_reservations of the frame
    VideoCommon::CohDir::TracePresent(); // EDEN_NX2_COH_DIR_TRACE (nothing without its hook)
    VideoCommon::CohHold::Present();     // EDEN_NX2_COH_HOLD=trace (nothing otherwise)
    draw_counter = 0;
    TickPairLedger();
    query_cache_runtime.DrainHoistChecks();
    if (!prov_args.empty()) {
        ProvPollArgs();
    }
    guest_descriptor_queue.TickFrame(scheduler);
    compute_pass_descriptor_queue.TickFrame(scheduler);
    descriptor_buffer_ring.TickFrame();
    fence_manager.TickFrame();
    staging_pool.TickFrame();
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.TickFrame();
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.TickFrame();
    }
}

bool RasterizerVulkan::AccelerateConditionalRendering() {
    gpu_memory->FlushCaching();
    if (VideoCommon::GpuCensus::On() &&
        maxwell3d->regs.render_enable_override ==
            Maxwell::RenderEnable::Override::UseRenderEnable) [[unlikely]] {
        // A conditional render begin reads its operands: the u64 there (Conditional), or the
        // ones there and 16 bytes on (IfEqual, IfNotEqual).
        const auto condition = maxwell3d->CurrentRenderCondition();
        const auto mode = static_cast<VideoCommon::ComparisonMode>(condition.mode);
        const u64 size = mode == VideoCommon::ComparisonMode::Conditional ? 8
                         : mode == VideoCommon::ComparisonMode::IfEqual ||
                                 mode == VideoCommon::ComparisonMode::IfNotEqual
                             ? 24
                             : 0;
        if (const auto device = gpu_memory->GpuToCpuAddress(condition.address); device && size) {
            VideoCommon::GpuCensus::NoteQueryUse(VideoCommon::GpuCensus::QueryUse::Cond, *device,
                                                 size, scheduler.CurrentTick());
        }
    }
    return query_cache.AccelerateHostConditionalRendering();
}

bool RasterizerVulkan::HasDrawTransformFeedback() {
    return device.IsTransformFeedbackDrawSupported();
}

bool RasterizerVulkan::AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                                             const Tegra::Engines::Fermi2D::Surface& dst,
                                             const Tegra::Engines::Fermi2D::Config& copy_config) {
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: a guest operation of its own
    std::scoped_lock lock{texture_cache.mutex};
    return texture_cache.BlitImage(dst, src, copy_config);
}

Tegra::Engines::AccelerateDMAInterface& RasterizerVulkan::AccessAccelerateDMA() {
    return accelerate_dma;
}

void RasterizerVulkan::AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                                std::span<const u8> memory) {
    VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Inline, address, copy_size);
    if (VideoCommon::Nx2Perf::enabled) {
        VideoCommon::Nx2Inline::MaybeLog();
        VideoCommon::Nx2Inline::Add(VideoCommon::Nx2Inline::Stat::Writes);
        VideoCommon::Nx2Inline::Add(VideoCommon::Nx2Inline::Stat::Bytes, copy_size);
    }
    auto cpu_addr = gpu_memory->GpuToCpuAddress(address);
    CohInline(cpu_addr, copy_size); // EDEN_NX2_COH_CENSUS
    if (gpu_memory->UsesNativeTiling()) {
        u32 first_word{};
        if (memory.size() >= sizeof(first_word)) std::memcpy(&first_word, memory.data(), sizeof(first_word));
        VideoCommon::TraceNativeQuery(11, gpu_memory->GetID(), address, cpu_addr.value_or(0),
            0, first_word, static_cast<u32>(copy_size));
        static const GPUVAddr watch = [] {
            const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
            return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
        }();
        if (watch != 0 && address < watch + 16 && address + copy_size > watch) {
            LOG_INFO(Render_Vulkan, "Semaphore watch: inline write {:#x} size {} first word {:#x}",
                     address, copy_size, first_word);
        }
    }
    if (VideoCommon::Prov::On()) {
        const auto& origin = VideoCommon::Prov::CurrentOrigin();
        const u64 seq = VideoCommon::Prov::Write(
            "cpy", fmt::format(R"("t":"inline","dst":"{:x}","dstd":"{:x}","n":{},"h":"{:x}",)"
                               R"("sub":{},"pbe":{},"mac":{},"drw":{})",
                               address, cpu_addr.value_or(0), copy_size,
                               VideoCommon::Prov::Hash(memory.data(), std::min(memory.size(), copy_size)),
                               origin.sub, origin.pbe, origin.mac,
                               VideoCommon::Prov::CurrentDrawSeq()));
        if (cpu_addr) {
            VideoCommon::Prov::NoteWrite(*cpu_addr, copy_size, 2, seq);
        }
    }
    if (!cpu_addr) [[unlikely]] {
        gpu_memory->WriteBlock(address, memory.data(), copy_size);
        return;
    }
    if (VideoCommon::Nx2Direct::Pages::AnyIn(*cpu_addr, copy_size)) [[unlikely]] {
        // Into direct pages: the GPU writes it into their window in order with the work around
        // it (earlier work still reading the old bytes); the CPU writes nothing now.
        bool handled;
        {
            std::scoped_lock lock{buffer_cache.mutex};
            // One device range only if the GPU range maps contiguously.
            handled = gpu_memory->MaxContinuousRange(address, copy_size) >= copy_size &&
                      buffer_cache.DirectInlineMemory(*cpu_addr, memory.subspan(0, copy_size));
            if (handled) {
                buffer_cache.WriteMemory(*cpu_addr, copy_size);
            } else {
                // Not one host range: written by the CPU below, once every GPU access recorded
                // so far has run.
                if (!buffer_cache.runtime.Finish()) [[unlikely]] {
                    return;
                }
            }
        }
        if (handled) {
            CohInlineEmit(cpu_addr, copy_size, true); // EDEN_NX2_COH: into a direct window
            query_cache.InvalidateRegion(*cpu_addr, copy_size);
            {
                std::scoped_lock lock{texture_cache.mutex};
                texture_cache.WriteMemory(*cpu_addr, copy_size);
            }
            pipeline_cache.InvalidateRegion(*cpu_addr, copy_size);
            return;
        }
    }
    // Guest memory first, the caches after: no ownership transfer may come in between and copy
    // GPU bytes over the new ones (BackingWriteScope).
    Core::Memory::BackingWriteScope backing_write;
    // One cache at a time: holding both while waiting for either (std::lock) waited longer, the
    // fencing thread and CPU write traps holding one of them most of the time.
    bool uploaded;
    {
        // The guest write under the same lock as InlineMemory's ClearDownload: no fence pop
        // can land a download over the new bytes in between (the lock is recursive; Draw holds
        // it already).
        std::scoped_lock lock{buffer_cache.mutex};
        uploaded = CohInlineWrite(address, *cpu_addr, copy_size, memory);
    }
    // Pending query results must not land over the new words later: drop them now.
    query_cache.InvalidateRegion(*cpu_addr, copy_size);
    if (!uploaded) {
        // Title 1 makes thousands of small inline writes between draws (~10% of the GPU
        // thread invalidating every cache for each). Guest memory is written; the buffer,
        // texture and shader caches see the merged ranges at the next FlushCaching, which runs
        // before anything of theirs is used. Writes into GPU-written buffer data were uploaded
        // in place above, as before.
        gpu_memory->AccumulateInvalidation(address, copy_size);
        return;
    }
    // EDEN_NX2_COH: uploaded in place (the path above is emitted with its FlushCaching batch)
    CohInlineEmit(cpu_addr, copy_size, false);
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(*cpu_addr, copy_size);
    }
    pipeline_cache.InvalidateRegion(*cpu_addr, copy_size);
}

std::optional<FramebufferTextureInfo> RasterizerVulkan::AccelerateDisplay(
    const Tegra::FramebufferConfig& config, DAddr framebuffer_addr, u32 pixel_stride) {
    if (!framebuffer_addr) {
        return {};
    }
    ApplyDeferredCpuWrites(true);
    std::scoped_lock lock{texture_cache.mutex};
    const auto [image_view, scaled] =
        texture_cache.TryFindFramebufferImageView(config, framebuffer_addr);
    static u32 display_trace_count{};
    static const bool frame_capture = std::getenv("EDEN_NATIVE_FRAME_CAPTURE") != nullptr;
    if (frame_capture && display_trace_count++ < 64) {
        LOG_INFO(HW_GPU, "Native display source: address={:#x}, offset={:#x}, dimensions={}x{}, stride={}, accelerated={}, mask={:#x}",
                 framebuffer_addr, config.offset, config.width, config.height, pixel_stride,
                 image_view != nullptr, config.layer_stack_mask);
    }
    if (!image_view) {
        return {};
    }

    query_cache.NotifySegment(false);

    const auto& resolution = Settings::values.resolution_info;

    FramebufferTextureInfo info{};
    info.image = image_view->ImageHandle();
    info.image_view = image_view->Handle(Shader::TextureType::Color2D);
    info.width = image_view->size.width;
    info.height = image_view->size.height;
    info.scaled_width = scaled ? resolution.ScaleUp(info.width) : info.width;
    info.scaled_height = scaled ? resolution.ScaleUp(info.height) : info.height;
    return info;
}

void RasterizerVulkan::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                         const VideoCore::DiskResourceLoadCallback& callback) {
    pipeline_cache.LoadDiskResources(title_id, stop_loading, callback);
}

void RasterizerVulkan::FlushWork() {
#ifdef __ANDROID__
    static constexpr u32 DRAWS_TO_DISPATCH = 512;
    static constexpr u32 CHECK_MASK = 3;
#else
    // Every 32 draws (was 8): each dispatch woke the worker thread, and Switch 2 titles make
    // ~55,000 draws a second. A full chunk is dispatched on its own (Scheduler::Record).
    static constexpr u32 DRAWS_TO_DISPATCH = 4096;
    static constexpr u32 CHECK_MASK = 31;
#endif // __ANDROID__

    static_assert(DRAWS_TO_DISPATCH % (CHECK_MASK + 1) == 0);
    // Each draw, clear and guest dispatch starts here: the buffer uses it notes get a new stamp.
    scheduler.AdvanceUseStamp();
    draws_since_epoch = true;
    if ((++draw_counter & CHECK_MASK) != CHECK_MASK) {
        return;
    }
    if (draw_counter < DRAWS_TO_DISPATCH) {
        // EDEN_NX2_RP_KEEP_*: a young pass's slot stays open (a dispatched chunk closes it).
        if (scheduler.HoldsPassSlot()) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::RpkHolds);
            return;
        }
        scheduler.DispatchWork();
        return;
    }
    scheduler.Flush();
    draw_counter = 0;
}

AccelerateDMA::AccelerateDMA(BufferCache& buffer_cache_, TextureCache& texture_cache_,
                             Scheduler& scheduler_)
    : buffer_cache{buffer_cache_}, texture_cache{texture_cache_}, scheduler{scheduler_} {}

bool AccelerateDMA::BufferClear(GPUVAddr src_address, u64 amount, u32 value) {
    VideoCommon::Coh::DiscardOp(); // EDEN_NX2_COH: an operation of its own
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: for the oracle too
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.DMAClear(src_address, amount, value);
}

bool AccelerateDMA::BufferClearInPlace(GPUVAddr address, u64 amount, u32 value) {
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: a guest operation of its own
    if (!VideoCommon::Nx2Direct::Pages::Any()) [[likely]] {
        return false;
    }
    DAddr device_addr{};
    {
        std::scoped_lock lock{buffer_cache.mutex};
        if (!buffer_cache.DMAClearDirect(address, amount, value, device_addr)) {
            return false;
        }
    }
    std::scoped_lock lock{texture_cache.mutex};
    texture_cache.WriteMemory(device_addr, amount * sizeof(u32));
    return true;
}

namespace {
/// EDEN_NX2_UPCENSUS: an accelerated DMA buffer copy and whether an image lies under its
/// destination (a call, so BufferCopy has no census branch).
[[gnu::noinline]] void CensusDmaCopy(bool copied, TextureCache& texture_cache, DAddr dest_device,
                                     u64 amount) noexcept {
    if (!copied || !Tegra::UpCensus::on) {
        return;
    }
    std::scoped_lock lock{texture_cache.mutex};
    Tegra::UpCensus::Add(Tegra::UpCensus::C::DmaCopy);
    Tegra::UpCensus::Add(Tegra::UpCensus::C::DmaCopyOverImage,
                         texture_cache.HasImageInRegion(dest_device, amount) ? 1 : 0);
}
} // Anonymous namespace

bool AccelerateDMA::WaitForRead(DAddr address, u64 size) {
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.runtime.Direct().WaitWrites(address, size);
}

Tegra::DMA::CopyResult AccelerateDMA::BufferCopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount) {
    VideoCommon::Coh::DiscardOp(); // EDEN_NX2_COH: an operation of its own
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: for the oracle too
    DAddr dest_device{};
    Tegra::DMA::CopyResult copied;
    {
        std::scoped_lock lock{buffer_cache.mutex};
        copied = buffer_cache.DMACopy(src_address, dest_address, amount, &dest_device);
    }
    CensusDmaCopy(copied == Tegra::DMA::CopyResult::Copied, texture_cache, dest_device, amount);
    return copied;
}

template <bool IS_IMAGE_UPLOAD>
bool AccelerateDMA::DmaBufferImageCopy(const Tegra::DMA::ImageCopy& copy_info,
                                       const Tegra::DMA::BufferOperand& buffer_operand,
                                       const Tegra::DMA::ImageOperand& image_operand) {
    VideoCommon::CohCensus::NoteGuestOp(3); // EDEN_NX2_COH_CENSUS: a guest operation of its own
    std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
    const auto image_id = texture_cache.DmaImageId(image_operand, IS_IMAGE_UPLOAD);
    if (image_id == VideoCommon::NULL_IMAGE_ID) {
        return false;
    }
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    // The buffer is marked written before the texture cache records the copy, which may submit.
    SCOPE_EXIT {
        scheduler.SubmitIfRequested(); // after the window closes, the copy recorded
    };
    scheduler.OpenRecordWindow();
    SCOPE_EXIT {
        scheduler.CloseRecordWindow();
    };
    if constexpr (!IS_IMAGE_UPLOAD) {
        // D3.2: the image's bytes onto the GPU timeline into guest memory (a window slice, its
        // pages made direct), not a cache copy guest memory gets only by a readback.
        if (DmaImageToGuest(copy_info, buffer_operand, image_operand, image_id, buffer_size)) {
            return true;
        }
    }
    static constexpr auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
    // The buffer is obtained without being marked written: an image -> buffer copy can still be
    // refused below, and a destination is marked (its records cut, its sequence number taken)
    // only once the copy is taken (plan amendment 6: behind acceptance)
    const auto [buffer, offset] = buffer_cache.ObtainBuffer(
        buffer_operand.address, buffer_size, sync_info, VideoCommon::ObtainBufferOperation::DoNothing);

    const auto [image, copy] = texture_cache.DmaBufferImageCopy(
        copy_info, buffer_operand, image_operand, image_id, IS_IMAGE_UPLOAD);
    const std::span copy_span{&copy, 1};

    if constexpr (IS_IMAGE_UPLOAD) {
        texture_cache.PrepareImage(image_id, true, false, copy.image_subresource.base_layer,
                                   copy.image_subresource.num_layers);
        image->UploadMemory(buffer->Handle(), offset, copy_span);
    } else {
        if (offset % BytesPerBlock(image->info.format)) {
            return false;
        }
        // Accepted: the obtained buffer is marked written now, before the texture cache
        // records the copy (which may submit). No second lookup: it could wait or replace the
        // buffer between the obtain and the write
        buffer_cache.AcceptObtainedWrite(buffer_operand.address, buffer_size);
        texture_cache.DownloadImageIntoBuffer(image, buffer->Handle(), offset, copy_span,
                                              buffer_operand.address, buffer_size);
    }
    return true;
}

bool AccelerateDMA::DmaImageToGuest(const Tegra::DMA::ImageCopy& copy_info,
                                    const Tegra::DMA::BufferOperand& buffer_operand,
                                    const Tegra::DMA::ImageOperand& image_operand,
                                    VideoCommon::ImageId image_id, u32 buffer_size) {
    // Both caches' mutexes are held (DmaBufferImageCopy). Another process's address space keeps
    // the cache-copy path (MemoryManager::DirectAllowed).
    if (!VideoCommon::Nx2Direct::Enabled() || buffer_size == 0 || !buffer_cache.DirectAllowed())
        [[likely]] {
        return false;
    }
    const std::optional<DAddr> dst =
        buffer_cache.ContiguousDeviceRange(buffer_operand.address, buffer_size);
    if (!dst || VideoCommon::Nx2Direct::Pages::DemotedIn(*dst, buffer_size)) {
        return false;
    }
    // Prepares the image for reading (again by the cache-copy path if this one fails).
    const auto [image, copy] =
        texture_cache.DmaBufferImageCopy(copy_info, buffer_operand, image_operand, image_id, false);
    const u32 block = BytesPerBlock(image->info.format);
    if (*dst % block != 0 || image->info.num_samples > 1) {
        return false; // a window slice keeps the address's offset in its page; MSAA: cache copy
    }
    // Image <-> buffer coherence: images with GPU writes over these bytes (a later readback of
    // them would land over this copy) keep the cache-copy path for now: their write-back can't
    // wait for the GPU inside this record window (counted).
    if (texture_cache.AnyGpuModifiedIn(*dst, buffer_size)) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectImageToGuestBlocked);
        return false;
    }
    bool written = false;
    buffer_cache.PrepareGuestWrite(
        *dst, buffer_size,
        [&](const auto& slice) {
            if (slice.offset % block != 0) {
                return true; // pages direct, the cache-copy path demotes what it writes
            }
            auto& direct = buffer_cache.runtime.Direct();
            if (!buffer_cache.CommitGuestWrite(*dst, buffer_size, slice.host,
                                               BufferCache::GuestWriteKind::Dma)) {
                return false; // a refused lease: the cache-copy path
            }
            direct.AcknowledgeProtection();
            // The GPU copy only: guest memory is the window (no readback written at a fence),
            // after the window's earlier uses.
            direct.RecordTransferBarrier();
            const std::span copy_span{&copy, 1};
            image->DownloadMemory(slice.buffer, slice.offset, copy_span);
            written = true;
            return true;
        },
        true);
    if (!written) {
        return false;
    }
    // EDEN_NX2_COH: not certain over the range: rows write their length, not the pitch, so
    // padding between them keeps its owner (gap-free coverage is not proven here)
    VideoCommon::Coh::EmitRange(VideoCommon::Coh::ViewDirect, VideoCommon::Coh::KindDma, false,
                                *dst, buffer_size);
    // ... and images over them are uploaded again at their next use.
    texture_cache.WriteMemory(*dst, buffer_size);
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DirectImageToGuest);
    return true;
}

bool AccelerateDMA::ImageToBuffer(const Tegra::DMA::ImageCopy& copy_info,
                                  const Tegra::DMA::ImageOperand& image_operand,
                                  const Tegra::DMA::BufferOperand& buffer_operand) {
    return DmaBufferImageCopy<false>(copy_info, buffer_operand, image_operand);
}

bool AccelerateDMA::BufferToImage(const Tegra::DMA::ImageCopy& copy_info,
                                  const Tegra::DMA::BufferOperand& buffer_operand,
                                  const Tegra::DMA::ImageOperand& image_operand) {
    return DmaBufferImageCopy<true>(copy_info, buffer_operand, image_operand);
}

bool AccelerateDMA::MaxwellOrderAt(GPUVAddr address, u64 size) {
    std::scoped_lock lock{texture_cache.mutex};
    return texture_cache.MaxwellOrderAt(address, size);
}

void RasterizerVulkan::UpdateDynamicStates() {
    auto& regs = maxwell3d->regs;
    auto& flags = maxwell3d->dirty.flags;
    const auto topology = maxwell3d->draw_manager.draw_state.topology;
    const bool topology_changed = state_tracker.ChangePrimitiveTopology(topology);
    if (topology_changed) {
        flags[Dirty::DepthBiasEnable] = true;
        flags[Dirty::PrimitiveRestartEnable] = true;
    }

    UpdateViewportsState(regs);
    UpdateScissorsState(regs);
    UpdateDepthBias(regs);
    UpdateBlendConstants(regs);
    UpdateDepthBounds(regs);
    UpdateStencilFaces(regs);
    UpdateLineWidth(regs);

    if (device.IsExtExtendedDynamicStateSupported()) {
        UpdateCullMode(regs);
        UpdateDepthCompareOp(regs);
        UpdateFrontFace(regs);
        UpdateStencilOp(regs);
        if (state_tracker.TouchStateEnable()) {
            UpdateDepthBoundsTestEnable(regs);
            UpdateDepthTestEnable(regs);
            UpdateDepthWriteEnable(regs);
            UpdateStencilTestEnable(regs);
        }
        if (topology_changed) {
            scheduler.Record([topology_vk = MaxwellToVK::PrimitiveTopology(device, topology)](
                                 vk::CommandBuffer cmdbuf) {
                cmdbuf.SetPrimitiveTopologyEXT(topology_vk);
            });
        }
    }

    if (device.IsExtExtendedDynamicState2Supported()) {
        UpdatePrimitiveRestartEnable(regs);
        UpdateRasterizerDiscardEnable(regs);
        UpdateDepthBiasEnable(regs);
    }

    if (device.IsExtExtendedDynamicState2ExtrasSupported()) {
        UpdateLogicOp(regs);
    }

    if (device.IsExtExtendedDynamicState3EnablesSupported()) {
        using namespace Tegra::Engines;
        // AMD Workaround: LogicOp incompatible with float render targets
        if (device.GetDriverID() == VkDriverIdKHR::VK_DRIVER_ID_AMD_OPEN_SOURCE ||
            device.GetDriverID() == VkDriverIdKHR::VK_DRIVER_ID_AMD_PROPRIETARY) {
            const auto has_float = std::any_of(
                regs.vertex_attrib_format.begin(), regs.vertex_attrib_format.end(),
                [](const auto& attrib) {
                    return attrib.type == Maxwell3D::Regs::VertexAttribute::Type::Float;
                }
            );
            if (regs.logic_op.enable) {
                regs.logic_op.enable = static_cast<u32>(!has_float);
            }
        }
        UpdateLogicOpEnable(regs);
        UpdateDepthClampEnable(regs);
        UpdateLineRasterizationMode(regs);
        UpdateLineStippleEnable(regs);
        UpdateConservativeRasterizationMode(regs);
        UpdateAlphaToCoverageEnable(regs);
        UpdateAlphaToOneEnable(regs);
    }

    if (device.IsExtExtendedDynamicState3BlendingSupported()) {
        UpdateBlending(regs);
    } else if (device.IsExtColorWriteEnableSupported()) {
        UpdateColorWriteEnable(regs);
    }

    if (device.IsExtVertexInputDynamicStateSupported()) {
        if (auto* gp = pipeline_cache.CurrentGraphicsPipeline(); gp && gp->HasDynamicVertexInput()) {
            UpdateVertexInput(regs);
        }
    }
}

void RasterizerVulkan::UpdateOcclusionCounter() {
    const bool enable = maxwell3d->regs.zpass_pixel_count_enable != 0;
    if (enable && !std::exchange(occlusion_epoch_open, true)) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::OcclEpochs);
        occlusion_epoch_reported = false;
    }
    query_cache.CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, enable);
}

void RasterizerVulkan::CommitDrawWrites() noexcept {
    CohCommitDraw(); // EDEN_NX2_COH: every accepted draw sends; the memo below skips bookkeeping
    // Mostly nothing to do: the bound targets were stamped by an earlier draw of this frame.
    if (!draw_emitted || texture_cache.DrawWritesNoted() ||
        query_cache_runtime.HostConditionalRenderingSet()) {
        return;
    }
    if (const u32 slots = draw_pipeline->CertainWriteSlots();
        slots != GraphicsPipeline::NoCertainWrites) {
        texture_cache.NoteRecordedWrites(slots, true);
    }
}

void RasterizerVulkan::CommitClearWrites(const Framebuffer& framebuffer, u32 slot, bool color,
                                         bool depth, bool stencil, bool covers) noexcept {
    CohCommitClear(framebuffer, slot, color, depth, stencil, covers); // EDEN_NX2_COH
    if (!covers || query_cache_runtime.HostConditionalRenderingSet()) {
        return;
    }
    u32 cleared{};
    if (color && slot < Maxwell::NumRenderTargets && framebuffer.HasAspectColorBit(slot)) {
        cleared |= 1U << slot;
    }
    // Depth/stencil: every aspect the target has (a stencil-only clear leaves its depth).
    const bool has_depth = framebuffer.HasAspectDepthBit();
    const bool has_stencil = framebuffer.HasAspectStencilBit();
    if ((has_depth || has_stencil) && (!has_depth || depth) && (!has_stencil || stencil)) {
        cleared |= 1U << Maxwell::NumRenderTargets;
    }
    texture_cache.NoteRecordedWrites(cleared, false);
}

void RasterizerVulkan::CommitDispatchWrites(const ComputePipeline& pipeline,
                                            const std::array<u32, 3>& dim) noexcept {
    // EDEN_NX2_COH: a dispatch that launches work writes its storage images (one that still
    // waits for its build may be dropped)
    CohCommitDispatch(&pipeline, dim.data());
    if (pipeline.IsBuiltAndBound() && dim[0] != 0 && dim[1] != 0 && dim[2] != 0) {
        texture_cache.NoteRecordedWrites(0, true);
    }
}

void RasterizerVulkan::HandleTransformFeedback() {
    const auto& regs = maxwell3d->regs;
    if (!device.IsExtTransformFeedbackSupported()) {
        // Separate guards: the note that the extension is missing must not swallow the warning
        // about a guest that actually asks for transform feedback.
        static std::once_flag note_unavailable;
        std::call_once(note_unavailable, [] {
            LOG_INFO(Render_Vulkan, "VK_EXT_transform_feedback not available on device");
        });
        if (regs.transform_feedback_enabled != 0) {
            VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::XfbRequestedUnavailable, [] {
                return std::string{"transform feedback requested by the guest, "
                                   "VK_EXT_transform_feedback unavailable: no stream output, "
                                   "no queries"};
            });
        }
        return;
    }
    query_cache.CounterEnable(VideoCommon::QueryType::StreamingByteCount,
                              regs.transform_feedback_enabled);
    if (regs.transform_feedback_enabled != 0) {
        // Log extension usage for transform feedback
        if (GPU::Logging::IsActive()) {
            GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
                "VK_EXT_transform_feedback", "HandleTransformFeedback");
        }
        UNIMPLEMENTED_IF(regs.IsShaderConfigEnabled(Maxwell::ShaderType::TessellationInit) ||
                         regs.IsShaderConfigEnabled(Maxwell::ShaderType::Tessellation));
    }
}

void RasterizerVulkan::UpdateViewportsState(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchViewports()) {
        return;
    }

    maxwell3d->dirty.flags[Dirty::Scissors] = true;

    if (!regs.viewport_scale_offset_enabled) {
        float x = static_cast<float>(regs.surface_clip.x);
        float y = static_cast<float>(regs.surface_clip.y);
        float width = (std::max)(1.0f, static_cast<float>(regs.surface_clip.width));
        float height = (std::max)(1.0f, static_cast<float>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y += height;
            height = -height;
        }
        VkViewport viewport{
            .x = x,
            .y = y,
            .width = width,
            .height = height,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        scheduler.Record([this, viewport](vk::CommandBuffer cmdbuf) {
            const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
            std::array<VkViewport, Maxwell::NumViewports> viewport_list{};
            viewport_list.fill(viewport);
            const vk::Span<VkViewport> viewports(viewport_list.data(), num_viewports);
            cmdbuf.SetViewport(0, viewports);
        });
        return;
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const float scale = is_rescaling ? Settings::values.resolution_info.up_factor : 1.0f;
    const std::array viewport_list{
        GetViewportState(device, regs, 0, scale),  GetViewportState(device, regs, 1, scale),
        GetViewportState(device, regs, 2, scale),  GetViewportState(device, regs, 3, scale),
        GetViewportState(device, regs, 4, scale),  GetViewportState(device, regs, 5, scale),
        GetViewportState(device, regs, 6, scale),  GetViewportState(device, regs, 7, scale),
        GetViewportState(device, regs, 8, scale),  GetViewportState(device, regs, 9, scale),
        GetViewportState(device, regs, 10, scale), GetViewportState(device, regs, 11, scale),
        GetViewportState(device, regs, 12, scale), GetViewportState(device, regs, 13, scale),
        GetViewportState(device, regs, 14, scale), GetViewportState(device, regs, 15, scale),
    };
    scheduler.Record([this, viewport_list](vk::CommandBuffer cmdbuf) {
        const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
        const vk::Span<VkViewport> viewports(viewport_list.data(), num_viewports);
        cmdbuf.SetViewport(0, viewports);
    });
}

void RasterizerVulkan::UpdateScissorsState(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchScissors()) {
        return;
    }
    if (!regs.viewport_scale_offset_enabled) {
        u32 x = regs.surface_clip.x;
        u32 y = regs.surface_clip.y;
        u32 width = (std::max)(1u, static_cast<u32>(regs.surface_clip.width));
        u32 height = (std::max)(1u, static_cast<u32>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y = regs.surface_clip.height - (y + height);
        }
        VkRect2D scissor{};
        scissor.offset.x = static_cast<int32_t>(x);
        scissor.offset.y = static_cast<int32_t>(y);
        scissor.extent.width  = width;
        scissor.extent.height = height;
        scheduler.Record([this, scissor](vk::CommandBuffer cmdbuf) {
            const u32 num_scissors = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
            std::array<VkRect2D, Maxwell::NumViewports> scissor_list{};
            scissor_list.fill(scissor);
            const vk::Span<VkRect2D> scissors(scissor_list.data(), num_scissors);
            cmdbuf.SetScissor(0, scissors);
        });
        return;
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (texture_cache.IsRescaling()) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    const std::array scissor_list{
        GetScissorState(regs, 0, up_scale, down_shift),
        GetScissorState(regs, 1, up_scale, down_shift),
        GetScissorState(regs, 2, up_scale, down_shift),
        GetScissorState(regs, 3, up_scale, down_shift),
        GetScissorState(regs, 4, up_scale, down_shift),
        GetScissorState(regs, 5, up_scale, down_shift),
        GetScissorState(regs, 6, up_scale, down_shift),
        GetScissorState(regs, 7, up_scale, down_shift),
        GetScissorState(regs, 8, up_scale, down_shift),
        GetScissorState(regs, 9, up_scale, down_shift),
        GetScissorState(regs, 10, up_scale, down_shift),
        GetScissorState(regs, 11, up_scale, down_shift),
        GetScissorState(regs, 12, up_scale, down_shift),
        GetScissorState(regs, 13, up_scale, down_shift),
        GetScissorState(regs, 14, up_scale, down_shift),
        GetScissorState(regs, 15, up_scale, down_shift),
    };
    scheduler.Record([this, scissor_list](vk::CommandBuffer cmdbuf) {
        const u32 num_scissors = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
        const vk::Span<VkRect2D> scissors(scissor_list.data(), num_scissors);
        cmdbuf.SetScissor(0, scissors);
    });
}

void RasterizerVulkan::UpdateDepthBias(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBias()) {
        return;
    }
    float units = regs.depth_bias / 2.0f;
    const bool is_d24 = regs.zeta.format == Tegra::DepthFormat::Z24_UNORM_S8_UINT ||
                        regs.zeta.format == Tegra::DepthFormat::X8Z24_UNORM ||
                        regs.zeta.format == Tegra::DepthFormat::S8Z24_UNORM ||
                        regs.zeta.format == Tegra::DepthFormat::V8Z24_UNORM;

    if (is_d24 && !device.SupportsD24DepthBuffer()) {
        static constexpr const size_t length = sizeof(NEEDS_D24) / sizeof(NEEDS_D24[0]);

        static constexpr const u64* start = NEEDS_D24;
        static constexpr const u64* end = NEEDS_D24 + length;

        const u64* it = std::find(start, end, program_id);

        if (it != end) {
            // the base formulas can be obtained from here:
            //   https://docs.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-output-merger-stage-depth-bias
            const double rescale_factor =
                static_cast<double>(1ULL << (32 - 24)) / (static_cast<double>(0x1.ep+127));
            units = static_cast<float>(static_cast<double>(units) * rescale_factor);
        }
    }

    scheduler.Record([constant = units, clamp = regs.depth_bias_clamp,
                      factor = regs.slope_scale_depth_bias, this](vk::CommandBuffer cmdbuf) {
        if (device.IsExtDepthBiasControlSupported()) {
            static VkDepthBiasRepresentationInfoEXT bias_info{
                .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
                .pNext = nullptr,
                .depthBiasRepresentation =
                    VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
                .depthBiasExact = VK_FALSE,
            };

            cmdbuf.SetDepthBias(constant, clamp, factor, &bias_info);
        } else {
            cmdbuf.SetDepthBias(constant, clamp, factor);
        }
    });
}

void RasterizerVulkan::UpdateBlendConstants(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchBlendConstants()) {
        return;
    }
    const std::array blend_color = {regs.blend_color.r, regs.blend_color.g, regs.blend_color.b,
                                    regs.blend_color.a};
    scheduler.Record(
        [blend_color](vk::CommandBuffer cmdbuf) { cmdbuf.SetBlendConstants(blend_color.data()); });
}

void RasterizerVulkan::UpdateDepthBounds(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBounds()) {
        return;
    }
    scheduler.Record([min = regs.depth_bounds[0], max = regs.depth_bounds[1]](
                         vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthBounds(min, max); });
}

void RasterizerVulkan::UpdateStencilFaces(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilProperties()) {
        return;
    }
    bool update_references = state_tracker.TouchStencilReference();
    bool update_write_mask = state_tracker.TouchStencilWriteMask();
    bool update_compare_masks = state_tracker.TouchStencilCompare();
    if (state_tracker.TouchStencilSide(regs.stencil_two_side_enable != 0)) {
        update_references = true;
        update_write_mask = true;
        update_compare_masks = true;
    }
    if (update_references) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilReferenceFront(regs.stencil_front_ref);
                const bool back_changed =
                    state_tracker.CheckStencilReferenceBack(regs.stencil_back_ref);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilReferenceFront(regs.stencil_front_ref);
                const bool back_changed =
                    state_tracker.CheckStencilReferenceBack(regs.stencil_front_ref);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_ref = regs.stencil_front_ref, back_ref = regs.stencil_back_ref,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_ref != back_ref;
                // Front face
                cmdbuf.SetStencilReference(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                    : VK_STENCIL_FACE_FRONT_AND_BACK,
                                           front_ref);
                if (set_back) {
                    cmdbuf.SetStencilReference(VK_STENCIL_FACE_BACK_BIT, back_ref);
                }
            });
        }();
    }
    if (update_write_mask) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilWriteMaskFront(regs.stencil_front_mask);
                const bool back_changed =
                    state_tracker.CheckStencilWriteMaskBack(regs.stencil_back_mask);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilWriteMaskFront(regs.stencil_front_mask);
                const bool back_changed =
                    state_tracker.CheckStencilWriteMaskBack(regs.stencil_front_mask);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_write_mask = regs.stencil_front_mask,
                              back_write_mask = regs.stencil_back_mask,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_write_mask != back_write_mask;
                // Front face
                cmdbuf.SetStencilWriteMask(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                    : VK_STENCIL_FACE_FRONT_AND_BACK,
                                           front_write_mask);
                if (set_back) {
                    cmdbuf.SetStencilWriteMask(VK_STENCIL_FACE_BACK_BIT, back_write_mask);
                }
            });
        }();
    }
    if (update_compare_masks) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilCompareMaskFront(regs.stencil_front_func_mask);
                const bool back_changed =
                    state_tracker.CheckStencilCompareMaskBack(regs.stencil_back_func_mask);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilCompareMaskFront(regs.stencil_front_func_mask);
                const bool back_changed =
                    state_tracker.CheckStencilCompareMaskBack(regs.stencil_front_func_mask);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_test_mask = regs.stencil_front_func_mask,
                              back_test_mask = regs.stencil_back_func_mask,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_test_mask != back_test_mask;
                // Front face
                cmdbuf.SetStencilCompareMask(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                      : VK_STENCIL_FACE_FRONT_AND_BACK,
                                             front_test_mask);
                if (set_back) {
                    cmdbuf.SetStencilCompareMask(VK_STENCIL_FACE_BACK_BIT, back_test_mask);
                }
            });
        }();
    }
    state_tracker.ClearStencilReset();
}

void RasterizerVulkan::UpdateLineWidth(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLineWidth()) {
        return;
    }
    const float width =
        regs.line_anti_alias_enable ? regs.line_width_smooth : regs.line_width_aliased;
    scheduler.Record([width](vk::CommandBuffer cmdbuf) { cmdbuf.SetLineWidth(width); });
}

void RasterizerVulkan::UpdateCullMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchCullMode()) {
        return;
    }
    scheduler.Record([enabled = regs.gl_cull_test_enabled,
                      cull_face = regs.gl_cull_face](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetCullModeEXT(enabled ? MaxwellToVK::CullFace(cull_face) : VK_CULL_MODE_NONE);
    });
}

void RasterizerVulkan::UpdateDepthBoundsTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBoundsTestEnable()) {
        return;
    }
    bool enabled = regs.depth_bounds_enable;
    if (enabled && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
        enabled = false;
    }
    scheduler.Record([enable = enabled](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthBoundsTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateDepthTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthTestEnable()) {
        return;
    }
    scheduler.Record([enable = regs.depth_test_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateDepthWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthWriteEnable()) {
        return;
    }
    scheduler.Record([enable = regs.depth_write_enabled](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthWriteEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdatePrimitiveRestartEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchPrimitiveRestartEnable()) {
        return;
    }

    bool enable = regs.primitive_restart.enabled != 0;
    if (enable) {
        const auto topology = MaxwellToVK::PrimitiveTopology(device, maxwell3d->draw_manager.draw_state.topology);
        enable = IsPrimitiveRestartSupported(device, topology);
    }

    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetPrimitiveRestartEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateRasterizerDiscardEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchRasterizerDiscardEnable()) {
        return;
    }
    scheduler.Record([disable = regs.rasterize_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetRasterizerDiscardEnableEXT(disable == 0);
    });
}

void RasterizerVulkan::UpdateConservativeRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchConservativeRasterizationMode()) {
        return;
    }

    if (!device.SupportsDynamicState3ConservativeRasterizationMode()) {
        return;
    }

    scheduler.Record([enable = regs.conservative_raster_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetConservativeRasterizationModeEXT(
            enable ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                   : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
    });
}

void RasterizerVulkan::UpdateLineStippleEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLineStippleEnable()) {
        return;
    }

    if (!device.SupportsDynamicState3LineStippleEnable()) {
        return;
    }

    scheduler.Record([enable = regs.line_stipple_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLineStippleEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateLineRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!device.IsExtLineRasterizationSupported()) {
        return;
    }
    if (!state_tracker.TouchLineRasterizationMode()) {
        return;
    }

    if (!device.SupportsDynamicState3LineRasterizationMode()) {
        static std::once_flag warn_missing_rect;
        std::call_once(warn_missing_rect, [] {
            LOG_WARNING(Render_Vulkan,
                        "Driver lacks rectangular line rasterization support; skipping dynamic "
                        "line state updates");
        });
        return;
    }

    const bool wants_smooth = regs.line_anti_alias_enable != 0;
    VkLineRasterizationModeEXT mode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT;
    if (wants_smooth) {
        if (device.SupportsSmoothLines()) {
            mode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT;
        } else {
            static std::once_flag warn_missing_smooth;
            std::call_once(warn_missing_smooth, [] {
                LOG_WARNING(Render_Vulkan,
                            "Line anti-aliasing requested but smoothLines feature unavailable; "
                            "using rectangular rasterization");
            });
        }
    }
    scheduler.Record([mode](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLineRasterizationModeEXT(mode);
    });
}

void RasterizerVulkan::UpdateDepthBiasEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBiasEnable()) {
        return;
    }
    constexpr size_t POINT = 0;
    constexpr size_t LINE = 1;
    constexpr size_t POLYGON = 2;
    static constexpr std::array POLYGON_OFFSET_ENABLE_LUT = {
        POINT,   // Points
        LINE,    // Lines
        LINE,    // LineLoop
        LINE,    // LineStrip
        POLYGON, // Triangles
        POLYGON, // TriangleStrip
        POLYGON, // TriangleFan
        POLYGON, // Quads
        POLYGON, // QuadStrip
        POLYGON, // Polygon
        LINE,    // LinesAdjacency
        LINE,    // LineStripAdjacency
        POLYGON, // TrianglesAdjacency
        POLYGON, // TriangleStripAdjacency
        POLYGON, // Patches
    };
    const std::array enabled_lut{
        regs.polygon_offset_point_enable,
        regs.polygon_offset_line_enable,
        regs.polygon_offset_fill_enable,
    };
    const u32 topology_index = u32(maxwell3d->draw_manager.draw_state.topology);
    const u32 enable = enabled_lut[POLYGON_OFFSET_ENABLE_LUT[topology_index]];
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthBiasEnableEXT(enable != 0); });
}

void RasterizerVulkan::UpdateLogicOpEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLogicOpEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3LogicOpEnable()) {
        return;
    }
    scheduler.Record([enable = regs.logic_op.enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLogicOpEnableEXT(enable != 0);
    });
}

void RasterizerVulkan::UpdateDepthClampEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthClampEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3DepthClampEnable()) {
        return;
    }
    bool is_enabled = !(regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::Passthrough ||
                        regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::FrustumXYZ ||
                        regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::FrustumZ);
    scheduler.Record(
        [is_enabled](vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthClampEnableEXT(is_enabled); });
}

void RasterizerVulkan::UpdateAlphaToCoverageEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchAlphaToCoverageEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3AlphaToCoverageEnable()) {
        return;
    }
    GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
    const bool enable = pipeline != nullptr && pipeline->SupportsAlphaToCoverage() &&
                        regs.anti_alias_alpha_control.alpha_to_coverage != 0;
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetAlphaToCoverageEnableEXT(enable ? VK_TRUE : VK_FALSE);
    });
}

void RasterizerVulkan::UpdateAlphaToOneEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchAlphaToOneEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3AlphaToOneEnable()) {
        static std::once_flag warn_alpha_to_one;
        std::call_once(warn_alpha_to_one, [] {
            LOG_WARNING(Render_Vulkan,
                        "Alpha-to-one is not supported on this device; forcing it disabled");
        });
        return;
    }
    GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
    const bool enable = pipeline != nullptr && pipeline->SupportsAlphaToOne() &&
                        regs.anti_alias_alpha_control.alpha_to_one != 0;
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetAlphaToOneEnableEXT(enable ? VK_TRUE : VK_FALSE);
    });
}

void RasterizerVulkan::UpdateDepthCompareOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthCompareOp()) {
        return;
    }
    scheduler.Record([func = regs.depth_test_func](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthCompareOpEXT(MaxwellToVK::ComparisonOp(func));
    });
}

void RasterizerVulkan::UpdateFrontFace(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchFrontFace()) {
        return;
    }

    VkFrontFace front_face = MaxwellToVK::FrontFace(regs.gl_front_face);
    if (regs.window_origin.flip_y != 0) {
        front_face = front_face == VK_FRONT_FACE_CLOCKWISE ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                                                           : VK_FRONT_FACE_CLOCKWISE;
    }
    scheduler.Record(
        [front_face](vk::CommandBuffer cmdbuf) { cmdbuf.SetFrontFaceEXT(front_face); });
}

void RasterizerVulkan::UpdateStencilOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilOp()) {
        return;
    }
    const Maxwell::StencilOp::Op fail = regs.stencil_front_op.fail;
    const Maxwell::StencilOp::Op zfail = regs.stencil_front_op.zfail;
    const Maxwell::StencilOp::Op zpass = regs.stencil_front_op.zpass;
    const Maxwell::ComparisonOp compare = regs.stencil_front_op.func;
    if (regs.stencil_two_side_enable) {
        // Separate stencil op per face
        const Maxwell::StencilOp::Op back_fail = regs.stencil_back_op.fail;
        const Maxwell::StencilOp::Op back_zfail = regs.stencil_back_op.zfail;
        const Maxwell::StencilOp::Op back_zpass = regs.stencil_back_op.zpass;
        const Maxwell::ComparisonOp back_compare = regs.stencil_back_op.func;
        scheduler.Record([fail, zfail, zpass, compare, back_fail, back_zfail, back_zpass,
                          back_compare](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_BIT, MaxwellToVK::StencilOp(fail),
                                   MaxwellToVK::StencilOp(zpass), MaxwellToVK::StencilOp(zfail),
                                   MaxwellToVK::ComparisonOp(compare));
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_BACK_BIT, MaxwellToVK::StencilOp(back_fail),
                                   MaxwellToVK::StencilOp(back_zpass),
                                   MaxwellToVK::StencilOp(back_zfail),
                                   MaxwellToVK::ComparisonOp(back_compare));
        });
    } else {
        // Front face defines the stencil op of both faces
        scheduler.Record([fail, zfail, zpass, compare](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_AND_BACK, MaxwellToVK::StencilOp(fail),
                                   MaxwellToVK::StencilOp(zpass), MaxwellToVK::StencilOp(zfail),
                                   MaxwellToVK::ComparisonOp(compare));
        });
    }
}

void RasterizerVulkan::UpdateLogicOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLogicOp()) {
        return;
    }
    const auto op_value = static_cast<u32>(regs.logic_op.op);
    auto op = op_value >= 0x1500 && op_value < 0x1510 ? static_cast<VkLogicOp>(op_value - 0x1500)
                                                      : VK_LOGIC_OP_NO_OP;
    scheduler.Record([op](vk::CommandBuffer cmdbuf) { cmdbuf.SetLogicOpEXT(op); });
}

void RasterizerVulkan::UpdateBlending(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchBlending()) {
        return;
    }

    if (state_tracker.TouchColorMask()) {
        std::array<VkColorComponentFlags, Maxwell::NumRenderTargets> setup_masks{};
        for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
            const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
            auto& current = setup_masks[index];
            if (mask.R) {
                current |= VK_COLOR_COMPONENT_R_BIT;
            }
            if (mask.G) {
                current |= VK_COLOR_COMPONENT_G_BIT;
            }
            if (mask.B) {
                current |= VK_COLOR_COMPONENT_B_BIT;
            }
            if (mask.A) {
                current |= VK_COLOR_COMPONENT_A_BIT;
            }
        }
        scheduler.Record([setup_masks](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorWriteMaskEXT(0, setup_masks);
        });
    }

    if (state_tracker.TouchBlendEnable()) {
        std::array<VkBool32, Maxwell::NumRenderTargets> setup_enables{};
        for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
            bool is_integer = false;
            if (regs.rt[index].format != Tegra::RenderTargetFormat::NONE) {
                const auto format =
                    VideoCore::Surface::PixelFormatFromRenderTargetFormat(regs.rt[index].format);
                is_integer = IsPixelFormatInteger(format);
            }
            setup_enables[index] =
                (!is_integer && regs.blend.enable[index] != 0) ? VK_TRUE : VK_FALSE;
        }
        scheduler.Record([setup_enables](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorBlendEnableEXT(0, setup_enables);
        });
    }

    if (state_tracker.TouchBlendEquations()) {
        std::array<VkColorBlendEquationEXT, Maxwell::NumRenderTargets> setup_blends{};

        const auto blend_setup = [&](auto& host_blend, const auto& guest_blend) {
            host_blend.srcColorBlendFactor = MaxwellToVK::BlendFactor(guest_blend.color_source);
            host_blend.dstColorBlendFactor = MaxwellToVK::BlendFactor(guest_blend.color_dest);
            host_blend.colorBlendOp = MaxwellToVK::BlendEquation(guest_blend.color_op);
            host_blend.srcAlphaBlendFactor = MaxwellToVK::BlendFactor(guest_blend.alpha_source);
            host_blend.dstAlphaBlendFactor = MaxwellToVK::BlendFactor(guest_blend.alpha_dest);
            host_blend.alphaBlendOp = MaxwellToVK::BlendEquation(guest_blend.alpha_op);
        };

        // Single blend equation for all targets
        if (!regs.blend_per_target_enabled) {
            // Temporary workaround for games that use iterated blending
            if (regs.iterated_blend.enable && Settings::values.use_squashed_iterated_blend) {
                setup_blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                setup_blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                setup_blends[0].colorBlendOp = VK_BLEND_OP_ADD;
                setup_blends[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
                setup_blends[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                setup_blends[0].alphaBlendOp = VK_BLEND_OP_ADD;
            } else {
                blend_setup(setup_blends[0], regs.blend);
            }

            // Copy first blend state to all other targets
            for (size_t index = 1; index < Maxwell::NumRenderTargets; index++) {
                setup_blends[index] = setup_blends[0];
            }
        } else {
            // Per-target blending
            for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
                blend_setup(setup_blends[index], regs.blend_per_target[index]);
            }
        }

        scheduler.Record([setup_blends](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorBlendEquationEXT(0, setup_blends);
        });
    }
}

void RasterizerVulkan::UpdateColorWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchColorMask()) {
        return;
    }
    std::array<VkBool32, Maxwell::NumRenderTargets> setup_enables{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
        const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
        setup_enables[index] = (mask.R || mask.G || mask.B || mask.A) ? VK_TRUE : VK_FALSE;
    }
    scheduler.Record([setup_enables](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetColorWriteEnableEXT(setup_enables);
    });
}

void RasterizerVulkan::UpdateStencilTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilTestEnable()) {
        return;
    }
    scheduler.Record([enable = regs.stencil_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetStencilTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateVertexInput(Tegra::Engines::Maxwell3D::Regs& regs) {
    auto& dirty{maxwell3d->dirty.flags};
    const bool vertex_input_dirty = dirty[Dirty::VertexInput];
    const bool vertex_buffers_dirty = dirty[VideoCommon::Dirty::VertexBuffers];
    if (!vertex_input_dirty && !vertex_buffers_dirty) {
        return;
    }
    dirty[Dirty::VertexInput] = false;

    boost::container::static_vector<VkVertexInputBindingDescription2EXT, 32> bindings;
    boost::container::static_vector<VkVertexInputAttributeDescription2EXT, 32> attributes;

    const u32 max_attributes =
        static_cast<u32>(std::min<size_t>(Maxwell::NumVertexAttributes,
                                          device.GetMaxVertexInputAttributes()));
    const u32 max_bindings =
        static_cast<u32>(std::min<size_t>(Maxwell::NumVertexArrays,
                                          device.GetMaxVertexInputBindings()));


    for (u32 index = 0; index < max_attributes; ++index) {
        const Maxwell::VertexAttribute attribute{regs.vertex_attrib_format[index]};
        const u32 binding{attribute.buffer};
        if (attribute.constant || binding >= max_bindings) {
            continue;
        }
        attributes.push_back({
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
            .pNext = nullptr,
            .location = index,
            .binding = binding,
            .format = MaxwellToVK::VertexFormat(device, attribute.type, attribute.size),
            .offset = attribute.offset,
        });
    }

    for (u32 binding = 0; binding < max_bindings; ++binding) {
        const auto& input_binding{regs.vertex_streams[binding]};
        // Same rule as the static path (FixedPipelineState binding_divisors): instancing with a
        // frequency of 0 is per-vertex.
        const bool is_instanced{regs.vertex_stream_instances.IsInstancingEnabled(binding) &&
                                input_binding.frequency != 0};
        bindings.push_back({
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
            .pNext = nullptr,
            .binding = binding,
            .stride = input_binding.stride,
            .inputRate = is_instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX,
            .divisor = is_instanced ? input_binding.frequency : 1,
        });
    }

    for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
        dirty[Dirty::VertexAttribute0 + index] = false;
    }
    for (size_t index = 0; index < Maxwell::NumVertexArrays; ++index) {
        dirty[Dirty::VertexBinding0 + index] = false;
    }

    scheduler.Record([bindings, attributes](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetVertexInputEXT(bindings, attributes);
    });
}

void RasterizerVulkan::InitializeChannel(Tegra::Control::ChannelState& channel) {
    CreateChannel(channel);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.CreateChannel(channel);
        buffer_cache.CreateChannel(channel);
    }
    pipeline_cache.CreateChannel(channel);
    query_cache.CreateChannel(channel);
    state_tracker.SetupTables(channel);
}

void RasterizerVulkan::BindChannel(Tegra::Control::ChannelState& channel) {
    const s32 channel_id = channel.bind_id;
    BindToChannel(channel_id);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.BindToChannel(channel_id);
        buffer_cache.BindToChannel(channel_id);
    }
    pipeline_cache.BindToChannel(channel_id);
    query_cache.BindToChannel(channel_id);
    state_tracker.ChangeChannel(channel);
    state_tracker.InvalidateState();
    XferSelfTest(); // EDEN_NX2_COH_XFER: once (it needs a channel's memory manager for its tiling)
}

void RasterizerVulkan::ReleaseChannel(s32 channel_id) {
    EraseChannel(channel_id);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.EraseChannel(channel_id);
        buffer_cache.EraseChannel(channel_id);
    }
    pipeline_cache.EraseChannel(channel_id);
    query_cache.EraseChannel(channel_id);
}

} // namespace Vulkan
