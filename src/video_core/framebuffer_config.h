// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "common/math_util.h"
#include "core/hle/service/nvnflinger/buffer_transform_flags.h"
#include "core/hle/service/nvnflinger/hwc_layer.h"
#include "core/hle/service/nvnflinger/pixel_format.h"
#include "core/hle/service/nvnflinger/ui/fence.h"
#include "video_core/host1x/gpu_device_memory_manager.h"

namespace Tegra {

enum class BlendMode {
    Opaque,
    Premultiplied,
    Coverage,
};

enum class ColorSpace {
    RGB709, // Presented as sRGB.
    RGB2020_PQ,
    RGB709_Linear,
};

/// The guest memory a picture without an image of ours is read from: one run of the DRAM backing.
struct RawSpan {
    u64 offset{~u64{0}}; ///< In the backing (none: ~0)
    u64 size{};

    bool operator==(const RawSpan&) const = default;
};

/**
 * Struct describing framebuffer configuration
 */
struct FramebufferConfig {
    DAddr address{};
    u32 offset{};
    u32 width{};
    u32 height{};
    u32 stride{};
    u64 allocation_size{};
    std::optional<u32> block_height_log2{};
    Service::android::PixelFormat pixel_format{};
    Service::android::BufferTransformFlags transform_flags{};
    Common::Rectangle<int> crop_rect{};
    BlendMode blending{};
    bool native_tiling{};
    u32 layer_stack_mask{Service::Nvnflinger::DefaultLayerStackMask};
    ColorSpace color_space{ColorSpace::RGB709};
    u16 linear_unit_luminance{}; // Nits per linear 1.0; typically 80 for scRGB (observed in MKW's SDK).
    RawSpan raw{}; ///< EDEN_NX2_EARLY_DONE: what the thread that asked for the picture has marked (GPU::RequestComposite)
};

/// How a picture without an image of ours lies in memory (TODO(Rodrigo): Read this from HLE), and what is read of it.
constexpr u32 RawBlockHeightLog2 = 4;
[[nodiscard]] u64 RawPictureSize(const FramebufferConfig& framebuffer);
/// The span as the device addresses lead now.
[[nodiscard]] RawSpan FindRawSpan(const FramebufferConfig& framebuffer,
                                  MaxwellDeviceMemoryManager& device_memory);

Common::Rectangle<f32> NormalizeCrop(const FramebufferConfig& framebuffer, u32 texture_width,
                                     u32 texture_height);

/**
 * Returns the subset of layers belonging to a stack.
 */
std::span<const FramebufferConfig> FilterLayerStack(std::span<const FramebufferConfig> layers,
                                                    Service::Nvnflinger::LayerStackId stack,
                                                    std::vector<FramebufferConfig>& scratch);

} // namespace Tegra
