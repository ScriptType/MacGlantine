// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>

#include "common/dynamic_library.h"
#include "core/frontend/graphics_context.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

std::shared_ptr<Common::DynamicLibrary> OpenLibrary(
    [[maybe_unused]] Core::Frontend::GraphicsContext* context = nullptr);

/// The device to run on: the first device of the one driver the loader sees (macOS: the bundled
/// KosmicKrisp), logged with the driver's name and version, as a warning when it is not
/// KosmicKrisp. std::runtime_error (logged) when there is no device.
VkPhysicalDevice SelectPhysicalDevice(const vk::Instance& instance,
                                      const vk::InstanceDispatch& dld);

/// The driver lines (paths tried, the driver found) also go to stderr: for the startup check's child
/// process, which has no log.
void ReportDriverToStderr();

} // namespace Vulkan
