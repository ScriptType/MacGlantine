// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>

#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

vk::DebugUtilsMessenger CreateDebugUtilsCallback(const vk::Instance& instance);

/// A messenger for the driver's errors only (no validation layer needed): each is logged (the
/// first 64) and kept for LastDriverError. Null when the instance has no debug utils.
vk::DebugUtilsMessenger CreateDriverErrorCallback(const vk::Instance& instance,
                                                  const vk::InstanceDispatch& dld);

/// The text of the last error the driver reported through that messenger, empty when none.
/// KosmicKrisp says there why a device was lost (the Metal error's domain, code and reason).
[[nodiscard]] std::string LastDriverError();

} // namespace Vulkan
