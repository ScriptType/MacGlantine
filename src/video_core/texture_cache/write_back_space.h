// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <span>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

/// The address space a downloaded image is written back through, of the `live` ones (id, memory
/// manager). Its own (`own_id`) while nvdrv has not closed that one. After that, one that maps
/// all of the image's GPU range to its device memory as one range, and only for an image its own
/// address space mapped to one device range and has not remapped since (`one_range`): the device
/// pages of any other are no longer known, so it is not written rather than risk writing other
/// memory. `fallback` is set when the result is not the image's own address space.
template <typename Memory>
[[nodiscard]] std::shared_ptr<Memory> ChooseWriteBackMemory(
    std::span<const std::pair<size_t, std::shared_ptr<Memory>>> live, size_t own_id, bool one_range,
    u64 gpu_addr, u64 cpu_addr, u64 size, bool& fallback) {
    fallback = false;
    for (const auto& [id, memory] : live) {
        if (id == own_id) {
            return memory;
        }
    }
    if (!one_range) {
        return nullptr;
    }
    for (const auto& [id, memory] : live) {
        if (memory->GpuToCpuAddress(gpu_addr) == cpu_addr &&
            memory->IsContinuousRange(gpu_addr, size)) {
            fallback = true;
            return memory;
        }
    }
    return nullptr;
}

} // namespace VideoCommon
