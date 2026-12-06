// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace VideoCore {

struct RasterizerDownloadArea {
    VAddr start_address;
    VAddr end_address;
    bool preemtive;
    u64 completed_generation{};
    /// Read buffer wait: nonzero when the read was not done because its buffer download
    /// would have waited for this host GPU tick (nothing was flushed or invalidated).
    u64 wait_tick{};
};

} // namespace VideoCore
