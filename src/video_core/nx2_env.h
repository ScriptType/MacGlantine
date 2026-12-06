// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "common/nx2_env.h"

namespace VideoCommon {

using Common::Nx2EnvOff;

enum class PrepMode : u8 { Verify, Worker };

/// EDEN_NX2_PREP (read once, draw_prep.cpp): verify (packets run inline on the front, checked)
/// or worker; unset, empty or unrecognized: worker.
PrepMode GetPrepMode();

} // namespace VideoCommon
