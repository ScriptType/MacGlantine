// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace Nx2Sampler {

// Starts the diagnostic sampler threads the environment asks for (macOS): per-thread CPU times
// of the perf window (EDEN_NX2_PERF_TRIGGER), the PC sampler (EDEN_NX2_PC_SAMPLE) and the fault
// probe (EDEN_NX2_FAULT_PROBE).
void StartFromEnvironment();

} // namespace Nx2Sampler
