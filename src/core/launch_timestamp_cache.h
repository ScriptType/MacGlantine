// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace Core::LaunchTimestampCache {

void SaveLaunchTimestamp(u64 title_id);
/// For the emulated application records: never launched titles get a fixed 2026-01-01 date.
s64 GetLaunchTimestamp(u64 title_id);
/// For the game library: unix seconds of the last launch, 0 when never launched.
s64 GetLastLaunched(u64 title_id);
u64 GetLaunchCount(u64 title_id);
/// Sets the last launch (unix seconds; 0 forgets it) without counting a launch (Move-in).
void SetLastLaunched(u64 title_id, s64 timestamp);

} // namespace Core::LaunchTimestampCache
