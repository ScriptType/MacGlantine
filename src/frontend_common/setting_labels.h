// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 Torzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// What the values of the enum settings are called (English), without a UI toolkit: the picker
// labels of the Settings window.

#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace SettingLabels {

/// Value and label, in the order a picker lists them.
using EnumLabels = std::vector<std::pair<u32, std::string>>;
/// By enum type (Settings::EnumMetadata<T>::Index()).
using EnumLabelMap = std::map<u32, EnumLabels>;

/// VSyncMode is not in the table: its choices depend on the driver and are named by the caller.
const EnumLabelMap& Enumerations();

} // namespace SettingLabels
