// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <memory>
#include <string>

#include "frontend_common/library_service.h"

namespace NativeHost {

/// Watches folders and files with kernel vnode events on the main queue. `changed` gets the
/// path when a folder's entries changed, a file was written, or either was deleted, renamed or
/// unmounted (the path is then no longer watched until it is set again).
std::unique_ptr<FrontendCommon::PathWatcher> MakePathWatcher(
    std::function<void(const std::string&)> changed);

} // namespace NativeHost
