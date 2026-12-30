// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>

#include "core/hle/service/os/multi_wait_holder.h"

namespace Kernel {
class KernelCore;
class KProcess;
} // namespace Kernel

namespace Service::AM {

struct Applet;

/// Waits for the end of an applet's process. Owns a reference to both: the window system may drop the
/// applet, and a relaunch may replace its process, while the holder is still being waited on.
class ProcessHolder : public MultiWaitHolder, public Common::IntrusiveListBaseNode<ProcessHolder> {
public:
    explicit ProcessHolder(Kernel::KernelCore& kernel, std::shared_ptr<Applet> applet);
    ~ProcessHolder();

    const std::shared_ptr<Applet>& GetApplet() const {
        return m_applet;
    }

    Kernel::KProcess& GetProcess() const {
        return *m_process;
    }

private:
    Kernel::KernelCore& m_kernel;
    std::shared_ptr<Applet> m_applet;
    Kernel::KProcess* m_process;
};

} // namespace Service::AM
