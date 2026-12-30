// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/hle/kernel/k_process.h"
#include "core/hle/service/am/applet.h"
#include "core/hle/service/am/process_holder.h"
#include "core/hle/service/os/process.h"

namespace Service::AM {

ProcessHolder::ProcessHolder(Kernel::KernelCore& kernel, std::shared_ptr<Applet> applet)
    : MultiWaitHolder(applet->process->GetHandle()), m_kernel(kernel), m_applet(std::move(applet)),
      m_process(m_applet->process->GetHandle()) {
    m_process->Open(m_kernel);
}

ProcessHolder::~ProcessHolder() {
    m_process->Close(m_kernel);
}

} // namespace Service::AM
