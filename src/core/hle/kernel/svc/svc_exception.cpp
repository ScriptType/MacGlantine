// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cctype>
#include "core/arm/debug.h"
#include "core/core.h"
#include "core/debugger/debugger.h"
#include "core/hle/kernel/k_hardware_timer.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/kernel/svc_types.h"
#include "core/memory.h"
#include "core/reporter.h"

namespace Kernel::Svc {

/// Break program execution
void Break(Core::System& system, BreakReason reason, u64 info1, u64 info2) {
    BreakReason break_reason =
        reason & static_cast<BreakReason>(~BreakReason::NotificationOnlyFlag);
    bool notification_only = True(reason & BreakReason::NotificationOnlyFlag);

    bool has_dumped_buffer{};
    std::vector<u8> debug_buffer;

    const auto handle_debug_buffer = [&](u64 addr, u64 sz) {
        if (sz == 0 || addr == 0 || has_dumped_buffer) {
            return;
        }

        auto& memory = GetCurrentMemory(system.Kernel());

        // This typically is an error code so we're going to assume this is the case
        if (sz == sizeof(u32)) {
            LOG_CRITICAL(Debug_Emulated, "debug_buffer_err_code={:X}", memory.Read32(addr));
        } else {
            // We don't know what's in here so we'll hexdump it
            debug_buffer.resize(sz);
            memory.ReadBlock(addr, debug_buffer.data(), sz);
            std::string hexdump;
            for (std::size_t i = 0; i < debug_buffer.size(); i++) {
                hexdump += fmt::format("{:02X} ", debug_buffer[i]);
                if ((i + 1) % 32 == 0) {
                    hexdump += '\n';
                }
            }
            LOG_CRITICAL(Debug_Emulated, "debug_buffer=\n{}", hexdump);
        }
        has_dumped_buffer = true;
    };
    switch (break_reason) {
    case BreakReason::Panic:
        LOG_CRITICAL(Debug_Emulated, "Userspace PANIC! info1={:#016x}, info2={:#016x}", info1,
                     info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::Assert:
        LOG_CRITICAL(Debug_Emulated, "Userspace Assertion failed! info1={:#016x}, info2={:#016x}",
                     info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::User:
        LOG_WARNING(Debug_Emulated, "Userspace Break! {:#016x} with size {:#016x}", info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::PreLoadDll:
        LOG_INFO(Debug_Emulated,
                 "Userspace Attempting to load an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PostLoadDll:
        LOG_INFO(Debug_Emulated, "Userspace Loaded an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PreUnloadDll:
        LOG_INFO(Debug_Emulated,
                 "Userspace Attempting to unload an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PostUnloadDll:
        LOG_INFO(Debug_Emulated, "Userspace Unloaded an NRO at {:#016x} with size {:#016x}",
                 info1, info2);
        break;
    case BreakReason::CppException:
        LOG_CRITICAL(Debug_Emulated, "Signalling debugger. Uncaught C++ exception encountered.");
        break;
    default:
        LOG_WARNING(
            Debug_Emulated,
            "Signalling debugger, Unknown break reason {:#x}, info1={:#016x}, info2={:#016x}",
            reason, info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    }

    system.GetReporter().SaveSvcBreakReport(
        static_cast<u32>(reason), notification_only, info1, info2,
        has_dumped_buffer ? std::make_optional(debug_buffer) : std::nullopt);

    if (!notification_only) {
        LOG_CRITICAL(
            Debug_Emulated,
            "Emulated program broke execution! reason={:#016x}, info1={:#016x}, info2={:#016x}",
            reason, info1, info2);

        handle_debug_buffer(info1, info2);

        system.CurrentPhysicalCore().LogBacktrace(system.Kernel());
        system.NotifyGuestError(fmt::format("The game stopped one of its threads after an error "
                                            "(svcBreak, reason {:#x}).",
                                            static_cast<u32>(break_reason)));
    }

    if (notification_only) {
        return;
    }

    auto& kernel = system.Kernel();
    auto* thread = kernel.GetCurrentEmuThread();
    if (system.DebuggerEnabled()) {
        system.GetDebugger().NotifyThreadStopped(thread);
        thread->RequestSuspend(kernel, Kernel::SuspendType::Debug);
        return;
    }

    // After a fatal break the SDK spins in `b .`, burning a host core forever. Park the thread
    // instead (it never runs again) and let the rest of the program keep going. A suspend does not
    // take effect while the thread owns a contended kernel mutex (TrySuspend waits for its kernel
    // waiters), so such a thread sleeps here until it is terminated instead.
    bool suspended{};
    {
        Kernel::KScopedSchedulerLock sl{kernel};
        suspended = thread->GetNumKernelWaiters() == 0;
        if (suspended) {
            thread->RequestSuspend(kernel, Kernel::SuspendType::Debug);
        }
    }

    Kernel::Svc::ThreadContext context{};
    GetCurrentProcess(kernel)
        .GetArmInterface(kernel.CurrentPhysicalCoreIndex())
        ->GetContext(context);
    LOG_CRITICAL(Debug_Emulated,
                 "Parked thread '{}' (id {}, {}) after fatal svcBreak: reason={:#x}, pc={:#x}, "
                 "lr={:#x}",
                 Core::GetThreadName(thread).value_or("?"), thread->GetThreadId(),
                 suspended ? "suspended" : "sleeping, owns a contended mutex", break_reason,
                 context.pc, context.lr);

    if (!suspended) {
        constexpr s64 one_second_ns = 1'000'000'000;
        while (!thread->IsTerminationRequested()) {
            static_cast<void>(
                thread->Sleep(kernel, kernel.HardwareTimer().GetTick() + one_second_ns));
        }
    }
}

void ReturnFromException(Core::System& system, Result result) {
    UNIMPLEMENTED();
}

void Break64(Core::System& system, BreakReason break_reason, uint64_t arg, uint64_t size) {
    Break(system, break_reason, arg, size);
}

void Break64From32(Core::System& system, BreakReason break_reason, uint32_t arg, uint32_t size) {
    Break(system, break_reason, arg, size);
}

void ReturnFromException64(Core::System& system, Result result) {
    ReturnFromException(system, result);
}

void ReturnFromException64From32(Core::System& system, Result result) {
    ReturnFromException(system, result);
}

} // namespace Kernel::Svc
