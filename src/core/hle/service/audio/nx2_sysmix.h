// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <memory>
#include "common/common_types.h"
#include "common/logging.h"
#include "core/hle/result.h"

namespace Core {
class System;
}
namespace Kernel {
class KProcess;
class KReadableEvent;
} // namespace Kernel
namespace AudioCore::Sink {
class Sink;
}

namespace Service::Audio {

/// EDEN_NX2_SYSMIX=0|1 (unset: off): the Switch 2 system mixer. On, audsmx:u and auddmg:u get
/// the stream services of nx2_sysmix_services.h (guest PCM rings played through the host sink;
/// capture streams hear silence), and aud:u hands out the registered audin:u/audout:u/audren:u
/// managers. Off, audsmx:u stays unregistered and auddmg:u is the device manager without
/// streams. Logged once, when the audio services start.
inline bool Nx2SysmixEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_SYSMIX");
        const bool result = value != nullptr && value[0] == '1';
        LOG_INFO(Service_Audio, "Switch 2 system mixer (EDEN_NX2_SYSMIX): {}", result ? "on" : "off");
        return result;
    }();
    return on;
}

struct SysmixOutputCounters {
    u64 ticks{};
    u64 copied_frames{};
    u64 accepted_frames{};
    u64 retried_frames{};
    u64 padded_frames{};
    u64 nonzero_frames{};
    u64 admitted_blocks{};
    u64 backpressure{};
    u64 deferred{};
    u64 faults{};
};

class SysmixOutput {
public:
    SysmixOutput(Core::System& system, Kernel::KProcess& process, AudioCore::Sink::Sink& sink,
                 u32 id, u64 buffer, u64 size, u32 creation_flags, bool input = false);
    ~SysmixOutput();
    static Result ValidateRegion(Kernel::KProcess& process, u64 buffer, u64 size,
                                 u32 creation_flags, bool input = false);
    static bool IsFormatSupported(u32 sample_type, u32 channels, u32 rate);
    static bool IsInputFormatSupported(u32 sample_type, u32 channels, u32 rate);
    bool IsInput() const;
    Result Purge(u32 frames, u32& purged);
    Result Open(u32 sample_type, u32 channels, u32 rate, u32 frames, u32 prefill, u32 flags);
    void Close();
    Result SetEngaged(bool engaged);
    Result SetDataNotification(u32 mode, s32 threshold);
    Result SetGain(f32 gain, s64 ramp_ns);
    f32 GetGain() const;
    u32 GetState() const;
    void Pump();
    Kernel::KReadableEvent* GetStateEvent();
    Kernel::KReadableEvent* GetDataEvent();
    SysmixOutputCounters GetCounters() const;
    bool IsOwnedBy(const Kernel::KProcess* process) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Service::Audio
