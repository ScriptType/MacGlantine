// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <exception>
#include <atomic>
#include <functional>
#include <string>
#include <string_view>

#include "common/common_types.h"

/// A fault of the host's graphics the session cannot go on after: the device was lost, device
/// memory ran out, or the graphics chip stands still. The first report is latched and logged, the
/// renderer's release hook cancels the GPU work (nothing more is submitted, what was submitted is
/// waited for a bounded time, then every wait for GPU work is released: nothing may hang on it
/// while the session is torn down), and the frontend's handler is called to end the session.
/// No thread parks: each keeps serving whoever waits for it. Nothing here is on a hot path.
namespace Common::HostFault {

enum class Kind : u32 {
    None,
    DeviceLost,  ///< VK_ERROR_DEVICE_LOST (on macOS usually the GPU memory limit)
    OutOfMemory, ///< An allocation of device or host memory for the renderer failed
    DriverError, ///< The driver failed a call the renderer cannot go on without
    Standstill,  ///< The chip finishes nothing it was given (video_core/nx2_gpu_watch.h)
};

/// Called once per session, on the thread that reports, with the fault and its detail text. It
/// must hand over to the frontend's own thread and return.
using Handler = std::function<void(Kind kind, const std::string& detail)>;
/// A handler set while a fault is latched that no handler has had is called at once.
void SetHandler(Handler handler);

/// The renderer's hook that cancels the GPU work and releases every wait for it (empty: none).
/// Called once per session, before the handler, on the reporting thread. It returns whether the
/// GPU finished all that was submitted to it (see GpuUnfinished).
void SetRelease(std::function<bool()> release);

/// The fault handler could not drain all submitted work. This enables additional
/// quarantine at teardown. Reuse always requires an actual GPU completion; never trust
/// the absence of this flag as proof (it can be set after waiters have woken).
extern std::atomic<bool> gpu_unfinished;
[[nodiscard]] inline bool GpuUnfinished() noexcept {
    return gpu_unfinished.load(std::memory_order_relaxed);
}

/// The graphics chip stands still, for the rest of the process. From here on the guest does not
/// run, no other game is started and nothing that uses the device is torn down. Any fault
/// reported after it is this one. One word, the watchdog's: the driver refuses submits by it too.
extern std::atomic<const std::atomic<u32>*> standstill;
inline void SetStandstillWord(const std::atomic<u32>& word) noexcept {
    standstill.store(&word, std::memory_order_release);
}
[[nodiscard]] inline bool Standstill() noexcept {
    const std::atomic<u32>* const word = standstill.load(std::memory_order_acquire);
    return word != nullptr && word->load(std::memory_order_seq_cst) != 0;
}
/// What the command line returns when it was quit with a chip that stands still.
constexpr int StandstillExitCode = 87;

/// A new session: nothing is latched.
void Reset() noexcept;

/// Latches and logs the first fault of the session and calls the handler; later ones only log
/// (a few).
void Report(Kind kind, std::string_view detail) noexcept;

/// The fault an error text names (a VkResult name in it), None when it is no such fault.
[[nodiscard]] Kind Classify(std::string_view what) noexcept;

/// Report(Classify(text), text) when the text names a fault. True when it did.
bool ReportText(std::string_view text) noexcept;

[[nodiscard]] bool Latched() noexcept;
[[nodiscard]] const char* Name(Kind kind) noexcept;

} // namespace Common::HostFault
