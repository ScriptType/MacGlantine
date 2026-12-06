// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>
#include "common/bit_field.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/engines/engine_interface.h"

namespace Core {
class System;
}

namespace Tegra {
class MemoryManager;
class DmaPusher;

enum class EngineID {
    NV01_TIMER = 0x0004,
    FERMI_TWOD_A = 0x902D, // 2D Engine
    MAXWELL_B = 0xB197,    // 3D Engine
    KEPLER_COMPUTE_B = 0xB1C0,
    KEPLER_INLINE_TO_MEMORY_B = 0xA140,
    MAXWELL_DMA_COPY_A = 0xB0B5,
};

namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCore {
class RasterizerInterface;
}

namespace Tegra::Engines {

class Puller final {
public:
    struct MethodCall {
        u32 method{};
        u32 argument{};
        u32 subchannel{};
        u32 method_count{};

        explicit MethodCall(u32 method_, u32 argument_, u32 subchannel_ = 0, u32 method_count_ = 0)
            : method(method_), argument(argument_), subchannel(subchannel_),
              method_count(method_count_) {}

        [[nodiscard]] bool IsLastCall() const {
            return method_count <= 1;
        }
    };

    enum class FenceOperation : u32 {
        Acquire = 0,
        Increment = 1,
    };

    union FenceAction {
        u32 raw;
        BitField<0, 1, FenceOperation> op;
        BitField<8, 24, u32> syncpoint_id;
    };

    /// Switch 2: a semaphore acquire this channel is suspended on.
    struct PendingAcquire {
        GPUVAddr address;
        u32 value;
        u32 operation;
        std::chrono::steady_clock::time_point since;
        bool reported;
        /// Draw prep: the ring end of a fence-path reduction over the word the last read did
        /// not drain to (0: none); the acquire looks again once the back passed it, or when the
        /// write latched it.
        u64 passed_end;
        /// A gate of it was passed (the back ran the reduction); its resume counts as the gate's.
        bool gate_opened;
        /// Acquire forwarding: 2 once its gate is decided not to forward (else 0: asked again).
        u8 forward{};
        /// ... the hold-offs counted for its gate (bit 0 readers, bit 1 queued), so each counts
        /// once while the acquire is decided again at every poll.
        u8 forward_held{};
        /// EDEN_NX2_HANDOFF_STATS: the front value chain met it at the park (it would pass), and
        /// it was gated then.
        bool hs_counted{};
        bool hs_pass{};
        bool hs_gated{};

        [[nodiscard]] bool Matches(u32 current) const;
    };

    [[nodiscard]] bool HasPendingAcquire() const {
        return pending_acquire.has_value();
    }
    /// The parked acquire's gate (PendingAcquire::passed_end), 0 when none.
    [[nodiscard]] u64 PendingPassedEnd() const {
        return pending_acquire ? pending_acquire->passed_end : 0;
    }
    /// Whether the parked acquire's gate was passed (PendingAcquire::gate_opened).
    [[nodiscard]] bool PendingGateOpened() const {
        return pending_acquire && pending_acquire->gate_opened;
    }
    /// CanResumeAcquire's last yes: 0 latch, 1 gate, 2 poll, 3 forward (resume_source; valid only
    /// right after a yes: a failed check leaves the previous value).
    [[nodiscard]] u8 ResumeSource() const {
        return resume_source;
    }
    /// Acquire forwarding: whether a forwarded resume committed since the last call (cleared).
    [[nodiscard]] bool TakeForwardedResume() {
        return std::exchange(forwarded_resume, false);
    }
    [[nodiscard]] bool CanResumeAcquire(DmaPusher& dma_pusher);
    /// Clears the pending acquire once it is met; false while the channel has to keep waiting.
    bool ResumeAcquire(DmaPusher& dma_pusher);

    void CallMethod(DmaPusher& dma_pusher, const MethodCall& method_call);
    void CallMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending);
    void BindRasterizer(DmaPusher& dma_pusher, VideoCore::RasterizerInterface* rasterizer);
    void CallPullerMethod(DmaPusher& dma_pusher, const MethodCall& method_call);
    void CallEngineMethod(DmaPusher& dma_pusher, const MethodCall& method_call);
    void CallEngineMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending);
private:
    static constexpr std::size_t NUM_REGS = 0x800;
    struct Regs {
        static constexpr size_t NUM_REGS = 0x40;

        union {
            struct {
                INSERT_PADDING_WORDS_NOINIT(0x4);
                struct {
                    u32 address_high;
                    u32 address_low;

                    [[nodiscard]] GPUVAddr SemaphoreAddress() const {
                        return static_cast<GPUVAddr>((static_cast<GPUVAddr>(address_high) << 32) |
                                                     address_low);
                    }
                } semaphore_address;

                u32 semaphore_sequence;
                u32 semaphore_trigger;
                INSERT_PADDING_WORDS_NOINIT(0xC);

                // The pusher and the puller share the reference counter, the pusher only has read
                // access
                u32 reference_count;
                INSERT_PADDING_WORDS_NOINIT(0x5);

                u32 semaphore_acquire;
                u32 semaphore_release;
                u32 fence_value;
                FenceAction fence_action;
                INSERT_PADDING_WORDS_NOINIT(0xE2);

                // Puller state
                u32 acquire_mode;
                u32 acquire_source;
                u32 acquire_active;
                u32 acquire_timeout;
                u32 acquire_value;
            };
            std::array<u32, NUM_REGS> reg_array;
        };
    } regs{};

    void ProcessBindMethod(DmaPusher& dma_pusher, const MethodCall& method_call);
    void ProcessFenceActionMethod(DmaPusher& dma_pusher);
    void ProcessSemaphoreAcquire(DmaPusher& dma_pusher);
    void ProcessSemaphoreRelease(DmaPusher& dma_pusher);
    void ProcessSemaphoreTriggerMethod(DmaPusher& dma_pusher);
    void ProcessSemaphoreExecute(DmaPusher& dma_pusher, u32 argument);
    [[nodiscard]] bool ExecuteMethodOnEngine(DmaPusher& dma_pusher, u32 method);

    std::optional<PendingAcquire> pending_acquire;
    /// EDEN_NX2_GPU_CENSUS (step 7a): GpuSplit::CensusBackIdleNs at the park (~0: none).
    u64 census_park_idle{~0ULL};
    /// ... a park's census counters (park_*), the acquire just parked.
    void CensusPark(DmaPusher& dma_pusher, std::optional<DAddr> device);
    /// What CanResumeAcquire's last yes came from: 0 the waiter latch (a write met it), 1 a
    /// read after the back passed the acquire's gate, 2 another read (frame timeline order), 3
    /// the value chain of the reductions its gate waits for (acquire forwarding).
    u8 resume_source{};
    /// Acquire forwarding: whether the gated pending acquire resumes now on the value chain (a
    /// probe without side effects on a yes).
    [[nodiscard]] bool ForwardGated(DmaPusher& dma_pusher);
    /// ... a forwarded resume happens: its counters and the front's forward window
    /// (PrepForwardActed) for the device word ForwardGated's yes decided on.
    void CommitForward();
    /// ... ForwardGated's last yes: the semaphore's device address (used by CommitForward only).
    DAddr forward_device{};
    /// ... a forwarded resume committed (TakeForwardedResume clears it).
    bool forwarded_resume{};

    /// Mapping of command subchannels to their bound engine ids
    std::array<EngineID, 8> bound_engines{};

    enum class GpuSemaphoreOperation {
        AcquireEqual = 0x1,
        WriteLong = 0x2,
        AcquireGequal = 0x4,
        AcquireMask = 0x8,
    };

#define ASSERT_REG_POSITION(field_name, position)                                                  \
    static_assert(offsetof(Regs, field_name) == position * 4, "Field " #field_name " has invalid position")

    ASSERT_REG_POSITION(semaphore_address, 0x4);
    ASSERT_REG_POSITION(semaphore_sequence, 0x6);
    ASSERT_REG_POSITION(semaphore_trigger, 0x7);
    ASSERT_REG_POSITION(reference_count, 0x14);
    ASSERT_REG_POSITION(semaphore_acquire, 0x1A);
    ASSERT_REG_POSITION(semaphore_release, 0x1B);
    ASSERT_REG_POSITION(fence_value, 0x1C);
    ASSERT_REG_POSITION(fence_action, 0x1D);

    ASSERT_REG_POSITION(acquire_mode, 0x100);
    ASSERT_REG_POSITION(acquire_source, 0x101);
    ASSERT_REG_POSITION(acquire_active, 0x102);
    ASSERT_REG_POSITION(acquire_timeout, 0x103);
    ASSERT_REG_POSITION(acquire_value, 0x104);

#undef ASSERT_REG_POSITION
};

} // namespace Tegra::Engines
