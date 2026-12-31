// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/spin_recursive_mutex.h"
#include "common/settings.h"
#include "video_core/nx2_store_short.h"
#include "video_core/cache_types.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/gpu.h"
#include "video_core/query_cache/types.h"
#include "video_core/rasterizer_download_area.h"

namespace Core::Memory {
class Memory;
}

namespace Tegra {
class MemoryManager;
namespace Engines {
class AccelerateDMAInterface;
}
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCommon {
namespace Preserve { struct Change; }
class PrepChannel;
}

namespace VideoCore {

struct NativeIndirectBuffer {
    virtual ~NativeIndirectBuffer() = default;
    u64 id{}; ///< Capture order (provenance records name snapshots by it)
};

/// Where a captured snapshot's words land in host memory, for a reader on another thread
/// (draw prep's front): readable once is_free(context, tick) holds.
struct NativeIndirectHostView {
    const u8* data{};
    u32 bytes{};
    u64 tick{};
    bool (*is_free)(const void* context, u64 tick){};
    const void* context{};
};

/// What an accepted native indirect preflight (CanUseNativeDrawIndirect) checked, so another
/// thread (draw prep's front) can evaluate the same checks for a later draw: the pipeline's
/// descriptor footprint, checked against the parameter window (constant buffer 0 + 0x640, 12
/// bytes, which moves every draw), and the storage bindings it made from descriptor words.
struct NativeIndirectProof {
    struct Handle {
        u32 stage;
        u32 bank;
        u32 offset;
        u64 bytes;
    };
    struct Storage {
        u32 stage;
        u32 bank;
        u32 cbuf_offset;
        u32 indirect_offset; ///< ~0: none
    };
    /// The storage buffer a descriptor's two words bind (for the mapping it was made with).
    struct Binding {
        u64 word0;
        u64 word1;
        GPUVAddr gpu_addr;
        u32 size;
        bool table_pointer; ///< Made as a table entry (EDEN_NX2_TABLE_PTR_REACH_MIB)
    };
    u32 max_draw_count{};
    std::vector<Handle> handles;
    std::vector<Storage> storages;
    std::vector<Binding> bindings;
};

enum class LoadCallbackStage {
    Prepare,
    Build,
    Complete,
    /// The shader precache builds compute programs from the game files (value = programs
    /// done, total = programs to build). Sent between Build and Complete, only when the step
    /// has work; VideoCommon::ShaderPrecache::RequestSkip ends it early.
    Precache,
};
using DiskResourceLoadCallback = std::function<void(LoadCallbackStage, std::size_t, std::size_t)>;

/// What RasterizerInterface::WaitQueryWrites found (for the caller's diagnostics).
struct QueryReadWait {
    bool reports{};   ///< The range held report values still to be written
    bool waited{};    ///< ... and the read waited for the fence writing them
    bool unfenced{};  ///< One of them is in no fence yet (not waited for; with
                      ///< Maxwell3D::WaitQueryWritesFenced: a fence was made for it and waited)
    u32 fence_seq{};  ///< That fence
    u64 fence_tick{}; ///< The host GPU tick it waits for (0: stubbed or unknown)
    u32 log_id{};     ///< Nonzero: logged as waited read #log_id
};

/// Early query read: how a guest CPU read fault goes on whose transfer the caches
/// refused only for query results not written back (RasterizerInterface::EarlyQueryRead).
enum class QueryReadEarly : u8 {
    Ordered, ///< The ordered flush through the GPU thread, as before the early query read
    Pass,    ///< The transfer once more, past the query results still to land (those due soon
             ///< were waited for)
};

/// RasterizerInterface::PayCommandEpoch's outcome.
enum class EpochPay : u8 { None, Paid };
/// RasterizerInterface::IdleDebtState's answer.
enum class IdleDebt : u8 { None, Due, Wait };

/// How a "done" (a sync point completion, a release or reduction into a semaphore region's first
/// page) reaches the guest. Now: at once, as fast fences do. Held: results of the work before it
/// are still on their way to guest memory, it goes behind them (SignalHeldFence). Delayed: every
/// fence's callback waits for its fence (High accuracy or the fence setting).
#ifdef NX2_COH_DIAG
/// What a release or a report has before it: the number of window writes recorded so far, and the tick of the chip that covers them.
struct ReleaseTicket {
    u64 writes{}, tick{};
};
#endif
enum class DoneMode : u8 { Now, Held, Delayed };

/// Set once the downloads queued before it have landed or were refused (FenceManager::SignalLanded).
using Landed = std::shared_ptr<std::atomic<bool>>;

class RasterizerInterface {
public:
    virtual ~RasterizerInterface() = default;

    /// The draw-prep front of a channel (draw_prep.h), which sends its calls to the back.
    virtual VideoCommon::PrepChannel* AsPrep() {
        return nullptr;
    }

    /// Dispatches a draw invocation
    virtual void Draw(bool is_indexed, u32 instance_count) = 0;

    /// Dispatches an indirect draw invocation
    virtual void DrawIndirect() {}

    /// Dispatches an draw texture invocation
    virtual void DrawTexture() = 0;

    /// Clear the current framebuffer
    virtual void Clear(u32 layer_count) = 0;

    /// Dispatches a compute shader invocation
    virtual void DispatchCompute() = 0;

    virtual bool CanUseNativeDrawIndirect(u32 draw_count) { return false; }
    /// CanUseNativeDrawIndirect; when it accepts, `proof` gets what the answer depended on.
    virtual bool CanUseNativeDrawIndirectProven(u32 draw_count, NativeIndirectProof& proof) {
        return CanUseNativeDrawIndirect(draw_count);
    }
    /// From any thread, lock-free: no direct GPU write into [addr, addr + size) is pending
    /// (false: unsure).
    virtual bool DirectWritesQuiet([[maybe_unused]] DAddr addr, [[maybe_unused]] u64 size) {
        return false;
    }
    /// From any thread, lock-free: whether a recorded direct GPU write over the bytes is still
    /// pending (nullopt: unsure, a tick only the recording thread can place). `why` gets
    /// DirectQuiet* bits for why DirectWritesQuiet did not answer.
    virtual std::optional<bool> FrontDirectWritePending([[maybe_unused]] DAddr addr,
                                                        [[maybe_unused]] u64 size,
                                                        [[maybe_unused]] u32& why) {
        return std::nullopt;
    }
    static constexpr u32 DirectQuietSpan = 1;   ///< The pend tree can't say for the range
    static constexpr u32 DirectQuietStamp = 2;  ///< A stamp above free_through over its block
    static constexpr u32 DirectQuietGpu = 4;    ///< The last write tick is past the GPU's
    static constexpr u32 DirectQuietWindow = 8; ///< A record window is open
    static constexpr u32 DirectQuietLate = 16;  ///< A late span may hold the last tick
    /// Fills `view` for a snapshot this rasterizer captured (false: none).
    virtual bool GetNativeIndirectHostView(const std::shared_ptr<NativeIndirectBuffer>& snapshot,
                                           NativeIndirectHostView& view) {
        return false;
    }
    virtual std::shared_ptr<NativeIndirectBuffer> CaptureNativeIndirectParameters(GPUVAddr source,
                                                                                 u32 byte_size) {
        return {};
    }
    /// A native array draw's command from the two words at `source` (count, first): read as 4
    /// words {count, instances, first, base_instance}; the draw is DrawIndirect's host_command.
    virtual std::shared_ptr<NativeIndirectBuffer> CaptureNativeArrayDraw(GPUVAddr source,
                                                                        u32 instances,
                                                                        u32 base_instance) {
        return {};
    }
    virtual bool ReadNativeIndirectParameters(const std::shared_ptr<NativeIndirectBuffer>& snapshot,
                                              std::span<u32> output) {
        return false;
    }
    virtual bool TryReadNativeIndirectParameters(const std::shared_ptr<NativeIndirectBuffer>& snapshot,
                                                 std::span<u32> output) {
        return false;
    }

    virtual std::shared_ptr<NativeIndirectBuffer> CaptureNativeIndirectDimensions(GPUVAddr source) {
        return {};
    }
    virtual bool ReadNativeIndirectDimensions(const std::shared_ptr<NativeIndirectBuffer>& snapshot,
                                              std::span<u32, 3> output) {
        return false;
    }
    /// `direct_guest`, when given and the copy is made: set to whether it writes guest memory
    /// on the GPU timeline (direct pages) rather than a buffer cache copy.
    virtual bool CopyNativeIndirectDimensions(const std::shared_ptr<NativeIndirectBuffer>& snapshot,
                                              GPUVAddr destination, bool* direct_guest = nullptr) {
        return false;
    }
    /// Whether a snapshot whose read failed is draw prep's null token: its capture (on the back)
    /// made no snapshot, so its draw was dropped. False for every other snapshot.
    virtual bool IsNullNativeToken(const std::shared_ptr<NativeIndirectBuffer>& snapshot) {
        return false;
    }

    /// Resets the counter of a query
    virtual void ResetCounter(VideoCommon::QueryType type) = 0;

    /// Records a GPU query and caches it
    virtual void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
                       VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) = 0;

    /// Signal an uniform buffer binding
    virtual void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                           u32 size) = 0;

    /// Signal disabling of a uniform buffer
    virtual void DisableGraphicsUniformBuffer(size_t stage, u32 index) = 0;

    /// Signal a GPU based semaphore as a fence. Returns the sequence number of the fence that
    /// runs `func` (FenceManager), or nothing when it ran already or fences are not counted.
    virtual std::optional<u32> SignalFence(std::function<void()>&& func) = 0;

    /// Send an operation to be done after a certain amount of flushes. Returns the sequence
    /// number of the fence that runs it, as SignalFence.
    virtual std::optional<u32> SyncOperation(std::function<void()>&& func) = 0;

    /// SyncOperation of a counter report: guest memory is owed it until it has run (NextDone).
    /// `addr`, `size`: the bytes it brings.
    virtual std::optional<u32> SyncReport(std::function<void()>&& func, [[maybe_unused]] DAddr addr, [[maybe_unused]] u32 size) {
        return SyncOperation(std::move(func));
    }

    /// EDEN_NX2_HELD_DONE, the thread that makes fences: how is a "done" told now?
    [[nodiscard]] virtual DoneMode NextDone() {
        return DoneMode::Now;
    }
#ifdef NX2_COH_DIAG
    /// A release or reduction of these bytes: held, or its value goes into memory now. Counts whether somebody promised what was recorded before it.
    virtual ReleaseTicket NoteRelease([[maybe_unused]] GPUVAddr word, [[maybe_unused]] DAddr addr, [[maybe_unused]] u32 size, [[maybe_unused]] bool held) {
        return {};
    }
    /// The value of a held release, or of a counter's report, goes into memory now: is what was recorded before it done or promised?
    virtual void NoteLanded([[maybe_unused]] ReleaseTicket ticket, [[maybe_unused]] bool counter) {}
    [[nodiscard]] virtual ReleaseTicket RecordedSoFar() {
        return {};
    }
#endif
    virtual std::optional<u32> SignalHeldFence(std::function<void()>&& func) {
        return SignalFence(std::move(func));
    }

    /// A release or reduction whose write waits for its fence: GPU acquires see its value from now
    /// on (PendingSemaphoreRelease), parked ones are woken. / Its write was made or refused.
    virtual void EnterRelease([[maybe_unused]] DAddr addr, [[maybe_unused]] u32 value) {}
    virtual void LeaveRelease([[maybe_unused]] DAddr addr, [[maybe_unused]] u32 value) {}

    /// ReleaseFences(true) that also waits for the held fences before it.
    virtual void ReleaseHeldFences() {
        ReleaseFences(true);
    }

    /// Before a "done" that may be held: bytes of it the GPU wrote and guest memory lacks are brought there. An earlier
    /// "done" promised them, and telling the views of this one cuts them. @pre recording thread, no cache lock held
    virtual void BringOwed([[maybe_unused]] DAddr addr, [[maybe_unused]] u32 size) {}
    /// Every cached view learns that [addr, addr + size) is new, with the report's number `seq` (Coh::EmitReport) and
    /// without another. `held`: guest memory gets it at the next fence made (HeldWords has the bytes already).
    virtual void TellWord([[maybe_unused]] DAddr addr, [[maybe_unused]] u32 size, [[maybe_unused]] u64 seq,
                          [[maybe_unused]] bool held) {}

    /// Signal a GPU based syncpoint as a fence
    virtual void SignalSyncPoint(u32 value) = 0;

    /// Signal a GPU based reference as point
    virtual void SignalReference() = 0;

    /// Release all pending fences.
    virtual void ReleaseFences(bool force = true) = 0;

    /// Before the command processor reads [addr, addr + size) of `memory` at record time (MME
    /// DMA reads): waits for report values their fences have not written there yet.
    virtual QueryReadWait WaitQueryWrites([[maybe_unused]] Tegra::MemoryManager& memory,
                                          [[maybe_unused]] GPUVAddr addr,
                                          [[maybe_unused]] u64 size) {
        return {};
    }

    /// Notify rasterizer that all caches should be flushed to Switch memory
    virtual void FlushAll() = 0;

    /// EDEN_NX2_DUMP (diagnostic): saves the host bytes behind GPU address `va` to `path` (the
    /// host image starting there, else the host buffer copies of [va, va + size)) and their
    /// description to `path`.txt. Waits for the GPU. Rasterizers without it write nothing.
    virtual void Nx2HostDump([[maybe_unused]] GPUVAddr va, [[maybe_unused]] u64 size,
                             [[maybe_unused]] const std::string& path) {}

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    virtual void FlushRegion(DAddr addr, u64 size,
                             VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// Check if the the specified memory area requires flushing to CPU Memory.
    virtual bool MustFlushRegion(DAddr addr, u64 size,
                                 VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    virtual RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) = 0;

    /// Which caches own the region (EDEN_NX2_GUEST_PROF): bit 0 a buffer, bit 1 GPU-modified
    /// buffer data, bit 2 an image, bit 3 a GPU-modified image.
    virtual u32 GuestProfCacheOwner(DAddr addr, u64 size) {
        return 0;
    }

    /// Whether somebody besides the book hears of every store, wherever it is (MemoryManager::WriteBlocks). By this thread's state and by switches. Who acts on
    /// the stores of one page only is said by its flags (StoreShort::WhoActs).
    [[nodiscard]] virtual VideoCommon::StoreShort::Way StoreNeeds() {
        return VideoCommon::StoreShort::Way::Switch;
    }
    /// Notify rasterizer that any caches of the specified region should be invalidated
    virtual void InvalidateRegion(DAddr addr, u64 size,
                                  VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// Notify rasterizer that any caches of the specified region are desync with guest
    virtual void OnCacheInvalidation(PAddr addr, u64 size) = 0;

    /// The forced opening of a guest page whose store can't be emulated, on the recording thread. While a download
    /// can still bring bytes to the memory page (`page`, seen by the GPU at `devices`), nothing is changed and nobody
    /// is told: false, the asking core waits for `landed` (WaitLanded) and its store asks again. Nothing is ever cut.
    /// Otherwise the GPU bytes only the caches have are written back and the caches give the page up: true, and the
    /// core opens it. `guest`: the address the store faulted at. `read`: a load did, so no store follows: nothing is told
    /// as stored.
    [[nodiscard]] virtual bool ForceOpen([[maybe_unused]] u64 page, [[maybe_unused]] std::span<const DAddr> devices,
                                         [[maybe_unused]] u64 guest, [[maybe_unused]] bool read,
                                         [[maybe_unused]] Landed& landed) {
        return true;
    }
    /// Sleeps until what `landed` stands for has landed or was refused. Any guest core, holding nothing.
    virtual void WaitLanded([[maybe_unused]] const Landed& landed) {}
    /// A core comes to a memory page that is shut (Common::PageGate): waits until no save is owed to it, then opens it to reads.
    /// False when emulation stops.
    virtual bool OpenShutPage([[maybe_unused]] u64 page) {
        return true;
    }
#ifdef NX2_COH_DIAG
    /// The page gate's planted cases (EDEN_NX2_GATE_TEST=1) on 2 MiB of memory of the test's own at `address`, its
    /// guest and GPU address, on the recording thread.
    virtual void GateSelfTest([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address,
                              [[maybe_unused]] bool control) {}
    /// ... a store that cuts a queued image download, which a later GPU write of the image makes void or not.
    virtual void GateSelfTestCut([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address,
                                 [[maybe_unused]] bool later_write) {}
    /// ... the order of events behind the black pipes in Orbitals: a mark, a partial write beside it, a store of the
    /// game on the marked bytes, the landing.
    virtual void GateSelfTestMarked([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address,
                                    [[maybe_unused]] bool control) {}
    /// ... the forced opening of a page a DMA download and of one a queued image download owes bytes to.
    virtual void GateSelfTestForced([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address,
                                    [[maybe_unused]] bool control) {}
    /// ... rescued copies under a forced opening. `mode` 0: the rule, 1: no forced opening, 2: one without the rule.
    virtual void GateSelfTestRescue([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address,
                                    [[maybe_unused]] u32 mode) {}
    /// Every diagnosis boot, once: a macro's write and its reduction (PrepChannel::MmeStore) on a page of the test's own,
    /// each as it is and once untold. The book must hear the first and its check must find the second.
    virtual void MmeStoreSelfTest([[maybe_unused]] Core::Memory::Memory& memory, [[maybe_unused]] u64 address) {}
#endif

    /// A guest CPU write to GPU-written memory, held back until now (InvalidateGPUCache, on the
    /// GPU thread): only those bytes changed.
    virtual void OnCachedWrite(DAddr addr, u64 size) {
        OnCacheInvalidation(addr, size);
    }

    /// Value of a release the GPU already processed whose write may still be in flight on the host.
    virtual std::optional<u32> PendingSemaphoreRelease(DAddr addr) {
        return std::nullopt;
    }

    /// Draw prep, back: a draw that is not made (conditional rendering) publishes its program
    /// set's write signature, from the shader infos of its programs when they are known
    /// (once per shader generation; nothing is bound or waited for).
    virtual void PublishPrepSignature([[maybe_unused]] bool is_indexed) {}

    virtual bool TryCacheInvalidation(DAddr addr, u64 size) {
        if (MustFlushRegion(addr, size, VideoCommon::CacheType::BufferCache)) return false;
        OnCacheInvalidation(addr, size);
        return true;
    }

    /// A read fault of a page inside an area a read fault just flushed (Memory::ReadInvalidateNCE):
    /// invalidates the page without a GPU-thread round trip, but only if, under the caches' locks,
    /// `fresh` (no GPU work published since that flush) holds and no cache has GPU-modified data
    /// there. False: nothing changed, take the ordered flush (GPU::ReadAndInvalidate).
    virtual bool TryReadInvalidation(DAddr addr, u64 size, const std::function<bool()>& fresh) {
        return false;
    }

    virtual bool OnCPUWrite(PAddr addr, u64 size) = 0;

    /// A guest CPU store or read fault on a page the GPU caches protect (hypervisor): gives the
    /// page to the CPU if that needs no wait (RasterizerVulkan::OpenForBook). False changes
    /// nothing. `cpu_read`: the fault is a read, not a store.
    virtual bool TryTransferGpuOwnership(DAddr addr, u64 size, const std::function<bool(u64&)>& cpu_chunks, u8* predicted, bool cpu_read) {
        return false;
    }
    virtual std::string DescribeGpuOwnership(DAddr addr, u64 size) {
        return {};
    }

    /// Early query read, on a vCPU thread holding no cache or page lock: a read fault's
    /// transfer of [addr, addr + size) was refused only for query results not written back.
    /// Waits for the report fences there the host GPU finishes soon, then says Pass, or says
    /// Ordered when only the ordered flush gives what the guest would see then.
    virtual QueryReadEarly EarlyQueryRead(DAddr addr, u64 size) {
        return QueryReadEarly::Ordered;
    }

    /// Read buffer wait, on a vCPU thread holding no cache or page lock: waits until the
    /// host GPU completed the work noted at `tick` (a transfer's Mark / Used refusal), asking for
    /// a submit if it is not submitted yet, up to a bound. True once completed.
    virtual bool WaitReadTick(u64 tick) {
        return false;
    }

    /// Read buffer wait, on the thread that records (an ordered read): the host GPU tick
    /// a buffer download of [addr, addr + size)'s pages would wait for now, 0 if none.
    virtual u64 PendingReadbackTick(DAddr addr, u64 size) {
        return 0;
    }

    /// Direct guest memory: makes the protections of the GPU work recorded so far take effect on
    /// every vCPU, before a fence the guest may see (it can run at record time) lets the guest
    /// write what that work still reads.
    virtual void AcknowledgeDirectLeases() {}

    /// Sync memory between guest and host.
    virtual void InvalidateGPUCache() = 0;

    /// Record threatened GPU-owned bytes before the old translation is lost.
    virtual void PreserveImages(const VideoCommon::Preserve::Change&) {}

    /// Unmap memory range
    virtual void UnmapMemory(DAddr addr, u64 size) = 0;

    /// Remap GPU memory range. This means underneath backing memory changed
    virtual void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) = 0;

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    /// and invalidated
    virtual void FlushAndInvalidateRegion(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// Notify the host renderer to wait for previous primitive and compute operations.
    virtual void WaitForIdle() = 0;

    /// Notify the host renderer to wait for reads and writes to render targets and flush caches.
    virtual void FragmentBarrier() = 0;

    /// Notify the host renderer to make available previous render target writes.
    virtual void TiledCacheBarrier() = 0;

    /// Notify the rasterizer to send all written commands to the host GPU.
    virtual void FlushCommands() = 0;

    /// Draw prep worker, the command list end of a park gated on the back: ends the command
    /// epoch FlushCommands would end without its submit. True when the submit is owed
    /// (PayCommandEpoch). Without epochs: FlushCommands.
    virtual bool EndCommandEpoch() {
        FlushCommands();
        return false;
    }

    /// Makes the submit EndCommandEpoch left owed, unless one came since (None).
    using EpochPay = VideoCore::EpochPay;

    /// Draw prep worker (the back, at idle): no submit owed, one due now (the GPU finished all
    /// submitted work, or the debt is 1 ms old), or one to wait for.
    using IdleDebt = VideoCore::IdleDebt;
    virtual IdleDebt IdleDebtState() {
        return IdleDebt::None;
    }
    virtual EpochPay PayCommandEpoch() {
        return EpochPay::None;
    }

    /// Ends and joins the thread that releases fences: the GPU object is about to go. The batch
    /// in work is finished, later fences are dropped. No thread that waits for one is left.
    virtual void StopFencing() {}

    /// Notify rasterizer that a frame is about to finish
    virtual void TickFrame() = 0;

    virtual bool AccelerateConditionalRendering() {
        return false;
    }

    /// Attempt to use a faster method to perform a surface copy
    [[nodiscard]] virtual bool AccelerateSurfaceCopy(
        const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
        const Tegra::Engines::Fermi2D::Config& copy_config) {
        return false;
    }

    [[nodiscard]] virtual Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() = 0;

    /// Direct guest memory: submits the work a guest CPU thread waits for if it asked
    /// (DirectMemory::ServiceSubmitRequest). The recording thread calls it between work items.
    virtual void ServiceSubmitRequest() {}

    virtual void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                          std::span<const u8> memory) = 0;

    /// Initialize disk cached resources for the game being emulated
    virtual void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                   const DiskResourceLoadCallback& callback) {}

    virtual void InitializeChannel(Tegra::Control::ChannelState& channel) {}

    virtual void BindChannel(Tegra::Control::ChannelState& channel) {}

    virtual void ReleaseChannel(s32 channel_id) {}

    /// Register the address as a Transform Feedback Object
    virtual void RegisterTransformFeedback(GPUVAddr tfb_object_addr) {}

    /// Returns true when the rasterizer has Draw Transform Feedback capabilities
    virtual bool HasDrawTransformFeedback() {
        return false;
    }
};
} // namespace VideoCore
