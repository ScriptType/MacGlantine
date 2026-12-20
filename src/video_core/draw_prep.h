// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "video_core/draw_prep_touched.h"
#include "video_core/nx2_env.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/rasterizer_interface.h"

namespace Core {
class System;
}

namespace Shader {
struct Info;
}

namespace Tegra {
class MemoryManager;
namespace Control {
struct ChannelState;
}
namespace Engines {
class Fermi2D;
class KeplerCompute;
class Maxwell3D;
class MaxwellDMA;
namespace Upload {
struct Registers;
}
} // namespace Engines
} // namespace Tegra

// Draw prep (split v2), EDEN_NX2_PREP=verify|worker (unset, empty or
// unrecognized: worker; Vulkan renderer only).
// The front (GPU thread) keeps the DMA pusher, the puller, the macros and the real engines;
// their rasterizer is a PrepChannel, which turns every rasterizer call and every guest memory
// side effect of the engines (constant buffer data, inline uploads, DMA copies, 2D blits,
// releases) into an ordered packet: the engine state that changed since the last packet
// (register delta, dirty flags, draw manager state, constant buffer bind tuples, compute launch)
// and the call. The back applies a packet to its own mirror engines without CallMethod or
// ProcessDirtyRegisters, then makes the call on the real rasterizer, whose caches read the
// mirrors (ChannelState::BackMaxwell3D, the state tracker's flags). The front writes no guest
// memory: the back does, in order. Constant buffer data and binds ride with the next packet
// (a front read that may see them sends them first). Calls that return something are
// synchronous (BackCall).
// Verify runs each packet on the front as soon as it is sent (inline) and compares the mirrors
// with the front engines after each packet and the back's guest memory writes with what the
// packet predicted (counted and logged, never repaired; the first failure latches
// prep_verify_failed). Worker: a back thread (GpuSplit) runs the packets; the front's guest
// memory reads drain only to the queued writers over them (matched by device address), overlay
// the queued stores (forwarding) and wait for pending direct GPU writes through a submit
// request; calls whose result doesn't depend on the queued packets run on the back between two
// packets (GpuSplit::Urgent).
namespace VideoCommon {


/// A front read of guest memory, checked against the queued writers (the ledger).
enum class PrepRead : u8 { Gpfifo, Sem, Mme, Qmd, Cbuf, Mem, Count };

/// Verify: a guest memory write the back makes while it applies a packet (the draw-prep census
/// hooks). Checked against the packet's predicted writes.
enum class PrepWrite : u8 { Storage, Image, Inline, Query, Dma, Count }; ///< Image: texel buffers

inline bool g_prep_check_writes = false;
void PrepBackWriteSlow(PrepWrite kind, GPUVAddr addr, u64 size);
inline void PrepBackWrite(PrepWrite kind, GPUVAddr addr, u64 size) {
    if (g_prep_check_writes) [[unlikely]] {
        PrepBackWriteSlow(kind, addr, size);
    }
}

/// Whether the back publishes write signatures (draw prep on; set when a channel starts it).
inline std::atomic<bool> g_prep_publish{false};

/// A shader cache entry as the signatures made from its program see it: `removed` is set
/// (release) when the entry is marked for removal (its guest code was written or unmapped).
struct ProgramToken {
    std::atomic<bool> removed{false};
    DAddr addr{}; ///< The entry's device range [addr, addr + size)
    u32 size{};
    u64 registered_seq{}; ///< PrepProgramRegistered's count when the entry was made
};
/// A program a signature was made from, at the GPU address the back's lookup of it used.
struct PrepProgramDep {
    std::shared_ptr<const ProgramToken> token;
    GPUVAddr gpu{};
    bool operator==(const PrepProgramDep&) const = default;
};
using PrepProgramDeps = boost::container::small_vector<PrepProgramDep, 6>;
/// Shader cache: the count a new entry's token gets (one clock for every thread).
u64 PrepProgramRegistered();
/// Shader cache: `count` entries were marked for removal (their tokens are set).
void PrepProgramsMarked(size_t count);

/// Back: the guest memory a draw or dispatch with these programs may write, from their shader
/// infos (written storage buffers by constant buffer slot; a wildcard for writes that are not
/// in a storage buffer), the stages its pipeline sets (configured) and the stages whose storage
/// bindings the draw replaces, set or emptied (the others keep theirs). Keyed by the programs'
/// addresses, as the front computes them. `deps`: the programs the infos are of, as the back
/// looked them up, the address space's mapping generation read before that lookup.
/// `stable_infos`: `infos` are a graphics pipeline's (never freed or changed while the session
/// lasts: the same pointer, the same infos).
void PrepPublishGraphics(const Tegra::Engines::Maxwell3D& maxwell3d,
                         std::span<const Shader::Info> infos, bool wildcard,
                         u8 configured_stages, u8 replaced_stages, const PrepProgramDeps& deps,
                         u64 mapping_gen, bool stable_infos = false);
/// Back thread, before reclaiming a retired compute pipeline's Info address.
void PrepForgetCompute(const Shader::Info& info);
void PrepPublishCompute(const Tegra::Engines::KeplerCompute& kepler_compute,
                        const Tegra::MemoryManager& memory, const Shader::Info& info,
                        const PrepProgramDeps& deps, u64 mapping_gen);
/// Back: whether the program set `maxwell3d` draws with has a signature whose programs are still
/// the ones it was made from.
bool PrepGraphicsPublished(const Tegra::Engines::Maxwell3D& maxwell3d);
/// Why the back has no signature for a program set (the front counts its unknown draws by it).
enum class PrepSigMiss : u8 { Other, Dropped, NoPipeline, Stale };
/// Back: the program set `maxwell3d` draws with got no signature for this reason.
void PrepGraphicsMissed(const Tegra::Engines::Maxwell3D& maxwell3d, PrepSigMiss why);
/// Shader cache: programs were removed (their tokens were set when they were marked).
void PrepShadersRemoved();
/// The emulation session ended (after GpuSplit::Stop, whose ring positions the queued writers
/// refer to): the ledger, the query pages and the write signatures start over.
void PrepSessionReset();

/// EDEN_NX2_GPU_CENSUS (step 7a), front: the ring end of the oldest queued max reduction (op 2,
/// the back has not run its packet) to `device` with a payload of at least `value`, which meets
/// a GEQ acquire of `value` whatever the old word; 0 when none (of the last 64 sent).
u64 PrepCensusQueuedMaxRelease(DAddr device, u32 value);

/// Front: the value the queued fenced reductions leave in `device` by the front's value chain
/// (nullopt: none known).
std::optional<u32> PrepChainValue(DAddr device);
/// Acquire forwarding: a prediction failed its check or went unchecked this session.
bool PrepForwardKilled();
/// Acquire forwarding, front: a forward on the word at `device` acted on the gate at ring
/// position `gate` (its reads until the back passed it are counted; a write over the word queued
/// before the reductions it passed wrote is a kill).
void PrepForwardActed(DAddr device, u64 gate);

/// The signed minimum and maximum of a QMD release with the signed reduction format (its ops 1
/// and 2).
inline constexpr u32 ReduceSignedMin = 9;
inline constexpr u32 ReduceSignedMax = 10;

/// A semaphore reduction's new value (SET_REPORT_SEMAPHORE's op in bits 11:9, a QMD release's in
/// bits 22:20; 0 the add): what the back and the non-prep fallback both write.
inline u32 Reduce(u32 op, u32 old_value, u32 payload) {
    switch (op) {
    case ReduceSignedMin:
        return static_cast<u32>((std::min)(static_cast<s32>(old_value), static_cast<s32>(payload)));
    case ReduceSignedMax:
        return static_cast<u32>((std::max)(static_cast<s32>(old_value), static_cast<s32>(payload)));
    case 0:
        return old_value + payload;
    case 1:
        return (std::min)(old_value, payload);
    case 2:
        return (std::max)(old_value, payload);
    case 3:
        return old_value >= payload ? 0 : old_value + 1;
    case 4:
        return old_value == 0 || old_value > payload ? payload : old_value - 1;
    case 5:
        return old_value & payload;
    case 6:
        return old_value | payload;
    default:
        return old_value ^ payload;
    }
}

class PrepChannel;
/// Worker: the PrepChannel of the command list the front (GPU thread) runs. The memory manager
/// asks it instead of the rasterizer, which belongs to the back.
inline thread_local PrepChannel* t_prep_front = nullptr;

/// The front's guest memory query that is running (flush query counters and logs).
enum class PrepCaller : u8 {
    Other,
    NativeParams, ///< DmaPusher::TryNativeGpuCommandParameters
    MacroParams,  ///< Macro parameters continued in an entry of their own
    StreamParams, ///< Parameters read word by word (synchronize_parameters)
    Entry,        ///< Command list entries on GPU-written pages
    Mme,          ///< MME DMA reads
    Qmd,          ///< QMDs
    Sem,          ///< Semaphore words
    Cond,         ///< Render condition reads
    Count,
};
inline thread_local PrepCaller t_prep_caller = PrepCaller::Other;

/// Sets t_prep_caller for its scope.
class PrepCallerScope {
public:
    explicit PrepCallerScope(PrepCaller caller) : previous{t_prep_caller} {
        t_prep_caller = caller;
    }
    ~PrepCallerScope() {
        t_prep_caller = previous;
    }
    PrepCallerScope(const PrepCallerScope&) = delete;
    PrepCallerScope& operator=(const PrepCallerScope&) = delete;

private:
    PrepCaller previous;
};

class PrepChannel final : public VideoCore::RasterizerInterface {
public:
    /// Draw prep is on (Vulkan renderer only).
    static bool Wanted();

    PrepChannel(Tegra::Control::ChannelState& channel, VideoCore::RasterizerInterface& real);
    ~PrepChannel() override;

    PrepChannel* AsPrep() override {
        return this;
    }

    /// The back's mirror engines.
    Tegra::Engines::Maxwell3D& Back3D() {
        return *back3d;
    }
    Tegra::Engines::KeplerCompute& BackCompute() {
        return *back_compute;
    }

    // The engines' ordered side effects (front).
    /// A constant buffer store: carried by the next packet (contiguous ones merged), its bytes
    /// kept once, in the ledger.
    void CbData(GPUVAddr address, const u32* words, size_t bytes);
    /// render_enable written: the back evaluates this condition (Maxwell3D::RenderCondition,
    /// the mode as its u32) at the packet's place in the order.
    void RenderEnable(u32 mode, GPUVAddr address);
    void DmaLaunch(const Tegra::Engines::MaxwellDMA& dma);
    void Blit(const Tegra::Engines::Fermi2D& fermi);
    void UploadBlockLinear(const Tegra::Engines::Upload::Registers& regs,
                           std::span<const u8> data);
    /// A front read of guest memory: checked against the writers still queued (drained to the
    /// overlapping one with a back thread; counted inline). With a back thread, queued stores
    /// over it are drained to too, unless `forward`: then true means the caller overlays them
    /// on what it read (Overlay). `parks`: a semaphore reader that parks on a mismatch and is
    /// woken by the write (Puller's Ampere acquire and its resume): fence-path reductions over
    /// the word are not drained to (PassedEnd). Readers that go on after one read, or spin,
    /// drain to them. `native_dims` (a launch descriptor read, front trim bit 4): the
    /// caller takes the grid words (bytes 0x30-0x3c) natively when told so; set true when queued
    /// native dimensions copies into them were not drained to (their words are not read then).
    /// The newest copy's outcome is kept for the dispatch from them (DispatchCompute: indirect
    /// for a GPU copy, direct with the dimensions its inline fallback wrote, none if it failed);
    /// the next launch descriptor read drops it.
    bool FrontRead(PrepRead kind, GPUVAddr addr, u64 size, bool forward = false,
                   bool parks = false, bool* native_dims = nullptr);
    /// EDEN_NX2_FRONT_TRIMS_CHECK: the launch descriptor at `addr` that FrontRead's `native_dims`
    /// read gave as `descriptor`, read again drained and compared (front_trim_qmd_check, ...).
    void CheckNativeDims(GPUVAddr addr, std::span<const u32, 64> descriptor);
    /// The last parking read's newest fence-path reduction it did not drain to: the end of its
    /// packet in the ring (GpuSplit::Consumed), else 0.
    u64 PassedEnd() const {
        return passed_end;
    }
    /// The queued stores and releases over [addr, addr + size), copied over `out` (read there).
    void Overlay(GPUVAddr addr, void* out, u64 size);
    /// EDEN_NX2_DRAWPREP_STATS (sem_park_already_known): whether a live ledger record over the
    /// u32 at `addr` (a queued store's or release's value) or a queued max reduction there meets
    /// an acquire of `value` (`operation`: Tegra::Nx2SemaphoreWaiters' values).
    bool StatsKnownMeets(GPUVAddr addr, u32 value, u32 operation);
    /// FrontRead with forwarding, a buffer cache flush where the GPU wrote, and the read.
    void FrontReadFlushed(PrepRead kind, GPUVAddr addr, void* out, u64 size);
    /// A read-modify-write semaphore release (reduction `op`, as SET_REPORT_SEMAPHORE's), made
    /// by the back at its place in the order: into direct memory as a payload computed then,
    /// else at its fence. Either way the semaphore waiters are told the new value.
    void Reduction(GPUVAddr address, u32 payload, u32 op);
    /// A dispatch the back's shader compilation rejected since the last call (worker: the
    /// exception stays on the back).
    bool TakeComputeRejection() {
        return compute_rejected.exchange(false, std::memory_order_relaxed);
    }
    /// The guest memory the next SignalFence's function writes when it runs.
    void SetFenceFootprint(GPUVAddr addr, u64 size);
    /// ReleaseFences for an acquire that re-checks its word (worker: a packet, not waited for).
    void ReleaseFencesAsync();
    /// A command list of this channel starts or resumes (DmaPusher::DispatchCalls, and each
    /// queued list's first entry in Step): other channels' packets and guest CPU writes may have
    /// come since its last packet, so every uniform slot is tagged (UboTags).
    void BeginCommandList();
    /// Sends the constant buffer stores and binds no packet carried yet (the end of a command
    /// list: the rasterizer may switch channels next).
    void SendPending();

    // RasterizerInterface: the front side.
    void Draw(bool is_indexed, u32 instance_count) override;
    void DrawIndirect() override;
    void DrawTexture() override;
    void Clear(u32 layer_count) override;
    void DispatchCompute() override;
    bool CanUseNativeDrawIndirect(u32 draw_count) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeIndirectParameters(
        GPUVAddr source, u32 byte_size) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeArrayDraw(
        GPUVAddr source, u32 instances, u32 base_instance) override;
    bool ReadNativeIndirectParameters(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
        std::span<u32> output) override;
    bool TryReadNativeIndirectParameters(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
        std::span<u32> output) override;
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNativeIndirectDimensions(
        GPUVAddr source) override;
    bool ReadNativeIndirectDimensions(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
        std::span<u32, 3> output) override;
    bool CopyNativeIndirectDimensions(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, GPUVAddr destination,
        bool* direct_guest = nullptr) override;
    bool IsNullNativeToken(
        const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot) override;
    void ResetCounter(VideoCommon::QueryType type) override;
    void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
               VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) override;
    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size) override;
    void DisableGraphicsUniformBuffer(size_t stage, u32 index) override;
    std::optional<u32> SignalFence(std::function<void()>&& func) override;
    std::optional<u32> SyncOperation(std::function<void()>&& func) override;
    void SignalSyncPoint(u32 value) override;
    void SignalReference() override;
    void ReleaseFences(bool force = true) override;
    VideoCore::QueryReadWait WaitQueryWrites(Tegra::MemoryManager& memory, GPUVAddr addr,
                                             u64 size) override;
    /// Maxwell3D::WaitQueryWritesFenced: the wait, and with an unfenced report the fence and a
    /// second wait, in one call on the back.
    VideoCore::QueryReadWait WaitQueryWritesFenced(Tegra::MemoryManager& memory, GPUVAddr addr,
                                                   u64 size);
    void FlushAll() override;
    void FlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    bool MustFlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) override;
    u32 GuestProfCacheOwner(DAddr addr, u64 size) override;
    void InvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    void InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) override;
    void OnCacheInvalidation(PAddr addr, u64 size) override;
    void OnCachedWrite(DAddr addr, u64 size) override;
    std::optional<u32> PendingSemaphoreRelease(DAddr addr) override;
    bool TryCacheInvalidation(DAddr addr, u64 size) override;
    bool TryReadInvalidation(DAddr addr, u64 size, const std::function<bool()>& fresh) override;
    bool OnCPUWrite(PAddr addr, u64 size) override;
    bool TryTransferGpuOwnership(DAddr addr, u64 size, const std::function<bool(u64&)>& cpu_chunks,
                                 u8* predicted, bool cpu_read) override;
    std::string DescribeGpuOwnership(DAddr addr, u64 size) override;
    void ApplyDeferredCpuWrites() override;
    void AcknowledgeDirectLeases() override;
    void InvalidateGPUCache() override;
    void UnmapMemory(DAddr addr, u64 size) override;
    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override;
    void FlushAndInvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    void WaitForIdle() override;
    void FragmentBarrier() override;
    void TiledCacheBarrier() override;
    void FlushCommands() override;
    void TickFrame() override;
    bool AccelerateConditionalRendering() override;
    bool AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                               const Tegra::Engines::Fermi2D::Surface& dst,
                               const Tegra::Engines::Fermi2D::Config& copy_config) override;
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override;
    void ServiceSubmitRequest() override;
    void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                  std::span<const u8> memory) override;
    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback) override;
    void InitializeChannel(Tegra::Control::ChannelState& channel) override;
    void BindChannel(Tegra::Control::ChannelState& channel) override;
    void ReleaseChannel(s32 channel_id) override;
    void RegisterTransformFeedback(GPUVAddr tfb_object_addr) override;
    bool HasDrawTransformFeedback() override;

    /// What a packet may write (the ledger), and its header in the ring.
    struct Footprint;
    struct Head;

private:
    enum class Kind : u8 { Draw, DrawIndirect, DrawTexture, Clear, Dispatch, Sync, Other };

    template <typename Func>
    u64 Emit(Kind kind, const Func& func, std::span<const u8> data, const Footprint* footprint);
    /// A call whose result the front needs: sent, then waited for.
    /// `site`: the perf counter of its type (Nx2Perf::Counter; ~0: PrepBackcallOther).
    /// `footprint`: guest memory the call writes (a ledger record, as for a packet).
    template <typename Func>
    void BackCall(const Func& func, bool native = false, u32 site = ~0U,
                  const Footprint* footprint = nullptr);
    /// Worker: run on the back between two packets, ahead of the queued ones (their writers to
    /// what it looks at were drained to); inline a BackCall. `site`: its type's perf counter.
    template <typename Func>
    void UrgentCall(const Func& func, bool native, u32 site);
    /// Worker, buffer cache only: whether a flush query must ask the back (memory the buffer
    /// cache never got GPU writes into has nothing to flush).
    bool BufferQueryNeeded(DAddr addr, u64 size, VideoCommon::CacheType which);
    /// Whether the back's buffer cache flush query would find nothing to flush there (worker:
    /// after FrontRead over the range; false when unsure).
    bool FrontClean(DAddr addr, u64 size);
    /// Where FrontClean is unsure: the back's answer read on the front (its buffer cache's
    /// GPU-modified ranges under their lock, the pending direct writes over the bytes), or
    /// nullopt when only the back can answer. `trace` (if set) gets why, as Trace* bits.
    std::optional<bool> FrontDirty(DAddr addr, u64 size, u32* trace);
    /// A buffer cache flush query, worker: on the front where it can, else an urgent call.
    bool WorkerMustFlush(DAddr addr, u64 size);
    /// Worker: whether queued inline stores the last forwarded read overlays (no packet since)
    /// cover [addr, addr + size): the reader takes those bytes from them, and once they ran the
    /// buffer cache has nothing to flush there (its GPU-modified ranges there may be stale now).
    bool ForwardedStoresCover(DAddr addr, u64 size);
    /// The urgent buffer cache flush (FlushRegion), the first ones and samples logged with their
    /// caller and the back's time to reach and run it.
    void UrgentFlush(DAddr addr, u64 size);
    /// Logs a flush call the back must order (first ones and samples).
    void LogOrderedFlush(const char* what, DAddr addr, u64 size, VideoCommon::CacheType which);
    /// Whether a query was ever sent for a page of the range (worker; inline: true).
    bool QueryPagesSent(Tegra::MemoryManager& memory, GPUVAddr addr, u64 size) const;

    /// Native indirect (S3): the preflight's checks on the front (the back's footprint of the
    /// program set; only accepts are answered); a capture as a packet filling a token; a
    /// token's read (on the front once the GPU finished it).
    bool FrontNativeAccepts(const VideoCore::NativeIndirectProof& footprint, u32 draw_count,
                            bool native);
    /// `table`: the descriptor is a table entry (its binding's reach differs:
    /// EDEN_NX2_TABLE_PTR_REACH_MIB).
    bool FrontStorageSafe(GPUVAddr descriptor, bool native,
                          std::span<const std::pair<DAddr, u64>> target, bool table = false);
    bool FrontAliases(GPUVAddr address, u64 size, std::span<const std::pair<DAddr, u64>> target);
    /// `array`: a native array draw's instances and base instance (CaptureNativeArrayDraw).
    std::shared_ptr<VideoCore::NativeIndirectBuffer> CaptureNative(
        GPUVAddr source, u32 byte_size, bool dimensions,
        std::optional<std::array<u32, 2>> array = std::nullopt);
    bool ReadNative(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                    std::span<u32> output, bool wait, bool dimensions);

    void CaptureSync(Kind kind);
    void ApplySync(u32 flags, const u32* words);
    void Verify(Kind kind, u64 seq);
    void PredictGraphics(Footprint& footprint);
    void PredictCompute(Footprint& footprint);
    std::optional<std::pair<GPUVAddr, GPUVAddr>> PredictPointer(GPUVAddr pointer,
                                                                u32 written_size);
    std::optional<std::pair<GPUVAddr, GPUVAddr>> PredictStorage(GPUVAddr cbuf_address,
                                                                u32 cbuf_offset,
                                                                u32 indirect_offset,
                                                                u32 written_size);
    /// Whether a read overlaps the constant buffer stores the next packet carries.
    bool PendingOverlaps(GPUVAddr addr, u64 size) const;
    /// Sends those stores (and binds) in a packet of their own.
    void FlushPending();
    u64 ReadFront64(GPUVAddr address);
    /// Waits until completion `ticket` (a fence callback's write over a front read) is reached.
    void WaitCompletion(u64 ticket);
    /// Worker, one of 4096 flush queries the front answered clean with nothing queued over the
    /// range: the back's answer instead (an under-answer is counted and latched as a failure).
    bool OracleMustFlush(DAddr addr, u64 size);
    void StartQueue();

    /// Runs a packet on the back (its closure type known: no call through a pointer).
    template <typename Func>
    static void Thunk(const u64* payload);
    /// The packet's state and stores, before its call; returns where its closure and data are.
    const u64* ApplyPacket(const Head& head, const u64* payload, std::span<const u8>& data);
    void FinishPacket(const Head& head, u64 start);

    Tegra::Control::ChannelState& channel;
    VideoCore::RasterizerInterface& real;
    Core::System& system;
    Tegra::MemoryManager& memory_manager;
    Tegra::Engines::Maxwell3D& front3d;
    Tegra::Engines::KeplerCompute& front_compute;
    std::unique_ptr<Tegra::Engines::Maxwell3D> back3d;
    std::unique_ptr<Tegra::Engines::KeplerCompute> back_compute;
    std::unique_ptr<Tegra::Engines::MaxwellDMA> back_dma;
    std::unique_ptr<Tegra::Engines::Fermi2D> back_2d;
    PrepTouched<0xE00> touched3d;
    PrepTouched<0xCF8> touched_compute;

    // Front: what the mirrors were last sent.
    struct Sent;
    std::unique_ptr<Sent> sent;
    std::vector<u32> staging;
    u32 staging_flags{};
    std::optional<std::pair<GPUVAddr, u64>> fence_footprint;
    /// What queues the next packet's ledger records (draw_prep.cpp Origin; 0: by its kind).
    u8 next_origin{};
    /// The completion ticket of the next packet's records (a write its fence callback makes).
    u64 next_ticket{};
    /// The last FrontRead whose caller overlays queued stores, until the next packet (`seq`):
    /// its device range (reads over one).
    struct ForwardedRead {
        u64 seq;
        DAddr begin;
        DAddr end;
    };
    std::optional<ForwardedRead> forwarded_read;
    std::atomic<bool> compute_rejected{};
    u64 passed_end{};
    /// A worker's native dimensions copy outcome (draw_prep.cpp).
    struct DimsCopy;
    /// The copies' outcomes by their packet's sequence number (a miss: FrontRead drains).
    std::array<std::pair<u64, std::shared_ptr<DimsCopy>>, 64> dims_copies{};
    /// The last launch descriptor read's native grid (FrontRead `native_dims`): the newest copy
    /// into its grid words and their GPU address, until the dispatch from there takes it.
    std::shared_ptr<DimsCopy> qmd_dims;
    GPUVAddr qmd_dims_grid{};
    /// The session (draw_prep.cpp shader_generation) the two above are of: a new one drops them
    /// (ResetDims; PrepSessionReset can't reach the channels).
    u64 dims_generation{};
    void ResetDims();
};

} // namespace VideoCommon
