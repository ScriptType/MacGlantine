// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "core/core.h"
#include <algorithm>
#include <cstdlib>
#include <array>
#include <concepts>
#include <atomic>
#include <bit>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/container/unordered_map.h"
#include <boost/container/static_vector.hpp>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/spin_recursive_mutex.h"
#include "common/div_ceil.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include "common/range_sets.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/buffer_cache/buffer_base.h"
#include "video_core/buffer_cache/virtual_range_cache.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/nx2.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/nx2_lc_census.h"
#include "video_core/nx2_page_census.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

using BufferId = Common::SlotId;

using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

#ifdef __APPLE__
constexpr u32 NUM_VERTEX_BUFFERS = 16;
#else
constexpr u32 NUM_VERTEX_BUFFERS = 32;
#endif
constexpr u32 NUM_TRANSFORM_FEEDBACK_BUFFERS = 4;
constexpr u32 NUM_GRAPHICS_UNIFORM_BUFFERS = 18;
constexpr u32 NUM_COMPUTE_UNIFORM_BUFFERS = 8;
constexpr u32 NUM_STORAGE_BUFFERS = Shader::Info::MAX_SSBOS;
constexpr u32 NUM_COMPUTE_STORAGE_BUFFERS = Shader::Info::MAX_SSBOS;
constexpr u32 NUM_TEXTURE_BUFFERS = 32;
constexpr u32 NUM_STAGES = 5;

/// Uploads into idle host-mapped coherent cache buffers are CPU writes, no ring copy. Read-only
/// bindings the GPU still uses get a guest snapshot in the upload ring instead of a GPU copy into
/// the cached buffer.

/// Largest binding bound as a ring snapshot; vertex buffer sizes come from guest limits and can be
/// far larger than what a draw reads.
constexpr u32 UMA_SHADOW_MAX_BYTES = 64_KiB;

static_assert(NUM_GRAPHICS_UNIFORM_BUFFERS <= 32, "fast bitmask must fit u32");
static_assert(NUM_COMPUTE_STORAGE_BUFFERS <= 64 && NUM_STORAGE_BUFFERS <= 64,
              "storage buffer bitmasks must fit u64");

using UniformBufferSizes = std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>;
using ComputeUniformBufferSizes = std::array<u32, NUM_COMPUTE_UNIFORM_BUFFERS>;

enum class ObtainBufferSynchronize : u32 {
    NoSynchronize = 0,
    FullSynchronize = 1,
    SynchronizeNoDirty = 2,
};

enum class ObtainBufferOperation : u32 {
    DoNothing = 0,
    MarkAsWritten = 1,
    DiscardWrite = 2,
    MarkQuery = 3,
};

static constexpr BufferId NULL_BUFFER_ID{0};
static constexpr u32 DEFAULT_SKIP_CACHE_SIZE = static_cast<u32>(4_KiB);

struct Binding {
    DAddr device_addr{};
    GPUVAddr gpu_addr{};
    u32 size{};
    BufferId buffer_id;
    u32 segment_first{};
    u32 segment_count{};
    /// Storage bindings: the bytes from device_addr the shader can write (0: all of size).
    u32 written_size{};
    /// Storage bindings: bound as a slice of a direct window (direct storage buffers), no buffer.
    bool direct{};
    /// Storage bindings (D3.3 S5): written over CPU-hot direct pages: a cache copy synced without
    /// demote, its written bytes copied back into guest memory after the draw/dispatch.
    bool writeback{};
    /// Storage bindings: a bare native pointer, its size a guess (to the end of the mapping).
    bool native{};
    /// Storage bindings: made from a pointer word a pending direct GPU write may still change
    /// (deferred pointer, D2 stage 1): it must bind direct, else it is made again after the wait.
    bool deferred{};
    /// Storage bindings: Shader::ReadBoundClass of the shader's reach (SDR gate counters; 7,
    /// Other, when not known).
    u8 read_class{7};
    /// Storage bindings: where size came from (SizeSource; cs_written_* stats).
    u8 size_source{};
};

/// Binding::size_source: the descriptor's size word, the shader's constant-offset reach, the
/// 8 MiB guess (no size word) or a native pointer's guess (to its mapping's end, up to 64 MiB).
enum class SizeSource : u8 { Exact, Shader, Guess8M, Guess64M };

struct MultiRangeSegment {
    BufferId buffer_id;
    DAddr device_addr{};
    u32 size{};
};

struct TextureBufferBinding : Binding {
    PixelFormat format;
};

/// NVN puts each graphics stage's storage buffer descriptors in bank 0 from 0x110 + stage * 0x100,
/// 16 bytes each: an address and a size. Whether a read-only, direct (no table) binding's pointer
/// is in such a slot the constant buffer holds whole.
[[nodiscard]] constexpr bool IsNvnStorageSlot(size_t stage, u32 cbuf_index, u32 cbuf_offset,
                                              bool indirect, bool is_written, bool cbuf_enabled,
                                              u32 cbuf_size) {
    const u32 slots = 0x110 + static_cast<u32>(stage) * 0x100;
    return !indirect && !is_written && cbuf_index == 0 && cbuf_offset >= slots &&
           cbuf_offset < slots + 0x100 && (cbuf_offset - slots) % 0x10 == 0 && cbuf_enabled &&
           u64{cbuf_size} >= u64{cbuf_offset} + 16;
}

/// Whether the size word of an NVN storage slot extends a native binding past `bare` bytes: a
/// 32-bit size inside the pointer's mapping run (`layout_size`).
[[nodiscard]] constexpr bool NvnDeclaredSizeExtends(u64 declared, u64 bare, u64 layout_size) {
    return (declared >> 32) == 0 && declared > bare && declared <= layout_size;
}

/// Who binds a storage buffer, for the Nx2Diag details: graphics stages 0 to 4, compute 5. The
/// alias check is no binding and is not counted (AliasCheck).
struct StorageBindingSite {
    static constexpr u32 Compute = 5;
    static constexpr u32 AliasCheck = ~0U;
    u64 shader_hash{};
    u32 stage{AliasCheck};
    u32 index{};
    /// Bytes the shader reaches at constant offsets (StorageBufferDescriptor::static_size).
    u32 static_size{};
    /// The pipeline's bits of bindings already reported too small (bit = index), or null.
    std::atomic<u64>* small_reported{};
    /// Bytes past the pointer the shader writes (StorageBufferDescriptor::written_size).
    u32 written_size{};
    /// Bytes past the pointer the shader reads or writes at most
    /// (StorageBufferDescriptor::access_size, 0: unknown).
    u32 access_size{};
    /// The shader takes its offsets from a host base (Shader::Info::storage_bases_first): a
    /// pointer word with a pending direct GPU write is read as it is, not waited for.
    bool defer{};
    /// Shader::ReadBoundClass of the binding's reach (Binding::read_class).
    u8 read_class{7};
    /// The pointer is an entry of a table the constant buffer points to (an indirect offset):
    /// read-only native ones reach EDEN_NX2_TABLE_PTR_REACH_MIB (Nx2TablePtr::reach).
    bool table_pointer{};
    /// The pointer is in one of the stage's NVN storage descriptor slots (bank 0, 0x110 + stage
    /// * 0x100, 16 bytes each: an address and a size): a read-only native binding reaches the
    /// size the slot declares when that is more than the bare pointer's range.
    bool sized{};
};

/// A storage binding made from a pointer word a pending direct GPU write may still change: what
/// it was made from, to make it again (after waiting) and to check it once the GPU has run.
struct DeferredPointer {
    GPUVAddr ssbo_addr{}; ///< The pointer word's GPU address
    DAddr slot{};         ///< Its device address
    u64 pointer{};        ///< Its value then
    u64 next_word{};      ///< The word after it (the NVN size, unless native)
    u32 cbuf_index{};
    bool is_written{};
    bool native{};
    StorageBindingSite site{};
};

/// EDEN_NX2_SSBO_BIND_MEMO: a storage slot's last decoded binding (StorageBufferBinding), valid
/// for the same words and site fields under the same memory manager and GPU mapping generation.
struct SsboDecodeMemo {
    u64 gpu_generation{}; ///< 0: empty (the GMMU's MemoryManager::MappingGeneration starts at 1)
    size_t gpu_id{};
    GPUVAddr pointer{};
    u64 size_word{}; ///< 0 for a native pointer outside an NVN slot (not read)
    u32 access_size{};
    u32 written_size{};
    u32 logical_size{}; ///< The small binding report's logical size and bound size
    u32 report_size{};
    u8 read_class{};
    u8 diag{}; ///< Nx2Diag notes the decode made (SsboDecodeDiag bits), made again on reuse
    bool native{};
    bool is_written{};
    bool table_pointer{};
    bool sized{};
    Binding binding{};
};

/// EDEN_NX2_SSBO_BIND_MEMO: a storage slot's last resolve that went direct (TryDirectStorage),
/// valid for the same binding range and write flag while the generations it saw are unchanged.
struct SsboDirectMemo {
    bool valid{};
    bool is_written{};
    DAddr device_addr{};
    GPUVAddr gpu_addr{};
    u32 size{};
    u32 written_size{};
    size_t gpu_id{};
    u64 gpu_generation{};
    u64 device_generation{};
    u64 direct_generation{};
};

/// EDEN_NX2_SSBO_BIND_MEMO: a storage slot whose direct decision memo had no hit in MISSES of
/// its own misses in a row keeps no memo (decode, decision) for its next RESOLVES << level
/// resolves (verify: counted only); each backoff without a hit since the previous one doubles
/// it (level, up to MAX_LEVEL: 1024), a hit starts again at RESOLVES. Only the slot's own misses
/// count (BufferCache::TryDirectStorageMemo): not token changes. A slot index is shared by every
/// shader that binds it and keeps one memo, so a run of draws with a different buffer there each
/// (per-object bindings) misses in a row even when the next phase hits: 8 misses / 256 resolves
/// backed such slots off through their hit phases. 64 without a hit is rare for those, and a
/// hit after the short first backoff ends the doubling.
struct SsboMemoBackoff {
    static constexpr u8 MISSES = 64;
    static constexpr u16 RESOLVES = 64;
    static constexpr u8 MAX_LEVEL = 4;
    u16 skip{};  ///< Resolves left in backoff
    u8 misses{}; ///< The slot's own misses since its last hit
    u8 level{};  ///< Backoffs since its last hit (the next one is RESOLVES << level)
};

/// EDEN_NX2_SSBO_BIND_MEMO=verify: every field of two storage bindings equal.
[[nodiscard]] inline bool SameStorageBinding(const Binding& a, const Binding& b) noexcept {
    return a.device_addr == b.device_addr && a.gpu_addr == b.gpu_addr && a.size == b.size &&
           a.buffer_id == b.buffer_id && a.segment_first == b.segment_first &&
           a.segment_count == b.segment_count && a.written_size == b.written_size &&
           a.direct == b.direct && a.writeback == b.writeback && a.native == b.native &&
           a.deferred == b.deferred && a.read_class == b.read_class;
}

static constexpr Binding NULL_BINDING{
    .device_addr = 0,
    .size = 0,
    .buffer_id = NULL_BUFFER_ID,
};

template <typename Buffer>
struct HostBindings {
    boost::container::static_vector<Buffer*, NUM_VERTEX_BUFFERS> buffers;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> offsets;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> sizes;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> strides;
    u32 min_index{NUM_VERTEX_BUFFERS};
    u32 max_index{0};
};

class BufferCacheChannelInfo : public ChannelInfo {
public:
    BufferCacheChannelInfo() = delete;
    BufferCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept : ChannelInfo(state) {}
    BufferCacheChannelInfo(const BufferCacheChannelInfo& state) = delete;
    BufferCacheChannelInfo& operator=(const BufferCacheChannelInfo&) = delete;

    Binding index_buffer;
    std::array<Binding, NUM_VERTEX_BUFFERS> vertex_buffers;
    std::array<std::array<Binding, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES> uniform_buffers;
    std::array<std::array<Binding, NUM_STORAGE_BUFFERS>, NUM_STAGES> storage_buffers;
    std::array<std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS>, NUM_STAGES> texture_buffers;
    std::array<Binding, NUM_TRANSFORM_FEEDBACK_BUFFERS> transform_feedback_buffers;
    Binding count_buffer_binding;
    Binding indirect_buffer_binding;

    std::array<Binding, NUM_COMPUTE_UNIFORM_BUFFERS> compute_uniform_buffers;
    std::array<Binding, NUM_COMPUTE_STORAGE_BUFFERS> compute_storage_buffers;
    std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS> compute_texture_buffers;

    std::array<u32, NUM_STAGES> enabled_uniform_buffer_masks{};
    u32 enabled_compute_uniform_buffer_mask = 0;

    const UniformBufferSizes* uniform_buffer_sizes{};
    const ComputeUniformBufferSizes* compute_uniform_buffer_sizes{};

    std::array<u64, NUM_STAGES> enabled_storage_buffers{};
    std::array<u64, NUM_STAGES> written_storage_buffers{};
    u64 enabled_compute_storage_buffers = 0;
    u64 written_compute_storage_buffers = 0;

    u32 total_graphics_storage_buffers = 0;
    u32 total_compute_storage_buffers = 0;

    std::array<u32, NUM_STAGES> enabled_texture_buffers{};
    std::array<u32, NUM_STAGES> written_texture_buffers{};
    std::array<u32, NUM_STAGES> image_texture_buffers{};
    u32 enabled_compute_texture_buffers = 0;
    u32 written_compute_texture_buffers = 0;
    u32 image_compute_texture_buffers = 0;

    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_hits{};
    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_shots{};

    u32 uniform_buffer_skip_cache_size = DEFAULT_SKIP_CACHE_SIZE;

    bool has_deleted_buffers = false;

    std::array<u32, NUM_STAGES> dirty_uniform_buffers{};
    std::array<u32, NUM_STAGES> fast_bound_uniform_buffers{};
    std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>
        uniform_buffer_binding_sizes{};
};

template <class P>
class BufferCache : public VideoCommon::ChannelSetupCaches<BufferCacheChannelInfo> {
    // Page size for caching purposes.
    // This is unrelated to the CPU page size and it can be changed as it seems optimal.
#ifdef YUZU_LEGACY
    static constexpr u32 CACHING_PAGEBITS = 12;
#else
    static constexpr u32 CACHING_PAGEBITS = 16;
#endif
    static constexpr u64 CACHING_PAGESIZE = u64{1} << CACHING_PAGEBITS;

    static constexpr bool IS_OPENGL = P::IS_OPENGL;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS =
        P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT =
        P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = P::NEEDS_BIND_UNIFORM_INDEX;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = P::NEEDS_BIND_STORAGE_INDEX;
    static constexpr bool USE_MEMORY_MAPS = P::USE_MEMORY_MAPS;
    static constexpr bool SEPARATE_IMAGE_BUFFERS_BINDINGS = P::SEPARATE_IMAGE_BUFFER_BINDINGS;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = P::USE_MEMORY_MAPS_FOR_UPLOADS;

#ifdef YUZU_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 512_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB;

    // Debug Flags.

    static constexpr bool DISABLE_DOWNLOADS = true;

    using Maxwell = Tegra::Engines::Maxwell3D::Regs;

    using Runtime = typename P::Runtime;
    using Buffer = typename P::Buffer;
    using Async_Buffer = typename P::Async_Buffer;
    using MemoryTracker = typename P::MemoryTracker;

    struct OverlapResult {
        boost::container::small_vector<BufferId, 16> ids;
        DAddr begin;
        DAddr end;
        bool has_stream_leap = false;
    };

public:
    explicit BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_);

    ~BufferCache();

    void TickFrame();

    bool BindMultiRangeStorage(const Binding& binding, bool is_written,
                               std::span<const MultiRangeSegment> pool);

    void ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                  std::vector<MultiRangeSegment>& pool);

    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    void WriteMemory(DAddr device_addr, u64 size);

    /// EDEN_NX2_INVAL_SKIP: what keeps WriteMemory(device_addr, size) from being a no-op here
    /// besides GPU-modified data (its published pages are tested without the lock): 0 nothing,
    /// 1 the tracker (a page not CPU modified, not untracked or cached-CPU), 2 an armed read
    /// trap on its pages (ForgetReadTraps would drop it). @pre mutex is locked
    [[nodiscard]] u8 InvalSkipBlocked(DAddr device_addr, u64 size);

#ifndef NX2_COH_LEGACY_BATCH
    [[nodiscard]] u8 ReceiveBatchStore(std::span<const std::pair<DAddr, size_t>> ranges,
                                       size_t ordinal, u64 seq, u8 flags) const noexcept;
#endif

    /// EDEN_NX2_INVAL_SKIP=verify and its re-checks: WriteMemory(device_addr, size) with change
    /// detection. nullptr when it changed nothing (no GPU-modified range and no read trap met,
    /// the tracker's page bits the same, no tracker notification), else what changed.
    /// @pre mutex is locked
    [[nodiscard]] const char* InvalSkipCheckedWrite(DAddr device_addr, u64 size);

    void CachedWriteMemory(DAddr device_addr, u64 size);
    /// EDEN_NX2_EXACT_STORES: the page's store lock with WriteBackDownload's protocol, timed.
    [[gnu::noinline]] std::unique_lock<std::mutex> LockGuestPage(DAddr page) noexcept;
    /// EDEN_NX2_EXACT_STORES, RasterizerVulkan::OnCachedWrite after the caches: when
    /// CachedWriteMemory applied the range without the exact inline, the gathering collector's
    /// entries there are applied (under the page's store lock).
    [[gnu::noinline]] void CachedWriteConsumeRest(DAddr device_addr, u64 size) noexcept;
    /// CachedWriteMemory's inline (out of line: EDEN_NX2_EXACT_STORES decides there).
    [[gnu::noinline]] void CachedWriteInline(DAddr device_addr, u64 size);
    /// EDEN_NX2_EXACT_STORES, WriteBackDownload under the page's store lock: in the page's
    /// collected chunks (`mask`) with a known fragment, the GPU bytes around the fragment go to
    /// guest memory (the main loop skips those chunks, as before).
    [[gnu::noinline]] void LandExact(DAddr page, DAddr begin, DAddr stop, const u8* data,
                                     DAddr device_addr, u64 mask,
                                     const CohDir::Ticket& ticket) noexcept;
    /// EDEN_NX2_EXACT_STORES, TransferGpuOwnership: a pending chunk with a known fragment keeps
    /// only the fragment's bytes (`differ` loses the fragment; the chunk's bit leaves the
    /// pending mask returned).
    [[gnu::noinline]] u64 TransferExact(DAddr device_addr, u64 pending, u64* differ) noexcept;
    /// EDEN_NX2_EXACT_STORES verify, TransferGpuOwnership after its copy-back: the owed bytes
    /// hold the GPU's values (coh_exact_checked_xfer / coh_exact_fail_xfer).
    [[gnu::noinline]] void TransferExactCheck(const u64* differ, const u8* gpu_bytes,
                                              const u8* guest, const u8* predicted) noexcept;
    /// EDEN_NX2_EXACT_STORES verify: TransferExact's inputs and guest memory before the copy-back
    struct XferVerify {
        bool valid = false;
        u64 pending = 0;
        u64 present = 0;
        std::array<u64, 64> differ{};
        std::array<u64, 64> frags{};
        std::array<u8, 4096> guest{};
    };
    XferVerify xfer_verify;
    /// EDEN_NX2_EXACT_STORES: CachedWriteMemory's inline of the stores' exact bytes.
    [[gnu::noinline]] void CachedWriteExact(DAddr device_addr, u64 size);
    [[gnu::noinline]] void InlineGather(DAddr at, DAddr end, DAddr base, const u64* stored);

    bool OnCPUWrite(DAddr device_addr, u64 size);

    /// Read buffer wait: the newest tick not completed that a download of the GPU-written
    /// bytes of [device_addr, device_addr + size)'s pages would wait for (ReadbackTick per buffer,
    /// as DownloadBufferMemory), 0 if none. Recording thread, cache lock held.
    u64 PendingReadbackTick(DAddr device_addr, u64 size);

    /// A guest CPU store to the GPU-written page [device_addr, device_addr + size) (hypervisor):
    /// if every GPU write marked over it has completed and no transfer into it is pending, copies
    /// the GPU bytes that differ from guest memory back to it, except in the 64-byte chunks
    /// `cpu_chunks` reports (CPU writes not applied yet; false: unknown, no transfer), and gives
    /// the page to the CPU (WriteMemory).
    /// Never waits. With `predicted`, changes nothing and writes the page as it would leave it.
    /// `commit` runs once just before the first change.
    bool TransferGpuOwnership(DAddr device_addr, u64 size,
                              const std::function<bool(u64&)>& cpu_chunks, u8* predicted,
                              const std::function<void()>& commit);
    /// The state TransferGpuOwnership decides on, for a debug log; empty if the GPU did not write
    /// the page.
    std::string DescribeGpuOwnership(DAddr device_addr, u64 size);

    /// Reports the 64-byte chunks of a 4 KiB device page that hold collected guest CPU writes not
    /// known applied (GPUDirtyMemoryManager::CollectedChunks over all cores; always answers).
    /// Downloads leave those chunks alone.
    /// The bool: the caller holds the page's CachedWriteLock (GPU::CollectedCpuChunks).
    void SetPendingCpuChunks(std::function<void(DAddr, u64&, bool)> func) {
        pending_cpu_chunks = std::move(func);
    }

    void DownloadMemory(DAddr device_addr, u64 size);

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr device_addr, u64 size);

    /// DownloadPagesOn: a write over part of a page with other unlanded GPU bytes notes the page
    /// as CPU-read (WriteMemory).
    void PromotePartialWrite(DAddr device_addr, u64 size);

    /// Whether every GPU-modified byte of [device_addr, device_addr + size) is queued for a
    /// fence download (uncommitted, committed or owed by a pending pop).
    bool GpuModifiedAllQueued(DAddr device_addr, u64 size) const;

    /// Without downloads at every fence, a guest CPU read is the only way GPU-written buffer
    /// data reaches guest memory, so reads must ask the buffer cache (GetFlushArea).
    bool FlushesOnCpuRead() const {
        return !AsyncBufferDownloads();
    }

    bool InlineMemory(DAddr dest_address, size_t copy_size, std::span<const u8> inlined_buffer);

    /// Direct storage buffers: an inline write that touches direct pages is recorded as a copy
    /// into their window (in order with the GPU work around it), not written by the CPU now.
    /// False when it touches none (or can't be recorded): the caller writes guest memory.
    bool DirectInlineMemory(DAddr dest_address, std::span<const u8> data);

    /// The current channel's address space may use direct guest memory
    /// (Tegra::MemoryManager::DirectAllowed: the hypervisor application's).
    [[nodiscard]] bool DirectAllowed() const noexcept {
        return gpu_memory != nullptr && gpu_memory->DirectAllowed();
    }

    /// D3.2 / D4: the canonical GPU-timeline write into guest memory (copies, fills, inline data,
    /// query payloads). PrepareGuestWrite takes [dst, dst + size) for a GPU write when any of it
    /// is direct (or `convert_plain`: none needs to be) and none of it class S: the rest goes
    /// direct (EnsureDirect) and `with_slice` gets the window slice to record into.
    /// CommitGuestWrite leases the bytes on `host` (the slice's, for dst) and notes the write
    /// (pending until its tick, class G); false, nothing noted: the lease was refused (record
    /// nothing). WriteGuest does both, acknowledges the leases and calls `record(slice)`.
    /// `with_slice` may return bool (false: PrepareGuestWrite returns false). False: the caller
    /// keeps its cache-copy path.
    template <typename Func>
    bool PrepareGuestWrite(DAddr dst, u64 size, Func&& with_slice, bool convert_plain = false);
    /// Whose guest write it is (lease-origin counters).
    enum class GuestWriteKind : u8 { Inline, Dma, Query, Snapshot };
    [[nodiscard]] bool CommitGuestWrite(DAddr dst, u64 size, u64 host,
                                        GuestWriteKind kind = GuestWriteKind::Inline);
    /// The write lease of CommitGuestWrite alone (a query page, whose values are committed one by
    /// one later).
    [[nodiscard]] bool LeaseGuestWrite(DAddr dst, u64 size, u64 host, GuestWriteKind kind);
    /// The pending-write note of CommitGuestWrite alone, for bytes leased earlier in the same
    /// record window (a shadow writer's write-back, leased at its bind).
    void PublishGuestWrite(DAddr dst, u64 size);
    /// EDEN_NX2_DIRECT_TEST=remapcheck: this generation comparison reads as changed.
    static bool RemapCheckFires();
    /// The device mapping generation once no Map/Unmap is rewriting the entries (a seqlock
    /// reader: yields while it is odd, a Map elsewhere is not a change of this range). False
    /// after 2 ms still odd (mapping_generation_wait_timeouts, CRITICAL once): the caller takes
    /// its conservative branch.
    [[nodiscard]] bool StableMappingGeneration(u64& generation);
    /// The write-back's publish decision: [addr, addr + size) maps the backing at `host` now, a
    /// HostRange walk confirmed by an even generation that did not move around it (a few
    /// tries). True when the generation stays odd (publishing is the conservative answer).
    bool StillMapsBacking(DAddr addr, u64 size, u64 host);
    /// EDEN_NX2_DIRECT_TEST=wbsubmit: this write-back submits and waits before its copy.
    static bool WriteBackSubmitFires();
    /// The device address of [gpu_addr, gpu_addr + size) when it maps contiguously.
    std::optional<DAddr> ContiguousDeviceRange(GPUVAddr gpu_addr, u64 size) {
        const std::optional<DAddr> addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!addr || gpu_memory->MaxContinuousRange(gpu_addr, size) < size) {
            return std::nullopt;
        }
        return addr;
    }
    template <typename Record>
    bool WriteGuest(DAddr dst, u64 size, Record&& record, bool convert_plain = false,
                    GuestWriteKind kind = GuestWriteKind::Inline);
    /// A GPU write into a cache copy only (see Nx2Perf::Counter::LegacyGpuWrite*).
    template <typename Counter>
    static void NoteLegacyGpuWrite(Counter site, u64 size);

    /// The same for DMA copies and clears into direct pages. The source of a copy is read from
    /// its window too (after any cached GPU writes to it were downloaded).
    bool DirectDmaCopy(DAddr src_address, DAddr dest_address, u64 amount);
    bool DirectDmaClear(DAddr dest_address, u64 size, u32 value);

    /// A DMA fill of `amount` words at `dst_address` touching direct pages, recorded in place
    /// (DirectDmaClear); `device_addr` gets its device address. False: nothing was done.
    bool DMAClearDirect(GPUVAddr dst_address, u64 amount, u32 value, DAddr& device_addr);

    /// Whether a recorded direct GPU write into the range may not have run yet: a CPU read of it
    /// would wait (the indirect grid check uses the GPU's copy instead).
    [[nodiscard]] bool IsDirectWritePending(DAddr addr, u64 size);

    /// The latest tick of GPU work that may still write [addr, addr + size) of the buffers over
    /// it (ReadbackTick: GPU-modified marks, uses that may write, pending transfers), 0 when none.
    [[nodiscard]] u64 PendingGpuWriteTick(DAddr addr, u64 size);

    /// The current channel's bindings (draw-prep verify: the writes a draw makes).
    [[nodiscard]] const BufferCacheChannelInfo& CurrentChannel() const noexcept {
        return *channel_state;
    }

    /// A GPU read (indirect parameters, their snapshot copies) of direct pages, from their
    /// window in order with the GPU writes before it: the buffer and offset to read, or nothing
    /// (not direct: ObtainBuffer as before). Noted as class R.
    [[nodiscard]] auto ObtainDirectRead(GPUVAddr gpu_addr, u32 size);

    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size);

    void DisableGraphicsUniformBuffer(size_t stage, u32 index);

    void UpdateGraphicsBuffers(bool is_indexed);

    /// `retry`: again after a refused compute admission (BindHostComputeBuffers):
    /// compute_reroute_slots kept, counted (direct_reroute_passes).
    void UpdateComputeBuffers(bool retry = false);

    void BindHostGeometryBuffers(bool is_indexed);

    void BindHostStageBuffers(size_t stage);

    void BindHostComputeBuffers();

    void SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                const UniformBufferSizes* sizes);

    void SetComputeUniformBufferState(u32 mask, const ComputeUniformBufferSizes* sizes);

    void UnbindGraphicsStorageBuffers(size_t stage);

    bool BindGraphicsRootStorageBuffer(size_t stage, size_t index,
                                       const Shader::StorageBufferDescriptor& desc,
                                       u64 shader_hash, std::atomic<u64>* small_reported,
                                       bool host_base);

    bool BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                   bool is_written, u64 shader_hash = 0, u32 static_size = 0,
                                   std::atomic<u64>* small_reported = nullptr,
                                   u32 written_size = 0, u32 indirect_offset = ~0U,
                                   u32 access_size = 0, bool host_base = false,
                                   u8 read_class = 7,
                                   const std::vector<u32>* read_bound = nullptr);

    void UnbindGraphicsTextureBuffers(size_t stage);

    void BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                   PixelFormat format, bool is_written, bool is_image);

    void UnbindComputeStorageBuffers();

    void BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                  bool is_written, u64 shader_hash = 0, u32 static_size = 0,
                                  std::atomic<u64>* small_reported = nullptr,
                                  u32 indirect_offset = ~0U, u32 written_size = 0,
                                  const std::vector<u32>* written_bound = nullptr,
                                  u32 access_size = 0, bool host_base = false,
                                  u8 read_class = 7,
                                  const std::vector<u32>* read_bound = nullptr);

    /// The host bases of a stage's storage bindings as bound (low 32 bits of the GPU address of
    /// each bound range's first byte, by binding index): the shader's offsets count from them
    /// (Shader::Info::storage_bases_first).
    [[nodiscard]] const std::array<u32, NUM_STORAGE_BUFFERS>& StorageHostBases(size_t stage) const {
        return storage_host_bases[stage];
    }
    [[nodiscard]] const std::array<u32, NUM_COMPUTE_STORAGE_BUFFERS>& ComputeStorageHostBases()
        const {
        return compute_storage_host_bases;
    }

    void UnbindComputeTextureBuffers();

    void BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size, PixelFormat format,
                                  bool is_written, bool is_image);

    [[nodiscard]] std::pair<Buffer*, u32> ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                       ObtainBufferSynchronize sync_info,
                                                       ObtainBufferOperation post_op);

    /// EDEN_NX2_COH_R1 (called by RasterizerVulkan::ConstantClear under both caches' locks): a
    /// constant clear of [device_addr, device_addr + size) is recorded over the whole pages
    /// there (returned; the edges are not: counted): they owe a repair (the coherence word) and
    /// are tracked again (their CPU-modified state is older than the clear: stores trap and cut
    /// the record from now on, a buffer or not). Their direct use is demoted (it would read
    /// guest memory).
    std::pair<DAddr, DAddr> R1Arm(DAddr device_addr, u64 size);
    /// Drain image write-back bytes only over the requested part of this buffer.
    [[gnu::noinline]] void RepairImageBytes(Buffer* target, DAddr device_addr, u64 size) noexcept;
    /// EDEN_NX2_COH_R1, the consumers' entry (SynchronizeBuffer, TryShadowBinding; `buffer`
    /// null: none, nothing is repaired): the recorded constants over [device_addr, device_addr +
    /// size) are filled into the buffer copy (marked used and written), by
    /// the reach rule (Coh::t_sync_reach); pages left with no record bytes stop owing a repair.
    [[gnu::noinline]] void R1Repair(Buffer* buffer, DAddr device_addr, u64 size) noexcept;
    /// 2C-c point 2, R1Repair's take: Coh::R1Take under the store locks of the pages its
    /// candidates lie on (Coh::R1Peek names them), every distinct stripe, in address order,
    /// after this cache's lock and before the record list's. A store section holds its page's
    /// lock from before the store to after its cut of the record: the take then sees a section
    /// either wholly before it (the record is cut) or wholly after. No GPU wait under them.
    [[gnu::noinline]] u32 R1TakeLocked(DAddr device_addr, u64 size, bool guessed,
                                       Coh::R1Piece* out, u32 max) noexcept;
    /// ... by buffer id (NULL_BUFFER_ID: none).
    [[gnu::noinline]] void R1Repair(BufferId buffer_id, DAddr device_addr, u64 size) noexcept;
    /// Plan amendment 6, ruling 3: a write bind with its reach class (`source`: the binding's
    /// SizeSource, `bounded`: a proven write bound gave `size`). In this order: the reach is
    /// decided (exact or bounded: the size; guessed: Coh::R1GuessedLimit); for a bind of an
    /// operation the buffer copy inherits over that reach (every record's bytes in it are
    /// filled, the exact repair); the bind goes to Coh::EmitBindReach, which reserves it with
    /// the reach for the commit's cut and mint. `buffer_id` NULL_BUFFER_ID or `view`
    /// Coh::ViewDirect: no buffer copy to fill.
    [[gnu::noinline]] void CohBindWritten(BufferId buffer_id, u8 view, DAddr device_addr, u64 size,
                                          u8 source, bool bounded, bool in_op) noexcept;
    /// MarkWrittenBuffer's: a write through the buffer copy with the caller's note
    /// (coh_bind_source, coh_bind_bounded, coh_bind_op), which it takes back.
    [[gnu::noinline]] void CohMarkWritten(BufferId buffer_id, DAddr device_addr,
                                          u64 size) noexcept;
    /// Pages owing a repair (the quick answer of R1Repair). Under the buffer cache's lock.
    u64 r1_coh_pages = 0;
    /// EDEN_NX2_COH_R1, under the buffer cache's lock: pages that owe no repair any more (a final
    /// cut, drop or CPU touch) lose their coherence word. Called first at the tracker's users
    /// here (R1Repair, R1Arm, OnCPUWrite, WriteMemory).
    [[gnu::noinline]] void R1ApplyPending() noexcept;
    /// EDEN_NX2_COH_R1: a CPU-side give-up of [device_addr, device_addr + size) (the buffer GC
    /// untracks it): its pages' record bytes go, as for a CPU write.
    [[gnu::noinline]] void R1CpuCut(DAddr device_addr, u64 size) noexcept;
    /// EDEN_NX2_COH_R1: a consumer reading guest memory over a page that owes a repair: counted.
    [[gnu::noinline]] void R1NoteBypass(DAddr device_addr, u64 size) noexcept;
    /// EDEN_NX2_COH_R1: a live record holds bytes of the range (the front/back flush queries
    /// and the readers: guest memory lacks those bytes for the buffer copy's readers).
    [[gnu::noinline]] bool R1Owes(DAddr device_addr, u64 size) noexcept;
    /// ... for the readers that choose guest memory over the buffer copy on every call (a
    /// uniform word, the flush question): in line, no call while no page owes a repair or the
    /// cached extents of the live records (R1MayHold) are current and none meets the range.
    /// A reader that gets true takes its buffer path, whose sync repairs. Under the buffer
    /// cache's lock. The cached extents are exact for up to 8 live records; past that they are
    /// the records' hull, so the pre-check then calls out of line more often. The answer stays
    /// exact either way: R1Owes decides on the records' bytes.
    [[nodiscard, gnu::always_inline]] bool R1OwesInline(DAddr device_addr, u64 size) noexcept {
        if (r1_coh_pages == 0) [[likely]] {
            return false;
        }
        bool near = Coh::r1_epoch.load(std::memory_order_acquire) != r1_extents_epoch;
        const DAddr end = device_addr + size;
        for (u32 i = 0; i < r1_extent_count; ++i) {
            near |= r1_extents[i].first < end && device_addr < r1_extents[i].second;
        }
        return near && R1MayHold(device_addr, size) && R1Owes(device_addr, size);
    }
    /// EDEN_NX2_COH_R1, DownloadMemory's first step: the recorded constants over [device_addr,
    /// device_addr + size) are filled into the buffer copies there (R1Repair per buffer), so
    /// the download lands them. Counted: a download that met an owed page
    /// (coh_r1_download_owed) and one that left pages owed (coh_r1_download_unfilled: no buffer
    /// copy over them).
    [[gnu::noinline]] void R1RepairRange(DAddr device_addr, u64 size) noexcept;
    /// EDEN_NX2_COH_R1 boot self-test of the buffer side (synthetic pages, no buffer): a CPU write
    /// gives a page up (no repair owed), the other page still owes; the front bit stays while a
    /// record owes the page; the GC cut.
    void R1SelfTest() noexcept;
    std::vector<Coh::R1PendingRun> r1_pending_scratch;
    /// EDEN_NX2_COH_R1 sync pre-filter, under the buffer cache's lock: whether a live record may
    /// hold a byte of [device_addr, device_addr + size). Exact (R1Repair repairs only what
    /// R1Take finds in the records): the extents are a snapshot of the records' (Coh::R1Extents,
    /// taken again whenever Coh::r1_epoch moved; records are made only under this lock, so the
    /// snapshot holds every record while the epoch stays).
    [[gnu::noinline]] bool R1MayHold(DAddr device_addr, u64 size) noexcept;
    std::array<std::pair<u64, u64>, 8> r1_extents{};
    u32 r1_extent_count = 0;
    u64 r1_extents_epoch = ~u64{0};
    /// Syncs that met no owed page (R1 on), that the extents filtered, that queried the tracker
    /// (the census: coh_r1_sync_*; drained at each frame, R1DrainSyncCounts).
    u64 r1_sync_zero = 0;
    u64 r1_sync_filtered = 0;
    u64 r1_sync_queried = 0;
    [[gnu::noinline]] void R1DrainSyncCounts() noexcept;

    /// EDEN_NX2_HOSTDUMP / EDEN_NX2_DUMP (diagnostic): the bytes the host holds for
    /// [gpu_addr, gpu_addr + size) into `out`: the buffer cache copy where a buffer covers a 4 KiB
    /// piece, guest memory where none does or `guest_only`, zeros where unmapped. Waits for the
    /// GPU; creates or synchronizes nothing. Returns per-source byte counts as JSON fields.
    [[nodiscard]] std::string Nx2HostDumpBuffer(GPUVAddr gpu_addr, u64 size, bool guest_only,
                                                std::vector<u8>& out);

    /// `may_write`: the caller's GPU use may write the range (false: it only reads it).
    [[nodiscard]] std::pair<Buffer*, u32> ObtainCPUBuffer(DAddr gpu_addr, u32 size,
                                                          ObtainBufferSynchronize sync_info,
                                                          ObtainBufferOperation post_op,
                                                          bool may_write = true);
    void FlushCachedWrites();

    /// Return true when there are uncommitted buffers to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    void AccumulateFlushes();

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();
    void CommitAsyncFlushesHigh();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();
    void PopAsyncBuffers();

    /// dest_device: the destination's device address, when it translates.
    Tegra::DMA::CopyResult DMACopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount,
                                   DAddr* dest_device = nullptr);

    bool DMAClear(GPUVAddr src_address, u64 amount, u32 value);
    /// The buffer ObtainBuffer found for this range with DoNothing is written after all: marked
    /// written now that its writer is accepted (ObtainBuffer's MarkAsWritten, without a second
    /// lookup: nothing is created, joined or waited for between the obtain and the write).
    void AcceptObtainedWrite(GPUVAddr gpu_addr, u32 size);
    /// ... at its device address, `size` bytes. False, and nothing changed (no record of R1's
    /// cut either), when no buffer copy holds the range: the fill then goes through guest
    /// memory, a CPU write that cuts by its own funnel.
    bool DMAClearAt(DAddr device_addr, u64 size, u32 value);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);
    /// Draw prep (any thread): PublishedRanges::Clears of the GPU-modified ranges.
    [[nodiscard]] u64 GpuModifiedClears() const {
        return gpu_modified_ranges.Clears();
    }
    void Nx2WatchLog(const char* kind, DAddr addr, u64 size);
    /// `binding_out`: the storage buffer the descriptor binds, when it was looked at.
    /// `table_pointer`: the descriptor is a table entry (an indirect offset), bound as far as
    /// EDEN_NX2_TABLE_PTR_REACH_MIB reaches (graphics).
    bool StorageBufferAliases(GPUVAddr descriptor, u32 cbuf_index, GPUVAddr target, u32 size,
                              std::pair<GPUVAddr, u32>* binding_out = nullptr,
                              bool table_pointer = false) const;
    bool GuestBuffersAlias(GPUVAddr source, u32 source_size, GPUVAddr target, u32 target_size) const;

    /// The guest CPU reads [addr, addr + size) (pages its reads are tracked on): without
    /// AsyncBufferDownloads, GPU writes there are still copied back at fences from now on.
    void NoteCpuRead(DAddr addr, size_t size);

    /// EDEN_NX2_PAGE_CENSUS: the page's GPU-modified state, and where its GPU-modified bytes in
    /// the buffer differ from guest memory.
    void CensusProbe(DAddr page, PageCensus::Probe& out);

    /// Return true when a region is registered on the cache
    [[nodiscard]] bool IsRegionRegistered(DAddr addr, size_t size);

    /// Return true when a CPU region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(DAddr addr, size_t size);

    void SetDrawIndirect(
        const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect_) {
        current_draw_indirect = current_draw_indirect_;
    }

    /// While set, indexed draws leave binding the index buffer to the caller.
    void SetSkipIndexBinding(bool skip) noexcept {
        skip_index_binding = skip;
    }

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectCount();

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectBuffer();

    template <typename Func>
    void BufferOperations(Func&& func) {
        do {
            channel_state->has_deleted_buffers = false;
            func();
        } while (channel_state->has_deleted_buffers);
    }

    Common::SpinRecursiveMutex mutex;
    Runtime& runtime;
    bool any_buffer_uploaded = false;
    /// EDEN_NX2_WRITE_BOUND_CHECK: per compute storage binding of the last dispatch, the bytes
    /// marked GPU-written from its base (BindHostComputeStorageBuffers).
    std::array<u32, NUM_COMPUTE_STORAGE_BUFFERS> compute_marked_sizes{};
    /// The sizes of the written ones (0: not written or not bound).
    std::array<u32, NUM_COMPUTE_STORAGE_BUFFERS> compute_written_binding_sizes{};
    /// Device ranges written by the direct storage bindings of the draw or dispatch being set up:
    /// the pipeline invalidates the images over them (TextureCache::DirectWriteMemory).
    std::vector<std::pair<DAddr, u64>> direct_written_ranges;
    /// Whether a GPU-modified image (content not in guest memory) overlaps the range: a binding
    /// writing it stays legacy, as the image's copy would go stale and could later be downloaded
    /// over the direct write. Called with the texture cache locked.
    std::function<bool(DAddr, u64)> direct_image_conflict;
    /// D3.2: the texture cache queued a readback that writes [addr, addr + size) of guest memory
    /// at its fence: its pages can't go direct before (TextureCache::FenceWritePendingIn).
    std::function<bool(DAddr, u64)> texture_fence_write_pending;
    /// Pages of [addr, addr + size) that are not direct yet can go direct now.
    bool CanConvertToDirect(DAddr addr, u64 size);
    /// D3.3 S1: the SynchronizeBuffer call in scope is a read-only use (index, vertex, indirect,
    /// uniform, read-only storage/texel, DMA source): over CPU-hot direct pages it is a shadow
    /// sync (no demote). Writers' syncs always demote.
    bool sync_read_only{};
    /// D3.3 S5: the SynchronizeBuffer call in scope is a shadow writer's (no demote at all).
    bool sync_no_demote{};
    /// EDEN_NX2_SYNC_FAST=verify: the range TryShadowBinding last found clean (bit 2's verdict)
    /// and left to its caller's SynchronizeBuffer, which must find nothing to upload or demote.
    std::pair<DAddr, u32> sync_fast_clean_verdict{};
    /// Step A: bytes and count of read-only shadow copies (no demote) this frame, against their
    /// budgets, the device ranges they copied (a second copy of one demotes; at most
    /// RO_SHADOW_RANGES_MAX a frame) and the bytes the unchanged-copy compare read.
    static constexpr size_t RO_SHADOW_RANGES_MAX = 1024;
    u64 ro_shadow_frame_bytes{};
    u64 ro_shadow_frame_count{};
    u64 ro_shadow_frame_cmp_bytes{};
    std::vector<std::pair<DAddr, DAddr>> ro_shadow_frame_ranges;
    /// Step A: the whole binding's size while a multi-range binding syncs its segments (the cap
    /// applies to it), else 0.
    u64 ro_shadow_binding_size{};
    struct ReadOnlySync {
        ReadOnlySync(bool& flag_, bool on) : flag{flag_}, previous{flag_} {
            flag = on;
        }
        ~ReadOnlySync() {
            flag = previous;
        }
        bool& flag;
        bool previous;
    };

private:
    /// GuestBuffersAlias answers by mapping generation: the native indirect draw check asks the
    /// same pairs for every draw (under the cache mutex).
    struct GuestAliasProof {
        size_t memory_id;
        u64 generation; // 0 when empty
        GPUVAddr source;
        GPUVAddr target;
        u32 source_size;
        u32 target_size;
        bool aliases;
    };
    static constexpr size_t GuestAliasProofCount = 64;
    mutable std::array<GuestAliasProof, GuestAliasProofCount> guest_alias_proofs{};
    bool GuestBuffersAliasUncached(GPUVAddr source, u32 source_size, GPUVAddr target,
                                   u32 target_size) const;

    /// The device ranges a source GPU range maps onto, by mapping generation. The target of the
    /// native indirect check (cbuf0 + 0x640) moves with every draw, so pairs rarely repeat, but
    /// the sources (SSBOs of up to 8 MiB) do: walk them once per mapping, then intersect.
    struct GuestSourceSegments {
        size_t memory_id;
        u64 generation; // 0 when empty
        GPUVAddr source;
        u32 source_size;
        bool aliases_any; // not fully mapped, or a range without translation: aliases any target
        boost::container::small_vector<std::pair<DAddr, u64>, 4> segments;
    };
    static constexpr size_t GuestSourceSegmentCount = 64;
    mutable std::array<GuestSourceSegments, GuestSourceSegmentCount> guest_source_segments{};
    /// Same answer as GuestBuffersAliasUncached, from the source's cached segments.
    bool GuestBuffersAliasSegments(GPUVAddr source, u32 source_size, GPUVAddr target,
                                   u32 target_size, size_t memory_id, u64 generation) const;

    /// EDEN_NX2_ALIAS_STATS=1: alias proof counters, logged every 600 frames.
    /// EDEN_NX2_ALIAS_SHADOW=1: every alias answer is compared with GuestBuffersAliasUncached.
    struct GuestAliasStats {
        u64 calls{};
        u64 hits{};
        u64 miss_new{};        // pair first seen in this window
        u64 miss_generation{}; // pair proven under an older mapping generation
        u64 miss_conflict{};   // pair proven under this generation, evicted from its slot
        u64 segment_hits{};
        u64 segment_miss_new{};
        u64 segment_miss_generation{};
        u64 segment_miss_conflict{};
        u64 pages_walked{}; // 4 KiB pages of the ranges walked (sources and targets)
        u64 pages_walked_full{}; // what the full walk of every pair miss would have walked
        u64 shadow_checks{};
        u64 shadow_mismatches{};
        std::array<u64, 7> ssbo_sizes{}; // <=256 B, <=4 KiB, <=64 KiB, <=1 MiB, <8 MiB, 8 MiB, >8 MiB
        u64 last_generation{};
        std::unordered_map<u64, u64> pairs;   // key hash -> generation last proven (window)
        std::unordered_map<u64, u64> sources; // key hash -> generation last walked (window)
    };
    mutable GuestAliasStats guest_alias_stats;
    void LogGuestAliasStats(u64 frames) const;

    template <typename Func>
    static void ForEachEnabledBit(std::unsigned_integral auto enabled_mask, Func&& func) {
        for (u32 index = 0; enabled_mask != 0; ++index, enabled_mask >>= 1) {
            const int disabled_bits = std::countr_zero(enabled_mask);
            index += disabled_bits;
            enabled_mask >>= disabled_bits;
            func(index);
        }
    }

    template <typename Func>
    void ForEachBufferInRange(DAddr device_addr, u64 size, Func&& func) {
        const u64 page_end = Common::DivCeil(device_addr + size, CACHING_PAGESIZE);
        for (u64 page = device_addr >> CACHING_PAGEBITS; page < page_end;) {
            const BufferId buffer_id = page_table[page];
            if (!buffer_id) {
                ++page;
                continue;
            }
            Buffer& buffer = slot_buffers[buffer_id];
            func(buffer_id, buffer);

            const DAddr end_addr = buffer.CpuAddr() + buffer.SizeBytes();
            page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
        }
    }

    /// Whether a non-empty GPU range lies inside one 4 KiB block, so inside one GPU page.
    static bool WithinGpuBlock(GPUVAddr gpu_addr, u64 size) {
        return size != 0 && (gpu_addr & 0xFFF) + size <= 0x1000;
    }

    static bool IsRangeGranular(DAddr device_addr, size_t size) {
        return (device_addr & ~Core::DEVICE_PAGEMASK) ==
               ((device_addr + size) & ~Core::DEVICE_PAGEMASK);
    }

    void RunGarbageCollector(bool aggressive_gc);

    void BindHostIndexBuffer();

    void BindHostVertexBuffers();

    void BindHostDrawIndirectBuffers();

    void BindHostGraphicsUniformBuffers(size_t stage);

    void BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind);

    /// Streams the 3D engine's root tables as constant bank 17 of `stage`.
    void BindRootTableUniform(size_t stage, u32 binding_index);

    /// EDEN_NX2_DRAWPREP_STATS: counts a uniform buffer copied from guest memory into the ring.
    void CountFastUniformBuffer(size_t stage, u32 index, DAddr device_addr, u32 size);

    /// EDEN_NX2_DRAWPREP_STATS: a storage slot's words at its bind (`pointer`: the word the
    /// binding was made from), then its resolve (ssbo_bind_* counters).
    void NoteSsboBind(u32 stage, u32 index, GPUVAddr pointer, u64 size_word, bool is_written);
    /// What a resolve's validity depends on, sampled before it (SsboGenerationsNow).
    struct SsboGenerations {
        u64 gpu{};
        u64 device{};
        u64 direct{};
    };
    [[nodiscard]] SsboGenerations SsboGenerationsNow() const;
    void NoteSsboResolve(const Binding& binding, u32 stage, u32 index, bool direct,
                         const SsboGenerations& generations);
    /// EDEN_NX2_DRAWPREP_STATS: a storage resolve over class S pages (ssbo_demoted_{gfx,cs}_*,
    /// ssbo_demoted_rule_*, ssbo_demoted_cpu_dirty_*). Reads state only.
    void NoteDemotedResolve(const Binding& binding, bool is_written, bool compute);

    /// EDEN_NX2_DRAWPREP_STATS: a compute storage write mark of `written` bytes (cs_written_*);
    /// `direct`: also the source stamp of its granules (g_read_fault_mark_*).
    void NoteCsWrittenSource(const Binding& binding, u32 written, bool shader_bound,
                             bool direct);

    void BindHostGraphicsStorageBuffers(size_t stage);

    void BindHostGraphicsTextureBuffers(size_t stage);

    void BindHostTransformFeedbackBuffers();

    void BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size, u32 stride);

    void BindHostComputeUniformBuffers();

    void BindHostComputeStorageBuffers();

    /// EDEN_NX2_LC_STATS (lc_gfx_leg_ro_clean_same): a graphics storage slot's last legacy bind.
    struct LcSlotKey {
        DAddr device_addr{};
        u32 size{};
        BufferId buffer_id{};
        bool operator==(const LcSlotKey&) const = default;
    };
    std::array<std::array<LcSlotKey, NUM_STORAGE_BUFFERS>, NUM_STAGES> lc_slot_keys{};

    /// copycensus: a storage binding's route at its host bind (cc_ssbo_*; binding span bytes).
    static void CountStorageRoute(const Binding& binding, bool is_written) {
        if (!Nx2Perf::enabled) {
            return;
        }
        using Nx2Perf::Counter;
        if (LcMaps::On()) [[unlikely]] {
            using LcMaps::Field;
            const bool compute = Nx2Perf::t_lc_compute;
            LcMaps::Note(binding.device_addr,
                         binding.direct ? (compute ? Field::DirCs : Field::DirGfx)
                         : compute      ? (is_written ? Field::LegCsRw : Field::LegCsRo)
                                        : (is_written ? Field::LegGfxRw : Field::LegGfxRo));
            if (binding.direct && is_written) {
                LcMaps::NoteBytes(binding.device_addr, binding.size, Field::DirWrBytes);
            }
        }
        if (binding.direct) {
            Nx2Perf::Add(Counter::CcSsboDirect);
            Nx2Perf::Add(Counter::CcSsboDirectBytes, binding.size);
            return;
        }
        Nx2Perf::Add(Counter::CcSsboLegacy);
        Nx2Perf::Add(Counter::CcSsboLegacyBytes, binding.size);
        if (is_written) {
            Nx2Perf::Add(Counter::CcSsboLegacyWr);
            Nx2Perf::Add(Counter::CcSsboLegacyWrBytes, binding.size);
        }
    }

    void BindHostComputeTextureBuffers();

    void DoUpdateGraphicsBuffers(bool is_indexed);

    void DoUpdateComputeBuffers();

    /// EDEN_NX2_GPU_CENSUS: the draw's or dispatch's buffer bindings over query copy
    /// destinations of the current command buffer (GpuCensus::NoteQueryUse).
    void CensusQueryUses(bool graphics, bool is_indexed);

    void UpdateIndexBuffer();

    void UpdateVertexBuffers();

    void UpdateVertexBuffer(u32 index);

    void UpdateDrawIndirect();

    void UpdateUniformBuffers(size_t stage);

    void UpdateStorageBuffers(size_t stage);

    void UpdateTextureBuffers(size_t stage);

    void UpdateTransformFeedbackBuffers();

    void UpdateTransformFeedbackBuffer(u32 index);

    void UpdateComputeUniformBuffers();

    void UpdateComputeStorageBuffers();

    void UpdateComputeTextureBuffers();

    /// `location`: the mark's site for the download census (GpuCensus::NoteDownloadMark).
    void MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync = false,
                           std::source_location location = std::source_location::current());

    /// Direct storage buffers: resolves a storage binding to a direct window if its range is one
    /// host range of the DRAM backing (binding.direct, no buffer); the pages become direct.
    /// `stage` (5: compute) and `index`: the binding's, for EDEN_NX2_SGATE_LOG.
    /// `image_conflict`: direct_image_conflict's answer for a written binding, when asked
    /// already.
    bool TryDirectStorage(Binding& binding, bool is_written, u32 stage, u32 index,
                          std::optional<bool> image_conflict = std::nullopt);

    /// TryDirectStorage through the slot's direct decision memo (EDEN_NX2_SSBO_BIND_MEMO); counts
    /// the slot's misses in a row and its backoff (SsboMemoBackoff).
    bool TryDirectStorageMemo(Binding& binding, bool is_written, u32 stage, u32 index);
    /// Whether the slot uses its memos now (not in backoff; EDEN_NX2_SSBO_BIND_MEMO=verify:
    /// always).
    [[nodiscard]] bool SsboBindMemoActive(u32 stage, u32 index) const {
        return ssbo_memo_backoffs[stage][index].skip == 0 || Nx2Perf::ssbo_bind_memo_verify;
    }
    /// The ssbo_bind_memo_counts index of an ssbo_bind_memo_* counter.
    [[nodiscard]] static constexpr u32 SsboMemoCount(Nx2Perf::Counter counter) {
        return static_cast<u32>(counter) - static_cast<u32>(Nx2Perf::Counter::SsboBindMemoHits);
    }

    /// A written storage binding that stays a cache copy over direct pages demotes them (class S).
    /// A written legacy storage binding over direct pages: the bytes it can write become class
    /// S (writer pages, never promoted back).
    void DemoteForLegacyWrite(const Binding& binding, bool is_written, u32 stage, u32 index,
                              bool alias = false);

    /// After every storage binding of a draw (graphics) or dispatch went direct or legacy: a
    /// direct one that overlaps a legacy one, either written, or whose pages a later one demoted,
    /// goes legacy too, so aliases in one draw share one copy.
    void ReconcileDirectAliases(bool graphics);

    /// Counts and logs a direct to legacy handoff over pending direct GPU writes.
    void NoteHandoffPending(DAddr addr, u64 size, const char* what);

    /// D2: a vertex or index buffer whose pages are all direct already (class G/R, none class
    /// S) resolves to a window slice, noted class R for the work recorded now: the draw reads
    /// guest memory itself, in GPU order with the writes before it. Pages are never made direct
    /// here. Null when it stays legacy (counted by reason when some page is direct).
    [[nodiscard]] auto ResolveDirectGeometry(DAddr device_addr, u32 size);

    /// Makes [addr, addr + size)'s pages direct: cached GPU writes to them are downloaded first,
    /// then the buffer cache stops protecting them and re-reads them on every sync.
    /// `walked_generation`: the device mapping generation read before the caller's HostRange or
    /// Resolve. False when a device remap since then changed the range: its unleasable pages are
    /// plain again (retired) and the range must stay legacy.
    [[nodiscard]] bool EnsureDirect(DAddr addr, u64 size, u64 walked_generation);

    /// EDEN_NX2_DIRECT_WHOLE_MARKS=1: every written direct binding counts as written whole.
    static bool DirectWholeMarks();
    /// The bytes from a direct storage binding's base its leases take as written (class G).
    static u32 DirectWrittenBytes(const Binding& binding, bool is_written, u32 written);
    /// A direct storage slot's one admission: its
    /// window slice and write extent, leased at the earliest point the extent is authoritative
    /// and a fallback still exists: graphics at routing (static extent), compute after the
    /// uniform buffers are bound (AdmitComputeStorage). BindDirectStorage only consumes it.
    /// `pass`: update_pass at admission, so an admission of an earlier dispatch or draw is never
    /// bound (a tripwire). It does not tell BufferOperations' repeats apart (update_pass moves
    /// only in DoUpdate*): their freshness comes from every enabled slot being routed (and
    /// graphics admitted) again on each repeat.
    struct DirectAdmission {
        decltype(std::declval<Buffer&>().Handle()) buffer{};
        u64 address{}; ///< Of the window (VkDeviceAddress)
        u64 offset{};  ///< Of the range in the window
        u64 host{};
        u32 written{};
        bool shader_bound{};
        /// EDEN_NX2_COH: coh_bound_proven as AdmitDirectStorage found it (meaningful for a
        /// written compute binding: ComputeWrittenSize ran just before)
        bool bound_proven{};
        u64 pass{};
    };
    std::array<std::array<DirectAdmission, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>
        direct_admissions{};
    /// EDEN_NX2_COH: a direct window bound for writing, with its reach class from the binding
    /// and its admission (CohBindWritten, no buffer copy to inherit into).
    [[gnu::noinline]] void CohBindDirect(const Binding& binding, u64 written_bytes,
                                         const DirectAdmission& admission, u32 stage) noexcept;
    /// Compute slots whose admission was refused: routed legacy until the next fresh update.
    u64 compute_reroute_slots{};
    /// Resolves and leases a direct storage binding (G over DirectWrittenBytes(written), R over
    /// the rest) and fills its slot's admission; false: refused (the missed pages demoted), or
    /// no window. A refusal a device remap raced is resolved and leased once more.
    [[nodiscard]] bool AdmitDirectStorage(const Binding& binding, bool is_written, u32 stage,
                                          u32 index, u32 written, bool shader_bound, u8 flags);
    /// Admits every direct compute storage slot (after BindHostComputeUniformBuffers, with the
    /// extents the shader's bounds give from the bound uniforms). Refused slots are set in
    /// compute_reroute_slots (all of them in one pass); false when any was.
    [[nodiscard]] bool AdmitComputeStorage();
    /// A direct storage binding's leases on `host` (G over its written bytes, R over the rest;
    /// DirectMemory::AccessFlags). False: refused (the pages it missed are demoted, unless
    /// `*raced`: a device remap since `resolved_generation`, nothing demoted).
    [[nodiscard]] bool LeaseDirectStorage(const Binding& binding, u32 written_bytes, u64 host,
                                          u8 flags, u64 resolved_generation = 0,
                                          bool* raced = nullptr);

    /// Binds a direct storage binding from its admission (no resolve, no lease). An admission
    /// of another pass is a tripwire (direct_admission_stale): admitted again here with the
    /// current split, bound as none only if refused (direct_bind_none). A deferred binding's
    /// pointer words are checked once the GPU has run.
    bool BindDirectStorage(const Binding& binding, bool is_written, u32 stage, u32 index,
                           DirectAdmission& admission, const DeferredPointer& deferred);

    /// Deferred pointers (on with direct storage buffers).
    [[nodiscard]] static bool DeferPointers();

    /// Whether TryDirectStorage would bind `binding` direct (without its side effects).
    [[nodiscard]] bool DirectFeasible(const Binding& binding, bool is_written);

    /// After StorageBufferBinding: a deferred binding that can't go direct is made again after
    /// waiting for the pointer word; waits taken anyway are counted by reason.
    void SettleDeferredPointer(Binding& binding, const DeferredPointer& deferred, bool host_base,
                               bool indirect, GPUVAddr* pointer = nullptr,
                               u64* size_word = nullptr);

    /// Waits for the pointer word's pending writes and makes the binding again from it.
    void RemakeDeferred(Binding& binding, const DeferredPointer& deferred,
                        GPUVAddr* pointer = nullptr, u64* size_word = nullptr);

    /// A compute uniform buffer over pending direct GPU writes: streamed from guest memory now,
    /// with the pending ranges copied in on the GPU timeline (after their writers), instead of
    /// waiting for them (the pointer words deferred storage bindings were made from).
    bool BindSnapshotUniform(DAddr device_addr, u32 size, u32 binding_index, const u8*& bytes);

    [[nodiscard]] BufferId FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible);

    /// Drops a binding FindBuffer gave no buffer for although it has an address (past the page
    /// table); returns true then. Logs the first one.
    bool RejectPastPageTable(Binding& binding, const char* kind, size_t stage, u32 index,
                             bool is_written = false);

    [[gnu::cold, gnu::noinline]] static void LogPastPageTable(const char* kind, size_t stage,
                                                              u32 index, DAddr device_addr, u32 size);

    void SynchronizeBufferWrites(Buffer& buffer);

    [[nodiscard]] OverlapResult ResolveOverlaps(DAddr device_addr, u32 wanted_size);

    void JoinOverlap(BufferId new_buffer_id, BufferId overlap_id, bool accumulate_stream_score);

    [[nodiscard]] BufferId CreateBuffer(DAddr device_addr, u32 wanted_size,
                                        bool sparse_compatible);

    void Register(BufferId buffer_id);

    void Unregister(BufferId buffer_id);

    template <bool insert>
    void ChangeRegister(BufferId buffer_id);

    void TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept;

    bool SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size);

    /// Returns true when it recorded a copy into the main command buffer.
    bool UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                      std::span<BufferCopy> copies);

    void ImmediateUploadMemory(Buffer& buffer, u64 largest_copy,
                               std::span<const BufferCopy> copies);

    bool MappedUploadMemory(Buffer& buffer, u64 total_size_bytes, std::span<BufferCopy> copies);

    [[nodiscard]] u8* DirectWritePointer(Buffer& buffer, std::span<const BufferCopy> copies);

    [[nodiscard]] std::optional<Async_Buffer> TryShadowBinding(BufferId buffer_id, DAddr device_addr,
                                                               u32 size, bool is_written,
                                                               bool is_compute, bool& synced);

    void DownloadBufferMemory(Buffer& buffer_id);

    void DownloadBufferMemory(Buffer& buffer_id, DAddr device_addr, u64 size);
    /// The part of a download request [device_addr, device_addr + size) that is the buffer
    /// [buffer_begin, buffer_end)'s: the pages the request touches, inside the buffer.
    [[nodiscard]] static constexpr std::pair<DAddr, DAddr> DownloadDemand(
        DAddr buffer_begin, DAddr buffer_end, DAddr device_addr, u64 size) noexcept {
        return {(std::max)(buffer_begin, Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE)),
                (std::min)(buffer_end,
                           Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE))};
    }
    /// The GPU-written bytes of the pages of [query_addr, query_addr + query_size) as copies out
    /// of the buffer at `buffer_addr` (offsets from it), taken out of the GPU-modified state.
    /// The query must lie inside that buffer.
    void CollectDownloadRanges(DAddr buffer_addr, DAddr query_addr, u64 query_size,
                               boost::container::small_vector<BufferCopy, 1>& copies,
                               u64& total_size_bytes, u64& largest_copy);

    /// Downloads the GPU-written data of several buffers with one wait for the GPU.
    void DownloadBuffersMemory(std::span<const BufferId> buffer_ids);

    /// The latest tick of GPU work that may still write [device_addr, device_addr + size) of
    /// `buffer`, as TransferGpuOwnership judges it: overlapping GPU-modified marks, unfinished
    /// uses of the range (Buffer::RangeUseTick), and pending transfers into it (inline CPU-wins
    /// uploads, query values). 0 when nothing may.
    [[nodiscard]] u64 ReadbackTick(Buffer& buffer, DAddr device_addr, u64 size);

    /// Writes downloaded GPU bytes back to guest memory, except the 64-byte chunks with collected
    /// CPU writes not applied yet: those keep the CPU's bytes, as if the writes had been applied
    /// (inlined over the GPU's, CPU wins) before the download. `pop`: an async download's pop
    /// (pop_pages, pop_masked_chunks instead of rb_masked_chunks).
    void WriteBackDownload(DAddr device_addr, const u8* data, u64 size,
                           const CohDir::Ticket& ticket, bool pop = false);

    void DeleteBuffer(BufferId buffer_id, bool do_not_mark = false);

    /// EDEN_NX2_COH: the reach class of the storage binding about to be marked written
    /// (MarkWrittenBuffer takes and clears them): Binding::size_source, and whether the shader's
    /// own write bound gave the size. Other callers mark exact sizes (the defaults).
    u8 coh_bind_source = 0;
    bool coh_bind_bounded = false;
    /// ... and whether it is a bind of the draw or dispatch being set up (reserved, minted at
    /// its commit) or a standalone write (a copy's destination: minted at once).
    bool coh_bind_op = false;
    /// EDEN_NX2_COH: ComputeWrittenSize's last call evaluated the shader's write bound (the
    /// size it returned is a proven reach, shortened or not).
    bool coh_bound_proven = false;

    /// EDEN_NX2_COH_CENSUS: the read-only shadow's compare found the copy equal to guest memory
    /// over [ro_begin, ro_end) outside the GPU-modified ranges (which it skips).
    [[gnu::noinline]] void CohNoteCompared(const Buffer& buffer, DAddr ro_begin,
                                           DAddr ro_end) noexcept;

    bool EnableGraphicsStorage(size_t stage, size_t ssbo_index, bool is_written);
    struct RootDescriptor {
        GPUVAddr address;
        u64 size;
    };
    /// `pointer`, when given, receives the pointer the binding was made from (0: none).
    /// `deferred`, when given with site.defer: filled when the pointer word was read before a
    /// pending direct GPU write of it had run (binding.deferred).
    /// `size_word`, when given (EDEN_NX2_DRAWPREP_STATS): receives the size word read (0: none,
    /// a native pointer's).
    /// `decode_memo`, when given (EDEN_NX2_SSBO_BIND_MEMO): the slot's last decode, reused for
    /// the same words (still read here) and kept for the next bind.
    template <typename Descriptor = GPUVAddr>
    [[nodiscard]] Binding StorageBufferBinding(Descriptor descriptor, u32 cbuf_index,
                                               bool is_written, bool native_pointer,
                                               StorageBindingSite site,
                                               GPUVAddr* pointer = nullptr,
                                               DeferredPointer* deferred = nullptr,
                                               u64* size_word = nullptr,
                                               SsboDecodeMemo* decode_memo = nullptr) const;
    /// Adds the ssbo_bind_memo_* counts kept since the last call.
    void FlushSsboMemoCounts() const;
    /// EDEN_NX2_SSBO_BIND_MEMO=verify: counts and logs (the first 16) a reused result unlike the
    /// fresh one.
    void NoteSsboBindMemoMismatch(const char* what, u32 stage, u32 index, const Binding& memo,
                                  const Binding& fresh, bool memo_direct, bool fresh_direct) const;

    [[nodiscard]] TextureBufferBinding GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                               PixelFormat format);

    [[nodiscard]] std::span<const u8> ImmediateBufferWithData(DAddr device_addr, size_t size);

    [[nodiscard]] std::span<u8> ImmediateBuffer(size_t wanted_capacity);

    [[nodiscard]] bool HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept;

    [[nodiscard]] Binding& VertexBufferSlot(u32 index);

    [[nodiscard]] const Binding& VertexBufferSlot(u32 index) const;

    void UpdateVertexBufferSlot(u32 index, const Binding& binding);

    void ClearDownload(DAddr base_addr, u64 size);

    void InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                    std::span<const u8> inlined_buffer, bool stored = true);

    Tegra::MaxwellDeviceMemoryManager& device_memory;

    Common::SlotVector<Buffer> slot_buffers;
#ifdef YUZU_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
#else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Buffer, TICKS_TO_DESTROY> delayed_destruction_ring;

    const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect{};
    bool skip_index_binding{};

    u32 last_index_count = 0;

    u32 enabled_vertex_buffers_mask = 0;
    u64 vertex_buffers_serial = 0;
    std::array<Binding, 32> v_buffer{};

    boost::container::small_vector<BufferCopy, 4> upload_copies;

    MemoryTracker memory_tracker;
    Common::RangeSet<DAddr> uncommitted_gpu_modified_ranges;
    /// GPU writes download pages left unqueued over a range an older fence still owed
    /// (GuardOwedGap): that fence's pop does not unmark them.
    Common::RangeSet<DAddr> owed_gap_ranges;

    /// Whether GPU-written buffer ranges are copied back to guest memory at the next fence;
    /// otherwise only when something flushes them (as upstream yuzu below High GPU accuracy).
    /// Not for Switch 2 titles: title 1 had 250-330 MB/s copied back (a fence per compute
    /// dispatch, the fencing thread holding the buffer cache while it wrote them), while its CPU
    /// read GPU-written memory at most 64 times in 200 s (counted with reactive flushing) and
    /// the native MME's DMA reads never touched those pages. Without them a fence costs ~1 us
    /// instead of ~5 and draw setup ~7% less. Pages the guest CPU does read back are copied at
    /// fences through cpu_read_ranges / DownloadsAtFence (no per-title list).
    bool AsyncBufferDownloads() const {
        return gpu_memory == nullptr || !gpu_memory->UsesNativeTiling();
    }

    /// Whether a GPU write to this range is copied back at the next fence. Ranges the guest CPU
    /// has read (Preflushable, set by the first reactive flush) always are: later reads skip the
    /// flush and rely on these downloads, e.g. collision meshes skinned by compute shaders.
    bool DownloadsAtFence(DAddr device_addr, u64 size) noexcept {
        return AsyncBufferDownloads() || memory_tracker.IsRegionPreflushable(device_addr, size);
    }

    /// Download pages: without AsyncBufferDownloads and with reactive flushing (every cached page
    /// read-blocked: a guest read of a page never lands at a fence faults and is flushed or
    /// transferred), a GPU write with a Preflushable page queues only its reader pages for the
    /// next fence (QueueDownload): the Preflushable ones and the CPU-read ones (cpu_read_ranges);
    /// its other pages (gap pages) stay GPU-modified until a flush, an ownership transfer, a CPU
    /// store or an eviction lands them. Without reactive flushing the whole write is queued (any
    /// Preflushable page queues all of it): OoT heavy landed ~18 MB a frame, 4 % of it in reader
    /// pages.
    static bool DownloadPagesOn() {
        return Settings::values.use_reactive_flushing.GetValue();
    }

    /// Whether anything uses the read traps ArmReadTraps arms: they are configured
    /// (Core::Memory::ReadTrapsConfigured; reactive flushing has them off) or the provenance
    /// census traces them (Prov::Enabled). Otherwise ArmReadTraps and ForgetReadTraps return at
    /// once and the memo stays empty.
    bool ReadTrapMemoUsed() const;

    /// GPU writes that are not downloaded at fences: trap the guest CPU's next read of their
    /// pages, which flushes them once and marks them Preflushable (then DownloadsAtFence). Only
    /// the pages of [begin, end) the memo does not cover are armed and added (ForgetReadTraps
    /// punches page holes into it): the cost is the holes', not the window's.
    void ArmReadTraps(DAddr device_addr, u64 size) {
        if (!ReadTrapMemoUsed()) {
            return;
        }
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        boost::container::small_vector<std::pair<DAddr, DAddr>, 4> gaps;
        DAddr cursor = begin;
        const auto add_gap = [&](DAddr lower, DAddr upper) {
            lower = Common::AlignDown(lower, Core::DEVICE_PAGESIZE);
            upper = std::min(Common::AlignUp(upper, Core::DEVICE_PAGESIZE), end);
            if (!gaps.empty() && lower <= gaps.back().second) {
                gaps.back().second = std::max(gaps.back().second, upper);
            } else if (lower < upper) {
                gaps.emplace_back(lower, upper);
            }
        };
        read_trapped_ranges.ForEachInRange(begin, end - begin, [&](DAddr lower, DAddr upper) {
            if (lower > cursor) {
                add_gap(cursor, lower);
            }
            cursor = std::max(cursor, upper);
        });
        if (cursor < end) {
            add_gap(cursor, end);
        }
        for (const auto& [lower, upper] : gaps) {
            read_trapped_ranges.Add(lower, upper - lower);
            inval_trap_pages.Mark(lower, upper - lower);
            device_memory.ArmReadTraps(lower, upper - lower);
        }
    }

    /// Pages the cache marks CPU-modified may go uncached, which drops their read traps
    /// (Memory::RasterizerMarkRegionCached): they leave the memo, so ArmReadTraps arms them again.
    void ForgetReadTraps(DAddr device_addr, u64 size) {
        if (!ReadTrapMemoUsed()) {
            return;
        }
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        read_trapped_ranges.Subtract(begin, end - begin);
        inval_trap_pages.Unmark(begin, end - begin, [](u64) { return false; });
    }

    /// The GPU-modified ranges, with their pages published (Tegra::g_nx2_gpu_modified_pages).
    class PublishedRanges {
    public:
        void Add(DAddr addr, size_t size) {
            if (Tegra::Nx2PublishGpuModified()) {
                Tegra::Nx2MarkGpuModified(addr, size);
            }
            set.Add(addr, size);
        }
        void Subtract(DAddr addr, size_t size) {
            const bool publish = Tegra::Nx2PublishGpuModified();
            const bool removes = publish && set.Intersects(addr, size);
            set.Subtract(addr, size);
            if (publish) {
                if (removes) {
                    clears.fetch_add(1, std::memory_order_release);
                }
                // (a page a recorded constant owes stays published: EDEN_NX2_COH_R1; a bitwise
                // or, no branch)
                Tegra::Nx2UnmarkGpuModified(addr, size, [this](DAddr page, u64 bytes) {
                    return set.Intersects(page, static_cast<size_t>(bytes)) |
                           Coh::R1Overlaps(page, bytes);
                });
            }
        }
        void Clear() {
            set.Clear();
            if (Tegra::Nx2PublishGpuModified()) {
                clears.fetch_add(1, std::memory_order_release);
                Tegra::Nx2ClearGpuModifiedPages();
            }
        }
        /// Draw prep: changes after every removal of GPU-modified bytes (Add only adds): a range
        /// found GPU-modified stays so while it is the same, readable without the lock.
        [[nodiscard]] u64 Clears() const {
            return clears.load(std::memory_order_acquire);
        }
        [[nodiscard]] bool Intersects(DAddr addr, size_t size) const {
            return set.Intersects(addr, size);
        }
        template <typename Func>
        void ForEachInRange(DAddr addr, size_t size, Func&& func) const {
            set.ForEachInRange(addr, size, std::forward<Func>(func));
        }

    private:
        Common::RangeSet<DAddr> set;
        std::atomic<u64> clears{};
    };

    Common::RangeSet<DAddr> read_trapped_ranges;
    /// EDEN_NX2_INVAL_SKIP: the 4 KiB pages read_trapped_ranges covers (under mutex).
    InvalSkip::PageFlags inval_trap_pages{InvalSkip::TrapBit};
    PublishedRanges gpu_modified_ranges;
    /// GPU-modified marks whose command buffer may not have run yet (TransferGpuOwnership).
    struct GpuMark {
        DAddr begin;
        DAddr end;
        u64 tick;
    };
    std::vector<GpuMark> gpu_marks;
    /// Per compute storage binding: its StorageBufferDescriptor::written_bound (null: none) and
    /// the pointer the binding was made from, evaluated after the uniform buffers are bound.
    struct ComputeWriteBound {
        const std::vector<u32>* program;
        GPUVAddr pointer;
        /// The uniform word the binding's pointer was read from (StorageBufferDescriptor).
        u32 cbuf_index;
        u32 cbuf_offset;
    };
    std::array<ComputeWriteBound, NUM_COMPUTE_STORAGE_BUFFERS> compute_write_bounds{};
    /// Per native storage binding with a StorageBufferDescriptor::read_bound (stage 5: compute):
    /// the program, the pointer the binding was made from, its uniform word, and the bytes its
    /// constant-offset accesses reach past the pointer (static_size). The census sizes a
    /// writer's read reach from it (ProvableWriterReach).
    struct ReadBoundSite {
        const std::vector<u32>* program{};
        GPUVAddr pointer{};
        u32 cbuf_index{};
        u32 cbuf_offset{};
        u32 static_size{};
    };
    std::array<std::array<ReadBoundSite, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>
        read_bound_sites{};
    /// EDEN_NX2_SGATE_LOG: the shader hash of each storage binding (stage 5: compute).
    std::array<std::array<u64, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1> sgate_hashes{};
    /// Deferred pointers of the storage bindings (Binding::deferred), by stage and index.
    std::array<std::array<DeferredPointer, NUM_STORAGE_BUFFERS>, NUM_STAGES> deferred_pointers{};
    std::array<DeferredPointer, NUM_COMPUTE_STORAGE_BUFFERS> compute_deferred_pointers{};
    /// EDEN_NX2_SSBO_BIND_MEMO: each storage slot's memos (stage 5: compute) and its
    /// ssbo_bind_memo_* counts (SsboMemoCount), added at Unbind*StorageBuffers (an atomic add
    /// per bind would cost what it saves).
    std::array<std::array<SsboDecodeMemo, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>
        ssbo_decode_memos{};
    std::array<std::array<SsboDirectMemo, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>
        ssbo_direct_memos{};
    std::array<std::array<SsboMemoBackoff, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>
        ssbo_memo_backoffs{};
    mutable std::array<u32, 7> ssbo_bind_memo_counts{};
    /// StorageHostBases / ComputeStorageHostBases.
    std::array<std::array<u32, NUM_STORAGE_BUFFERS>, NUM_STAGES> storage_host_bases{};
    std::array<u32, NUM_COMPUTE_STORAGE_BUFFERS> compute_storage_host_bases{};
    /// Some binding of the dispatch has a written_bound to evaluate.
    bool compute_write_bound_any{};
    /// EDEN_NX2_GPU_CENSUS: each native compute storage binding's provable reach (none: unknown),
    /// for the dispatch hazard census.
    std::array<std::optional<u64>, NUM_COMPUTE_STORAGE_BUFFERS> compute_census_reach{};
    /// The bytes each compute uniform buffer of the dispatch holds, for the write bounds
    /// (ComputeWrittenSize, read by AdmitComputeStorage after every uniform bind): the streamed
    /// snapshot, or (cached) guest memory's bytes copied right after the cached buffer was
    /// synchronized, which it holds where they are not GPU-written. Known imprecision (predates
    /// the direct leases, legacy marks share it): a later bind of the dispatch may still queue an
    /// upload into the cached range.
    struct ComputeUniformView {
        const u8* bytes;
        bool cached;
        DAddr device_addr;
        u32 size;
        BufferId buffer_id;
    };
    std::array<ComputeUniformView, NUM_COMPUTE_UNIFORM_BUFFERS> compute_uniform_views{};
    std::array<std::vector<u8>, NUM_COMPUTE_UNIFORM_BUFFERS> compute_uniform_copies;
    /// The word at `offset` of compute uniform buffer `index` exactly as the dispatch reads it, or
    /// nothing when that is not known (disabled, past its size, GPU-written or CPU-dirty).
    std::optional<u32> ComputeUniformWord(u32 index, u32 offset);
    /// Bytes from a written compute storage binding's base its shader can write. `shader_bound`
    /// (if given): whether the shader bounds them below the binding's size (constant-offset
    /// writes or the dispatch's write bound).
    u32 ComputeWrittenSize(u32 index, const Binding& binding, bool current = false,
                           bool* shader_bound = nullptr);
    /// The word a stage's uniform buffer `index` (stage 5: compute) holds at `offset` as the draw
    /// or dispatch being prepared will see it: read from guest memory through the binding the
    /// Update*Buffers pass resolved (the host views are only bound after it). Nothing when
    /// unknown (GPU-written, pending GPU data, out of range).
    std::optional<u32> CurrentUniformWord(u32 stage, u32 index, u32 offset);
    /// The read reach's uniform words (SDR N4): as CurrentUniformWord, but a uniform buffer with no
    /// GPU-written byte, pending direct write or queued GPU data anywhere in it (checked once an
    /// update pass) is read straight from guest memory.
    std::optional<u32> ReachUniformWord(u32 stage, u32 index, u32 offset);
    struct UniformClean {
        DAddr addr{};
        u32 size{};
        u64 pass{};
        bool clean{};
    };
    std::array<std::array<UniformClean, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES + 1>
        uniform_clean{};
    u64 update_pass{1}; ///< DoUpdateGraphicsBuffers / DoUpdateComputeBuffers calls
    /// A written binding's provable reach: its write reach (written_size / the dispatch's write
    /// bound) and read reach (read_bound, current uniforms) both bounded; the larger one, at
    /// most its size. Perf runs also count the sizing (sw_* counters). A binding not `written`
    /// has no write reach: its read reach alone.
    std::optional<u64> ProvableWriterReach(const Binding& binding, u32 stage, u32 index,
                                           bool written = true);
    /// Census (perf runs): a writer over class S with a provable reach, the other bindings of
    /// the draw over its pages by kind (alias_reach_*: on the proven reach; alias_guess_*: only
    /// on the guessed range).
    void MeasureWriterAliases(const Binding& binding, u32 stage, u32 index);
    /// D3.3 S5: shadow writers' write-backs, recorded after the draw/dispatch (FlushWriteBacks).
    /// The cache buffer's handle and offset taken at bind (a join or delete before the copy
    /// can't change what the draw's descriptors wrote; deleted buffers die delayed).
    /// The bind is the write-back's one admission: its window slice (window, window_offset,
    /// host) leased there, the device mapping generation its snapshot was taken under. The flush
    /// only records into that slice and publishes the pending write.
    struct WriteBack {
        decltype(std::declval<Buffer&>().Handle()) handle;
        u64 offset;
        DAddr addr;
        decltype(std::declval<Buffer&>().Handle()) window;
        u64 window_offset;
        u64 host; ///< The backing the bind leased (the write-back goes there, not to addr's now)
        u64 generation;
        u32 size;
    };
    boost::container::small_vector<WriteBack, 4> pending_writebacks;
    /// Shadow writer bind: resolve, G over its written bytes before the snapshot, a sync without
    /// demote, all under one device mapping generation (one retry). False when that failed
    /// (refused, no window, outside a record window, a remap raced twice): nothing pending, the
    /// binding takes the legacy written path (sync, GPU-written marks).
    [[nodiscard]] bool BindShadowWriter(Buffer& buffer, const Binding& binding, u32 written);

public:
    /// After a draw (graphics: a forced render pass break) or dispatch was recorded.
    void FlushWriteBacks(bool graphics);
    /// Write-backs of a draw/dispatch bound but never recorded: no shader wrote the copy, guest
    /// memory keeps its bytes (also those stored after the lease ended).
    void CancelWriteBacks();
    [[nodiscard]] bool HasWriteBacks() const noexcept {
        return !pending_writebacks.empty();
    }

private:

public:
    /// After a draw's or dispatch's bindings, before direct_written_ranges is cleared.
    void RefreshRedemotedDirectWrites();

private:
    /// EDEN_NX2_PARAM_FLUSH_TRACE: stage of the storage binding being marked (5 compute, ~0 other).
    u32 nx2_mark_stage{~0U};
    void NoteGpuMark(DAddr device_addr, u64 size);
    std::function<void(DAddr, u64&, bool)> pending_cpu_chunks;

    /// Early submit: device ranges a CPU readback had to
    /// wait or submit for. A GPU write marked over one asks the scheduler to submit once the
    /// work is recorded, so the GPU runs it while this thread goes on and the readback finds it
    /// done or nearly. Any readback of a range keeps it; one no readback touched for
    /// READBACK_HOT_FRAMES frames goes. At most READBACK_HOT_RANGES (the oldest makes room).
    struct ReadbackHotRange {
        DAddr begin;
        DAddr end;
        u64 frame; ///< Last readback over it
    };
    static constexpr size_t READBACK_HOT_RANGES = 16;
    static constexpr u64 READBACK_HOT_FRAMES = 256;
    static constexpr u32 EARLY_SUBMITS_PER_FRAME = 8;
    std::array<ReadbackHotRange, READBACK_HOT_RANGES> readback_hot{};
    size_t readback_hot_count{};
    u64 readback_frame{};
    u32 early_submit_requests{};
    /// A readback of [begin, end): keeps overlapping ranges hot, and adds it when it `waited`.
    void NoteReadbackRange(DAddr begin, DAddr end, bool waited);
    std::deque<Common::RangeSet<DAddr>> committed_gpu_modified_ranges;
    /// Buffer pages the guest CPU reads (NoteCpuRead). Without AsyncBufferDownloads, GPU writes
    /// to them are still copied back at fences: Pokemon Pokopia builds its sky, fog and exposure
    /// constants from values the GPU computes, and drew a black, flickering sky without them.
    /// Copying every GPU-written range back instead (each written native storage binding is an
    /// 8 MiB window) dropped it from 60 to about 42 frames a second.
    Common::RangeSet<DAddr> cpu_read_ranges;

    /// Queues the parts of a GPU write to [addr, addr + size) that are copied back at the next
    /// fence. `location`: the write's site for the download census.
    void QueueDownload(DAddr addr, u64 size,
                       std::source_location location = std::source_location::current()) {
        const bool census = GpuCensus::On();
        if (DownloadsAtFence(addr, size)) {
            // Some page is Preflushable (gc_dlp_*: the bytes in Preflushable pages, and those
            // neither Preflushable nor CPU-read: the gap pages). DownloadPagesOn: only the reader
            // pages are queued.
            const bool split = !AsyncBufferDownloads();
            const bool pages = split && DownloadPagesOn();
            if (split && (pages || census)) [[unlikely]] {
                const DAddr end = addr + size;
                boost::container::small_vector<std::pair<DAddr, DAddr>, 8> queued;
                u64 preflushable_bytes = 0;
                u64 preflushable_pages = 0;
                const auto queue = [&](DAddr start, DAddr stop, bool cpu_read) {
                    start = (std::max)(start, addr);
                    stop = (std::min)(stop, end);
                    if (start >= stop) {
                        return;
                    }
                    if (!cpu_read) {
                        preflushable_bytes += stop - start;
                        preflushable_pages +=
                            (Common::AlignUp(stop, Core::DEVICE_PAGESIZE) -
                             Common::AlignDown(start, Core::DEVICE_PAGESIZE)) /
                            Core::DEVICE_PAGESIZE;
                    }
                    if (pages) {
                        if (census) {
                            CensusQueuedDownload(start, stop - start, cpu_read, location);
                        }
                        uncommitted_gpu_modified_ranges.Add(start, stop - start);
                        owed_gap_ranges.Subtract(start, stop - start); // queued: lands newest
                        if (census) {
                            // Queued whole pages land at the fence: no gap pages (a page the
                            // switch-off prediction keeps is landed by the whole-range rule).
                            GpuCensus::GapPagesClear(start, stop - start, true);
                        }
                    }
                    queued.emplace_back(start, stop);
                };
                memory_tracker.ForEachPreflushableRange(
                    addr, size, [&](DAddr start, u64 bytes) { queue(start, start + bytes, false); });
                cpu_read_ranges.ForEachInRange(
                    addr, size, [&](DAddr start, DAddr stop) { queue(start, stop, true); });
                std::ranges::sort(queued);
                u64 gap_bytes = 0;
                u64 gap_pages = 0;
                const auto gap = [&](DAddr start, DAddr stop) {
                    gap_bytes += stop - start;
                    gap_pages += (Common::AlignUp(stop, Core::DEVICE_PAGESIZE) -
                                  Common::AlignDown(start, Core::DEVICE_PAGESIZE)) /
                                 Core::DEVICE_PAGESIZE;
                    if (pages) {
                        GuardOwedGap(start, stop);
                        ArmReadTraps(start, stop - start);
                    }
                    if (census) {
                        GpuCensus::GapPagesSet(start, stop - start); // the tripwire's gap pages
                    }
                };
                DAddr cursor = addr;
                for (const auto& [start, stop] : queued) {
                    if (start > cursor) {
                        gap(cursor, start);
                    }
                    cursor = (std::max)(cursor, stop);
                }
                if (cursor < end) {
                    gap(cursor, end);
                }
                if (census) {
                    GpuCensus::Add(GpuCensus::Key::DlpQueuedBytes, preflushable_bytes);
                    GpuCensus::Add(GpuCensus::Key::DlpQueuedPages, preflushable_pages);
                    GpuCensus::Add(GpuCensus::Key::DlpOldOnlyBytes, gap_bytes);
                    GpuCensus::Add(GpuCensus::Key::DlpOldOnlyPages, gap_pages);
                }
                if (pages) {
                    return;
                }
            }
            if (census) [[unlikely]] {
                CensusQueuedDownload(addr, size, false, location);
            }
            uncommitted_gpu_modified_ranges.Add(addr, size);
            if (!owed_gap_ranges.Empty()) [[unlikely]] {
                owed_gap_ranges.Subtract(addr, size); // queued: lands the newest bytes
            }
            return;
        }
        const bool guard = !AsyncBufferDownloads() && DownloadPagesOn();
        DAddr cursor = addr;
        cpu_read_ranges.ForEachInRange(addr, size, [&](DAddr start, DAddr end) {
            if (census) [[unlikely]] {
                CensusQueuedDownload(start, end - start, true, location);
            }
            uncommitted_gpu_modified_ranges.Add(start, end - start);
            if (!owed_gap_ranges.Empty()) [[unlikely]] {
                owed_gap_ranges.Subtract(start, end - start);
            }
            if (guard && start > cursor) [[unlikely]] {
                GuardOwedGap(cursor, start); // also a write with no Preflushable page
            }
            cursor = (std::max)(cursor, end);
        });
        if (guard && cursor < addr + size) [[unlikely]] {
            GuardOwedGap(cursor, addr + size);
        }
        ArmReadTraps(addr, size);
    }

    /// DownloadPagesOn: a GPU write left unqueued over [start, stop) while an older fence still
    /// owes a copy of it (committed or popping: queued whole before the switch turned on, ab).
    /// That pop lands the older bytes; its unmark must not drop the range from
    /// gpu_modified_ranges under this write (PopAsyncBuffers skips owed_gap_ranges). Kept until
    /// a flush, transfer, CPU store or eviction lands the range (ClearDownload).
    void GuardOwedGap(DAddr start, DAddr stop) {
        bool owed = false;
        async_downloads.ForEachInRange(start, stop - start,
                                       [&](DAddr, DAddr, s32) { owed = true; });
        owed = owed || std::ranges::any_of(committed_gpu_modified_ranges, [&](const auto& ranges) {
                   return ranges.Intersects(start, stop - start);
               });
        if (owed) {
            owed_gap_ranges.Add(start, stop - start);
            if (GpuCensus::On()) [[unlikely]] {
                GpuCensus::Add(GpuCensus::Key::DlpOwedGapBytes, stop - start);
            }
        }
    }

    /// The download census: the bytes of [addr, addr + size) not queued yet, by mark site.
    void CensusQueuedDownload(DAddr addr, u64 size, bool cpu_read, std::source_location location) {
        u64 queued = 0;
        uncommitted_gpu_modified_ranges.ForEachInRange(
            addr, size, [&](DAddr start, DAddr end) { queued += end - start; });
        if (queued < size) {
            const u64 cs_hash = nx2_mark_stage == 5
                                    ? Core::g_nx2_current_cs_hash.load(std::memory_order_relaxed)
                                    : 0;
            GpuCensus::NoteDownloadMark(location, nx2_mark_stage, cpu_read, addr, size,
                                        size - queued, cs_hash);
        }
    }

    // Async Buffers
    Common::OverlapRangeSet<DAddr> async_downloads;
    std::deque<std::optional<Async_Buffer>> async_buffers;
#ifdef NX2_COH_DIAG
    struct RefreshRead {
        Async_Buffer staging;
        u64 tick;
        size_t size;
        std::shared_ptr<CohDir::DiscardSample> sample;
    };
    std::vector<RefreshRead> refresh_reads;
#endif
    struct PendingCopy {
        BufferCopy copy;
        CohDir::Ticket ticket;
    };
    std::deque<boost::container::small_vector<PendingCopy, 4>> pending_downloads;
    /// Per pending_downloads entry: the ranges it still owes guest memory (its copies, less what
    /// ClearDownload dropped since): the pop lands and subtracts only these, not whatever
    /// async_downloads holds for its copies (an entry a later fence added after a DeleteAll).
    std::deque<Common::RangeSet<DAddr>> pending_download_owed;
    std::optional<Async_Buffer> current_buffer;

    std::deque<Async_Buffer> async_buffers_death_ring;

    size_t immediate_buffer_capacity = 0;
    Common::ScratchBuffer<u8> immediate_buffer_alloc;

    struct LRUItemParams {
        using ObjectType = BufferId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;
    VirtualRangeCache virtual_ranges;
    std::vector<MultiRangeSegment> graphics_segments;
    std::vector<MultiRangeSegment> compute_segments;
    u64 frame_tick = 0;
    u64 total_used_memory = 0;
    u64 buffer_bytes = 0; ///< The buffers' own size (total_used_memory may be the device's)
    u64 minimum_memory = 0;
    u64 critical_memory = 0;
    BufferId inline_buffer_id;
#ifdef YUZU_LEGACY
    bool immediately_free = false;
#endif

    // Covers the device address space (MaxwellDeviceTraits::device_virtual_bits).
    std::array<BufferId, ((1ULL << 36) >> CACHING_PAGEBITS)> page_table;

    Common::ScratchBuffer<u8> tmp_buffer;

    /// EDEN_NX2_DRAWPREP_STATS: the last uniform buffer copy of each stage and slot.
    struct UniformCopyStat {
        DAddr device_addr{};
        u32 size{};
        u64 tick{};
        std::array<u8, DEFAULT_SKIP_CACHE_SIZE> bytes{};
    };
    std::unique_ptr<std::array<std::array<UniformCopyStat, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>>
        uniform_copy_stats;

    /// EDEN_NX2_DRAWPREP_STATS: each storage slot's words at its bind (StorageBufferBinding's
    /// pointer and size words, the write flag) and what its previous resolve saw (stage 5:
    /// compute; NoteSsboResolve).
    struct SsboResolveStat {
        GPUVAddr pointer{};
        u64 size_word{};
        bool written{};
        GPUVAddr last_pointer{};
        u64 last_size_word{};
        bool last_written{};
        bool resolved{}; ///< A previous resolve's fields are set
        size_t gpu_id{};
        u64 gpu_generation{};
        u64 device_generation{};
        u64 direct_generation{};
    };
    std::unique_ptr<
        std::array<std::array<SsboResolveStat, NUM_COMPUTE_STORAGE_BUFFERS>, NUM_STAGES + 1>>
        ssbo_resolve_stats;
    /// EDEN_NX2_DRAWPREP_STATS (ssbo_resolve_*): storage resolves counted for the one-in-64
    /// sample; while a sampled one runs (ssbo_resolve_timed), whether it took TryDirectStorage's
    /// demoted branch and the ns of that branch's stats bookkeeping (left out of its time); per
    /// stage (5: compute), the slots whose sampled resolve was demoted (their host bind is timed).
    u32 ssbo_resolve_sample{};
    bool ssbo_resolve_timed{};
    bool ssbo_resolve_demoted{};
    u64 ssbo_resolve_excluded_ns{};
    std::array<u64, NUM_STAGES + 1> ssbo_resolve_demoted_binds{};
};

} // namespace VideoCommon
