// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>
#include <chrono>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <thread>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/awake_mutex.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/nx2_early_done.h"
#include "video_core/nx2_conflicts.h"
#include "video_core/nx2_loose_stores.h"
#include "video_core/nx2_store_beside.h"
#include "common/nx2_direct_hook.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

/// Direct guest memory (direct storage buffers, on with the hypervisor;
/// VideoCommon::Nx2Direct): windows, VkBuffers imported over parts of the guest DRAM backing
/// (VK_EXT_external_memory_host, a NoCopy Metal buffer on KosmicKrisp), and the GPU writes
/// recorded into them that may not have run yet.
/// Recording thread only, except the ownership waits of the guest CPU (WaitOwnership) and the
/// releaser thread.
///
/// Ownership (demand):
/// - class G, GPU-written: the pages are protected for every guest access from the record-time
///   mark until the writing tick has really completed; an access meanwhile faults and waits for
///   exactly that tick (an early submit if it is unsubmitted).
/// - class R, GPU-read: write-protected while reads are in flight; a write fault waits and demotes
///   the range to class S (the legacy copy, sticky).
/// Revocations are acknowledged by every vCPU before the GPU work is submitted (or a fence the
/// guest sees); completed GPU-written ranges are unprotected by the releaser thread, read-only
/// ones stay armed (sticky, up to EDEN_NX2_DIRECT_STICKY_MB) until a guest write lifts its page.
///
/// Bookkeeping (D3.4): lock-free max-tick trees (pending writes by device
/// address; GPU reads and writes by backing page) and the protection state per backing page
/// under owned_mutex, which the recording thread takes only for ranges not known to be armed.
class DirectMemory {
public:
    /// Why a binding was not bound direct (the direct_fallback_* counters).
    enum class Fallback : u8 {
        Unavailable,   ///< No VK_EXT_external_memory_host, or no backing yet
        Unmapped,      ///< A page of the range has no memory
        NonContiguous, ///< The range is not one host range (device or host side)
        OutsideBacking,///< The host range is not in the DRAM backing
        TooLarge,      ///< Over maxBufferSize
        Import,        ///< Importing the host range failed
        Cap,           ///< Over EDEN_NX2_DIRECT_MAX_MB with nothing to retire
        Unleasable,    ///< A page of the range belongs to a process no lease protects
        Count,
    };

    /// Where a direct range is in its window.
    /// Before a transfer into a window recorded elsewhere (an image readback): earlier reads and
    /// writes of window memory (shaders, slice copies) are done.
    void RecordTransferBarrier();

    struct Slice {
        VkBuffer buffer{};
        VkDeviceAddress address{}; ///< Of the window (offset 0)
        u64 offset{};              ///< Of the range in the window
        u64 host{};                ///< Host address of the range (the hazard key)
    };

    /// A storage binding made from pointer words a pending GPU write may still change (deferred
    /// pointer): once the GPU has run the work recorded with it, the words are read again.
    struct PointerCheck {
        u64 tick{};           ///< Set by NotePointerCheck
        DAddr slot{};         ///< Device address of the pointer word
        u64 pointer{};        ///< The pointer the binding was made from
        u64 next_word{};      ///< The word after it then (the NVN size, unless native)
        u64 bound_begin{};    ///< GPU address range bound
        u64 bound_end{};
        u32 reach{};          ///< Bytes the shader reaches from the aligned pointer
        u32 alignment{};      ///< Storage buffer alignment (set by NotePointerCheck)
        bool native{};        ///< The word after the pointer is no size
        bool written{};
        u64 present{};
    };

    explicit DirectMemory(const Device& device, Scheduler& scheduler);
    ~DirectMemory();

    DirectMemory(const DirectMemory&) = delete;
    DirectMemory& operator=(const DirectMemory&) = delete;

    /// Takes the DRAM backing from the device memory; direct bindings work from then on.
    void Init(Tegra::MaxwellDeviceMemoryManager& device_memory);

    [[nodiscard]] bool Available() const noexcept {
        return available;
    }

    /// The host range of device memory [addr, addr + size): one contiguous range in the DRAM
    /// backing, else nullptr and the reason. Does not read the memory. `heal`: direct bits over
    /// unleasable pages it finds are retired, counted and logged (false: a probe without side
    /// effects, BufferCache::DirectFeasible).
    [[nodiscard]] const u8* HostRange(DAddr addr, u64 size, Fallback& why, bool heal = true) const;

    /// The window slice over host [host, host + size), created on first use, used by work
    /// recorded now. `required`: the range is direct already, so the live cap gives way.
    [[nodiscard]] std::optional<Slice> Acquire(const u8* host, u64 size, bool required, Fallback& why);

    /// HostRange + Acquire for device memory [addr, addr + size), remembered per (range, mapping
    /// generation) until a window retires: bindings resolve once a draw, not twice, and repeats
    /// across draws cost one table probe.
    [[nodiscard]] std::optional<Slice> Resolve(DAddr addr, u64 size, bool required,
                                               Fallback& why);

    /// A GPU write into device memory [addr, addr + size) recorded now (or about to be).
    void NoteGpuWrite(DAddr addr, u64 size);
#ifdef NX2_COH_DIAG
    void NotePointerHole(DAddr addr);
#endif
    /// X: includes unsubmitted and lifted writes. No refresh or recorder wait.
    [[nodiscard]] bool WindowWritePending(u64 covered = 0);
    /// EDEN_NX2_EARLY_DONE: may a "done" be told now although window writes are under way? Yes if each of them goes to pages
    /// closed to all cores that nobody reads round the closing, and no raw store is running. No page is opened to reads while a
    /// write stamped on it is not done, so the answer stays true until the caller tells. A yes leaves a submit owed for
    /// the open tick. Recording thread only; @pre no lock of a cache is held.
    /// `in_line`: asked for a done that is queued behind another one and told later. It counts as told from this look on.
    [[nodiscard]] bool TellEarly(bool in_line);
    /// A new "done": it may look for a running store to end once more (StoreEnds), however often it asks. Recording thread.
    void NewDone() {
        looked = {};
    }
    /// ... although saves are still owed to these backing pages (ascending): closes them to reads first. The saves are recorded, and
    /// nothing else is owed but window writes. A page left closed by a refusal opens by itself: who looks waits and opens it.
    [[nodiscard]] bool TellOverSaves(std::span<const u64> pages);
    /// Common::EarlyDone::g_window_promised.
    [[nodiscard]] bool WindowPromised(u64 page);
#ifdef NX2_COH_DIAG
    /// RasterizerInterface::NoteRelease. `where`: 0 the first page of a semaphore region, 1 its second, 2 any other word. / A core comes to a shut page.
    void NoteRelease(u32 where, DAddr addr, u32 size, bool held);
    void NoteReleaseRead(u64 page, u64 place, u32 bytes, u64 pc);
    /// NoteLanded, RecordedSoFar of the RasterizerInterface. / A core has opened a page, perhaps its neighbours too.
    void NoteLanded(u64 writes, u64 tick, bool counter);
    [[nodiscard]] std::pair<u64, u64> RecordedSoFar();
    void NoteOpened();
#endif
    /// For a core that reads a shut page, holding nothing: waits until no window write is under way there that was promised when it asked.
    /// False when emulation stops.
    [[nodiscard]] bool WaitPromised(u64 page);
    /// Held by a core that has waited once and found newer writes announced on its page: no "done" is told early until it is in, so what is
    /// announced rises at most once more and its wait ends.
    class ReaderHold {
    public:
        explicit ReaderHold(DirectMemory& direct_) : direct{direct_} {
            direct.readers_let_in.fetch_add(1, std::memory_order_seq_cst);
        }
        ~ReaderHold() {
            direct.readers_let_in.fetch_sub(1, std::memory_order_seq_cst);
        }
        ReaderHold(const ReaderHold&) = delete;
        ReaderHold& operator=(const ReaderHold&) = delete;

    private:
        DirectMemory& direct;
    };

    /// The open record window closes after a submit inside it (Scheduler::RegisterOnWindowLifted):
    /// the writes noted in it are stamped again, at the tick they were recorded in at the latest.
    void LiftWindowWrites();

    /// Whether a recorded GPU write into the range may not have run yet.
    [[nodiscard]] bool WritePending(DAddr addr, u64 size);
    /// Whether the chip has written there through a window since the picture before this one began. By whole pages, so a hint: nothing right or wrong
    /// may hang on it. Recording thread.
    [[nodiscard]] bool WrittenLately(DAddr addr, u64 size) const;
    /// The largest pending (recorded, not yet run) GPU write tick over device [addr, addr + size),
    /// or 0. Any thread.
    [[nodiscard]] u64 PendingWriteTick(DAddr addr, u64 size);
    /// From any thread, lock-free (atomics only): no recorded GPU write into the range is
    /// pending. False when unsure (WritePending's slow paths).
    [[nodiscard]] bool WritesQuiet(DAddr addr, u64 size) const;
    /// From any thread, lock-free but for the pend tree's span lists: whether a recorded GPU
    /// write into the range is still pending, as WritePending would answer; nullopt when a tick
    /// only its slow path can place (a late span) decides. `why` gets the
    /// RasterizerInterface::DirectQuiet* bits of why WritesQuiet did not answer.
    [[nodiscard]] std::optional<bool> FrontWritePending(DAddr addr, u64 size, u32& why) const;

    /// Waits until every recorded GPU write into the range has run (submitting if needed).
    [[nodiscard]] bool WaitWrites(DAddr addr, u64 size);

    /// Such a read of bytes of the range may not have run yet. Recording thread.
    [[nodiscard]] bool WindowReadPending(DAddr addr, u64 size);

    /// The next writes into the range are submitted early (NoteGpuWrite), so the GPU has run them
    /// by the time they are read.
    void NoteHotRead(DAddr addr, u64 size);

    /// The parts [begin, end) of [addr, addr + size) that recorded GPU writes which may not
    /// have run yet cover.
    [[nodiscard]] std::vector<std::pair<DAddr, DAddr>> PendingWritesIn(DAddr addr, u64 size);

    /// Checks a deferred storage binding's pointer words once the work recorded now has run
    /// (on the releaser thread): a moved pointer is CRITICAL.
    void NotePointerCheck(PointerCheck check);

    /// Pointer words that changed under a deferred binding (sticky): bindings made from them
    /// wait for their writers instead.
    [[nodiscard]] bool SlotMoving(DAddr slot) {
        if (!any_moving.load(std::memory_order_acquire)) [[likely]] {
            return false;
        }
        std::scoped_lock lock{pointer_mutex};
        return moving_slots.contains(slot);
    }

    /// Retires and destroys windows, forgets finished writes, samples the gauges.
    void TickFrame();

    /// Records a copy of `size` bytes from `src` (offset `src_offset`) into a slice, with full
    /// barriers around it: a GPU-timeline write into direct memory (inline data, DMA).
    void RecordCopyToSlice(VkBuffer src, u64 src_offset, const Slice& dst, u64 size);

    /// Records a copy of `size` bytes from a slice into `dst` (offset `dst_offset`), barriered
    /// like RecordCopyToSlice: a GPU-timeline read of direct memory after its writers.
    void RecordCopyFromSlice(const Slice& src, u64 size, VkBuffer dst, u64 dst_offset);

    /// Records a 32-bit fill of a slice (DMA clears), barriered like RecordCopyToSlice.
    void RecordFillSlice(const Slice& dst, u64 size, u32 value);

    /// Demand ownership: GPU work recorded now writes (class G) or reads (class R) device memory
    /// [addr, addr + size), one host range. Protects its pages until that work completed; the
    /// revocation counts once AcknowledgeProtection ran. `exact`: the GPU may access every byte
    /// (a known reach); false for a native binding's guessed size (SDR: a fault there does not
    /// prove the GPU reads the byte).
    /// Who asked for a lease (D3.3 S0 lease-origin counters lease_{r,g}_kib_<origin>).
    enum class LeaseOrigin : u8 {
        Storage,      ///< Direct storage bindings
        Uniform,      ///< Direct uniform buffers
        Geometry,     ///< Direct vertex/index/indirect ranges
        UniformPatch, ///< Uniform snapshots' GPU patches (pending direct writes read)
        ObtainRead,   ///< ObtainDirectRead users (native indirect reads, DMA image uploads)
        GuestWrite,   ///< WriteGuest/CommitGuestWrite: inline data and others
        DmaSource,    ///< DMA copy sources
        DmaDest,      ///< ... DMA copy/clear and image-to-buffer destinations
        Query,        ///< ... query values
        Snapshot,     ///< ... native indirect (pusher-side) snapshots
        Count,
    };
    /// `host`: the host address of `addr` the caller resolved (its window slice's): the lease is
    /// verified on exactly that backing. False
    /// when it could not be installed there (a page remapped, unmapped, aliased, not the leased
    /// process's): nothing may be recorded over the range then, the caller falls back, and the
    /// pages it missed are demoted (direct_refused_lease). `flags`: AccessFlags.
    enum AccessFlags : u8 {
        /// EDEN_NX2_DIRECT_TEST=nolease may refuse it (not for a caller with no fallback left).
        AccessRefusable = 1,
        /// A compute storage admission (BufferCache::AdmitComputeStorage):
        /// EDEN_NX2_DIRECT_TEST=noleasebind may refuse it.
        AccessBind = 2,
        /// The recorder checked this storage slice in this open operation (rule A).
        AccessWindowChecked = 4,
#ifdef NX2_COH_DIAG
        AccessEndGuessed = 8, ///< A write whose end nobody has proven (StoreBeside). Changes nothing
#endif
    };
#ifdef NX2_COH_DIAG
    /// StoreBeside. The next read lease ends after so many bytes, said by the program's read bound (its lease is a guess). Recording thread.
    std::optional<u64> known_read_bytes;
    /// A store has waited lately at a page of the range.
    [[nodiscard]] bool StoresMetAt(u64 host, u64 size) const;
    /// A binding over a hot page (CpuHotIn) becomes a copy.
    void CountHotCopy(DAddr addr, u64 size, bool written);
#endif
    /// `resolved_generation` (0: none): the device mapping generation sampled before the
    /// caller's Resolve. A refusal while it has moved since (or was odd) may be a remap between
    /// the resolve and the lease, not a lease the range cannot have: nothing is demoted,
    /// `*raced` is set (when given) and the caller resolves again.
    [[nodiscard]] bool NoteGpuAccess(DAddr addr, u64 size, u64 host, bool write, bool exact = true,
                                     LeaseOrigin origin = LeaseOrigin::Storage,
                                     u8 flags = AccessRefusable, u64 resolved_generation = 0,
                                     bool* raced = nullptr);
    /// Backing lifetime (Common::Nx2Direct::g_backing_changed):
    /// who maps DRAM backing [offset, offset + size) changes. Lock-free gate on the granules'
    /// owned counts; a MappingAlias takes the direct device pages over it out of direct. Under owned_mutex: RevalidateLeases, then the void: the disarm bump,
    /// a fence and the access memo void, settled owned pages forgotten, in-
    /// flight ones made orphans and queued; for Unmapped each run of them is
    /// reported with its newest tick through `in_flight` (the kernel holds them; never waits).
    /// A Mapping onto in-flight backing then waits for the newest tick (WaitBacking).
    [[nodiscard]] bool BackingChanged(u64 offset, u64 size, Common::Nx2Direct::BackingChange change,
                        Common::Nx2Direct::BackingInFlightFn in_flight, void* ctx);
    /// Waits for `tick` before a mapping is published, under the caller's page-table lock:
    /// polled, a submit requested when needed (retire_waits, retire_wait_us); ERROR at 100 ms and
    /// every second after; a fatal lifetime fault after 10 s or on the recording thread; returns
    /// true during normal shutdown, false on cancellation (no publication).
    [[nodiscard]] bool WaitBacking(u64 offset, u64 size, u64 tick);

    /// D3.3: CPU-hot pages, from real conflict events only (a guest or kernel/HLE write into a
    /// range a GPU read was still pending on), by device address (the routers' key: no backing
    /// translation): a table of 64 KiB granules with a page mask, each hot until 8 << level
    /// frames after its last event (level: how often it came back from cold), at most 256
    /// granules. True: the book's routers will avoid the whole range while hot;
    /// no permanent demotion needed for this conflict. Any thread.
    [[nodiscard]] bool NoteCpuHot(DAddr addr, u64 size);
    /// Some page of device range [addr, addr + size) is CPU-hot.
    [[nodiscard]] bool CpuHotIn(DAddr addr, u64 size);

    /// Waits until every vCPU dropped the TLB entries the protections since the last call
    /// revoked. Before the work they protect is submitted.
    void AcknowledgeProtection();

    /// Guest fault into an owned page (DRAM backing offset `paddr`): waits for the GPU work
    /// holding it, then lifts the protection. A write into pending R makes the page hot
    /// or demotes it to class S. False when no ownership covers the page.
    bool WaitOwnership(u64 paddr, bool is_write, void (*clear)(u64, u64) = nullptr, u64 clear_arg = 0);

    /// Kernel/HLE access (Common::Nx2Direct::g_host_access_begin/end).
    int HostAccessBegin(u64 begin, u64 size, bool is_write, bool wait);
    void HostAccessEnd();

    /// A fencing-thread report/semaphore write into device memory [addr, addr + size)
    /// (Common::Nx2Direct::g_device_write_begin): reserved like a kernel/HLE write unless GPU work
    /// owns the bytes now, which it never waits for: then it is written unreserved (CRITICAL).
    u64 DeviceWriteBegin(DAddr addr, u64 size, const u8* landing);
    void DeviceWriteEnd(u64 reservation);

    /// A CPU write by this (the recording) thread into device memory [addr, addr + size): waits
    /// for the GPU work that reads or writes it there.
    [[nodiscard]] bool WaitOwnedWrite(DAddr addr, u64 size);
    /// Whether GPU work that is not done reads the range there (Common::Nx2Direct::g_gpu_reads).
    [[nodiscard]] bool GpuReads(DAddr addr, u64 size);
    [[nodiscard]] bool GpuReadsHost(const u8* host, u64 size, u64& offset);
    /// Whether no store of the game can reach these bytes (by host address) before the chip has read them: a read recorded now is
    /// noted there, every core knows the pages' last protection already, and no write of the chip is under way there. Never waits, never asks the cores. Recording thread.
    [[nodiscard]] bool ReadHeld(u64 host, u64 size);

    /// Recording thread, from loops that wait for the guest without returning to the GPU
    /// thread's queue (semaphore acquires): submits the tick a guest CPU thread waits for
    /// (WaitTickFromGuest), which the queued request would only do after the loop.
    void ServiceSubmitRequest();
    /// The recorder enters the kernel: submits open work that uses direct memory (RecorderInKernelScope).
    void HandOver();
#ifdef NX2_COH_DIAG
    /// The first hot page (CpuHotIn) of the range by device address >> 12, or 0.
    [[nodiscard]] u64 HotPageIn(DAddr addr, u64 size);
#endif
    /// EDEN_NX2_EARLY_DONE: work of the open tick uses windows (told or held), and the chip has nothing left to do. To wait longer with
    /// its submission saves nothing then: the chip stands still, and so does whoever waits for one of the pages. Recording thread.
    [[nodiscard]] bool OpenWorkAndIdleChip();
    /// Whether the open tick has such work.
    [[nodiscard]] bool OpenWork();

    /// The backing offset of host address `host`, or nullopt outside the DRAM backing.
    [[nodiscard]] std::optional<u64> BackingOffset(const u8* host) const noexcept {
        if (host == nullptr || host < backing || host >= backing + backing_size) {
            return std::nullopt;
        }
        return static_cast<u64>(host - backing);
    }

    /// Sets how a guest CPU thread gets an unsubmitted tick submitted (in order on the GPU
    /// thread). It never blocks: false when the request could not be queued now.
    void SetSubmitRequester(std::function<bool()>&& func) {
        submit_requester = std::move(func);
    }

    /// A guest CPU thread that waits for `recorded` itself (bounded, read buffer wait):
    /// RequestSubmit's never-blocking request; call it again each poll.
    void RequestSubmitFromGuest(u64 recorded) {
        RequestSubmit(recorded);
    }

private:
    struct Window {
        u64 begin{}; ///< Backing offset
        u64 size{};
        VkBuffer buffer{};
        VkDeviceMemory memory{};
        VkDeviceAddress address{};
        u64 last_tick{};
        std::list<Window*>::iterator lru;
    };

    /// Max ticks over a page-indexed space: a page entry (tick, and the byte span within the page
    /// it covers), a cover and the max of every stamp inside per 64 KiB block and per 2 MiB
    /// granule. A stamp covers whole granules and blocks where it can, pages at its edges. One
    /// writer (the recording thread; ticks it stamps only grow), lock-free readers. Zeroed memory,
    /// committed where touched.
    class TickTree {
    public:
        static constexpr u64 PAGE_BITS = 12;
        static constexpr u64 BLOCK_PAGES = 16;
        static constexpr u64 GRANULE_PAGES = 512;

        TickTree() = default;
        ~TickTree();
        TickTree(const TickTree&) = delete;
        TickTree& operator=(const TickTree&) = delete;

        /// `exact_spans`: page entries keep every pending partial span exactly (pending writes);
        /// else a page's spans merge (ownership: whole pages only).
        bool Init(u64 pages, bool exact_spans);
        /// Bytes [begin, end) accessed at `tick`. `done(t)`: tick t completed (an older span
        /// still pending is kept).
        template <class Done>
        void Stamp(u64 begin, u64 end, u64 tick, const Done& done);
        /// The largest not-done tick of stamps overlapping bytes [begin, end), or 0.
        template <class Done>
        [[nodiscard]] u64 Pending(u64 begin, u64 end, const Done& done) const;
        /// Calls fn(begin, end) for the bytes of [begin, end) not-done stamps cover, in address
        /// order (pieces may touch or overlap within a page).
        template <class Done, class Fn>
        void ForEachPending(u64 begin, u64 end, const Done& done, const Fn& fn) const;
        /// Writer: forgets exact span lists whose spans are all done.
        template <class Done>
        void PruneSpans(const Done& done);
        /// The largest tick stamped over any byte of page `page`.
        [[nodiscard]] u64 Point(u64 page) const noexcept;
        [[nodiscard]] u64 GranuleMax(u64 granule) const noexcept {
            return Load(granule_max, granule);
        }
        /// No stamp over bytes [begin, end) (non-empty) has a tick above `through`: the 2 MiB
        /// granule's max, or its cover and the 64 KiB block's max. False when unsure (a range
        /// across granules or blocks, outside the tree): ask Pending.
        /// Why QuietThrough is false: 1 the tree can't say (across granules, outside it), 2 a
        /// stamp above `through` over the range's granule or block.
        [[nodiscard]] u32 QuietReason(u64 begin, u64 end) const noexcept {
            const u64 first = begin >> PAGE_BITS;
            const u64 last = (end - 1) >> PAGE_BITS;
            return last >= pages || last / GRANULE_PAGES != first / GRANULE_PAGES ? 1U : 2U;
        }
        [[nodiscard]] bool QuietThrough(u64 begin, u64 end, u64 through) const noexcept {
            const u64 first = begin >> PAGE_BITS;
            const u64 last = (end - 1) >> PAGE_BITS;
            const u64 g = first / GRANULE_PAGES;
            if (last >= pages || last / GRANULE_PAGES != g) {
                return false;
            }
            if (Load(granule_max, g) <= through) [[likely]] {
                return true;
            }
            // A stamp over the block raises its max, unless it covers the whole granule.
            return last / BLOCK_PAGES == first / BLOCK_PAGES && Load(granule, g) <= through &&
                   Load(block_max, first / BLOCK_PAGES) <= through;
        }

    private:
        static constexpr u64 TICK_SHIFT = 25;
        static constexpr u64 SPAN_LIST = u64{1} << 24; ///< Exact spans in `overflow`
        static u64 Load(u64* array, u64 index) noexcept {
            return std::atomic_ref<u64>(array[index]).load(std::memory_order_acquire);
        }
        static void Raise(u64* array, u64 index, u64 value) noexcept {
            std::atomic_ref<u64> ref(array[index]);
            if (ref.load(std::memory_order_relaxed) < value) {
                ref.store(value, std::memory_order_release);
            }
        }
        template <class Done>
        void StampPage(u64 p, u64 lo, u64 hi, u64 tick, const Done& done);
        /// Calls fn(lo, hi, tick) for page `p`'s pending spans (entry already loaded).
        template <class Done, class Fn>
        void PageSpans(u64 p, u64 entry, const Done& done, const Fn& fn) const;

        u64 pages{};
        u64* page{};        ///< tick << 25 | SPAN_LIST | span begin << 12 | (span end - 1)
        u64* block{};
        u64* block_max{};
        u64* granule{};
        u64* granule_max{};
        void* memory{};
        u64 memory_bytes{};
        bool exact{};
        struct Span {
            u16 lo{};
            u16 hi{};
            u64 tick{};
        };
        /// Pages whose pending spans are more than one (writer: the recording thread).
        mutable std::mutex overflow_mutex;
        std::unordered_map<u64, std::vector<Span>> overflow;
    };

    [[nodiscard]] Window* CreateWindow(u64 begin, u64 size, Fallback& why);
    /// A window over any host memory [host, host + size) (aligned to the import alignment);
    /// `begin` is its backing offset (0 for memory outside the backing).
    [[nodiscard]] Window* ImportHost(u8* host, u64 begin, u64 size, Fallback& why);
    /// Acquire's window for backing [offset, offset + size).
    [[nodiscard]] Window* AcquireWindow(u64 offset, u64 size, bool required, Fallback& why);

    struct ResolveMemo {
        DAddr addr{};
        u64 size{};
        u64 generation{};
        u64 epoch{};
        Window* window{};
        u64 offset{}; ///< Of the range in the window
        u64 host{};
    };
    /// Recording thread only, as access_memo (no locks).
    std::array<ResolveMemo, 1024> resolve_memo{};
    /// NoteGpuAccess calls already applied for the tick being recorded: a repeat (the same
    /// range and kind, same tick) changes nothing (nothing lifts or narrows ownership of a tick
    /// still being recorded), so it skips the lock.
    /// `tick` is atomic (relaxed: a plain load on arm64) so that a re-arm that missed can void
    /// every entry from another thread (InvalidateAccessMemo); the recording thread writes the
    /// other fields, then `tick`.
    struct AccessMemo {
        u64 begin{}; ///< Backing offsets
        u64 end{};
        std::atomic<u64> tick{};
        u8 wanted{};
        bool write{};
        bool exact{};
    };
    std::array<AccessMemo, 256> access_memo{};
    /// Bumped by InvalidateAccessMemo: an admission that read an older value before it decided
    /// does not write its memo (it may predate the invalidation).
    std::atomic<u64> access_memo_voids{};
    void InvalidateAccessMemo();
    u64 window_epoch{1}; ///< Bumped whenever a window retires (memo entries may point to it)
    void DestroyWindow(Window& window);
    void RetireLeastRecent(u64 wanted);
    void DestroyRetired(bool all);
    /// WaitWrites for a known pending tick.
    [[nodiscard]] bool WaitWriteTick(DAddr addr, u64 size, u64 tick);
    // Ownership by backing page (under owned_mutex unless noted).
    static constexpr u8 MODE_MASK = 3; ///< Protection installed: 0 none (not owned), 1 writes, 2 all
    /// The device range was remapped while the page was in flight: its protection is left as it
    /// is (the guest's mapping of the backing page didn't change) and never changed through `da`,
    /// which may reach other pages now. A lease bit left over faults once and is cleared. The next
    /// NoteGpuAccess of the page gives a current `da` again.
    static constexpr u8 ORPHAN = 4;
    /// The page was an orphan once: its mode may not have been the installed one, so it never
    /// becomes sticky (G -> R).
    static constexpr u8 STALE = 8;
    /// Left armed at its write's completion (LazyKeep) and not changed since. Cleared with any
    /// mode change (ChangeMode). Only such pages get the fault rule and count against the sticky
    /// cap at mode 2.
    static constexpr u8 KEPT = 16;
    [[nodiscard]] bool Done(u64 tick);
    /// Read / written by GPU work since the page became owned.
    [[nodiscard]] bool ReadOwned(u64 page) const noexcept {
        return rt.Point(page) >= owned_since[page];
    }
    /// Recording thread: no host reservation conflicts with backing pages [first, last]
    /// (lock-free, page-granular: a hit takes the locked path, which checks bytes).
    [[nodiscard]] bool HostReservedLockFree(u64 first, u64 last, bool write) const;
    /// Recording thread: backing pages [first, last] are known armed to at least `wanted`.
    [[nodiscard]] bool LeaseKnown(u64 first, u64 last, u8 wanted);
    /// Before lowering protection (release, downgrade, lift, forget, orphan, evict) of backing
    /// pages [first, last]: bumps the disarm sequences of their blocks and granules (`below_one`:
    /// to mode 0, else 2 to 1), then a full fence. The caller re-reads the pages' ticks after it
    /// and lowers only done ones: a recording thread that stamped a newer tick is seen there, or
    /// it sees the bump and arms again under the lock (LeaseKnown).
    void BeginLowering(u64 first, u64 last, bool below_one);
    /// BeginLowering's bump alone (a fence follows before any tick is re-read).
    void DisarmBump(u64 first, u64 last, bool below_one);
    /// MarkLeased runs over consecutive device pages with one mode.
    /// Lowering runs (`lowering`) remember their pages: when a lease report came in since a run
    /// began, nothing goes through its possibly stale `da`, and its pages' bookkeeping follows
    /// the protection still installed (downgrades undone, releases stay forgotten; `discarded`).
    struct LeaseRuns {
        struct LoweredPage {
            u64 page{};
            u64 old_g_done{};
            u8 old_mode{};
            bool kept{}; ///< KEPT before the lowering (restored with an undone one)
        };
        DirectMemory& self;
        u32 counter{}; ///< Perf counter per run
        bool lowering{};
        u64 da{};
        u64 count{};
        u8 mode{};
        u64 reports{}; ///< lost_reported when the run began
        std::vector<LoweredPage> pages;
        bool discarded{};
        /// Revalidate's re-installs and ArmLocked's restore: a run that misses has its pages
        /// made orphans (OrphanRun).
        bool rearm{};
        /// Admits GPU work (ArmLocked's runs, revalidation's re-arm): MarkLeased with
        /// LEASE_ADMIT. Not a restore or a lowering run.
        bool admit{};
        bool inject{}; ///< EDEN_NX2_DIRECT_TEST=nolease applies (every n-th arming run refused)
        u64 backing{}; ///< Backing page of the run's first page (MarkLeased checks it)
        /// Pages arming runs (not lowering, not rearm) could not install, and the device pages
        /// [missed_lo, missed_hi) of those runs (what the refusal demotes).
        Common::Nx2Direct::LeaseMiss missed{};
        u64 missed_lo{~u64{0}};
        u64 missed_hi{};
        void Add(u64 page, u64 page_da, u8 page_mode, u8 old_mode, bool was_kept = false);
        void Flush();
        ~LeaseRuns() {
            Flush();
        }
    };
    /// Changes a page's mode (byte counts kept); `runs`: through `da` (never for an orphan).
    void ChangeMode(u64 page, u8 mode, LeaseRuns* runs);
    /// The locked part of NoteGpuAccess: backing pages [first, last] (device page `dpage` at
    /// `first`) armed to at least `wanted`, orphans given a current `da`. False when an
    /// installation missed: every page's bookkeeping is as before (a lease bit installed on the
    /// way faults once and is cleared or lowered), no lease memo.
    /// Stops at the first run that missed. `missed`: the device pages [first, second) of the
    /// runs that missed. A report instead of a miss: undo as well, retry after that report.
    [[nodiscard]] bool ArmLocked(u64 first, u64 last, u64 dpage, u8 wanted, u64 tick,
                                 bool refusable, std::pair<u64, u64>& missed, std::atomic<u64>*& report);
    /// A re-install over backing pages [first, first + count) missed: their mode stays (GPU work
    /// over them is still in flight, its ticks kept), but they become orphans, so no admission
    /// takes them as armed (ArmLocked installs them again, verified), and the lease and access
    /// memos over them are void. Forgotten once their work completed.
    void OrphanRun(u64 first, u64 count);
    /// The access memo was voided in this revalidation or restore (once each, not per run;
    /// under owned_mutex).
    bool orphan_memo_voided{};
    /// A refusal under a resolved generation that moved since (or was odd): counted, no demote,
    /// reported in `*raced` (when given).
    [[nodiscard]] bool RefusalRaced(u64 resolved_generation, bool* raced);
    /// Counts, logs and demotes a refused direct use (device pages [first, last)); `bind`: a
    /// compute storage admission (AccessBind), re-routed legacy by the buffer cache.
    void RefuseLease(u64 first_dpage, u64 end_dpage, u64 backing_offset, bool write,
                     bool bind = false);
    /// ArmLocked's changes, to undo them when it fails (recording thread, under owned_mutex).
    struct ArmUndo {
        u64 page;
        u64 owned_since;
        u64 g_done;
        u32 da;
        u8 flags;
    };
    std::vector<ArmUndo> arm_undo;
    static constexpr u64 ARM_UNDO_KEEP = 65536; ///< Pages of undo capacity kept between calls
    /// EDEN_NX2_DIRECT_TEST=nolease:<n> (0: off) and the refusable arming runs counted;
    /// noleaseall:<n> and the refusable NoteGpuAccess calls counted (memo and known hits too);
    /// noleasebind:<n> and the compute storage admissions counted. test_refusals: either of the
    /// last two on
    /// (the one test before the memo check).
    u64 nolease_every{};
    u64 nolease_count{};
    bool test_refusals{};
    u64 nolease_all_every{};
    std::atomic<u64> nolease_all_count{};
    u64 nolease_bind_every{};
    std::atomic<u64> nolease_bind_count{};
    /// Lifts or narrows the protection of queued pages whose GPU work completed (all: every owned
    /// page, at shutdown). Read-only pages stay armed once their reads ran (sticky R leases, SDR
    /// N1): a guest write into one faults and lifts only its page (WaitOwnership); over the cap
    /// the least recently read go.
    void ProcessReleases(bool all);
    /// Applies the completion rules to backing pages [first, first + count): 0 when nothing is
    /// left to do there, else the earliest tick to look again at.
    u64 ReleaseRange(u64 first, u64 count);
    /// Over the cap: lifts the least recently read settled sticky pages.
    void EvictSticky();
    /// Mode-1 bytes over the sticky cap, and this frame's eviction not found empty.
    [[nodiscard]] bool EvictDue() const noexcept {
        return sticky_cap != 0 && StickyBytes() > sticky_cap &&
               !evict_tried.load(std::memory_order_relaxed);
    }
    /// Bytes against the sticky cap: mode-1 pages and KEPT mode-2 pages.
    [[nodiscard]] u64 StickyBytes() const noexcept {
        return r_armed_bytes.load(std::memory_order_relaxed) +
               kept2_bytes.load(std::memory_order_relaxed);
    }
    /// Under owned_mutex: page `p` (owned, not an orphan) becomes KEPT.
    void SetKept(u64 p);
    /// Hands written (or, without sticky leases, any) backing pages to the releaser.
    void QueueRelease(u64 first, u64 count, u64 tick);
    /// NoteGpuAccess's QueueRelease of an admitted GPU access. EDEN_NX2_DIRECT_LAZY_DONE: with
    /// sticky leases and guest reads not waiting (every write arms mode 1), a write's entry is
    /// not queued: its completion would only keep the page as it is (Keep/LazyKeep), which a
    /// guest fault on the page does itself (WaitOwnership's ReleaseRange). Every orphan-producing
    /// path queues its own entry (OrphanRun, BackingChanged, the revalidation).
    [[gnu::noinline]] void QueueWriteRelease(u64 first, u64 count, u64 tick);
    /// Adds (key, tick) entries to release_queue (identical ranges keep the earliest tick) and
    /// wakes the releaser when the queue was empty.
    void Enqueue(std::span<const std::pair<u64, u64>> entries);
    /// After guest or device mapping changes (Common::Nx2Direct::g_lease_lost reports): the
    /// protections recorded as installed over the reported ranges may be gone. Overlapping
    /// settled sticky pages are forgotten (a lease bit left behind faults once and is cleared),
    /// overlapping in-flight ones installed again (acknowledged before the work is submitted).
    /// Only those: the rest keeps its leases. Under owned_mutex.
    void RevalidateLeases();
    /// Forgets settled owned pages or installs in-flight ones' protection again (`device`: a
    /// device remap, in-flight pages become orphans). Ascending.
    void Revalidate(std::span<const u64> pages, bool device);
    static void LeaseLostHook(u64 begin, u64 size, Common::Nx2Direct::LeaseLoss source);
    void ReleaserLoop(std::stop_token token);
    /// False: emulation stops (g_gpu_stopping) and the tick was never submitted.
    bool WaitTickFromGuest(u64 tick);
    /// The draw-prep worker front (ReaderMode::Front) waits for GPU work the back recorded:
    /// a submit request the back serves between packets, then the GPU (never RunInOrder: the
    /// front is the thread that would run it).
    void WaitTickFromFront(u64 tick);
    [[nodiscard]] bool TickDone(u64 tick);

    static void ReadHook(u64 addr, u64 size);
    /// ReadHook past its prefilter (out of line: the common return saves no registers).
    [[gnu::noinline]] void ReadPending(u64 addr, u64 size);
    static bool OwnershipHook(u64 backing_offset, bool is_write, void (*clear)(u64, u64), u64 clear_arg);
    /// A reserved host access overlaps [begin, end) in a way GPU work accessing it (`write`)
    /// conflicts with. Under owned_mutex.
    [[nodiscard]] bool HostAccessConflict(u64 begin, u64 end, bool write) const;

    const Device& device;
    Scheduler& scheduler;
    Tegra::MaxwellDeviceMemoryManager* device_memory{};
    bool available{};
    u8* backing{};
    u64 backing_size{};
    u64 window_size{};
    u64 max_live{};
    u64 max_buffer_size{};
    u64 host_alignment{};
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties{};

    struct SpanEntry {
        DAddr addr{};
        u64 size{};
        const u8* host{};
        bool unleasable{}; ///< host is null for the owner check alone (Fallback::Unleasable)
    };
    /// HostSpan answers by (addr, size), for the mapping generation span_generation and the
    /// lease domain span_domain (Common::Nx2Direct::g_lease_domain: the owner check's answer).
    mutable std::unordered_map<u64, SpanEntry> span_cache;
    mutable u64 span_generation{};
    mutable u64 span_domain{};

    /// Live windows by (begin, size) in units of 16 KiB.
    std::unordered_map<u64, std::unique_ptr<Window>> windows;
    std::list<Window*> lru; ///< Most recently used first
    std::deque<std::unique_ptr<Window>> retired;
    u64 live_bytes{};

    /// Recorded GPU writes into guest memory, by device address (readers and writers speak device
    /// addresses), byte-exact. Written by the recording thread, read by any.
    TickTree pend;
    /// The latest tick a GPU write was noted at: done, nothing is pending anywhere.
    std::atomic<u64> last_write_tick{};
    std::atomic<u64> last_stamp_tick{}; ///< The newest tick any page was stamped with, by any thread: only ever raised (HandOver)
    /// Every tick through it is free for good (FreeRecordedState::through, raised by the queries
    /// that load a state): a granule or block whose stamps are all at most it is quiet.
    std::atomic<u64> free_through{};
    void RaiseFreeThrough(u64 through) noexcept {
        if (free_through.load(std::memory_order_relaxed) < through) {
            free_through.store(through, std::memory_order_release); // a racing lower one is valid
        }
    }
    /// Ticks of the writes noted, oldest first, until they ran (the pending-ranges gauge: noted
    /// ranges in flight, not merged).
    std::deque<u64> pend_stamps;
    struct NotedWrite {
        DAddr begin{};
        DAddr end{};
    };
    /// The writes noted in the record window window_writes_serial (Scheduler::RecordWindowSerial).
    /// While it is open their work may not be recorded yet. Every other stamp of `pend` names the
    /// command buffer its work is in: LiftWindowWrites stamps these again if a submit came first.
    std::vector<NotedWrite> window_writes;
    u64 window_writes_serial{};
    /// A write was noted off the recording thread: window_writes may miss some.
    std::atomic<bool> foreign_writes{};
    /// Whether the stamps over the range may be earlier than the tick their work is recorded in
    /// (Scheduler::RecordedTick decides): a write noted in the open window overlaps it, or the
    /// caller is not the recording thread.
    [[nodiscard]] bool MayBeUnrecorded(DAddr addr, u64 size) const;
    /// pend.Pending as of `state` (Scheduler::FreeRecordedState): a stamp is done once the GPU ran
    /// the tick its work is in.
    template <class FreeState>
    [[nodiscard]] u64 LatestPendingWrite(const FreeState& state, DAddr addr, u64 size) const;
    /// The thread that stamps (NoteGpuWrite, NoteGpuAccess): the trees have one writer.
    std::thread::id stamper{};
    /// False (and logged) on another thread than the first one.
    bool CheckStamper();
    struct LastAdd {
        DAddr begin{};
        DAddr end{};
        u64 tick{};
    };
    std::array<LastAdd, 64> last_adds{};
#ifdef NX2_COH_DIAG
    // Recorder-only sample. Collisions lose evidence, never authority. At most
    // one avoided wait per still-open tick, not one per alias or repeated bind.
    struct PointerHole { DAddr addr{}; u64 tick{}; };
    std::array<PointerHole, 128> pointer_holes{};
    u64 pointer_wait_counted{};
#endif
    /// Deferred pointer checks (NotePointerCheck), under pointer_mutex; run by CheckPointers.
    std::mutex pointer_mutex;
    std::vector<PointerCheck> pointer_checks;
    std::atomic<bool> pointers_live{};
    std::unordered_set<DAddr> moving_slots; ///< Under pointer_mutex (SlotMoving)
    std::atomic<bool> any_moving{};
    void CheckPointers();
    bool in_wait{};
    /// Ranges a GPU-thread read had to wait for lately (command data the GPU fills): writes into
    /// them ask for an early submit, so the GPU has run them by the time they are read.
    struct HotRange {
        DAddr begin{};
        DAddr end{};
        u64 frame{};
        u64 requested_frame{~u64{0}}; ///< A prediction, not a completion tick.
    };
    std::array<HotRange, 8> hot_ranges{};
    struct HotGranule {
        u64 last_frame{};
        u16 pages{};
        u8 level{};
    };
    std::mutex cpu_hot_mutex;
    std::unordered_map<u64, HotGranule> cpu_hot;     ///< By device address >> 16
    std::unordered_map<u64, u8> cpu_hot_levels;      ///< Backoff of granules that went cold
    /// One bit per device granule (2^36 >> 16): the lock-free gate
    std::vector<std::atomic<u64>> cpu_hot_bits = std::vector<std::atomic<u64>>((u64{1} << 20) / 64);
    std::atomic<u64> cpu_hot_live{};
    void ExpireCpuHot();
#ifdef NX2_COH_DIAG
    VideoCommon::StoreBeside::Tables hot_tables; ///< Under cpu_hot_mutex
    VideoCommon::StoreBeside::Ring chip_accesses;
    /// The store of the backing bytes [begin, end) against all open work of the chip. `sized`: end is known. `waits`: it waits for that work;
    /// else only reads without a write are looked at (what makes a page hot).
    [[nodiscard]] VideoCommon::StoreBeside::Verdict JudgeStore(u64 begin, u64 end, bool sized, bool waits);
#endif
    size_t hot_count{};
    u64 frame_number{};
    u64 picture_tick{1}, lately_tick{1}; ///< The ticks in which this picture and the one before it began
    /// EDEN_NX2_DIRECT_AUDIT=N: AuditDirectOwners every N frames (0: never).
    u64 audit_every{};
    /// Logs the mapped direct pages no lease protects.
    void AuditDirectOwners();

    /// Guest reads of GPU-written direct pages wait for the writes (reactive flushing).
    const bool guest_reads_wait{Settings::values.use_reactive_flushing.GetValue()};
    Common::AwakeMutex owned_mutex; ///< Every lease of the recorder takes it, against the fence thread and the cores
    /// Kernel/HLE accesses in progress (backing offsets), one slot each, under owned_mutex;
    /// NoteGpuAccess waits on host_cv until no conflicting one remains. `range` is the lock-free
    /// view (valid | write | last page | first page) the recording thread's admission reads.
    struct HostAccess {
        u64 begin{};
        u64 end{};
        bool write{};
        std::thread::id thread{};
    };
    static constexpr size_t HOST_SLOTS = 64;
    std::array<HostAccess, HOST_SLOTS> host_accesses{};
    std::array<std::atomic<u64>, HOST_SLOTS> host_ranges{};
    std::atomic<u32> host_active{}; ///< Slots in use
    std::condition_variable_any host_cv;
    /// The recording thread's admission (NoteGpuAccess): odd inside. A host reservation waits
    /// out one in progress before it reads ticks: either the admission saw the reservation (and
    /// stamps nothing before waiting for it), or its stamps are visible to the reservation.
    std::atomic<u64> admit_seq{};

    /// GPU reads (exact reaches: xt) and writes by backing page, stamped by the recording thread.
    TickTree wt, rt, xt;
    u64 backing_pages{};
    /// Per backing page: MODE_MASK | ORPHAN | STALE, the device page its protection went through,
    /// the tick it became owned at, the write tick whose completion was applied (once each).
    u8* page_flags{};
    u32* page_da{};
    u64* owned_since{};
    u64* g_done{};
    /// Per backing page: zero when free, an arm number while owned, or one fencing-thread
    /// report. The first arm and the report both claim zero. Neither report value can
    /// certify a protection in ReadHeld. Further arms are serialized by owned_mutex.
    static constexpr u64 Report = ~u64{0};
    static constexpr u64 ReportWaiter = Report - 1;
    /// From the first rollback through the end of that admission. While nonzero new reports
    /// use the original host slots, checked under owned_mutex before any installation.
    std::atomic<u32> report_retries{};
    std::atomic<u64>* armed_at{};
    std::atomic<u64> arm_seq{};   ///< Protections up to here are installed (raised under owned_mutex, after needs_ack)
    std::atomic<u64> acked_seq{}; ///< ... and known to every core (AcknowledgeProtection)
    void* page_memory{};
    u64 page_memory_bytes{};
    /// Owned pages per 2 MiB backing granule (scans skip the rest; BackingChanged's lock-free
    /// gate reads it). Written under owned_mutex.
    std::unique_ptr<std::atomic<u16>[]> granule_owned;
    u64 granule_count{};
    /// disarm_seq at the last lowering to mode 0 (1) / from mode 2 (2), per 2 MiB granule and per
    /// 64 KiB block of the backing.
    std::atomic<u64>* disarm1_granule{};
    std::atomic<u64>* disarm2_granule{};
    std::atomic<u64>* disarm1_block{};
    std::atomic<u64>* disarm2_block{};
    void* disarm_memory{};
    u64 disarm_memory_bytes{};
    u64 disarm_seq{};
    std::atomic<u64> armed_bytes{};   ///< Owned pages' bytes
    std::atomic<u64> r_armed_bytes{}; ///< Of those, mode 1 (the sticky cap's measure)
    std::atomic<bool> evict_tried{}; ///< This frame, over the cap: nothing was evictable
    /// Recording thread: backing page ranges known armed to at least `wanted` (not orphans) when
    /// the disarm sequence was `seq`.
    struct LeaseMemo {
        u64 first{};
        u64 last{};
        u64 seq{};
        u64 marks{}; ///< MarksNumber() when `open` was looked at
        u8 wanted{};
        bool open{}; ///< Closed to the cores, but a page is marked (Common::EarlyDone)
    };
    std::array<LeaseMemo, 4096> lease_memo{};
    std::atomic<u64> mark_rounds{1}; ///< Raised under owned_mutex: how often pages were marked (MarkRound)
    /// Differs from what it was as soon as a page was marked, or given away with its marks: both counts only rise.
    [[nodiscard]] u64 MarksNumber() const noexcept {
        return mark_rounds.load(std::memory_order_seq_cst) + Common::EarlyDone::g_given_away.load(std::memory_order_seq_cst);
    }
    /// EDEN_NX2_EARLY_DONE. The newest GPU access that touched a marked page: until it is done no "done" is told early.
    std::atomic<u64> open_tick{};
    /// EDEN_NX2_EARLY_DONE: a window write closes its pages to stores when it is recorded (lease), and to reads only when a "done" is about to be
    /// told over it, through the gate as the saves. Nobody was promised a write that no "done" covers: a core may read the bytes from before it.
    /// TellEarly announces (told_tick), closes (CloseForTell), acknowledges, and then looks at every page it covers (AllClosedForTell).
    struct Written {
        u64 first{}, last{}, tick{};
        u32 slot{};
        bool looked{}; ///< Has passed a look, and none of its pages was opened since. Else it is in doubt: closed and looked at by the next tell
    };
    std::vector<Written> written;       ///< Window writes under way, each range once with its newest tick. Recording thread, as the next four
    std::array<u32, 1024> written_at{}; ///< Where in `written` the range can be, plus 1. Good only if that one names this slot
    u64 written_newest{};
    bool closing_due{true};              ///< A range is in doubt
    u64 looked_domain{};                 ///< Nx2Direct::g_lease_domain of the marks `looked`
    std::span<const u64> saves_to_close; ///< Pages of the saves this "done" owes (TellOverSaves)
    std::chrono::steady_clock::duration looked{}; ///< So long has this "done" looked whether a store ends (NewDone). Recording thread
    /// Pages opened to reads since the last tell, by 2 MiB of the backing (16 GiB, then the same ones again), and whether there are any. Who opens
    /// sets the bit, then `reopened`, and only then reads told_tick (WindowPromised, for every page by itself). Who tells raises told_tick, then takes
    /// the flag, then the bits (TakeNotes). So he sees the note, or he was seen.
    static constexpr u32 NoteShift = 9;
    std::array<std::atomic<u64>, 128> opened_near{};
    std::atomic<bool> reopened{};
    /// Puts the ranges in doubt that one of these pages, or a change of the lease domain, can concern.
    void TakeNotes();
    std::atomic<u32> readers_let_in{}; ///< ReaderHold
    void NoteWritten(u64 first, u64 last, u64 tick);
    void CloseForTell();
    [[nodiscard]] bool StoreEnds(bool closed);
    [[nodiscard]] bool AllClosedForTell();
    /// The tick of the chip after which no window write is under way on the page that a "done" was announced over.
    [[nodiscard]] u64 PromisedTick(u64 page);
    /// No "done" is told before the chip is through with this tick.
    void HoldTells(u64 tick);
    std::atomic<u64> told_tick{}; ///< The newest tick a "done" told early would have waited for
    /// Common::EarlyDone::g_mark, g_store_tick.
    [[nodiscard]] bool MarkRound(u64 first, u64 last, bool may_wait, Common::EarlyDone::Who who);
    [[nodiscard]] u64 StoreTick(u64 offset, u64 size, bool& sure);
    /// Waits until the GPU itself is at `tick`, a recorded one (told_tick). False when emulation stops.
    [[nodiscard]] bool WaitChip(u64 tick);
#ifdef NX2_COH_DIAG
    /// Line "nx2early" each 600 pictures.
    struct EarlyCounts {
        struct Waits {
            std::atomic<u64> count{}, us{}, longest{};
            [[nodiscard]] std::string Text() {
                return fmt::format("n={} us={} longest_us={}", count.exchange(0), us.exchange(0), longest.exchange(0));
            }
            void Add(std::chrono::steady_clock::time_point start) {
                const u64 took = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
                ++count;
                us += took;
                for (u64 old = longest.load(); old < took && !longest.compare_exchange_weak(old, took);) {
                }
            }
        };
        struct Timer {
            Waits& waits;
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            ~Timer() {
                waits.Add(start);
            }
        };
        Waits reader_waits, store_waits, core_read_waits, core_store_waits;
        Waits recorder_store_waits; ///< Before it writes a word itself (WaitOwnedWrite): more of them with dones told early
        Waits unsent_waits; ///< Of all waiters: began before the work was submitted, whether told or not
        std::atomic<u64> told_unsent{}, sent_for_request{}, sent_for_idle_chip{}; ///< Tells that left work in the open tick; its submits: for a request, for an idle chip
        std::atomic<u64> closed_at_tell{}, nothing_new{}, ranges_looked{}, left_out_asked{}, left_out_open{}, nets{}; ///< Pages closed to reads / tells without closing and look / ranges looked at by the others / left out of a tell and asked all the same (every 64th tell) / of these open, 0 expected / tells
        std::atomic<u64> not_closable{}, held_newer{}, held_not_shut{};    ///< Ranges that failed the look / tells held: a write newer than the announcement, the look
        std::atomic<u64> let_through{}, held_for_a_reader{};               ///< Core reads over a write nobody was promised / tells held for a core (ReaderHold)
        Waits tell_closings;                                               ///< Closing, acknowledgement and look of the tells that had something to do
        std::atomic<u64> cache_lock_waits{}; ///< Begun while this thread holds a lock of the caches: 0, or it can hang
        void CountLock() {
            cache_lock_waits += Common::EarlyDone::g_holds_cache_lock && Common::EarlyDone::g_holds_cache_lock();
        }
        std::atomic<u64> told{}, told_in_line{}, held_open{}, held_stores{}, held_state{}, said_not_told{}, write_raises{}, read_raises{}, read_raises_alone{};
        std::atomic<u64> blind_told{}, blind_maybe{}, reads{}, reads_waited{}, reads_beside{};
        /// Line "nx2release": how each release or reduction got into memory. UNPROMISED: at once, over window writes no "done" has told of: 0 expected.
        struct Releases {
            std::atomic<u64> promised{}, held{}, nothing_owed{}, unpromised{};
        };
        std::array<Releases, 3> releases{};
        std::atomic<u64> writes{}, writes_told{}; ///< Window writes recorded so far / ... when the last "done" was told early: these have their promise
        std::array<std::pair<std::atomic<u64>, std::atomic<u64>>, 2> landed{}; ///< Held releases, counter reports: their values stored / over a write neither done nor promised
        VideoCommon::LooseStores unpromised;
        std::atomic<u64> outside{}; ///< Writes to pages outside the kernel's heap
        std::atomic<u64> code{};    ///< ... to pages with the execute right
    };
    EarlyCounts early;
    /// The bytes between the end of a program's stores and the end of that page (CohStoresOnly), one binding at a time. The page is closed to the game
    /// as long as it is leased: if they differ before it opens, the bound was too short (or our own hands landed something there). Under owned_mutex.
public:
    /// Whose end is watched: the binding as its pipeline declared it (stage 5: compute; `size`: the whole binding, `cbuf`, `offset`: where its pointer
    /// lies, `why`: what the bound said), and what nobody could read a second time (Lack bits, 0: all was read).
    struct BehindName {
        enum Lack : u32 { Image = 1, Window = 2, Copy = 4, Index = 8 }; ///< A word an image has / out of a window / of a buffer copy; the index list
        u64 program{};
        u32 stage{}, index{}, size{}, why{}, cbuf{}, offset{}, lacks{};
    };

private:
    struct Behind {
        u64 page{}, begin{}, tick{}; ///< tick 0: none
        BehindName name;
        u32 written{};
        std::vector<u8> bytes;
        u64 asked{}, looked{}, looked_unread{}, spoiled{}, wrong{}, planted{}, found{};
        u64 own_only{}, own_changed{}; ///< Of those given up: only our own hands stored there / and the bytes are others now
        std::array<u64, 4> lacks{};    ///< Looked at, by Lack bit
    } behind;
    void LookBehind();

public:
    /// One whose end rests on something nobody could look at twice (`name.lacks`) goes before the others.
    void WatchBehind(DAddr addr, u32 written, u64 host_addr, const BehindName& name);

private:
    void TouchedMarked(u64 first, u64 last, bool write);
    void PrintEarly();

#endif
    /// Backing page ranges to apply completion rules to, by (first << 32 | count) -> the earliest
    /// tick to look at (identical ranges merge), with the recording thread's new ones; under
    /// queue_mutex (taken after owned_mutex).
    std::mutex queue_mutex;
    std::condition_variable_any release_cv;
    std::unordered_map<u64, u64> release_queue;
    /// Ranges whose leases mapping changes may have dropped (LeaseLostHook, any thread), drained
    /// by RevalidateLeases; over the limit, everything is revalidated.
    struct LostLease {
        u64 begin{};
        u64 size{};
        Common::Nx2Direct::LeaseLoss source{};
    };
    std::mutex lost_mutex;
    std::vector<LostLease> lost_leases;
    bool lost_overflow{};
    std::atomic<bool> lost_any{};
    /// Reports so far / revalidated (stored once a revalidation's re-installs and needs_ack are
    /// done): unequal, a revalidation is outstanding (AcknowledgeProtection waits for it).
    std::atomic<u64> lost_reported{};
    std::atomic<u64> lost_revalidated{};
    /// Mode-1 bytes before EvictSticky lifts settled ones (EDEN_NX2_DIRECT_STICKY_MB, 1024).
    u64 sticky_cap{};
    /// EDEN_NX2_DIRECT_LAZY_DONE (default on since gate 6; =off: a release entry for every
    /// write, as before): no release entry for ordinary sticky writes (QueueWriteRelease).
    bool lazy_done{true};
    /// ReleaseRange: a read-only page (no write since it was owned or kept) is left as it is
    /// when bit (flags & STALE) is set: bit 0 for a page not stale, bit STALE for a stale one.
    /// With sticky leases, both; with lazy_done, not a STALE one (an orphan re-armed by a read:
    /// possibly uncertain installed protection, released at its orphan entry's completion).
    u64 skip_read_only{};
    /// With sticky leases a written page stays armed as it is when its write completes (no
    /// downgrade, no release; KEPT); a guest fault lowers it (WaitOwnership: a read to 1, a write
    /// to 0). KEPT pages (count) and their mode-2 bytes.
    std::atomic<u64> kept_pages{};
    std::atomic<u64> kept2_bytes{};
    std::atomic<bool> needs_ack{};
    std::mutex ack_mutex; ///< Held across a whole AcknowledgeProtection (before owned_mutex)
    std::atomic<u64> submit_requested_tick{};
    std::function<bool()> submit_requester;
    /// Asks for a submit of `recorded` once (submit_requested_tick); a request that could not be
    /// queued is taken back, so the caller's next poll asks again. Never blocks.
    void RequestSubmit(u64 recorded);
    std::jthread releaser;

    static inline DirectMemory* instance{};
};

} // namespace Vulkan
