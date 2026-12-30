// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string_view>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_env.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_range_summary.h"

// Direct guest memory, phase D1: storage buffers bind host-imported windows
// over the guest DRAM backing (VK_EXT_external_memory_host) instead of buffer cache copies, so
// guest memory is the one copy of their bytes.
//
// Direct storage buffers are on whenever the application runs on the hypervisor (its VM
// attached); otherwise storage buffers stay buffer cache copies (the legacy path). Decided once
// for the emulator process, by its first session: one without the hypervisor (a Dynarmic title,
// a firmware applet booted first) keeps it off until a restart.
// Demand ownership (no switch): GPU-written direct pages (class G) are protected for the guest
// until the writing tick really completed, GPU-read ones (class R) for writes while reads are in
// flight; a fault waits for exactly that work, a write into class R demotes it to the legacy copy
// (class S). Fences stay as they are (Vulkan::DirectMemory).
// EDEN_NX2_DIRECT_RO_ONLY=1   only read-only storage bindings go direct (written ones stay legacy)
// EDEN_NX2_DIRECT_WINDOW=N    window granularity in bytes (K/M suffix), default 2M; a multiple of
//                             the host page (16 KiB)
// EDEN_NX2_DIRECT_MAX_MB=N    live window bytes before least recently used ones retire (default an
//                             eighth of the host's memory, 2048 to 6144): a window's pages are
//                             wired once it is resident
namespace VideoCommon::Nx2Direct {

struct Config {
    bool enabled{};
    bool ro_only{};
    u64 window_size{};
    u64 max_live_bytes{};
};

inline const Config& Get() {
    static const Config config = [] {
        using namespace Common::Literals;
        Config c{};
        // Only on the hypervisor, whose page leases protect guest memory from the guest while
        // GPU work over it is in flight (Common::Nx2Direct::CpuBackend). The application (and its
        // backend) exists before the GPU, the first reader; decided once for the process.
        const auto backend = Common::Nx2Direct::g_cpu_backend.load();
        c.enabled = backend == Common::Nx2Direct::CpuBackend::Hypervisor;
        if (backend == Common::Nx2Direct::CpuBackend::Unknown) {
            LOG_CRITICAL(HW_GPU, "nx2direct: read before the application's CPU backend is "
                                 "known: off, legacy storage buffers");
        } else if (!c.enabled) {
            LOG_INFO(HW_GPU, "nx2direct: off, legacy storage buffers: the session does not "
                             "run on the hypervisor");
        }
        Common::Nx2Direct::g_direct_latched.store(c.enabled);
        const char* ro_only = std::getenv("EDEN_NX2_DIRECT_RO_ONLY");
        c.ro_only = ro_only != nullptr && ro_only[0] == '1';
        c.window_size = 2_MiB;
        if (const char* window = std::getenv("EDEN_NX2_DIRECT_WINDOW")) {
            char* end = nullptr;
            u64 value = std::strtoull(window, &end, 0);
            if (end != nullptr && (*end == 'K' || *end == 'k')) {
                value <<= 10;
            } else if (end != nullptr && (*end == 'M' || *end == 'm')) {
                value <<= 20;
            }
            if (value != 0) {
                c.window_size = std::bit_ceil(Common::AlignUp(value, u64{16_KiB}));
            }
        }
        // Against unbounded growth, and against wiring too much of a small host's memory. Past it
        // windows retire and are imported again, which costs time: Ocarina and Mario Kart stay near
        // 500 MiB, but Donkey Kong passes 2 GiB (0.65 imports a picture there, none with 6 GiB).
        // Windows are guest memory, so the process does not grow with them; Metal's count of
        // allocated memory, and with it the texture collector's, does.
        c.max_live_bytes = std::clamp<u64>(Common::GetMemInfo().TotalPhysicalMemory / 8, 2048_MiB, 6144_MiB);
        if (const char* max_mb = std::getenv("EDEN_NX2_DIRECT_MAX_MB")) {
            const u64 value = std::strtoull(max_mb, nullptr, 0);
            if (value != 0) {
                c.max_live_bytes = value << 20;
            }
        }
        return c;
    }();
    return config;
}

inline bool Enabled() {
    static const bool on = Get().enabled;
    return on;
}

/// Direct pages: 4 KiB device pages whose bytes live only in guest memory (sticky in D1). The
/// buffer cache never write-protects them and never treats its copies of them as current.
/// One bit per page over the 2^36 bytes of device address space, laid out like the buffer
/// cache's word managers (64 pages a word).
class Pages {
public:
    static constexpr u64 PAGE_BITS = 12;
    static constexpr u64 PAGE_SIZE = u64{1} << PAGE_BITS;
    static constexpr u64 ADDRESS_BITS = 36;
    static constexpr u64 NUM_WORDS = (u64{1} << (ADDRESS_BITS - PAGE_BITS)) / 64;

    /// Any page is direct (cheap gate for the hot paths).
    [[nodiscard]] static bool Any() noexcept {
        return any.load(std::memory_order_acquire);
    }

    /// Bits of word `word_index` (pages word_index * 64 ...), 0 while nothing is direct.
    [[nodiscard]] static u64 Word(u64 word_index) noexcept {
        if (!Any() || word_index >= NUM_WORDS) [[likely]] {
            return 0;
        }
        return words[word_index].load(std::memory_order_relaxed);
    }

    [[nodiscard]] static bool AnyIn(u64 addr, u64 size) noexcept {
        if (!Any() || size == 0) [[likely]] {
            return false;
        }
        if (size < (u64{2} << BLOCK_BITS) || !RangeSummary::On()) [[likely]] {
            return WalkAny(addr, size);
        }
        return AnyInLong(addr, size);
    }

    [[nodiscard]] static bool WalkAny(u64 addr, u64 size) noexcept {
        bool found = false;
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            found |= (words[index].load(std::memory_order_relaxed) & mask) != 0;
            return found;
        });
        return found;
    }

    /// AnyIn of a long range: only the 2 MiB blocks that ever had a direct page are walked, as in
    /// DemotedIn. Not inlined: AnyIn is, at many places.
    [[nodiscard, gnu::noinline]] static bool AnyInLong(u64 addr, u64 size) noexcept {
        const auto blocks = [&] {
            const u64 end = addr + size;
            const u64 last = (std::min)((end - 1) >> BLOCK_BITS, NUM_BLOCK_WORDS * 64 - 1);
            for (u64 at = addr >> BLOCK_BITS; at <= last;) {
                const u64 stop = (std::min)(last, at | 63);
                u64 look = direct_blocks[at >> 6].load(std::memory_order_relaxed) &
                           (~u64{0} << (at & 63)) & (~u64{0} >> (63 - (stop & 63)));
                for (; look != 0; look &= look - 1) {
                    const u64 block = (at & ~u64{63}) + static_cast<u64>(std::countr_zero(look));
                    const u64 begin = (std::max)(addr, block << BLOCK_BITS);
                    if (WalkAny(begin, (std::min)(end, (block + 1) << BLOCK_BITS) - begin)) {
                        return true;
                    }
                }
                at = stop + 1;
            }
            return false;
        };
        const bool found = blocks();
        if (RangeSummary::Verify()) {
            return RangeSummary::Compare("direct", addr, size, found, WalkAny(addr, size));
        }
        return found;
    }

    [[nodiscard]] static bool AllIn(u64 addr, u64 size) noexcept {
        if (!Any() || size == 0) {
            return size == 0;
        }
        bool all = true;
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            all &= (words[index].load(std::memory_order_relaxed) & mask) == mask;
            return !all;
        });
        return all;
    }

    /// Some page of the range was demoted (class S: never direct again).
    [[nodiscard]] static bool DemotedIn(u64 addr, u64 size) noexcept {
        if (!demoted_any.load(std::memory_order_acquire) || size == 0) [[likely]] {
            return false;
        }
        // Only the 2 MiB blocks that ever had a demoted page are walked (SDR N4).
        const u64 end = addr + size;
        for (u64 block = addr >> BLOCK_BITS;
             block <= (end - 1) >> BLOCK_BITS && (block >> 6) < NUM_BLOCK_WORDS; ++block) {
            if (((demoted_blocks[block >> 6].load(std::memory_order_relaxed) >> (block & 63)) &
                 1) == 0) {
                continue;
            }
            const u64 begin = (std::max)(addr, block << BLOCK_BITS);
            const u64 stop = (std::min)(end, (block + 1) << BLOCK_BITS);
            bool found = false;
            ForEachWord(begin, stop - begin, [&](u64 index, u64 mask) {
                found |= (demoted[index].load(std::memory_order_relaxed) & mask) != 0;
                return found;
            });
            if (found) {
                return true;
            }
        }
        return false;
    }

    /// Bytes of the pages of [addr, addr + size) that are demoted (whole pages).
    [[nodiscard]] static u64 DemotedBytes(u64 addr, u64 size) noexcept {
        if (!demoted_any.load(std::memory_order_acquire) || size == 0) {
            return 0;
        }
        u64 pages = 0;
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            pages += static_cast<u64>(
                std::popcount(demoted[index].load(std::memory_order_relaxed) & mask));
            return false;
        });
        return pages << PAGE_BITS;
    }

    /// Bytes from addr before the first demoted page of [addr, addr + size) (size if none).
    [[nodiscard]] static u64 UndemotedPrefix(u64 addr, u64 size) noexcept {
        if (!demoted_any.load(std::memory_order_acquire) || size == 0) {
            return size;
        }
        const u64 first = addr >> PAGE_BITS;
        const u64 last = (addr + size - 1) >> PAGE_BITS;
        for (u64 page = first; page <= last && (page >> 6) < NUM_WORDS; ++page) {
            if (((demoted[page >> 6].load(std::memory_order_relaxed) >> (page & 63)) & 1) != 0) {
                return page == first ? 0 : (page << PAGE_BITS) - addr;
            }
        }
        return size;
    }

    /// What demoted a page (census: the first source of each 2 MiB block, FirstDemote*).
    enum class Source : u8 {
        RoSync = 1,  ///< A legacy read-only sync over direct pages
        WriterSync,  ///< A writer's (or unannotated) sync, before the tracker pass
        LegacyWrite, ///< DemoteForLegacyWrite: a written legacy storage binding
        Alias,       ///< ... sent legacy by an alias rule (ReconcileDirectAliases)
        MarkWritten, ///< MarkWrittenBuffer: a legacy GPU writer (texel, TFB, ObtainBuffer, ...)
        RFault,      ///< A guest write fault into class R with a pending read
        HostR,       ///< A kernel/HLE write into class R with a pending read
        Lease,       ///< A lease that could not be installed on the resolved backing
    };

    /// Demotes the pages of [addr, addr + size) to class S: no longer direct (sticky; D3.3 makes
    /// the sources expire instead). Any thread (the guest's fault path).
    static void Demote(u64 addr, u64 size, Source source) {
        if (size == 0 || !words) {
            return;
        }
        if (Nx2Perf::enabled) [[unlikely]] {
            // Census: each 2 MiB block's first demote source (and whether after frame 600).
            const bool late = frame.load(std::memory_order_relaxed) >= 600;
            for (u64 block = addr >> BLOCK_BITS; block <= (addr + size - 1) >> BLOCK_BITS &&
                                                 block < (NUM_BLOCK_WORDS << 6);
                 ++block) {
                u8 none = 0;
                if (first_source[block].compare_exchange_strong(none, static_cast<u8>(source),
                                                                std::memory_order_relaxed)) {
                    const u32 index = static_cast<u32>(source) - 1;
                    Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                        static_cast<u32>(Nx2Perf::Counter::FirstDemoteRoSync) + index));
                    if (late) {
                        Nx2Perf::Add(static_cast<Nx2Perf::Counter>(
                            static_cast<u32>(Nx2Perf::Counter::FirstDemoteLateRoSync) + index));
                    }
                }
            }
        }
        // Blocks before pages: a reader synchronized with this demote sees both (relaxed: an
        // unsynchronized reader may miss a demote in flight, as before).
        for (u64 block = addr >> BLOCK_BITS;
             block <= (addr + size - 1) >> BLOCK_BITS && (block >> 6) < NUM_BLOCK_WORDS; ++block) {
            demoted_blocks[block >> 6].fetch_or(u64{1} << (block & 63), std::memory_order_relaxed);
        }
        // Demoted before cleared, the clear a release: a Mark whose acquiring fetch_or reads
        // this clear (or a later RMW) sees the demoted bit and takes the page back out.
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            demoted[index].fetch_or(mask, std::memory_order_relaxed);
            words[index].fetch_and(~mask, std::memory_order_release);
            return false;
        });
        demoted_any.store(true, std::memory_order_release);
        Nx2Perf::BumpDirectStateGen();
    }

    /// Takes the pages of [addr, addr + size) out of direct (plain again, convertible later):
    /// their device mapping no longer reaches memory a lease protects (a device Map to another
    /// owner, a stale bit HostRange or EnsureDirect found). Demoted bits stay. Any thread.
    /// Returns how many pages were direct; only those bump
    /// direct_state_gen.
    static u64 Retire(u64 addr, u64 size) {
        if (size == 0 || !words) {
            return 0;
        }
        u64 cleared = 0;
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            // Always the RMW, never a load first: Mark's acquire fetch_or and this release
            // fetch_and are ordered on the word, so either the clear wins or the mark sees the
            // Map that retired (and walks again). A plain load could miss a racing mark.
            const u64 old = words[index].fetch_and(~mask, std::memory_order_release);
            cleared += static_cast<u64>(std::popcount(old & mask));
            return false;
        });
        if (cleared != 0) {
            Nx2Perf::BumpDirectStateGen();
        }
        return cleared;
    }

    /// A new emulation session (DirectMemory::Init, before any guest work): no page is direct or
    /// demoted. The bits are process statics and device addresses repeat across sessions, so a
    /// bit left by the last session would make the next one's memory (an LLE applet's) direct.
    /// Allocates the arrays on the first call (Mark still does if Init never ran).
    static void Reset() {
        if (!words) {
            AllocateArrays();
        } else {
            for (u64 i = 0; i < NUM_WORDS; ++i) {
                words[i].store(0, std::memory_order_relaxed);
                demoted[i].store(0, std::memory_order_relaxed);
            }
            for (u64 i = 0; i < NUM_BLOCK_WORDS; ++i) {
                demoted_blocks[i].store(0, std::memory_order_relaxed);
                direct_blocks[i].store(0, std::memory_order_relaxed);
            }
            for (u64 i = 0; i < NUM_BLOCK_WORDS * 64; ++i) {
                first_source[i].store(0, std::memory_order_relaxed);
            }
        }
        any.store(false, std::memory_order_release);
        demoted_any.store(false, std::memory_order_release);
        Nx2Perf::BumpDirectStateGen();
    }

    /// Demote with a reason for the log (the first 48 of a run): which cache copy displaced it.
    static void DemoteFor(u64 addr, u64 size, const char* why, u64 detail, Source source);

    /// Frames (DirectMemory::TickFrame).
    static inline std::atomic<u64> frame{};

    /// Marks the pages of [addr, addr + size) direct; `on_new(begin, end)` gets each run of pages
    /// that was not direct before (page-aligned byte addresses), before it is marked.
    template <typename Func>
    static void Mark(u64 addr, u64 size, Func&& on_new) {
        if (size == 0) {
            return;
        }
        if (!words) {
            AllocateArrays();
        }
        const u64 first = addr >> PAGE_BITS;
        const u64 last = (addr + size - 1) >> PAGE_BITS;
        u64 run_begin = 0;
        bool in_run = false;
        bool any_new = false;
        for (u64 page = first; page <= last && (page >> 6) < NUM_WORDS; ++page) {
            const bool direct =
                ((words[page >> 6].load(std::memory_order_relaxed) >> (page & 63)) & 1) != 0;
            if (!direct && !in_run) {
                run_begin = page;
                in_run = true;
                any_new = true;
            } else if (direct && in_run) {
                on_new(run_begin << PAGE_BITS, page << PAGE_BITS);
                in_run = false;
            }
        }
        if (in_run) {
            on_new(run_begin << PAGE_BITS, (last + 1) << PAGE_BITS);
        }
        // Blocks before pages, as in Demote: a reader synchronized with this mark sees both.
        if (!RangeSummary::Planted(RangeSummary::Place::Direct)) {
            for (u64 block = addr >> BLOCK_BITS;
                 block <= (addr + size - 1) >> BLOCK_BITS && (block >> 6) < NUM_BLOCK_WORDS;
                 ++block) {
                direct_blocks[block >> 6].fetch_or(u64{1} << (block & 63),
                                                   std::memory_order_acquire);
            }
        }
        RangeSummary::NotePlace(RangeSummary::Place::Direct);
        // A Demote racing this mark (after the caller's DemotedIn check) must not leave a page
        // direct and demoted: either its clear comes after this fetch_or in the word's order and
        // wins, or this acquiring fetch_or reads it, so the demoted bit (set before the clear) is
        // visible to the re-read below and the page is cleared again. Demoted bits never clear.
        ForEachWord(addr, size, [&](u64 index, u64 mask) {
            words[index].fetch_or(mask, std::memory_order_acquire);
            const u64 lost = mask & demoted[index].load(std::memory_order_relaxed);
            if (lost != 0) [[unlikely]] {
                words[index].fetch_and(~lost, std::memory_order_relaxed);
            }
            return false;
        });
        any.store(true, std::memory_order_release);
        if (any_new) {
            Nx2Perf::BumpDirectStateGen();
        }
    }

private:
    /// The bit arrays, zeroed (words last: it is what the !words checks test).
    static void AllocateArrays() {
        demoted = std::make_unique<std::atomic<u64>[]>(NUM_WORDS);
        demoted_blocks = std::make_unique<std::atomic<u64>[]>(NUM_BLOCK_WORDS);
        direct_blocks = std::make_unique<std::atomic<u64>[]>(NUM_BLOCK_WORDS);
        first_source = std::make_unique<std::atomic<u8>[]>(NUM_BLOCK_WORDS * 64);
        words = std::make_unique<std::atomic<u64>[]>(NUM_WORDS);
    }

    template <typename Func>
    static void ForEachWord(u64 addr, u64 size, Func&& func) {
        const u64 first = addr >> PAGE_BITS;
        const u64 last = (addr + size - 1) >> PAGE_BITS;
        for (u64 index = first >> 6; index <= (last >> 6) && index < NUM_WORDS; ++index) {
            const u64 lo = index == (first >> 6) ? (first & 63) : 0;
            const u64 hi = index == (last >> 6) ? (last & 63) : 63;
            const u64 mask = (hi == 63 ? ~u64{0} : ((u64{1} << (hi + 1)) - 1)) & (~u64{0} << lo);
            if (func(index, mask)) {
                return;
            }
        }
    }

    static inline std::atomic<bool> any{false};
    static inline std::unique_ptr<std::atomic<u64>[]> words;
    static inline std::atomic<bool> demoted_any{false};
    static inline std::unique_ptr<std::atomic<u64>[]> demoted;
    /// One bit per 2 MiB block that ever had a demoted page (DemotedIn's summary).
    static constexpr u64 BLOCK_BITS = 21;
    static constexpr u64 NUM_BLOCK_WORDS = (u64{1} << (ADDRESS_BITS - BLOCK_BITS)) / 64;
    static inline std::unique_ptr<std::atomic<u64>[]> demoted_blocks;
    /// One bit per 2 MiB block that ever had a direct page (AnyIn's summary).
    static inline std::unique_ptr<std::atomic<u64>[]> direct_blocks;
    /// Census: each 2 MiB block's first demote Source (0: never demoted).
    static inline std::unique_ptr<std::atomic<u8>[]> first_source;
};

inline void Pages::DemoteFor(u64 addr, u64 size, const char* why, u64 detail, Source source) {
    // Book windows never mark a page direct. A fault on their R lease still demotes it.
    if (!AnyIn(addr, size) && !(BookDoor::decide && (source == Source::RFault || source == Source::HostR))) {
        return;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
        LOG_INFO(HW_GPU, "nx2direct: demote {:#x}+{:#x} to class S: {} {}", addr, size, why,
                 detail);
    }
    Demote(addr, size, source);
}

} // namespace VideoCommon::Nx2Direct
