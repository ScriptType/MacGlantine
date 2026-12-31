// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "common/logging.h"
#include "video_core/nx2_book_door.h"
#include "video_core/cache_types.h"
#include "video_core/nx2_coh_store.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_perf_counters.h"

namespace VideoCommon::Coh {

namespace {
#ifdef NX2_COH_DIAG
// A negative control for the boot self-test only. Never drop a guest publication.
const bool drop_test_section = [] {
    const char* value = std::getenv("EDEN_NX2_COH_FAULT");
    const std::string_view spec{value ? value : ""};
    return spec.substr(0, spec.find(':')) == "section";
}();
#endif
constinit thread_local bool t_selftest = false;
/// Bit 2: publication at section end. Bit 3: its backing was already published.
constinit thread_local u8 t_fabric_only = 0;

/// One range per device alias of the marked store in the next section.
struct StoreNotes {
    u32 count = 0;
    std::array<std::pair<u64, u64>, 32> ranges{};
};
constinit thread_local StoreNotes t_store_notes{};
/// The section's number, shared by its aliases (0: none taken yet).
constinit thread_local u64 t_section_seq = 0;
/// The number of this thread's last CPU publication (0: the gather's, which mints none). Nobody reads it today.
constinit thread_local u64 t_cpu_seq = 0;
[[gnu::noinline]] void SectionMint() noexcept;
[[gnu::noinline]] void SectionCollected(bool stored) noexcept;
[[gnu::noinline]] void CpuMint(bool certain) noexcept;
[[gnu::noinline]] void PublishMarked(u64 device_addr, u64 size, bool physical) noexcept;

} // Anonymous namespace

u64 StampStandalone() noexcept {
    const u64 number = seq.fetch_add(1) + 1;
    g_op.stamp = number;
    return number;
}

namespace {
/// Checks the self-tests failed since boot (the measurement window starts the counters at 0
/// long after the boot self-tests ran: the tally is added again every frame)
std::atomic<u64> selftest_failed{0};
} // Anonymous namespace

void FlushOpCounters() noexcept {
    Nx2Perf::Add(Nx2Perf::Counter::CohSelftestFail,
                 selftest_failed.load(std::memory_order_relaxed));
}

void SelftestFailed(u64 count) noexcept {
    selftest_failed.fetch_add(count, std::memory_order_relaxed);
}

u64 AcceptStandalone() noexcept {
    return seq.fetch_add(1) + 1;
}

u8 ProdState() noexcept {
    return static_cast<u8>((t_selftest ? 1U : 0U) |
                           (t_materialising != 0 ? 2U : 0U) | t_fabric_only);
}

u64 EmitRange(u8 view, u8 kind, bool certain, u64 device_addr, u64 size) noexcept {
    u64 standalone = 0;
    if (kind == KindCpu) {
        if (!t_materialising) {
            CpuMint(certain);
            standalone = t_cpu_seq;
        }
    } else if (kind != KindUnprotect && kind != KindReprotect && !t_materialising) {
        standalone = AcceptStandalone();
    }
    // A CPU section already published the backing once; aliases below
    // are not new book stores.
    if (kind != KindCpu || !(t_fabric_only & 8)) BookDoor::Emitted(view, kind, certain, device_addr, size, standalone);
    return 0;
}

u64 EmitReport(u64 device_addr, bool has_timestamp) noexcept {
    const u64 number = AcceptStandalone();
    if (!t_selftest) CohBook::Feed::ReportBegins(device_addr, device_addr + (has_timestamp ? 16 : 4));
    const CohBook::Feed::ReportTelling told{device_addr, has_timestamp ? 16U : 4U};
    return number;
}

u64 EmitBindReach(u8 view, u64 device_addr, u64 size, bool in_op) noexcept {
    // A bind of the operation being set up is reserved: its cut and its
    // sequence number come at the commit, after all of the operation's preparation (a publish
    // that preparation causes must not outrank the write that consumes its bytes), and not at
    // all when the operation is dropped.
    const bool reserve = in_op && g_op.open;
    if (reserve && g_op.reserved < g_op.reservations.size()) {
        g_op.reservations[g_op.reserved++] = {device_addr, size, view, t_materialising == 0};
        g_op.reservations[g_op.reserved - 1].book = CohBook::Feed::Now();
        return 0;
    }
    if (reserve) [[unlikely]] {
        // No sequence number before the operation is accepted.
        CohBook::Feed::BindOverflow();
        return 0;
    }
    // A write of its own (a copy's or a DMA's destination marked written, a fill): accepted
    // where it is called.
    if (t_materialising == 0) {
        const u64 number = AcceptStandalone();
        if (number != 0) BookDoor::Emitted(view, KindDma, false, device_addr, size, number);
    }
    return 0;
}

std::span<const Reservation> TakeReservations() noexcept {
    OpState& op = g_op;
    const u32 count = std::exchange(op.reserved, 0U);
    return {op.reservations.data(), count};
}

std::span<const Reservation> Reserved() noexcept {
    return {g_op.reservations.data(), g_op.reserved};
}

void CommitReservation(const Reservation& reservation, bool mint) noexcept {
    const CohBook::Feed::Resolves told{reservation.book, reservation.view == ViewDirect, reservation.addr, reservation.addr + reservation.size, mint && reservation.mint};
}

void StoreMarked(u64 device_addr, u64 size) noexcept {
    if (size == 0) {
        return;
    }
    StoreNotes& notes = t_store_notes;
    if (notes.count == notes.ranges.size()) [[unlikely]] {
        // (the book goes by the place in the backing, and all addresses of one store are one place. Their hull is not)
        return;
    }
    notes.ranges[notes.count++] = {device_addr, size};
}

StoreNumber::StoreNumber() noexcept {
    t_section_seq = seq.fetch_add(1) + 1;
}

StoreNumber::StoreNumber(u64 published) noexcept {
    t_section_seq = published;
    t_fabric_only |= 8; // these alias notifications do not write a second time
}

void PublishBlock(const u8* host, u64 size, u64 device, u64& number) noexcept {
    if (!host || !size || StoreExcluded() || !BookDoor::Active()) return;
    if (!number) number = seq.fetch_add(1) + 1;
    t_cpu_seq = number;
    BookDoor::StoredPhysical(host, size, device, number);
}

u64 PublishRow(const u8* page, u64 device, std::span<const StoreShort::Block> stores) noexcept {
    const u64 first = seq.fetch_add(stores.size()) + 1;
    t_cpu_seq = first + stores.size() - 1;
    BookDoor::StoredRow(page, device, stores, first);
    return first;
}

StoreNumber::~StoreNumber() {
    t_fabric_only &= ~u8{8};
    t_section_seq = 0;
}

void PublishPhysical(const u8* host, u64 size, bool stored) noexcept {
    if (!stored || !size || t_host_access == 2 || (ProdState() & 3) || !BookDoor::Active()) return;
    SectionMint();
    t_cpu_seq = t_section_seq;
    const u64 device = t_store_notes.count ? t_store_notes.ranges[0].first : t_collect.count ? t_collect.addrs[0] : 0;
    BookDoor::StoredPhysical(host, size, device, t_section_seq);
}

void StoreSectionEnd(std::mutex& mutex, bool stored, StoreCut* /*cut*/) noexcept {
    if (std::exchange(t_host_access, 0) == 2) {
        stored = false; // a refused reservation: the write comes again
    }
    // ... and its exact bytes are published now, under the page lock, per alias and at
    // the section's one number (the gather publishes nothing for its rounded chunks any more)
    const bool physical = t_section_seq != 0;
    if (!physical) SectionCollected(stored);
    // The note of where the store is collected points into its caller's frame: it ends with the section.
    t_collect = {};
    t_collect_repair = false;
    // Under the page lock: a transfer or a landing sees the bytes and their version together
    StoreNotes& notes = t_store_notes;
#ifdef NX2_COH_DIAG
    if (t_selftest && drop_test_section) stored = false;
#endif
    if (stored) {
        for (u32 i = 0; i < notes.count; ++i) {
            PublishMarked(notes.ranges[i].first, notes.ranges[i].second, physical);
        }
    }
    notes.count = 0;
    t_section_seq = 0;
    mutex.unlock();
}

namespace {
// StoreSectionEnd, before a marked store's first publication: the section's number, under the
// page lock (a clear accepted before it has a smaller one, one accepted after it a larger one)
void SectionMint() noexcept {
    if (t_section_seq != 0) {
        return;
    }
    t_section_seq = seq.fetch_add(1) + 1;
}

// StoreSectionEnd, every section: the collected aliases of a store that happened. A store that
// did not happen (a re-mark, maintenance, a failed exclusive, a refused reservation) publishes
// nothing; what it announced is withdrawn.
void SectionCollected(bool stored) noexcept {
    const CollectNote& note = t_collect;
    if (note.count == 0 || note.size == 0) {
        return;
    }
    if (!stored) {
        return;
    }
    SectionMint();
    for (u64 i = 0; i < note.count; ++i) {
        BookDoor::Stored(note.addrs[i], note.addrs[i] + note.size, t_section_seq);
    }
}

// EmitRange, a CPU publication: its number. The gather's publication of a collector's rounded
// chunk (not certain, no tag) takes none: the store's section end published the exact bytes.
void CpuMint(bool certain) noexcept {
    if ((!certain && t_fabric_only == 0) || ((t_fabric_only & 8) && !t_section_seq)) {
        t_cpu_seq = 0;
        return;
    }
    const u64 own = t_section_seq;
    t_cpu_seq = own != 0 ? own : seq.fetch_add(1) + 1;
}

void PublishMarked(u64 device_addr, u64 size, bool physical) noexcept {
    SectionMint();
    t_fabric_only = physical ? 4 | 8 : 4; // bit 3: the backing was published before its aliases
    (void)EmitRange(ViewRam, KindCpu, true, device_addr, size);
    t_fabric_only = 0;
}

} // Anonymous namespace

void EdgeOpen(u64 device_page) noexcept {
    CohBook::Feed::Opened(device_page);
}

void NotifyInvalidation(u64 addr, u64 size, u32 which) noexcept {
    EmitInvalidate(addr, size, which);
}

u64 EmitTrap(u64 device_addr, u64 size) noexcept {
    const bool read_fault = t_read_fault == device_addr;
    t_read_fault = 0;
    if (read_fault) {
        return EmitRange(ViewRam, KindUnprotect, false, device_addr, size);
    }
    return 0;
}

u64 EmitInvalidate(u64 device_addr, u64 size, u32 which) noexcept {
    // Without the buffer cache: a mirror. Every cache but the query cache: a query result's
    // landing (the legacy query cache's; the report is the guest write). With the retire bit:
    // an unmap, not a write.
    if ((which & static_cast<u32>(CacheType::BufferCache)) == 0 ||
        (which & static_cast<u32>(CacheType::Retire)) != 0 ||
        which == static_cast<u32>(CacheType::NoQueryCache)) {
        return 0;
    }
    // The caller's bytes are in guest memory (its copy came first)
    return EmitRange(ViewRam, KindCpu, true, device_addr, size);
}

void DiscardOp() noexcept {
    OpState& op = g_op;
    op.open = false;
    op.seq = 0;
    op.reserved = 0;
}

void SelfTest() noexcept {
#ifdef NX2_COH_DIAG
    static std::atomic<bool> ran{};
    if (ran.exchange(true)) {
        return; // once a process
    }
    u32 failed = 0;
    std::string detail;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++failed;
            detail += detail.empty() ? "" : ", ";
            detail += what;
        }
    };
    // Also covers the joined helper thread created inside this test.
    const ImageExclusion suppress_images;
    t_selftest = true;
    try {
        // A reader takes the lock between the mark and the store. A failed store never publishes.
        {
            constexpr u64 addr = (u64{1} << 36) - 0x2000 + 0x40;
            std::mutex page_lock;
            std::atomic<u32> stage{0};
            u64 ram = 1;
            u64 reader_seq = 0;
            u64 reader_value = 0;
            const u64 before = seq.load(std::memory_order_relaxed);
            std::thread reader{[&] {
                t_selftest = true;
                while (stage.load(std::memory_order_acquire) != 1) {
                    std::this_thread::yield();
                }
                {
                    std::scoped_lock lock{page_lock};
                    reader_seq = seq.load(std::memory_order_relaxed);
                    reader_value = ram;
                }
                stage.store(2, std::memory_order_release);
            }};
            StoreMarked(addr, 8);
            stage.store(1, std::memory_order_release);
            while (stage.load(std::memory_order_acquire) != 2) {
                std::this_thread::yield();
            }
            {
                StoreSection section{page_lock};
                ram = 2;
            }
            reader.join();
            const u64 after = seq.load(std::memory_order_relaxed);
            check(reader_value == 1, "host: the reader saw the store");
            check(after - before == 1, "host: not exactly one publish");
            check(reader_seq < after, "host: the reader ranks at or above the store");
            // A store that did not happen publishes nothing
            StoreMarked(addr, 8);
            {
                StoreSection section{page_lock};
                section.stored = false;
            }
            check(seq.load(std::memory_order_relaxed) == after, "host: a failed store published");
        }
    } catch (...) {
        ++failed;
        detail += " (exception)";
    }
    t_selftest = false;
    const char* const fault = drop_test_section ? "section" : "";
    if (failed != 0) {
        SelftestFailed(failed);
        LOG_ERROR(Render_Vulkan, "EDEN_NX2_COH self-test: {} checks failed (fault \"{}\"): {}",
                  failed, fault, detail);
    } else {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_COH self-test: passed (fault \"{}\")", fault);
    }
#endif
}

} // namespace VideoCommon::Coh
