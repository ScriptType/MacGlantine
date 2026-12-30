// SPDX-License-Identifier: GPL-2.0-or-later
// nx2_save_reads.h. Included by nx2_coh_book_feed.cpp.
#include "video_core/nx2_save_reads.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace VideoCommon::SaveReads {
namespace {
const char* const option = std::getenv("EDEN_NX2_BOOK_SAVE_READS");
const bool plant = option && std::string_view{option} == "plant";
constexpr u64 Bits = 12, Group = 4; ///< 4 KB; four of them are 16 KB
struct Page {
    u64 device{};      ///< Its page there, for the trace
    u32 live4{};       ///< Bytes of the last batch, not touched and not saved again yet
    u32 live16{};      ///< ... and nobody has touched the 16 KB either
    struct Copy {
        u32 bytes{};
        u64 after{};   ///< The last fence recorded before it. A later one covers it
    };
    std::array<Copy, 2> copies{}; ///< Mirrored at once / owed, the chip had not finished the source
    u64 batch{}, asked{};
    bool armed{}, stored_first{}, saved{}, read{};
};
std::mutex mutex;
std::unordered_map<u64, Page> pages; ///< By page of the backing. Bounded by the memory of the console
std::vector<u64> to_arm;             ///< Pages of the backing
struct Sums {
    u64 bytes{}, landings{}, other_bytes{};                                ///< Saved for fences: bytes, pages x landings. By others
    u64 read4{}, read16{}, stored4{}, stored16{}, again{}, again_less{};   ///< What became of them. again_less: replaced by a smaller save
    u64 pages_saved{}, pages_read{}, groups_read{}, reads{}, stores{};
    struct Copies {
        u64 copies{}, bytes{}, read{}, read_bytes{}, stored{}, stored_bytes{};
    };
    std::array<Copies, 2> copied{};
    u64 asked{}, armed{}, planted{}, caught{}, pictures{}, full{};
} sums;
u64 batch{1}, fences{}, signalled{}, arm_calls{};
u64 (*arm_hook)(void*, std::span<const u64>){};
bool (*touch_hook)(void*, u64){};
void* hook_context{};
thread_local std::vector<Run> wrote;
thread_local bool listening{};

void Trace(u64 number, Page& page) {
    // Asked at every landing: a trace that still stands stays, one that a change of the mapping took is set again.
    page.armed = true;
    if (std::exchange(page.asked, batch) != batch) to_arm.push_back(number);
}
/// Each page of a run: its number, its device page, the bytes in it.
template <class F>
void EachPage(const Run& run, F&& each) {
    for (u64 at = 0; at < run.size;) {
        const u64 size = (std::min)(run.size - at, (u64{1} << Bits) - ((run.place + at) & ((u64{1} << Bits) - 1)));
        each((run.place + at) >> Bits, (run.device + at) >> Bits, static_cast<u32>(size));
        at += size;
    }
}
/// Whether the page was waiting for a touch. A planted one is only counted; a real reader after it is not seen before the next save.
bool Touch(u64 number, bool write, bool planted) {
    const auto it = pages.find(number);
    if (it == pages.end() || !std::exchange(it->second.armed, false)) return false;
    if (planted) return true;
    Page& page = it->second;
    ++(write ? sums.stores : sums.reads);
    for (size_t i = 0; i < page.copies.size(); ++i) {
        const Page::Copy copy = std::exchange(page.copies[i], {});
        if (!copy.bytes || signalled > copy.after) continue;
        ++(write ? sums.copied[i].stored : sums.copied[i].read);
        (write ? sums.copied[i].stored_bytes : sums.copied[i].read_bytes) += copy.bytes;
    }
    (write ? sums.stored4 : sums.read4) += std::exchange(page.live4, 0);
    const u64 first = number / Group * Group;
    bool group_read = false;
    for (u64 other = first; other < first + Group; ++other) {
        Page& near = pages[other];
        (write ? sums.stored16 : sums.read16) += std::exchange(near.live16, 0);
        group_read |= near.read;
    }
    if (write) return true;
    sums.groups_read += !group_read;
    sums.pages_read += !std::exchange(page.read, true);
    return true;
}
void Report() {
    const u64 n = (std::max<u64>)(sums.pictures, 1);
    u64 left = 0;
    for (const auto& [number, page] : pages) left += page.live4;
    LOG_INFO(HW_GPU,
             "coh_book save_reads {}: pictures={} saved={} ({}/picture) landings={}; 4 KB: read={} stored_first={} saved_again={} (by a smaller save={}) "
             "untouched={}; 16 KB: read={} stored_first={}; pages saved={} ever read={} 16 KB ever read={}; faults read={} store={}; "
             "saved by others={}; asked={} armed={} planted={} caught={} full={}",
             sums.full || sums.planted != sums.caught ? "WRONG" : !sums.armed ? "NOT_EXERCISED" : sums.planted ? "RIGHT" : "COUNTED",
             sums.pictures, sums.bytes, sums.bytes / n, sums.landings, sums.read4, sums.stored4, sums.again, sums.again_less, left, sums.read16, sums.stored16,
             sums.pages_saved, sums.pages_read, sums.groups_read, sums.reads, sums.stores, sums.other_bytes, sums.asked, sums.armed, sums.planted, sums.caught, sums.full);
    for (size_t i = 0; i < sums.copied.size(); ++i) {
        const auto& c = sums.copied[i];
        LOG_INFO(HW_GPU,
                 "coh_book copy_reads {} {}: copies={} bytes={}; a core at the target before a fence after the copy was signalled: read first pages={} bytes={}, "
                 "stored first pages={} bytes={} (a read after such a store is not seen); fences recorded={} signalled={}",
                 i ? "source_unfinished" : "mirrored", !c.copies ? "NOT_EXERCISED" : c.read ? "READ" : c.stored ? "NOT_READ_BUT_STORED" : "NOT_READ", c.copies, c.bytes,
                 c.read, c.read_bytes, c.stored, c.stored_bytes, fences, signalled);
    }
}
} // Anonymous namespace

const bool on = option && (std::string_view{option} == "1" || plant) && BookDoor::decide;

void SetHook(u64 (*arm)(void*, std::span<const u64>), bool (*touch)(void*, u64), void* context) noexcept {
    std::scoped_lock lock{mutex};
    arm_hook = arm;
    touch_hook = touch;
    hook_context = context;
}
void Listen() noexcept {
    wrote.clear();
    listening = true;
}
void Wrote(u64 place, u64 device, u64 size) noexcept try {
    if (listening) wrote.push_back({place, device, size});
} catch (...) {
    ++sums.full;
}
void Saved(bool fence) noexcept try {
    listening = false;
    std::scoped_lock lock{mutex};
    for (const Run& run : wrote) {
        if (!fence) {
            sums.other_bytes += run.size;
            continue;
        }
        sums.bytes += run.size;
        EachPage(run, [](u64 number, u64 device, u32 size) {
            const u64 first = number / Group * Group;
            // The other pages of the 16 KB are traced too: a read there counts for this save.
            for (u64 other = first; other < first + Group; ++other) {
                Page& near = pages[other];
                if (other != number && !near.device) near.device = device + other - number;
            }
            Page& page = pages[number];
            page.device = device;
            if (page.batch != batch) {
                ++sums.landings;
                sums.again += page.live4;
                if (size < page.live4) sums.again_less += page.live4;
                page.live4 = page.live16 = 0;
                page.batch = batch;
            }
            page.live4 += size;
            page.live16 += size;
            sums.pages_saved += !std::exchange(page.saved, true);
            for (u64 other = first; other < first + Group; ++other) Trace(other, pages[other]);
        });
    }
    wrote.clear();
} catch (...) {
    ++sums.full;
    wrote.clear();
}
static void Copied(size_t kind) noexcept try {
    listening = false;
    {
        std::scoped_lock lock{mutex};
        sums.copied[kind].copies += !wrote.empty();
        for (const Run& run : wrote) {
            sums.copied[kind].bytes += run.size;
            EachPage(run, [kind](u64 number, u64 device, u32 size) {
                Page& page = pages[number];
                page.device = device;
                Page::Copy& copy = page.copies[kind];
                copy = {.bytes = signalled > copy.after ? size : copy.bytes + size, .after = fences};
                Trace(number, page);
            });
        }
        wrote.clear();
    }
    Arm();
} catch (...) {
    ++sums.full;
    wrote.clear();
}
void Arm() noexcept try {
    std::vector<u64> devices, planted;
    {
        std::scoped_lock lock{mutex};
        ++batch;
        if (to_arm.empty() || !arm_hook) return;
        for (const u64 number : to_arm) devices.push_back(pages[number].device);
        if (plant) {
            for (const u64 number : to_arm) if (++arm_calls % 1000 == 0) planted.push_back(number);
        }
        to_arm.clear();
        sums.asked += devices.size();
    }
    // Not under the mutex: a core that faults meanwhile asks for it.
    std::ranges::sort(devices);
    const u64 armed = arm_hook(hook_context, devices);
    for (const u64 number : planted) {
        u64 device;
        {
            std::scoped_lock lock{mutex};
            device = pages[number].device;
        }
        if (!touch_hook(hook_context, device << Bits)) continue; // (a core was first, or the page takes no trace)
        std::scoped_lock lock{mutex};
        ++sums.planted;
        sums.caught += Touch(number, false, true);
    }
    std::scoped_lock lock{mutex};
    sums.armed += armed;
} catch (...) {
    ++sums.full;
}
void Mirrored() noexcept {
    Copied(0);
}
void Owed() noexcept {
    Copied(1);
}
u64 Fence() noexcept {
    std::scoped_lock lock{mutex};
    return ++fences;
}
void Signalled(u64 fence) noexcept {
    std::scoped_lock lock{mutex};
    signalled = (std::max)(signalled, fence);
}
namespace {
struct ReportPage {
    u64 device{};
    u32 due{};                                     ///< Fences with a report for it that are not through
    std::chrono::steady_clock::time_point first{}; ///< A read of it before the "done", with `left` of them due
    u32 left{};
};
std::unordered_map<u64, ReportPage> report_at; ///< Under mutex
} // namespace
void ReportAt(u64 page, u64 device) noexcept {
    if (!on) return;
    std::scoped_lock lock{mutex};
    report_at[page].device = device;
}
void ReportsDue(std::span<const u64> which) noexcept try {
    if (!on) return;
    std::vector<u64> devices;
    {
        std::scoped_lock lock{mutex};
        if (!arm_hook) return;
        for (const u64 page : which) {
            ReportPage& at = report_at[page];
            ++at.due;
            devices.push_back(at.device);
        }
    }
    std::ranges::sort(devices);
    (void)arm_hook(hook_context, devices); // (not under the mutex, as in Arm)
} catch (...) {
}
void ReportsIn(std::span<const u64> which) noexcept {
    if (!on) return;
    auto& counts = Common::EarlyDone::g_saves;
    std::scoped_lock lock{mutex};
    for (const u64 page : which) {
        const auto it = report_at.find(page);
        if (it == report_at.end() || it->second.due == 0) continue;
        --it->second.due;
        if (it->second.left != 0 && --it->second.left == 0) {
            const auto first = it->second.first;
            const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - first).count());
            counts.early_read_us += us;
            for (u64 old = counts.early_read_most.load(); old < us && !counts.early_read_most.compare_exchange_weak(old, us);) {
            }
        }
    }
}
void Touched(u64 place, bool write) noexcept {
    std::scoped_lock lock{mutex};
    if (const auto it = report_at.find(place >> Bits); it != report_at.end() && it->second.due != 0 && !write && !Common::PageGate::Load(place >> Bits).IsShut()) {
        ++Common::EarlyDone::g_saves.early_reads;
        if (it->second.left == 0) it->second.left = it->second.due, it->second.first = std::chrono::steady_clock::now();
    }
    (void)Touch(place >> Bits, write, false);
}
void Picture() noexcept {
    std::scoped_lock lock{mutex};
    if (++sums.pictures % 1800 == 0) Report();
}
} // namespace VideoCommon::SaveReads
