// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <pthread.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

#include "common/nx2_frame_timeline.h"

namespace Common::FrameTimeline {

namespace {

struct Record32 {
    u64 t;
    u64 a;
    u64 b;
    u32 c;
    u16 ev;
    u16 host;
};
static_assert(sizeof(Record32) == 32);

constexpr u32 MaxHostThreads = 4096;

u64 Now() {
#ifdef __APPLE__
    return mach_absolute_time();
#else
    return static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

u64 MonoRawNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ULL + static_cast<u64>(ts.tv_nsec);
}

struct Timeline {
    Timeline() {
        const char* events = std::getenv("EDEN_NX2_FRAME_TIMELINE_EVENTS");
        size_t count = events != nullptr ? std::strtoull(events, nullptr, 0) : 0;
        if (count == 0) {
            count = size_t{8} << 20;
        }
        mask = std::bit_ceil(count) - 1;
        // calloc: pages are only backed as the ring reaches them.
        ring = static_cast<Record32*>(std::calloc(mask + 1, sizeof(Record32)));
        const char* out = std::getenv("EDEN_NX2_FRAME_TIMELINE_OUT");
        path = out != nullptr ? out : "frame_timeline.bin";
    }

    Record32* ring{};
    size_t mask{};
    std::string path;
    std::atomic<u64> head{};
    std::atomic<bool> frozen{};
    std::atomic<u32> next_host{1};

    std::mutex names_mutex;
    std::vector<std::string> host_names = std::vector<std::string>(MaxHostThreads);
    std::map<u64, std::string> guest_names;
    std::map<u64, std::string> object_names;
    std::unordered_set<u64> guest_asked;
    std::array<std::atomic<u64>, 1024> guest_asked_bits{}; ///< tids below 65536
};

Timeline& Get() {
    static Timeline* timeline = new Timeline{}; // Never destroyed: recorders may outlive exit.
    return *timeline;
}

thread_local u16 t_host = 0;

std::string CurrentThreadName() {
    char name[64]{};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    return name;
}

u16 HostIndex(Timeline& tl) {
    if (t_host == 0) [[unlikely]] {
        const u32 index = tl.next_host.fetch_add(1, std::memory_order_relaxed);
        t_host = static_cast<u16>(index < MaxHostThreads ? index : 0);
        if (t_host != 0) {
            std::string name = CurrentThreadName();
            std::scoped_lock lk{tl.names_mutex};
            tl.host_names[t_host] = name.empty() ? "?" : name;
        }
    }
    return t_host;
}

#ifdef NX2_TIMELINE_WAITS
/// The records after which the thread's CPU time is stored: what begins or ends a run, a wait, an
/// idle time or a command. frame_timeline.py takes work from it instead of from what is left over.
constexpr bool IsStamped(Ev ev) {
    switch (ev) {
    case Ev::ThreadRun:
    case Ev::HostBlockBegin:
    case Ev::HostBlockEnd:
    case Ev::GpuCmdBegin:
    case Ev::GpuCmdEnd:
    case Ev::GpuPendingBegin:
    case Ev::GpuPendingEnd:
    case Ev::VkSubmit:
    case Ev::FenceReleased:
    case Ev::PresentEnter:
    case Ev::PresentWaited:
    case Ev::PresentComposited:
    case Ev::PresentPaced:
    case Ev::OcclReadWaitBegin:
    case Ev::OcclReadWaitEnd:
    case Ev::BackIdleBegin:
    case Ev::BackIdleEnd:
    case Ev::XferRetryBegin:
    case Ev::XferRetryEnd:
        return true;
    default:
        return false;
    }
}
#endif

void WriteDump(Timeline& tl) {
    // Let recorders that passed the frozen check finish their slot.
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    const u64 head = tl.head.load(std::memory_order_acquire);
    const u64 size = tl.mask + 1;
    const u64 count = head < size ? head : size;
    const u64 first = head - count;
    std::FILE* file = std::fopen(tl.path.c_str(), "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "nx2timeline: cannot write %s\n", tl.path.c_str());
        return;
    }
    u32 numer = 1, denom = 1;
#ifdef __APPLE__
    mach_timebase_info_data_t info{};
    mach_timebase_info(&info);
    numer = info.numer;
    denom = info.denom;
#endif
    const u64 calib_t = Now();
    const u64 calib_ns = MonoRawNs();
    std::fwrite("NX2FTL01", 1, 8, file);
    const u64 header[6]{numer, denom, calib_t, calib_ns, count, head};
    std::fwrite(header, sizeof(header), 1, file);
    for (u64 i = 0; i < count; ++i) {
        std::fwrite(&tl.ring[(first + i) & tl.mask], sizeof(Record32), 1, file);
    }
    // Text section: host threads, guest threads, objects, then the static strings records point
    // at (KAutoObject type names, HLE service names).
    std::string text;
    std::unordered_set<u64> strings;
    for (u64 i = 0; i < count; ++i) {
        const Record32& r = tl.ring[(first + i) & tl.mask];
        if (r.ev == static_cast<u16>(Ev::Signal) && r.b != 0) {
            strings.insert(r.b);
        } else if (r.ev == static_cast<u16>(Ev::HleBegin) && r.a != 0) {
            strings.insert(r.a);
        }
    }
    {
        std::scoped_lock lk{tl.names_mutex};
        for (u32 i = 1; i < MaxHostThreads; ++i) {
            if (!tl.host_names[i].empty()) {
                text += "H " + std::to_string(i) + " " + tl.host_names[i] + "\n";
            }
        }
        for (const auto& [tid, name] : tl.guest_names) {
            text += "G " + std::to_string(tid) + " " + name + "\n";
        }
        for (const auto& [key, name] : tl.object_names) {
            text += "O " + std::to_string(key) + " " + name + "\n";
        }
    }
    for (const u64 pointer : strings) {
        text += "S " + std::to_string(pointer) + " " + reinterpret_cast<const char*>(pointer) + "\n";
    }
    std::fwrite(text.data(), 1, text.size(), file);
    std::fclose(file);
    std::fprintf(stderr, "nx2timeline wrote %llu records (%llu recorded) to %s\n",
                 static_cast<unsigned long long>(count), static_cast<unsigned long long>(head),
                 tl.path.c_str());
}

} // Anonymous namespace

void RecordSlow(Ev ev, u64 a, u64 b, u64 c) {
    Timeline& tl = Get();
    if (tl.frozen.load(std::memory_order_relaxed) || tl.ring == nullptr) {
        return;
    }
    const u16 host = HostIndex(tl);
    const u64 slot = tl.head.fetch_add(1, std::memory_order_relaxed) & tl.mask;
    tl.ring[slot] = {Now(), a, b, static_cast<u32>(c), static_cast<u16>(ev), host};
#if defined(NX2_TIMELINE_WAITS) && defined(__APPLE__)
    if (IsStamped(ev)) {
        const u64 cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        const u64 stamp = tl.head.fetch_add(1, std::memory_order_relaxed) & tl.mask;
        tl.ring[stamp] = {tl.ring[slot].t, cpu, 0, 0, static_cast<u16>(Ev::CpuStamp), host};
    }
#endif
}

void NameHostThread(const char* name) {
    if (!enabled) {
        return;
    }
    Timeline& tl = Get();
    const u16 host = HostIndex(tl);
    if (host != 0) {
        std::scoped_lock lk{tl.names_mutex};
        tl.host_names[host] = name;
    }
}

void NameObject(u64 key, std::string name) {
    if (!enabled) {
        return;
    }
    Timeline& tl = Get();
    std::scoped_lock lk{tl.names_mutex};
    tl.object_names.try_emplace(key, std::move(name));
}

void NameGuestThread(u64 tid, std::string name) {
    if (!enabled) {
        return;
    }
    Timeline& tl = Get();
    std::scoped_lock lk{tl.names_mutex};
    tl.guest_names[tid] = std::move(name);
}

bool NeedGuestThreadName(u64 tid) {
    if (!enabled) {
        return false;
    }
    Timeline& tl = Get();
    if (tid < tl.guest_asked_bits.size() * 64) {
        const u64 bit = u64{1} << (tid % 64);
        auto& word = tl.guest_asked_bits[tid / 64];
        return (word.load(std::memory_order_relaxed) & bit) == 0 &&
               (word.fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
    }
    std::scoped_lock lk{tl.names_mutex};
    return tl.guest_asked.insert(tid).second;
}

void Finish() {
    if (!enabled) {
        return;
    }
    Timeline& tl = Get();
    if (tl.frozen.exchange(true)) {
        return;
    }
    std::thread([&tl] { WriteDump(tl); }).detach();
}

} // namespace Common::FrameTimeline
