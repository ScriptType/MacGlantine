// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "yuzu_cmd/nx2_sampler.h"

#if defined(__APPLE__)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include "video_core/nx2_perf_counters.h"

namespace Nx2Sampler {
namespace {

constinit std::atomic<bool> stop_requested{};

// Owns the sampler threads: at exit (static destruction, after SDL_AppQuit shut the system
// down) it stops and joins them, so none outlives the process teardown mid-sample.
struct Runner {
    std::vector<std::thread> threads;

    ~Runner() {
        stop_requested.store(true, std::memory_order_relaxed);
        for (std::thread& thread : threads) {
            thread.join();
        }
    }
};

bool Stopping() {
    return stop_requested.load(std::memory_order_relaxed);
}

// Sleeps in short steps; false once the process is shutting down.
bool SleepFor(std::chrono::duration<double> duration) {
    const auto end = std::chrono::steady_clock::now() +
                     std::chrono::duration_cast<std::chrono::steady_clock::duration>(duration);
    while (std::chrono::steady_clock::now() < end) {
        if (Stopping()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{5});
    }
    return !Stopping();
}

unsigned long long MonoRawNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<unsigned long long>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<unsigned long long>(ts.tv_nsec);
}

// EDEN_NX2_FAULT_PROBE=1: a thread that every 2 ms takes one zero-fill page fault and one
// mprotect (both need this process's VM map lock) and logs their latency per second. Long
// latencies mean another thread or the kernel holds the map lock (or the system is short of
// memory), which stalls every thread that faults.
void FaultProbe() {
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t region = size_t{1} << 30;
    using clock = std::chrono::steady_clock;
    const auto us = [](clock::duration d) {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()) / 1000.0;
    };
    char* base = nullptr;
    size_t offset = region;
    std::vector<double> faults, protects;
    auto window = clock::now();
    while (!Stopping()) {
        if (offset + page > region) {
            if (base) {
                munmap(base, region);
            }
            void* const mapped = mmap(nullptr, region, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
            if (mapped == MAP_FAILED) {
                std::fprintf(stderr, "nx2 fault probe: mmap failed\n");
                return;
            }
            base = static_cast<char*>(mapped);
            offset = 0;
        }
        const auto t0 = clock::now();
        *reinterpret_cast<volatile char*>(base + offset) = 1;
        const auto t1 = clock::now();
        mprotect(base + offset, page, PROT_READ | PROT_WRITE);
        const auto t2 = clock::now();
        offset += page;
        faults.push_back(us(t1 - t0));
        protects.push_back(us(t2 - t1));
        if (t2 - window >= std::chrono::seconds{1}) {
            const auto stats = [](std::vector<double>& v, double& p50, double& p99, double& mx,
                                  double& avg) {
                std::sort(v.begin(), v.end());
                p50 = v[v.size() / 2];
                p99 = v[v.size() * 99 / 100];
                mx = v.back();
                avg = 0;
                for (double x : v) {
                    avg += x;
                }
                avg /= static_cast<double>(v.size());
            };
            double f50, f99, fmx, favg, m50, m99, mmx, mavg;
            stats(faults, f50, f99, fmx, favg);
            stats(protects, m50, m99, mmx, mavg);
            std::fprintf(stderr,
                         "nx2 fault probe: %zu faults avg %.1f us p50 %.1f p99 %.1f max %.0f | "
                         "mprotect avg %.1f p50 %.1f p99 %.1f max %.0f\n",
                         faults.size(), favg, f50, f99, fmx, mavg, m50, m99, mmx);
            faults.clear();
            protects.clear();
            window = t2;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    if (base) {
        munmap(base, region);
    }
}

// Finds the thread by name. Returns a send right the caller deallocates, or MACH_PORT_NULL.
mach_port_t FindThread(const std::string& name) {
    thread_act_array_t threads{};
    mach_msg_type_number_t count{};
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) {
        return MACH_PORT_NULL;
    }
    mach_port_t target = MACH_PORT_NULL;
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        char buffer[64]{};
        // pthread_getname_np validates the pthread_t, so a thread exiting meanwhile is harmless.
        if (target == MACH_PORT_NULL) {
            if (pthread_t pt = pthread_from_mach_thread_np(threads[i]);
                pt && pthread_getname_np(pt, buffer, sizeof(buffer)) == 0 && name == buffer) {
                target = threads[i];
                continue;
            }
        }
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads),
                  count * sizeof(thread_act_t));
    return target;
}

// EDEN_NX2_PC_SAMPLE=<thread name>: for EDEN_NX2_SAMPLE_SECONDS s (default 10), suspends that
// thread ~1000 times a second and records its PC with its scheduler state (running or
// waiting), to find where a thread blocks without a system call frame (page faults,
// exceptions). With EDEN_NX2_PERF_TRIGGER it starts at the perf window's first present
// (`nx2perf sampler_begin/sampler_end` give the sampled span); otherwise
// EDEN_NX2_SAMPLE_START s (default 60) after start-up. Results go to stderr.
//
// Between suspend and resume only kernel calls run (no allocation, no locks), so a target
// paused holding the heap or a pthread lock can't deadlock the sampler. If the target exits, its
// port turns into a dead name (we hold the send right, so the name isn't reused) and
// thread_suspend fails, which ends the sampling.
void PcSample(std::string name, double start, double seconds) {
    if (VideoCommon::Nx2Perf::enabled) {
        while (VideoCommon::Nx2Perf::window_begin_ns.load(std::memory_order_acquire) == 0) {
            if (!SleepFor(std::chrono::milliseconds{2})) {
                return;
            }
        }
    } else if (!SleepFor(std::chrono::duration<double>(start))) {
        return;
    }
    const mach_port_t target = FindThread(name);
    if (target == MACH_PORT_NULL) {
        std::fprintf(stderr, "nx2 pc sample: no thread %s\n", name.c_str());
        return;
    }
    struct Key {
        uintptr_t pc;
        int state;
        bool operator<(const Key& o) const {
            return pc != o.pc ? pc < o.pc : state < o.state;
        }
    };
    std::map<Key, unsigned> hits;
    std::map<int, unsigned> states;
    std::map<std::string, unsigned> chains;
    if (VideoCommon::Nx2Perf::enabled) {
        std::fprintf(stderr, "nx2perf sampler_begin mono_ns=%llu thread=%s\n", MonoRawNs(),
                     name.c_str());
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    unsigned total = 0;
    while (std::chrono::steady_clock::now() < end && !Stopping()) {
        // Read the scheduling state before suspending: a suspended thread never reports running.
        thread_basic_info_data_t info{};
        mach_msg_type_number_t info_count = THREAD_BASIC_INFO_COUNT;
        const bool got_info = thread_info(target, THREAD_BASIC_INFO,
                                          reinterpret_cast<thread_info_t>(&info),
                                          &info_count) == KERN_SUCCESS;
        if (thread_suspend(target) != KERN_SUCCESS) {
            break;
        }
        arm_thread_state64_t ts{};
        mach_msg_type_number_t ts_count = ARM_THREAD_STATE64_COUNT;
        const bool got_state = thread_get_state(target, ARM_THREAD_STATE64,
                                                reinterpret_cast<thread_state_t>(&ts),
                                                &ts_count) == KERN_SUCCESS;
        const bool waiting = got_state && got_info && info.run_state == TH_STATE_WAITING &&
                             !(info.flags & TH_FLAGS_SWAPPED);
        // While suspended, copy the caller chain (LR, then frame records) without faulting.
        uintptr_t rets[14]{};
        if (waiting) {
            constexpr uintptr_t mask = 0x0000ffffffffffffULL;
            rets[0] = static_cast<uintptr_t>(arm_thread_state64_get_lr(ts)) & mask;
            uintptr_t fp = static_cast<uintptr_t>(arm_thread_state64_get_fp(ts)) & mask;
            for (int depth = 1; depth < 14 && fp && !(fp & 7); ++depth) {
                uintptr_t frame[2]{};
                mach_vm_size_t got = 0;
                if (mach_vm_read_overwrite(mach_task_self(), fp, sizeof(frame),
                                           reinterpret_cast<mach_vm_address_t>(frame),
                                           &got) != KERN_SUCCESS ||
                    got != sizeof(frame)) {
                    break;
                }
                rets[depth] = frame[1] & mask;
                fp = frame[0] & mask;
            }
        }
        thread_resume(target);
        if (waiting) {
            std::string chain;
            for (int depth = 0; depth < 14 && rets[depth]; ++depth) {
                Dl_info dl{};
                chain += dladdr(reinterpret_cast<void*>(rets[depth]), &dl) && dl.dli_sname
                             ? dl.dli_sname
                             : "?";
                chain += " < ";
            }
            ++chains[chain];
        }
        if (got_state && got_info) {
            const int state = info.run_state * 16 + (info.flags & 0xf);
            ++hits[{static_cast<uintptr_t>(arm_thread_state64_get_pc(ts)), state}];
            ++states[state];
            ++total;
        }
        std::this_thread::sleep_for(std::chrono::microseconds{900});
    }
    mach_port_deallocate(mach_task_self(), target);
    if (VideoCommon::Nx2Perf::enabled) {
        std::fprintf(stderr, "nx2perf sampler_end mono_ns=%llu samples=%u\n", MonoRawNs(), total);
    }
    std::fprintf(stderr, "nx2 pc sample %s: %u samples\n", name.c_str(), total);
    {
        std::vector<std::pair<unsigned, std::string>> c;
        for (const auto& [k, n] : chains) {
            c.push_back({n, k});
        }
        std::sort(c.rbegin(), c.rend());
        for (size_t i = 0; i < std::min<size_t>(c.size(), 25); ++i) {
            std::fprintf(stderr, "nx2 pc sample chain %5u %s\n", c[i].first, c[i].second.c_str());
        }
    }
    for (const auto& [state, n] : states) {
        std::fprintf(stderr, "nx2 pc sample state run_state %d flags %d: %u\n", state / 16,
                     state % 16, n);
    }
    // Per symbol and state, plus the hottest PCs.
    std::map<std::pair<std::string, int>, unsigned> by_symbol;
    std::vector<std::pair<unsigned, Key>> top;
    for (const auto& [key, n] : hits) {
        Dl_info dl{};
        std::string symbol = "?";
        if (dladdr(reinterpret_cast<void*>(key.pc), &dl) && dl.dli_sname) {
            symbol = dl.dli_sname;
        }
        by_symbol[{symbol, key.state}] += n;
        top.push_back({n, key});
    }
    std::vector<std::pair<unsigned, std::pair<std::string, int>>> sorted;
    for (const auto& [k, n] : by_symbol) {
        sorted.push_back({n, k});
    }
    std::sort(sorted.rbegin(), sorted.rend());
    for (size_t i = 0; i < std::min<size_t>(sorted.size(), 60); ++i) {
        std::fprintf(stderr, "nx2 pc sample sym %5u state %d/%d %s\n", sorted[i].first,
                     sorted[i].second.second / 16, sorted[i].second.second % 16,
                     sorted[i].second.first.c_str());
    }
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < std::min<size_t>(top.size(), 40); ++i) {
        Dl_info dl{};
        const char* image = "?";
        uintptr_t image_offset = 0;
        if (dladdr(reinterpret_cast<void*>(top[i].second.pc), &dl)) {
            image = dl.dli_fname;
            image_offset = top[i].second.pc - reinterpret_cast<uintptr_t>(dl.dli_fbase);
        }
        std::fprintf(stderr, "nx2 pc sample pc %5u state %d/%d %s+%#lx %s\n", top[i].first,
                     top[i].second.state / 16, top[i].second.state % 16, image,
                     static_cast<unsigned long>(image_offset),
                     dl.dli_sname ? dl.dli_sname : "?");
    }
}

struct ThreadTime {
    std::string name;
    uint64_t user_ns;
    uint64_t sys_ns;
};

// User and system CPU time of every thread of this process, by kernel thread id.
std::map<uint64_t, ThreadTime> ThreadTimes() {
    std::map<uint64_t, ThreadTime> times;
    thread_act_array_t threads{};
    mach_msg_type_number_t count{};
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) {
        return times;
    }
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        thread_identifier_info_data_t id{};
        mach_msg_type_number_t id_count = THREAD_IDENTIFIER_INFO_COUNT;
        thread_extended_info_data_t info{};
        mach_msg_type_number_t info_count = THREAD_EXTENDED_INFO_COUNT;
        if (thread_info(threads[i], THREAD_IDENTIFIER_INFO, reinterpret_cast<thread_info_t>(&id),
                        &id_count) == KERN_SUCCESS &&
            thread_info(threads[i], THREAD_EXTENDED_INFO, reinterpret_cast<thread_info_t>(&info),
                        &info_count) == KERN_SUCCESS) {
            std::string name{info.pth_name, strnlen(info.pth_name, sizeof(info.pth_name))};
            std::replace(name.begin(), name.end(), ' ', '_');
            times[id.thread_id] = {name.empty() ? "?" : name, info.pth_user_time,
                                   info.pth_system_time};
        }
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads),
                  count * sizeof(thread_act_t));
    return times;
}

uint64_t ProcessCpuNs(bool user) {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const timeval& tv = user ? usage.ru_utime : usage.ru_stime;
    return static_cast<uint64_t>(tv.tv_sec) * 1'000'000'000ULL +
           static_cast<uint64_t>(tv.tv_usec) * 1000ULL;
}

// With EDEN_NX2_PERF_TRIGGER: reads every thread's CPU time at the perf window's first and last
// present (polled every millisecond) and prints, after `nx2perf window_end`, one
// `nx2perf thread` line per thread with the CPU time it used inside the window, then
// `nx2perf process` (getrusage, so it includes threads that exited meanwhile).
void WindowCpuTimes() {
    const auto wait_for = [](const std::atomic<u64>& mark) {
        while (mark.load(std::memory_order_acquire) == 0) {
            if (Stopping()) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        return true;
    };
    if (!wait_for(VideoCommon::Nx2Perf::window_begin_ns)) {
        return;
    }
    const unsigned long long begin_ns = MonoRawNs();
    const uint64_t begin_user = ProcessCpuNs(true), begin_sys = ProcessCpuNs(false);
    const auto begin = ThreadTimes();
    if (!wait_for(VideoCommon::Nx2Perf::window_end_ns)) {
        return;
    }
    const unsigned long long end_ns = MonoRawNs();
    const uint64_t end_user = ProcessCpuNs(true), end_sys = ProcessCpuNs(false);
    const auto end = ThreadTimes();
    for (const auto& [id, t] : end) {
        const auto it = begin.find(id);
        const uint64_t user = t.user_ns - (it != begin.end() ? it->second.user_ns : 0);
        const uint64_t sys = t.sys_ns - (it != begin.end() ? it->second.sys_ns : 0);
        std::fprintf(stderr,
                     "nx2perf thread name=%s tid=%llu cpu_us=%llu user_us=%llu sys_us=%llu%s\n",
                     t.name.c_str(), static_cast<unsigned long long>(id),
                     static_cast<unsigned long long>((user + sys) / 1000),
                     static_cast<unsigned long long>(user / 1000),
                     static_cast<unsigned long long>(sys / 1000),
                     it != begin.end() ? "" : " new=1");
    }
    const uint64_t user = end_user - begin_user, sys = end_sys - begin_sys;
    std::fprintf(stderr,
                 "nx2perf process cpu_us=%llu user_us=%llu sys_us=%llu wall_us=%llu threads=%zu "
                 "exited=%zu\n",
                 static_cast<unsigned long long>((user + sys) / 1000),
                 static_cast<unsigned long long>(user / 1000),
                 static_cast<unsigned long long>(sys / 1000), (end_ns - begin_ns) / 1000,
                 end.size(),
                 static_cast<size_t>(std::count_if(begin.begin(), begin.end(), [&](const auto& b) {
                     return !end.contains(b.first);
                 })));
}

} // Anonymous namespace

void StartFromEnvironment() {
    static Runner runner;
    if (VideoCommon::Nx2Perf::enabled) {
        runner.threads.emplace_back(WindowCpuTimes);
    }
    if (const char* name = std::getenv("EDEN_NX2_PC_SAMPLE"); name && *name) {
        const auto env_seconds = [](const char* var, double fallback) {
            const char* text = std::getenv(var);
            return text ? std::strtod(text, nullptr) : fallback;
        };
        runner.threads.emplace_back(PcSample, std::string{name},
                                    env_seconds("EDEN_NX2_SAMPLE_START", 60.0),
                                    env_seconds("EDEN_NX2_SAMPLE_SECONDS", 10.0));
    }
    const char* probe = std::getenv("EDEN_NX2_FAULT_PROBE");
    if (probe != nullptr && probe[0] == '1') {
        runner.threads.emplace_back(FaultProbe);
    }
}

} // namespace Nx2Sampler

#else

namespace Nx2Sampler {
void StartFromEnvironment() {}
} // namespace Nx2Sampler

#endif
