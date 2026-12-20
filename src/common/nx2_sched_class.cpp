// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/format.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/task_policy.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <time.h>

// Private (bsd/sys/resource_private.h), exported by libSystem: the calling thread's counters.
extern "C" int thread_selfcounts(int kind, void* buf, size_t size);
#endif

#include "common/logging.h"
#include "common/nx2_sched_class.h"

namespace Common::SchedClass {
namespace {

enum class Class : u8 { Default, Fixed, UserInitiated };
enum class Mode : u8 { Off, Fixed, FixedVw, VcpuUi, Ab, FixedAb };

constexpr size_t MaxSlots = 64;
constexpr size_t MaxLevels = 4;
/// THSC_TIME_CPI_PER_PERF_LEVEL: per level {instructions, cycles, user mach, system mach}.
constexpr int ThscTimeCpiPerPerfLevel = 4;
/// Fixed threads: a 10 us block every 200 ms keeps them far from the 1 s fail-safe.
constexpr u64 BlockPeriodUs = 200'000;
constexpr u64 BlockUs = 10;

Mode ParseMode(const char* value) {
    if (value == nullptr) {
        return Mode::Off;
    }
    const std::string_view text{value};
    if (text == "fixed") {
        return Mode::Fixed;
    }
    if (text == "fixedvw") {
        return Mode::FixedVw;
    }
    if (text == "vcpuui") {
        return Mode::VcpuUi;
    }
    if (text == "ab") {
        return Mode::Ab;
    }
    if (text == "fixedab") {
        return Mode::FixedAb;
    }
    if (!text.empty() && text != "0") {
        LOG_WARNING(Common, "SchedClass: unknown class '{}', off", text);
    }
    return Mode::Off;
}

struct Config {
    bool census = false;
    Mode mode = Mode::Off;
    Mode ab_variant = Mode::VcpuUi;
    bool task_role_fg = false;
    bool task_role_ab = false; // EDEN_NX2_TASK_ROLE_FG=ab: foreground in A/B phase 1 only
    std::FILE* out = nullptr; // census lines; nullptr: stderr with the "nx2thr " prefix
    double ns_per_mach = 1.0;
    u64 block_period_ticks = 0;
    int levels = 2;
};

const Config& Get() {
    static const Config config = [] {
        Config c;
        const char* census = std::getenv("EDEN_NX2_THREAD_CENSUS");
        c.census = census != nullptr && census[0] == '1';
        // Default fixed (schedclass A/B 2026-12-02: MKW -0.45 ms, OoT heavy -0.3 ms; a later measurement: balcony
        // +0.5 ms, open item: a faster front finds fewer landed occlusion reports).
        const char* sched_class = std::getenv("EDEN_NX2_SCHED_CLASS");
        c.mode = sched_class != nullptr && sched_class[0] != '\0' ? ParseMode(sched_class)
                                                                   : Mode::Fixed;
        if (c.mode == Mode::Ab) {
            const char* variant = std::getenv("EDEN_NX2_SCHED_CLASS_AB");
            c.ab_variant = variant != nullptr && variant[0] != '\0' ? ParseMode(variant)
                                                                     : Mode::VcpuUi;
            if (c.ab_variant != Mode::VcpuUi) {
                LOG_WARNING(Common,
                            "EDEN_NX2_SCHED_CLASS=ab: only vcpuui can flip at run time (a thread "
                            "that left QoS cannot get it back); the class switch is off");
                c.mode = Mode::Off;
            }
        }
        const char* role = std::getenv("EDEN_NX2_TASK_ROLE_FG");
        c.task_role_ab = role != nullptr && std::string_view{role} == "ab";
        c.task_role_fg = c.task_role_ab || (role != nullptr && role[0] == '1');
#ifdef __APPLE__
        mach_timebase_info_data_t timebase{};
        mach_timebase_info(&timebase);
        c.ns_per_mach = timebase.denom != 0 ? static_cast<double>(timebase.numer) /
                                                  static_cast<double>(timebase.denom)
                                            : 1.0;
        int levels = 0;
        size_t size = sizeof(levels);
        if (sysctlbyname("hw.nperflevels", &levels, &size, nullptr, 0) == 0 && levels > 0) {
            c.levels = levels < static_cast<int>(MaxLevels) ? levels : static_cast<int>(MaxLevels);
        }
#endif
#if defined(__aarch64__)
        c.block_period_ticks = __builtin_arm_rsr64("CNTFRQ_EL0") * BlockPeriodUs / 1'000'000;
#endif
        if (c.block_period_ticks == 0 &&
            (c.mode == Mode::Fixed || c.mode == Mode::FixedVw || c.mode == Mode::FixedAb)) {
            c.mode = Mode::Off; // no micro-block: the fail-safe would demote every few seconds
        }
        if (c.census) {
            if (const char* path = std::getenv("EDEN_NX2_THREAD_CENSUS_OUT");
                path != nullptr && path[0] != '\0') {
                c.out = std::fopen(path, "wb");
                if (c.out == nullptr) {
                    LOG_ERROR(Common, "Thread census: cannot create {}", path);
                } else {
                    std::setvbuf(c.out, nullptr, _IOFBF, 1 << 20);
                }
            }
        }
        if (c.census || c.mode != Mode::Off || c.task_role_fg) {
            LOG_INFO(Common, "SchedClass: census {} class {} (ab variant {}) task role fg {}",
                     c.census, static_cast<int>(c.mode), static_cast<int>(c.ab_variant),
                     c.task_role_fg);
        }
        return c;
    }();
    return config;
}

/// The class `role` gets in A/B phase `phase`.
Class Desired(const Config& c, Role role, u32 phase) {
    if (c.mode == Mode::FixedAb) {
        // GPU and GPUBack fixed throughout, vcpuui in A/B phase 1 on top.
        if (role == Role::Gpu || role == Role::GpuBack) {
            return Class::Fixed;
        }
        return role == Role::Vcpu && phase != 0 ? Class::UserInitiated : Class::Default;
    }
    const Mode mode = c.mode == Mode::Ab ? (phase != 0 ? c.ab_variant : Mode::Off) : c.mode;
    switch (mode) {
    case Mode::Fixed:
        return role == Role::Gpu || role == Role::GpuBack ? Class::Fixed : Class::Default;
    case Mode::FixedVw:
        return role == Role::Gpu || role == Role::GpuBack || role == Role::VkWorker
                   ? Class::Fixed
                   : Class::Default;
    case Mode::VcpuUi:
        return role == Role::Vcpu ? Class::UserInitiated : Class::Default;
    default:
        return Class::Default;
    }
}

/// Written by the owning thread under its sequence count, read by OnPresent.
struct Sample {
    std::array<std::atomic<u64>, MaxLevels> instr{};
    std::array<std::atomic<u64>, MaxLevels> cycles{};
    std::array<std::atomic<u64>, MaxLevels> user{};   // mach units
    std::array<std::atomic<u64>, MaxLevels> system{}; // mach units
    std::atomic<u64> frame{};
    std::atomic<u32> cpu{};
    std::atomic<u32> cluster{};
    std::atomic<s32> priority{};
    std::atomic<s32> current{};
    std::atomic<s32> policy{};
    std::atomic<u32> cls{};
    std::atomic<u32> demotions{};
    std::atomic<u32> micro_blocks{};
    std::atomic<u32> block_max_us{};
};

struct alignas(64) SlotImpl : Slot {
    char name[32]{};
    Role role{};
    Class applied = Class::Default;
#ifdef __APPLE__
    mach_port_t port = MACH_PORT_NULL;
    qos_class_t qos = QOS_CLASS_UNSPECIFIED;
    int relpri = 0;
#endif
    std::atomic<u32> seq{};
    Sample sample;
    u64 last_sites{}; // owner only, census snapshots
    // Owner-only counts, published with the next sample.
    u32 demotions = 0;
    u32 micro_blocks = 0;
    u32 block_max_us = 0; // longest micro-block, wake latency included
    bool demoted = false;
    bool apply_failed = false; // a failed class change is not retried
    std::atomic<bool> alive{};  // census slots: false once the thread exited
};

std::array<SlotImpl, MaxSlots> slots;
std::atomic<u32> slot_count{};
std::atomic<u64> demotions_total{};

/// The calling thread's own slot when it has no census slot (class only, or the census table is
/// full), and the census slot's retirement at thread exit.
struct ThreadSlot {
    SlotImpl own;
    SlotImpl* census = nullptr;
    ~ThreadSlot() {
        if (census != nullptr) {
            census->alive.store(false, std::memory_order_release);
        }
    }
};
thread_local ThreadSlot t_thread_slot;

/// One thread's sample in a census record (copied out of its slot at the present).
struct Entry {
    u32 id;
    u64 frame;
    std::array<u64, MaxLevels * 4> v; // per level: instructions, cycles, user, system (mach)
    u32 cpu, cluster, cls, demotions, micro_blocks, block_max_us;
    s32 priority, current, policy;
};

struct Header {
    u64 present;
    u32 ran;
    u32 first; // index of its first Entry in the batch
    u32 count;
};

/// The census writer: OnPresent copies the slots into the pending batch; a thread formats and
/// writes it every 250 ms, so formatting and file I/O stay off the present path.
struct Writer {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Header> headers;
    std::vector<Entry> entries;
    bool stop = false;
    bool done = false;   // Run returned
    bool failed = false;
    u64 dropped = 0;     // records left out while the batch was full
    std::thread thread;

    void Run();
    void Write(const std::vector<Header>& batch_headers, const std::vector<Entry>& batch_entries);
};

/// Never destroyed: a present that arrives during exit still finds a valid (stopped) writer, and
/// a writer stuck in a blocked write can be left behind.
Writer& GetWriter() {
    static Writer& writer = *new Writer;
    return writer;
}

/// Pending records at most (about a minute of presents): a stalled sink drops records, counted.
constexpr size_t MaxPendingRecords = 4096;

void Writer::Write(const std::vector<Header>& batch_headers,
                   const std::vector<Entry>& batch_entries) {
    const Config& c = Get();
    const auto ns = [&c](u64 mach) {
        return static_cast<u64>(static_cast<double>(mach) * c.ns_per_mach);
    };
    fmt::memory_buffer text;
    auto out = std::back_inserter(text);
    for (const Header& h : batch_headers) {
        if (c.out == nullptr) {
            fmt::format_to(out, "nx2thr ");
        }
        fmt::format_to(out, R"({{"p":{},"ab":{},"t":[)", h.present, h.ran);
        for (u32 k = 0; k < h.count; ++k) {
            const Entry& e = batch_entries[h.first + k];
            fmt::format_to(out, R"({}{{"n":"{}","id":{},"f":{},)", k == 0 ? "" : ",",
                           slots[e.id].name, e.id, e.frame);
            constexpr std::array<const char*, 4> keys{"i", "c", "u", "k"};
            for (int field = 0; field < 4; ++field) {
                fmt::format_to(out, R"("{}":[)", keys[field]);
                for (int level = 0; level < c.levels; ++level) {
                    const u64 value = e.v[level * 4 + field];
                    fmt::format_to(out, "{}{}", level == 0 ? "" : ",",
                                   field >= 2 ? ns(value) : value);
                }
                fmt::format_to(out, "],");
            }
            fmt::format_to(
                out, R"("cpu":{},"cl":{},"pri":{},"cur":{},"pol":{},"cls":{},"dem":{},"mb":{},"mbx":{}}})",
                e.cpu, e.cluster, e.priority, e.current, e.policy, e.cls, e.demotions,
                e.micro_blocks, e.block_max_us);
        }
        fmt::format_to(out, "]}}\n");
    }
    std::FILE* file = c.out != nullptr ? c.out : stderr;
    const bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size() &&
                    std::fflush(file) == 0;
    if (!ok && !failed) {
        failed = true;
        LOG_ERROR(Common, "Thread census: write failed, the census file is incomplete");
    }
}

void Writer::Run() {
    std::vector<Header> batch_headers;
    std::vector<Entry> batch_entries;
    std::unique_lock lock{mutex};
    while (true) {
        cv.wait_for(lock, std::chrono::milliseconds{250}, [this] { return stop; });
        batch_headers.clear();
        batch_entries.clear();
        std::swap(batch_headers, headers);
        std::swap(batch_entries, entries);
        const bool last = stop;
        lock.unlock();
        if (!batch_headers.empty()) {
            Write(batch_headers, batch_entries);
        }
        if (last) {
            lock.lock();
            done = true;
            cv.notify_all();
            return;
        }
        lock.lock();
    }
}

void StopWriter() {
    Writer& w = GetWriter();
    std::unique_lock lock{w.mutex};
    w.stop = true;
    w.cv.notify_all();
    // Bounded: a write blocked on a stalled sink must not hang the quit.
    const bool done = w.cv.wait_for(lock, std::chrono::seconds{2}, [&w] { return w.done; });
    if (w.dropped != 0) {
        std::fprintf(stderr, "Thread census: %llu records dropped (sink too slow)\n",
                     static_cast<unsigned long long>(w.dropped));
    }
    lock.unlock();
    if (done) {
        w.thread.join();
    } else {
        w.thread.detach();
    }
}

#ifdef __APPLE__
int GetTaskRole() {
    task_category_policy_data_t policy{};
    mach_msg_type_number_t count = TASK_CATEGORY_POLICY_COUNT;
    boolean_t get_default = FALSE;
    if (task_policy_get(mach_task_self(), TASK_CATEGORY_POLICY,
                        reinterpret_cast<task_policy_t>(&policy), &count,
                        &get_default) != KERN_SUCCESS) {
        return -1;
    }
    return policy.role;
}

bool SetTaskRole(int role) {
    task_category_policy_data_t policy{};
    policy.role = static_cast<task_role_t>(role);
    const kern_return_t kr =
        task_policy_set(mach_task_self(), TASK_CATEGORY_POLICY,
                        reinterpret_cast<task_policy_t>(&policy), TASK_CATEGORY_POLICY_COUNT);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_INFO(Common, "SchedClass: task role {}: kr {}", role, kr);
    }
    return kr == KERN_SUCCESS;
}
#endif

/// EDEN_NX2_TASK_ROLE_FG: the system sets the role again when the window registers or loses
/// focus (seen: TASK_BACKGROUND_APPLICATION at present 60 after the self-set), so it is checked
/// once a second and set again. `ab`: foreground in A/B phase 1; phase 0 gets back the role the
/// system gave (and keeps whatever it sets meanwhile).
void KeepTaskRole(const Config& c, u64 present, u32 next) {
#ifdef __APPLE__
    // OnPresent's single caller only.
    static int system_role = -1;    // the role this code replaced, -1: none (nothing to restore)
    static bool foreground = false; // phase wants foreground (always without `ab`)
    const bool want = !c.task_role_ab || next != 0;
    if (want != foreground) {
        foreground = want;
        const int role = GetTaskRole();
        if (want) {
            if (role >= 0 && role != TASK_FOREGROUND_APPLICATION &&
                SetTaskRole(TASK_FOREGROUND_APPLICATION)) {
                system_role = role;
            }
        } else if (system_role >= 0 && role == TASK_FOREGROUND_APPLICATION) {
            // Back to the system's role, unless the system changed it meanwhile.
            SetTaskRole(system_role);
            system_role = -1;
        } else {
            system_role = -1;
        }
        return;
    }
    if (!want || present % 60 != 0) {
        return;
    }
    const int role = GetTaskRole();
    if (role >= 0 && role != TASK_FOREGROUND_APPLICATION &&
        SetTaskRole(TASK_FOREGROUND_APPLICATION)) {
        system_role = role;
    }
#else
    (void)c;
    (void)present;
    (void)next;
#endif
}

void Apply(SlotImpl& slot, Class want) {
#ifdef __APPLE__
    int result = 0;
    switch (want) {
    case Class::Fixed: {
        thread_extended_policy_data_t extended{};
        extended.timeshare = FALSE;
        result = thread_policy_set(slot.port, THREAD_EXTENDED_POLICY,
                                   reinterpret_cast<thread_policy_t>(&extended),
                                   THREAD_EXTENDED_POLICY_COUNT);
        if (result != KERN_SUCCESS) {
            break;
        }
        // Fixed (and out of QoS) from here, whatever the priority: the micro-block is armed.
        thread_precedence_policy_data_t precedence{};
        precedence.importance = 63;
        const int priority_result = thread_policy_set(
            slot.port, THREAD_PRECEDENCE_POLICY, reinterpret_cast<thread_policy_t>(&precedence),
            THREAD_PRECEDENCE_POLICY_COUNT);
        if (priority_result != KERN_SUCCESS) {
            LOG_WARNING(Common, "SchedClass: {} is fixed but its priority was not raised: {}",
                        slot.name, priority_result);
        }
        break;
    }
    case Class::UserInitiated:
        result = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        break;
    case Class::Default:
        // Only from UserInitiated (Desired never asks a fixed thread back).
        result = pthread_set_qos_class_self_np(slot.qos, slot.relpri);
        break;
    }
    if (result != 0) {
        LOG_WARNING(Common, "SchedClass: {} to class {} failed: {}", slot.name,
                    static_cast<int>(want), result);
        slot.apply_failed = true;
        return;
    }
    slot.applied = want;
    slot.block_deadline = want == Class::Fixed ? Ticks() + Get().block_period_ticks : 0;
#else
    (void)slot;
    (void)want;
#endif
}

} // namespace

Slot* Register(Role role, const char* name) {
    const Config& c = Get();
#ifdef __APPLE__
    static std::once_flag role_once;
    if (c.task_role_fg && !c.task_role_ab) {
        std::call_once(role_once, [] { SetTaskRole(TASK_FOREGROUND_APPLICATION); });
    }
    if (!c.census && c.mode == Mode::Off) {
        return nullptr;
    }
    // Without census only the roles a class can change need a slot.
    if (!c.census && Desired(c, role, 0) == Class::Default && Desired(c, role, 1) == Class::Default) {
        return nullptr;
    }
    // Census: a slot of the table (OnPresent reads it); class only, or the table is full: the
    // thread's own, so the class never depends on the table.
    ThreadSlot& own = t_thread_slot;
    SlotImpl* chosen = &own.own;
    if (c.census) {
        const u32 index = slot_count.fetch_add(1, std::memory_order_relaxed);
        if (index < MaxSlots) {
            chosen = &slots[index];
            own.census = chosen;
        } else {
            static std::once_flag full_once;
            std::call_once(full_once, [] {
                LOG_WARNING(Common, "Thread census: {} slots used, later threads are not counted",
                            MaxSlots);
            });
        }
    }
    SlotImpl& slot = *chosen;
    std::snprintf(slot.name, sizeof(slot.name), "%s", name);
    slot.role = role;
    slot.port = pthread_mach_thread_np(pthread_self());
    pthread_get_qos_class_np(pthread_self(), &slot.qos, &slot.relpri);
    // Fixed now if it is the class outside A/B phases (Tick changes it at the next present).
    const Class want = Desired(c, role, 0);
    if (want != Class::Default) {
        Apply(slot, want);
    }
    slot.alive.store(true, std::memory_order_release);
    t_slot = &slot;
    return &slot;
#else
    (void)c;
    (void)role;
    (void)name;
    return nullptr;
#endif
}

void MicroBlock(Slot& base) {
#ifdef __APPLE__
    auto& slot = static_cast<SlotImpl&>(base);
    // A real block (assert_wait_deadline + thread_block, clock.c:1529-1542): the wakeup clears
    // the fail-safe's computation (sched_prim.c:941). Interrupted: again at the next Tick.
    const u64 start = mach_absolute_time();
    const kern_return_t result = mach_wait_until(
        start + static_cast<u64>(static_cast<double>(BlockUs * 1000) / Get().ns_per_mach));
    if (result == KERN_SUCCESS) {
        ++slot.micro_blocks;
        const u64 us = static_cast<u64>(
            static_cast<double>(mach_absolute_time() - start) * Get().ns_per_mach / 1000.0);
        slot.block_max_us = (std::max)(slot.block_max_us, static_cast<u32>(us));
        slot.block_deadline = Ticks() + Get().block_period_ticks;
    }
#else
    (void)base;
#endif
}

void TickSlow(Slot& base, u64 packed) {
#ifdef __APPLE__
    // Pairs with OnPresent's release store: the slots' snapshot for this present is taken.
    std::atomic_thread_fence(std::memory_order_acquire);
    auto& slot = static_cast<SlotImpl&>(base);
    slot.seen_frame = packed;
    const u64 frame = packed >> 1;
    const u32 phase = static_cast<u32>(packed & 1);
    const Config& c = Get();
    const Class want = Desired(c, slot.role, phase);
    if (want != slot.applied && slot.applied != Class::Fixed && !slot.apply_failed) {
        Apply(slot, want);
    }
    if (slot.block_deadline != 0 && Ticks() >= slot.block_deadline) {
        MicroBlock(slot);
    }
    // Without census the fail-safe check runs every 30th present.
    if (!c.census && (slot.applied != Class::Fixed || frame % 30 != 0)) {
        return;
    }
    thread_extended_info_data_t info{};
    mach_msg_type_number_t count = THREAD_EXTENDED_INFO_COUNT;
    const bool have_info = thread_info(slot.port, THREAD_EXTENDED_INFO,
                                       reinterpret_cast<thread_info_t>(&info),
                                       &count) == KERN_SUCCESS;
    if (have_info && slot.applied == Class::Fixed) {
        const bool demoted = info.pth_policy == POLICY_TIMESHARE;
        if (demoted && !slot.demoted) {
            ++slot.demotions;
            const u64 total = demotions_total.fetch_add(1, std::memory_order_relaxed) + 1;
            if (total <= 16) {
                LOG_WARNING(Common,
                            "SchedClass: {} fixed thread demoted to timeshare (fail-safe?), "
                            "priority {} at present {}",
                            slot.name, info.pth_priority, frame);
            }
        }
        slot.demoted = demoted;
    }
    if (!c.census) {
        return;
    }
    // Keep population snapshots off the hot hooks and out of the shared
    // sample. Differences between two in-window frames exclude boot counts.
    if (frame - slot.last_sites >= 32 && (slot.role == Role::Vcpu ||
        slot.role == Role::GpuBack || slot.role == Role::Gpu)) {
        slot.last_sites = frame;
        u64 id{};
        pthread_threadid_np(nullptr, &id);
        using enum CohSite;
        LOG_INFO(Common, "coh_site tid={} frame={} transfer={} dirty={} changed={} accepted={} "
                 "live={} gap={} planned={} scans={} words={} nonempty={} bytes={} bind={} "
                 "guessed={} granules={} commit={} gate={} passed={}", id, frame,
                 t_coh_site<Transfer>.calls, t_coh_site<Dirty>.calls, t_coh_site<Changed>.calls,
                 t_coh_site<Accepted>.calls, t_coh_site<Live>.calls, t_coh_site<Gap>.calls,
                 t_coh_site<Planned>.calls, t_coh_site<Scan>.calls, t_coh_site<Scan>.work,
                 t_coh_site<Nonempty>.calls, t_coh_site<Nonempty>.work, t_coh_site<Bind>.calls,
                 t_coh_site<Bind>.work, t_coh_site<Bind>.extent, t_coh_site<Commit>.calls,
                 t_coh_site<Gate>.calls, t_coh_site<Gate>.work);
    }
    std::array<u64, MaxLevels * 4> counts{};
    // A failed read publishes nothing: the next sample covers the frames since the last one.
    if (!have_info || thread_selfcounts(ThscTimeCpiPerPerfLevel, counts.data(),
                                        sizeof(u64) * 4 * c.levels) != 0) {
        return;
    }
    u64 tpidr = 0;
#if defined(__aarch64__)
    tpidr = __builtin_arm_rsr64("TPIDR_EL0");
#endif
    const u32 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    Sample& s = slot.sample;
    for (int level = 0; level < c.levels; ++level) {
        s.instr[level].store(counts[level * 4 + 0], std::memory_order_relaxed);
        s.cycles[level].store(counts[level * 4 + 1], std::memory_order_relaxed);
        s.user[level].store(counts[level * 4 + 2], std::memory_order_relaxed);
        s.system[level].store(counts[level * 4 + 3], std::memory_order_relaxed);
    }
    s.frame.store(frame, std::memory_order_relaxed);
    s.cpu.store(static_cast<u32>(tpidr & 0xfff), std::memory_order_relaxed);
    s.cluster.store(static_cast<u32>((tpidr >> 12) & 0xff), std::memory_order_relaxed);
    s.priority.store(info.pth_priority, std::memory_order_relaxed);
    s.current.store(info.pth_curpri, std::memory_order_relaxed);
    s.policy.store(info.pth_policy, std::memory_order_relaxed);
    s.cls.store(static_cast<u32>(slot.applied), std::memory_order_relaxed);
    s.demotions.store(slot.demotions, std::memory_order_relaxed);
    s.micro_blocks.store(slot.micro_blocks, std::memory_order_relaxed);
    s.block_max_us.store(slot.block_max_us, std::memory_order_relaxed);
    slot.seq.store(seq + 2, std::memory_order_release);
#else
    (void)base;
    (void)frame;
#endif
}

namespace {

/// Census: copies every slot's last sample into the pending batch (before the new present is
/// published, so the record holds samples of frames up to `present` - 1 only).
void Snapshot(const Config& c, u64 present, u32 ran) {
    Writer& w = GetWriter();
    static std::once_flag start_once;
    std::call_once(start_once, [&w] {
        w.thread = std::thread{[&w] { w.Run(); }};
        std::atexit(StopWriter);
    });
    const u32 n = (std::min)(slot_count.load(std::memory_order_acquire),
                             static_cast<u32>(MaxSlots));
    std::scoped_lock lock{w.mutex};
    if (w.stop) {
        return;
    }
    if (w.headers.size() >= MaxPendingRecords) {
        ++w.dropped;
        return;
    }
    Header header{present, ran, static_cast<u32>(w.entries.size()), 0};
    for (u32 i = 0; i < n; ++i) {
        SlotImpl& slot = slots[i];
        if (!slot.alive.load(std::memory_order_acquire)) {
            continue; // retired (its thread exited) or not registered yet
        }
        const Sample& s = slot.sample;
        // Seqlock read: a few tries; a thread mid-write is left out of this record.
        Entry e{};
        e.id = i;
        bool ok = false;
        for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
            const u32 before = slot.seq.load(std::memory_order_acquire);
            if ((before & 1) != 0) {
                continue;
            }
            for (int level = 0; level < c.levels; ++level) {
                e.v[level * 4 + 0] = s.instr[level].load(std::memory_order_relaxed);
                e.v[level * 4 + 1] = s.cycles[level].load(std::memory_order_relaxed);
                e.v[level * 4 + 2] = s.user[level].load(std::memory_order_relaxed);
                e.v[level * 4 + 3] = s.system[level].load(std::memory_order_relaxed);
            }
            e.frame = s.frame.load(std::memory_order_relaxed);
            e.cpu = s.cpu.load(std::memory_order_relaxed);
            e.cluster = s.cluster.load(std::memory_order_relaxed);
            e.priority = s.priority.load(std::memory_order_relaxed);
            e.current = s.current.load(std::memory_order_relaxed);
            e.policy = s.policy.load(std::memory_order_relaxed);
            e.cls = s.cls.load(std::memory_order_relaxed);
            e.demotions = s.demotions.load(std::memory_order_relaxed);
            e.micro_blocks = s.micro_blocks.load(std::memory_order_relaxed);
            e.block_max_us = s.block_max_us.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            ok = slot.seq.load(std::memory_order_relaxed) == before;
        }
        if (!ok || e.frame == 0) {
            continue;
        }
        w.entries.push_back(e);
        ++header.count;
    }
    w.headers.push_back(header);
}

} // namespace

void OnPresent(u64 present, u32 ran, u32 next) {
    const Config& c = Get();
    if (c.census) {
        Snapshot(c, present, ran);
    }
    if (c.task_role_fg) {
        KeepTaskRole(c, present, next);
    }
    // One value, so a thread reads the present and its phase together; release pairs with
    // TickSlow's acquire fence.
    g_frame.store(present << 1 | (next & 1), std::memory_order_release);
}

} // namespace Common::SchedClass
