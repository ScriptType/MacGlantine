// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <pthread.h>
#include <Hypervisor/Hypervisor.h>

#include "common/logging.h"
#include "common/scratch_buffer.h"
#include "core/arm/hypervisor/hv_gprof.h"
#include "core/arm/hypervisor/hv_vm.h"
#include "core/arm/symbols.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hardware_properties.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2.h"
#include "video_core/nx2_page_census.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"

namespace Core::Hv::Gprof {

namespace {

constexpr size_t Cores = Core::Hardware::NUM_CPU_CORES;
constexpr u64 PageMask = 0xFFF;

s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

u64 Hz() {
    static const u64 hz = [] {
        const char* value = std::getenv("EDEN_NX2_GUEST_PROF");
        return value != nullptr ? std::strtoull(value, nullptr, 0) : u64{0};
    }();
    return hz;
}

struct ExitKey {
    u64 elr;
    u64 far_page; ///< Page | kind.
    bool operator==(const ExitKey&) const = default;
};
struct ExitKeyHash {
    size_t operator()(const ExitKey& key) const {
        return std::hash<u64>{}(key.elr * 0x9E3779B97F4A7C15ULL ^ key.far_page);
    }
};

enum Mode : u32 { Outside, InLoop, InGuest, Modes };

struct CoreState {
    std::atomic<u32> request{};
    std::atomic<u64> vcpu{~u64{0}};
    std::atomic<u32> mode{Outside};
    std::array<std::atomic<u64>, Modes> ticks{};
    std::array<std::atomic<u64>, static_cast<size_t>(Cost::Count)> cost_n{};
    std::array<std::atomic<u64>, static_cast<size_t>(Cost::Count)> cost_ns{};
    std::array<std::atomic<u64>, 40> run_hist{}; ///< hv_vcpu_run durations, by log2 ns.
    std::atomic<u64> samples{};

    std::mutex mutex;
    std::vector<Sample> pending;
    std::unordered_map<ExitKey, u64, ExitKeyHash> exits;
};

struct Profiler {
    Core::System* system{};
    std::filesystem::path dir;
    std::array<CoreState, Cores> cores;
    s64 start_ns{};

    std::mutex names_mutex;
    std::map<u64, std::string> threads;
    std::vector<std::tuple<std::string, u64, u64>> regions;

    // Sampler thread only.
    std::FILE* samples_file{};
    std::unordered_map<u64, u64> register_pages; ///< Mapped data pages register values point to.
};

Profiler& Get() {
    static Profiler* profiler = new Profiler{}; // Never destroyed: the sampler thread outlives exit.
    return *profiler;
}

void ResetAggregates(Profiler& p) {
    for (auto& core : p.cores) {
        for (auto& t : core.ticks) {
            t.store(0, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < core.cost_n.size(); ++i) {
            core.cost_n[i].store(0, std::memory_order_relaxed);
            core.cost_ns[i].store(0, std::memory_order_relaxed);
        }
        for (auto& h : core.run_hist) {
            h.store(0, std::memory_order_relaxed);
        }
        core.samples.store(0, std::memory_order_relaxed);
        std::scoped_lock lk{core.mutex};
        core.exits.clear();
    }
    p.register_pages.clear();
    p.start_ns = NowNs();
    VideoCommon::PageCensus::Reset();
}

void Drain(Profiler& p) {
    auto& vm = Vm::Get();
    std::vector<Sample> batch;
    for (auto& core : p.cores) {
        {
            std::scoped_lock lk{core.mutex};
            batch.swap(core.pending);
        }
        if (batch.empty()) {
            continue;
        }
        if (p.samples_file != nullptr) {
            std::fwrite(batch.data(), sizeof(Sample), batch.size(), p.samples_file);
        }
        for (const Sample& s : batch) {
            for (const u64 value : s.x) {
                if (value < 0x1000 || value >= (u64{1} << 40)) {
                    continue;
                }
                const auto state = vm.Query(value);
                if (state.mapped && !state.executable) {
                    ++p.register_pages[value & ~PageMask];
                }
            }
        }
        batch.clear();
    }
    if (p.samples_file != nullptr) {
        std::fflush(p.samples_file);
    }
}

std::FILE* Open(const Profiler& p, const char* name) {
    return std::fopen((p.dir / name).string().c_str(), "w");
}

std::string SafeName(std::string name) {
    for (char& c : name) {
        if (c == '/' || c == ' ' || c == '\\') {
            c = '_';
        }
    }
    return name;
}

void DumpModules(Profiler& p, std::vector<std::pair<u64, u64>>& code_ranges) {
    auto& vm = Vm::Get();
    Loader::AppLoader::Modules modules;
    static_cast<void>(p.system->GetAppLoader().ReadNSOModules(modules));
    std::FILE* mod_file = Open(p, "modules.tsv");
    std::FILE* sym_file = Open(p, "symbols.tsv");
    std::filesystem::create_directories(p.dir / "code");
    auto& memory = p.system->ApplicationMemory();
    for (auto it = modules.begin(); it != modules.end(); ++it) {
        const u64 base = it->first;
        const u64 limit = std::next(it) != modules.end() ? std::next(it)->first : base + (1ULL << 30);
        u64 text_end = base;
        while (text_end < limit && vm.Query(text_end).mapped && vm.Query(text_end).executable) {
            text_end += PageMask + 1;
        }
        u64 end = text_end;
        while (end < limit && vm.Query(end).mapped) {
            end += PageMask + 1;
        }
        const std::string name = SafeName(it->second);
        if (mod_file != nullptr) {
            fmt::print(mod_file, "{}\t{:x}\t{:x}\t{:x}\n", name, base, text_end, end);
        }
        code_ranges.emplace_back(base, end);
        // The module's text and read-only data straight from the DRAM backing.
        if (std::FILE* code = std::fopen((p.dir / "code" / (name + ".bin")).string().c_str(), "wb")) {
            std::vector<u8> zero(PageMask + 1);
            for (u64 page = base; page < end; page += PageMask + 1) {
                const auto state = vm.Query(page);
                const u8* bytes = state.mapped ? vm.BackingPointer(state.paddr, PageMask + 1) : nullptr;
                std::fwrite(bytes != nullptr ? bytes : zero.data(), 1, PageMask + 1, code);
            }
            std::fclose(code);
        }
        if (sym_file != nullptr) {
            const auto symbols = Core::Symbols::GetSymbols(base, memory);
            for (const auto& [symbol, range] : symbols) {
                if (range.first != 0) {
                    fmt::print(sym_file, "{}\t{:x}\t{:x}\t{}\n", name, base + range.first,
                               range.second, symbol);
                }
            }
        }
    }
    if (mod_file != nullptr) {
        std::fclose(mod_file);
    }
    if (sym_file != nullptr) {
        std::fclose(sym_file);
    }
}

void DumpPages(Profiler& p, const std::vector<u64>& pages) {
    auto& vm = Vm::Get();
    auto& device_memory = p.system->Host1x().MemoryManager();
    auto* const rasterizer = p.system->GPU().Renderer().ReadRasterizer();
    std::FILE* file = Open(p, "pages.tsv");
    if (file == nullptr) {
        return;
    }
    fmt::print(file, "page\tmapped\tr\tw\tx\tcached\tpaddr\tda\taliases\tgpu_written\towner\tsem\n");
    Common::ScratchBuffer<u32> scratch;
    for (const u64 page : pages) {
        const auto state = vm.Query(page);
        u64 da = 0;
        u32 aliases = 0;
        if (state.mapped && state.paddr >= DramMemoryMap::Base) {
            device_memory.ApplyOpOnPAddr(state.paddr - DramMemoryMap::Base, scratch,
                                         [&](DAddr address) {
                                             if ((address >> Core::DEVICE_PAGEBITS) == 0) {
                                                 return;
                                             }
                                             if (aliases++ == 0) {
                                                 da = address;
                                             }
                                         });
        }
        const bool gpu_written = aliases != 0 && Tegra::Nx2IsGpuWritten(da);
        const u32 owner = aliases != 0 && rasterizer != nullptr
                              ? rasterizer->GuestProfCacheOwner(da, PageMask + 1)
                              : 0;
        int sem = Tegra::Nx2FindSemaphoreRegion(page);
        if (sem < 0 && page >= 0x1000) {
            sem = Tegra::Nx2FindSemaphoreRegion(page - 0x1000);
        }
        fmt::print(file, "{:x}\t{}\t{}\t{}\t{}\t{}\t{:x}\t{:x}\t{}\t{}\t{}\t{}\n", page,
                   state.mapped ? 1 : 0, state.readable ? 1 : 0, state.writable ? 1 : 0,
                   state.executable ? 1 : 0, state.cached ? 1 : 0, state.paddr, da, aliases,
                   gpu_written ? 1 : 0, owner, sem);
    }
    std::fclose(file);
}

// Round-trip cost of an exit without guest work: a spare vCPU enters the EL1 stub at its first
// vector (HVC) and exits again; then the register traffic the exit handlers do.
void ExitMicrobench(Profiler& p) {
    auto& vm = Vm::Get();
    std::FILE* file = Open(p, "bench.tsv");
    if (file == nullptr || !vm.IsReady()) {
        if (file != nullptr) {
            std::fclose(file);
        }
        return;
    }
    hv_vcpu_t id{};
    hv_vcpu_exit_t* exit{};
    if (hv_vcpu_create(&id, &exit, nullptr) != HV_SUCCESS) {
        fmt::print(file, "error\tvcpu_create\n");
        std::fclose(file);
        return;
    }
    constexpr u64 SctlrRes1 = (1ULL << 11) | (1ULL << 20) | (1ULL << 22) | (1ULL << 23) |
                              (1ULL << 28) | (1ULL << 29);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_MAIR_EL1, 0xFF);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_TCR_EL1, vm.Tcr());
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_TTBR0_EL1, vm.Ttbr0());
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_TTBR1_EL1, vm.Ttbr1());
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_VBAR_EL1, Vm::StubVa);
    hv_vcpu_set_sys_reg(id, HV_SYS_REG_SCTLR_EL1, SctlrRes1 | 1 | (1ULL << 2) | (1ULL << 12));
    constexpr int Rounds = 20000;
    u32 failures = 0;
    std::vector<s64> times;
    times.reserve(Rounds);
    for (int i = 0; i < Rounds; ++i) {
        hv_vcpu_set_reg(id, HV_REG_CPSR, 0x3C5);
        hv_vcpu_set_reg(id, HV_REG_PC, Vm::StubVa);
        const s64 begin = NowNs();
        const hv_return_t result = hv_vcpu_run(id);
        times.push_back(NowNs() - begin);
        if (result != HV_SUCCESS || exit->reason != HV_EXIT_REASON_EXCEPTION) {
            ++failures;
        }
    }
    std::sort(times.begin(), times.end());
    fmt::print(file, "hvc_roundtrip_ns\tp10={}\tp50={}\tp90={}\tfailures={}\n",
               times[Rounds / 10], times[Rounds / 2], times[Rounds * 9 / 10], failures);
    // The registers a precise store reads (31 + SP) and the exit's ESR/FAR/ELR/SPSR.
    times.clear();
    for (int i = 0; i < Rounds; ++i) {
        const s64 begin = NowNs();
        u64 value{};
        for (u32 r = 0; r < 31; ++r) {
            hv_vcpu_get_reg(id, static_cast<hv_reg_t>(HV_REG_X0 + r), &value);
        }
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_SP_EL0, &value);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_ESR_EL1, &value);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_FAR_EL1, &value);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_ELR_EL1, &value);
        hv_vcpu_get_sys_reg(id, HV_SYS_REG_SPSR_EL1, &value);
        times.push_back(NowNs() - begin);
    }
    std::sort(times.begin(), times.end());
    fmt::print(file, "get36_ns\tp10={}\tp50={}\tp90={}\n", times[Rounds / 10],
               times[Rounds / 2], times[Rounds * 9 / 10]);
    hv_vcpu_destroy(id);
    std::fclose(file);
}

void Dump(Profiler& p) {
    Drain(p);
    const s64 dump_ns = NowNs();
    if (std::FILE* meta = Open(p, "meta.tsv")) {
        fmt::print(meta, "hz\t{}\nstart_ns\t{}\ndump_ns\t{}\nsample_size\t{}\n", Hz(), p.start_ns,
                   dump_ns, sizeof(Sample));
        for (size_t c = 0; c < Cores; ++c) {
            const auto& core = p.cores[c];
            fmt::print(meta, "ticks\t{}\t{}\t{}\t{}\t{}\n", c, core.ticks[Outside].load(),
                       core.ticks[InLoop].load(), core.ticks[InGuest].load(), core.samples.load());
        }
        std::fclose(meta);
    }
    if (std::FILE* cost = Open(p, "costs.tsv")) {
        for (size_t c = 0; c < Cores; ++c) {
            for (size_t k = 0; k < p.cores[c].cost_n.size(); ++k) {
                fmt::print(cost, "cost\t{}\t{}\t{}\t{}\n", c, k, p.cores[c].cost_n[k].load(),
                           p.cores[c].cost_ns[k].load());
            }
            for (size_t b = 0; b < p.cores[c].run_hist.size(); ++b) {
                fmt::print(cost, "run\t{}\t{}\t{}\n", c, b, p.cores[c].run_hist[b].load());
            }
        }
        std::fclose(cost);
    }

    std::unordered_set<u64> page_set;
    if (std::FILE* exits = Open(p, "exits.tsv")) {
        for (size_t c = 0; c < Cores; ++c) {
            std::vector<std::pair<ExitKey, u64>> entries;
            {
                std::scoped_lock lk{p.cores[c].mutex};
                entries.assign(p.cores[c].exits.begin(), p.cores[c].exits.end());
            }
            for (const auto& [key, count] : entries) {
                fmt::print(exits, "{}\t{}\t{:x}\t{:x}\t{}\n", c, key.far_page & PageMask, key.elr,
                           key.far_page & ~PageMask, count);
                page_set.insert(key.far_page & ~PageMask);
            }
        }
        std::fclose(exits);
    }
    {
        std::scoped_lock lk{p.names_mutex};
        if (std::FILE* threads = Open(p, "threads.tsv")) {
            for (const auto& [tid, name] : p.threads) {
                fmt::print(threads, "{}\t{}\n", tid, name);
            }
            std::fclose(threads);
        }
        if (std::FILE* regions = Open(p, "regions.tsv")) {
            for (const auto& [name, address, size] : p.regions) {
                fmt::print(regions, "{}\t{:x}\t{:x}\n", name, address, size);
            }
            for (size_t i = 0; i < Tegra::g_nx2_semaphore_regions.size(); ++i) {
                const u64 start = Tegra::g_nx2_semaphore_regions[i].load();
                if (start > Tegra::Nx2SemaphoreRegionRemoved) {
                    fmt::print(regions, "semaphore{}\t{:x}\t{:x}\n", i, start, 0x2000);
                }
            }
            std::fclose(regions);
        }
    }

    std::vector<std::pair<u64, u64>> code_ranges;
    DumpModules(p, code_ranges);
    ExitMicrobench(p);

    // The pages register values pointed to most often, with the exits' pages.
    std::vector<std::pair<u64, u64>> by_count(p.register_pages.begin(), p.register_pages.end());
    std::sort(by_count.begin(), by_count.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (size_t i = 0; i < by_count.size() && i < 50000; ++i) {
        page_set.insert(by_count[i].first);
    }
    std::vector<u64> pages(page_set.begin(), page_set.end());
    std::sort(pages.begin(), pages.end());
    DumpPages(p, pages);
    VideoCommon::PageCensus::Dump((p.dir / "census.txt").string());
    if (std::FILE* done = Open(p, "dump.done")) {
        fmt::print(done, "{}\n", NowNs() - dump_ns);
        std::fclose(done);
    }
    LOG_INFO(Core_ARM, "Guest profiler: dumped to {} in {} ms", p.dir.string(),
             (NowNs() - dump_ns) / 1'000'000);
}

void SamplerLoop(Profiler& p) {
    pthread_setname_np("GuestProf");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const s64 period = static_cast<s64>(1'000'000'000ULL / std::max<u64>(Hz(), 1));
    auto next = std::chrono::steady_clock::now();
    s64 last_drain = NowNs();
    std::error_code ec;
    while (true) {
        next += std::chrono::nanoseconds{period};
        const auto now = std::chrono::steady_clock::now();
        if (next < now) {
            next = now; // Fell behind (a dump): no burst of catch-up kicks.
        }
        std::this_thread::sleep_until(next);

        std::array<hv_vcpu_t, Cores> ids{};
        u32 count = 0;
        for (auto& core : p.cores) {
            const u32 mode = core.mode.load(std::memory_order_acquire);
            core.ticks[mode].fetch_add(1, std::memory_order_relaxed);
            if (mode == InGuest) {
                core.request.store(1, std::memory_order_release);
                ids[count++] = static_cast<hv_vcpu_t>(core.vcpu.load(std::memory_order_relaxed));
            }
        }
        if (count != 0) {
            hv_vcpus_exit(ids.data(), count);
        }

        const s64 now_ns = NowNs();
        if (now_ns - last_drain < 250'000'000) {
            continue;
        }
        last_drain = now_ns;
        Drain(p);
        if (std::filesystem::exists(p.dir / "start", ec)) {
            std::filesystem::remove(p.dir / "start", ec);
            ResetAggregates(p);
            LOG_INFO(Core_ARM, "Guest profiler: aggregates reset at {}", p.start_ns);
        }
        if (std::filesystem::exists(p.dir / "dump", ec)) {
            std::filesystem::remove(p.dir / "dump", ec);
            Dump(p);
        }
    }
}

} // namespace

bool Enabled() {
    return Hz() != 0;
}

void Start(Core::System& system) {
    if (!Enabled()) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, [&system] {
        Profiler& p = Get();
        p.system = &system;
        const char* dir = std::getenv("EDEN_NX2_GUEST_PROF_DIR");
        p.dir = dir != nullptr ? dir : "gprof";
        std::error_code ec;
        std::filesystem::create_directories(p.dir, ec);
        std::filesystem::remove(p.dir / "dump.done", ec);
        p.samples_file = std::fopen((p.dir / "samples.bin").string().c_str(), "wb");
        p.start_ns = NowNs();
        LOG_INFO(Core_ARM, "Guest profiler: {} Hz into {}", Hz(), p.dir.string());
        std::thread{[&p] { SamplerLoop(p); }}.detach();
    });
}

bool TakeRequest(size_t core) {
    return Get().cores[core].request.exchange(0, std::memory_order_acq_rel) != 0;
}

void AddSample(const Sample& sample) {
    auto& core = Get().cores[sample.core];
    core.samples.fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lk{core.mutex};
    core.pending.push_back(sample);
}

void AddExit(size_t core, Exit kind, u64 elr, u64 far) {
    auto& state = Get().cores[core];
    std::scoped_lock lk{state.mutex};
    ++state.exits[ExitKey{elr, (far & ~PageMask) | static_cast<u64>(kind)}];
}

void AddCost(size_t core, Cost kind, u64 ns) {
    auto& state = Get().cores[core];
    const auto k = static_cast<size_t>(kind);
    state.cost_n[k].fetch_add(1, std::memory_order_relaxed);
    state.cost_ns[k].fetch_add(ns, std::memory_order_relaxed);
}

void AddRun(size_t core, u64 ns) {
    auto& state = Get().cores[core];
    const size_t bucket = std::min<size_t>(std::bit_width(ns), state.run_hist.size() - 1);
    state.run_hist[bucket].fetch_add(1, std::memory_order_relaxed);
}

void SetInGuest(size_t core, u64 vcpu, bool in_guest) {
    auto& state = Get().cores[core];
    if (in_guest) {
        state.vcpu.store(vcpu, std::memory_order_relaxed);
    }
    state.mode.store(in_guest ? InGuest : InLoop, std::memory_order_release);
}

void SetInLoop(size_t core, bool in_loop) {
    Get().cores[core].mode.store(in_loop ? InLoop : Outside, std::memory_order_release);
}

bool NeedThreadName(u64 tid) {
    Profiler& p = Get();
    std::scoped_lock lk{p.names_mutex};
    return !p.threads.contains(tid);
}

void NoteThread(u64 tid, std::string name) {
    Profiler& p = Get();
    std::scoped_lock lk{p.names_mutex};
    p.threads.emplace(tid, std::move(name));
}

void NoteRegion(std::string_view name, u64 address, u64 size) {
    if (!Enabled()) {
        return;
    }
    Profiler& p = Get();
    std::scoped_lock lk{p.names_mutex};
    p.regions.emplace_back(std::string{name}, address, size);
}

} // namespace Core::Hv::Gprof
