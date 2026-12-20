// SPDX-License-Identifier: GPL-3.0-or-later
// Included only in the measurement variant of gpu_split.cpp, once in the executable.
#include <sys/sysctl.h>
#include <memory>
#include <new>
#include "video_core/nx2_coh_dir.h"
#include "video_core/nx2_coh_measure.h"

extern "C" int thread_selfcounts(int kind, void* buf, size_t size);
namespace VideoCommon::CohMeasure {
namespace {
// Same libSystem flavor and per-performance-level layout as SchedClass::TickSlow.
thread_local size_t levels;
[[gnu::noinline]] Reading Read() noexcept {
    u64 data[4][4];
    if (thread_selfcounts(4, data, levels * sizeof(data[0])) != 0) {
        ++local.row.failures;
        return {};
    }
    Reading total{};
    for (size_t i = 0; i < levels; ++i) {
        total.instructions += data[i][0];
        total.cycles += data[i][1];
    }
    return total;
}
} // namespace

[[gnu::noinline]] Probe::Probe(Path path) noexcept
    : parent{local.top}, sums{&local.row.paths[static_cast<size_t>(path)]} {
    ++sums->calls;
    local.top = this;
    if (parent && path != Path::Dry) {
        sampled = parent->sampled;
    } else if (path >= Path::Empty) {
        sampled = true;
    } else {
        // Independent root selection; do not systematically sample every 64th operation.
        local.random ^= local.random << 13;
        local.random ^= local.random >> 7;
        local.random ^= local.random << 17;
        sampled = local.row.mode == 2 && !(local.random & 63);
    }
    if (sampled) start = Read();
}
[[gnu::noinline]] Probe::~Probe() {
    if (sampled) {
        const Reading stop = Read();
        if (stop.instructions < start.instructions || stop.cycles < start.cycles) {
            ++local.row.failures;
        } else {
            const Reading delta{stop.instructions - start.instructions, stop.cycles - start.cycles};
            ++sums->sampled;
            sums->inclusive.instructions += delta.instructions;
            sums->inclusive.cycles += delta.cycles;
            if (parent) {
                ++parent->sums->children;
                parent->sums->nested.instructions += delta.instructions;
                parent->sums->nested.cycles += delta.cycles;
            }
        }
    }
    local.top = parent;
}

// Own all memory on GPUBack. No I/O while probing or inside a cache/permission lock.
struct Recording {
    std::FILE* out{};
    std::unique_ptr<Row[]> rows;
    std::unique_ptr<Record[]> trace;
    u64 seen{~0ULL}, begin{}, count{};
    Recording() {
        const char* census = std::getenv("EDEN_NX2_THREAD_CENSUS");
        const char* file = std::getenv("EDEN_NX2_THREAD_CENSUS_OUT");
        if (!census || *census != '1' || !file || !*file) return;
        char path[4096];
        const int length = std::snprintf(path, sizeof(path), "%s.bin", file);
        if (length < 0 || static_cast<size_t>(length) >= sizeof(path)) return;
        int n{};
        size_t size = sizeof(n);
        if (sysctlbyname("hw.nperflevels", &n, &size, nullptr, 0) || n < 1 || n > 4) return;
        levels = n;
        rows.reset(new (std::nothrow) Row[4096]{});
        trace.reset(new (std::nothrow) Record[TraceLimit]{});
        if (!rows || !trace) return;
        out = std::fopen(path, "wbx");
        local.random = 0x31a34f15bc785e99ULL;
    }
    void Tick(u64 packed) noexcept {
        if (packed == seen || !out) return;
        seen = packed;
        const u64 frame = packed >> 1;
        if (!Nx2Perf::window_begin_ns.load(std::memory_order_acquire)) return;
        if (begin) {
            local.row.last = frame;
            rows[count++] = local.row;
        } else {
            begin = frame;
        }
        local.row = {};
        local.trace = nullptr;
        if (Nx2Perf::window_end_ns.load(std::memory_order_acquire) || count == 4096) {
            Finish();
            return;
        }
        // One counts-only and one sparse-probe frame per adjacent pair in pseudo-random
        // order. The first eight trace intervals and their partners are separate controls.
        local.row.first = frame;
        CohDir::SignalFrame(frame);
        const u64 offset = frame - begin;
        const u64 order = ((offset >> 1) * 0x9e3779b97f4a7c15ULL) >> 63;
        local.row.mode = 1 + ((offset & 1) ^ order);
        if (offset < 512 && offset % 64 == 32) {
            local.row.mode = 3;
            local.trace = trace.get();
        }
        for (int i = 0; i < 4; ++i) {
            { COH_SCOPE(Empty); }
            { COH_SCOPE(Outer); COH_SCOPE(Inner); }
        }
        // A counts-only root, a TLS increment and a disabled trace check. This measures a
        // representative hook, not the cost of compiler layout or every individual hook.
        const u64 saved = local.row.mode;
        Record* const events = local.trace;
        local.row.mode = 1;
        local.trace = nullptr;
        {
            COH_SCOPE(Observer);
            for (int i = 0; i < 64; ++i) {
                COH_SCOPE(Dry);
                COH_COUNT(ObserverCalls);
                COH_EVENT(Arm, i, i + 1, i);
            }
        }
        local.row.mode = saved;
        local.trace = events;
    }
    void Finish(bool completed=true) noexcept {
        if (!out) return;
        CohDir::SignalFrame(0,completed);
#define COH_NAME(x) #x " "
        static_assert(sizeof(Row) == sizeof(u64) * (5 + static_cast<size_t>(Key::Count) +
                                                   7 * static_cast<size_t>(Path::Count)));
        static_assert(sizeof(Record) == 7 * sizeof(u64));
        const bool ok = std::fprintf(out, "coh5c-v1 %llu %zu %zu\n" COH_COLUMNS(COH_NAME) "\n"
                                    COH_PATHS(COH_NAME) "\n" COH_EVENTS(COH_NAME) "\n",
                                    static_cast<unsigned long long>(count), local.used, levels) > 0 &&
                        std::fwrite(rows.get(), sizeof(Row), count, out) == count &&
                        std::fwrite(trace.get(), sizeof(Record), local.used, out) == local.used;
#undef COH_NAME
        if (std::fclose(out) || !ok) LOG_ERROR(HW_GPU, "coh5c: recording failed");
        out = nullptr;
    }
    ~Recording() { Finish(false); }
};
} // namespace VideoCommon::CohMeasure
