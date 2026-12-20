// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#ifdef NX2_COH_DIAG
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include "video_core/nx2_bind_diag.h"

namespace Core {
extern std::atomic<u64> g_nx2_present_count;
}

// One CLI boot. Only relaxed additions on the producers; no file IO until process exit.
// A row names the next guest present at observation time, NOT a GPU completion or fence.
namespace VideoCommon::L5 {
using Cell = std::atomic<u64>;
inline const char* const path = std::getenv("EDEN_NX2_L5_DIAG");
inline u64 Now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline u64 Present() {
    return Core::g_nx2_present_count.load(std::memory_order_relaxed) + 1;
}
inline void Add(Cell& cell, u64 n = 1) {
    cell.fetch_add(n, std::memory_order_relaxed);
}

enum Site { Whole, Layer, Tile, Sparse, Chunk, Partial, Linear, Other, Sites };
enum Tex { Calls, Bytes, Layout, Alloc, Copy, Record, Records, TexFields };
enum Part { Rest, Sync, Upload, Shadow, Mark, Observer, Parts };
enum Bind { Population = 2 * Parts, Samples, Clean, Uploaded, Shadowed, Both, UploadBytes,
            ShadowBytes, Phases, BindFields };
enum Frame { Refresh, BlockBytes, LinearBytes, LinearCandidate, SharedEdge, FrontWait,
             HvRead, HvStore, Rfault, RwaitUs, FrameFields };
enum Event { Bulk, PartialPending, UnsatisfiedPrefix, ShortPayload, Unsplit, Mixed, Tail,
             Staging, ShortStage, ImageUpload, NoRecord, EmptyCopies, ReserveRefused,
             ReadDirect, ReadStaged, ReadShadow, ReadTexture, ReadLayer, ReadRows, ShortLayers,
             Published, Unrecorded, StageException, Single, ReadAccelerated, ReadTrimmed, Events };
struct Row {
    std::array<Cell, FrameFields> frame;
    std::array<std::array<Cell, TexFields>, Sites> tex;
    std::array<std::array<Cell, BindFields>, 4> bind; // graphics R/W, compute R/W
};
inline std::array<Row, 16384> rows{};
inline Cell overflow{};
inline std::array<Cell, Events> counts{};
struct Witness { u64 present, arg, size, detail; };
inline std::array<std::array<Witness, 4>, Events> witnesses{};
inline Row& At(u64 present) {
    if (present < rows.size()) return rows[present];
    Add(overflow);
    return rows[0];
}
inline void Note(Event event, u64 arg = 0, u64 size = 0, u64 detail = 0) {
    if (!path) return;
    const u64 i = counts[event].fetch_add(1, std::memory_order_relaxed);
    if (i < witnesses[event].size()) witnesses[event][i] = {Present(), arg, size, detail};
}
inline u64 Unmapped() {
    return Nx2Diag::counts[static_cast<size_t>(Nx2Diag::Counter::UnmappedDevRead)].load(
        std::memory_order_relaxed);
}
// Correlation only: the existing call counter is process-wide. The first 16 logged addresses
// can corroborate an overlapping read; never claim that a concurrent increment proves a loss.
struct ReadScope {
    Event event;
    u64 address, size;
    u64 before = path ? Unmapped() : 0;
    ~ReadScope() {
        if (path) {
            const u64 after = Unmapped();
            if (after > before) Note(event, address, size, after - before);
        }
    }
};

// Read-only page walk: unlike IsContinuousRange, this never seeds a proof cache.
template <class Memory>
bool Continuous(const Memory& memory, u64 address, u64 size) {
    const auto first = memory.GpuToCpuAddressWalked(address);
    if (!first || size == 0 || size > ~address) return false;
    for (u64 off = 4096 - (address & 4095); off < size; off += 4096) {
        if (memory.GpuToCpuAddressWalked(address + off) != *first + off) return false;
    }
    return true;
}
template <class Memory>
void InlineRange(const Memory& memory, u64 address, u64 size) {
    if (path && size > 4096 - (address & 4095) && !Continuous(memory, address, size)) {
        Note(Unsplit, address, size);
    }
}

inline void SinglePayload(u64 address, u64 written, u64 expected) {
    Note(Single, address, written, expected);
    if (written < expected) Note(ShortPayload, address, written, expected);
}

// A refresh can span a guest present. Attribute all its nested work to the same observation,
// including the ScopedNs destructor that emits CcTexRefreshNs. Never pin unrelated wait/faults.
inline thread_local u64 refresh_present{};
struct RefreshScope {
    u64 old = std::exchange(refresh_present, path ? Present() : 0);
    ~RefreshScope() { refresh_present = old; }
};
inline u64 TexturePresent() {
    return refresh_present != 0 ? refresh_present : Present();
}
inline thread_local Site site = Other;
struct Texture {
    Site old;
    explicit Texture(Site next) : old{std::exchange(site, next)} {}
    ~Texture() { site = old; }
};
inline void FrameAdd(Frame key, u64 n) {
    if (path) Add(At(key <= SharedEdge ? TexturePresent() : Present()).frame[key], n);
}
inline void TexAdd(Tex key, u64 n) {
    if (path) Add(At(TexturePresent()).tex[site][key], n);
}
// gpu_split.cpp samples space and urgent waits 1:16 and multiplies the duration by 16.
// Keep only observed elapsed time for exposure gates; the drain path is already exact.
inline void FrontObserved(u64 reported, bool scaled) {
    FrameAdd(FrontWait, scaled ? reported / 16 : reported);
}
struct Timer {
    Tex key;
    u64 start = path ? Now() : 0;
    ~Timer() {
        if (start) TexAdd(key, Now() - start);
    }
};
inline void Stage(size_t requested, size_t mapped, bool valid) {
    Note(Staging, site, requested, mapped);
    if (!valid || mapped < requested) Note(ShortStage, site, requested, mapped);
}
inline void Copied(size_t bytes, u64 start) {
    const u64 elapsed = Now() - start;
    TexAdd(Copy, elapsed);
    TexAdd(Bytes, bytes);
    TexAdd(Calls, 1);
}
// Only plain staging publications expect Image::UploadMemory. GPU codec passes have their
// own recording protocol; never treat those as missing Vulkan buffer-to-image copies.
struct Publication;
inline thread_local Publication* publication{};
struct Publication {
    const void* image;
    u64 address;
    Publication* previous;
    bool recorded{};
    Publication(const void* target, u64 gpu, bool plain)
        : image{target}, address{gpu}, previous{publication} {
        publication = plain && path ? this : nullptr;
        if (publication) Note(Published, address, site);
    }
    ~Publication() {
        if (publication == this && !recorded) Note(Unrecorded, address, site);
        publication = previous;
    }
};
inline void Recorded(const void* image, u64 bytes, bool nonempty) {
    if (publication && publication->image == image && nonempty) publication->recorded = true;
    if (site == Whole || site == Layer || site == Linear || site == Other) {
        TexAdd(Calls, 1);
        TexAdd(Bytes, bytes);
    }
    TexAdd(Records, 1);
}

// One pseudo-random phase per block, shared by graphics and compute. A fixed phase
// would repeatedly select the same operation in a 64-resolve loop. Report which phases hit.
inline bool Sample(u32& sequence) {
    const u32 ordinal = sequence++;
    if (!path) return (sequence & 63) == 0;
    u32 phase = (ordinal >> 6) + 0x9e3779b9U;
    phase = (phase ^ (phase >> 16)) * 0x7feb352dU;
    phase = (phase ^ (phase >> 15)) * 0x846ca68bU;
    return ((phase ^ (phase >> 16) ^ ordinal) & 63) == 0;
}

// Minimum of seven batches in picoseconds/read. Publish both estimates; subtract raw
// leg counts offline, without clamping short legs or baking a preemption into every bind.
inline u64 Calibrate() {
    u64 best = ~u64{0};
    for (unsigned batch = 0; batch < 7; ++batch) {
        const u64 start = Now();
        for (int i = 0; i < 2048; ++i) (void)Now();
        best = (std::min)(best, Now() - start);
    }
    return best * 1000 / 2049;
}
inline const u64 clock_ps = path ? Calibrate() : 0;
struct Binding;
inline thread_local Binding* active{};
struct Binding {
    Binding* previous;
    unsigned route;
    Part part = Rest;
    u64 last{}, uploaded{}, shadow{};
    std::array<u64, Parts> time{}, legs{};
    Binding(bool timed, bool compute, bool write)
        : previous{active}, route{2U * compute + write} {
        active = timed && path ? this : nullptr;
        if (active) {
            last = Now();
        }
    }
    Part Switch(Part next) {
        const u64 now = Now();
        time[part] += now - last;
        ++legs[part];
        last = now;
        return std::exchange(part, next);
    }
    ~Binding() {
        if (active == this) {
            Switch(Rest);
            auto& out = At(Present()).bind[route];
            for (size_t i = 0; i < Parts; ++i) {
                if (!legs[i]) continue;
                Add(out[i], time[i]);
                Add(out[Parts + i], legs[i]);
            }
            Add(out[Samples]);
            Add(out[uploaded && shadow ? Both : uploaded ? Uploaded : shadow ? Shadowed : Clean]);
            Add(out[UploadBytes], uploaded);
            Add(out[ShadowBytes], shadow);
        }
        active = previous;
    }
};
struct Charge {
    Binding* bind = active;
    Part old;
    explicit Charge(Part part, u64 bytes = 0) : old{bind ? bind->Switch(part) : Rest} {
        if (bind && part == Upload) bind->uploaded += bytes;
        if (bind && part == Shadow) bind->shadow += bytes;
    }
    ~Charge() {
        if (bind) bind->Switch(old);
    }
};
inline void Demoted(bool compute, bool write, bool timed, u32 sequence) {
    if (!path) return;
    auto& out = At(Present()).bind[2U * compute + write];
    Add(out[Population]);
    if (timed) out[Phases].fetch_or(u64{1} << ((sequence - 1) & 63), std::memory_order_relaxed);
}

// Compact sidecar: [present,kind,subgroup,...fields], kind 0=frame,1=bind,2=texture.
// Event rows: [0,3,event,total,[present,arg,size,detail],...]. Trailer is mandatory.
struct Dump {
    ~Dump() {
        if (!path) return;
        auto* file = std::fopen(path, "wx");
        if (!file) return;
        const auto emit = [&](size_t p, int kind, size_t group, const auto& fields) {
            if (std::ranges::none_of(fields, [](const Cell& c) { return c.load() != 0; })) return;
            std::fprintf(file, "[%zu,%d,%zu", p, kind, group);
            for (const Cell& c : fields) std::fprintf(file, ",%llu", static_cast<unsigned long long>(c.load()));
            std::fputs("]\n", file);
        };
        for (size_t i = 1; i < rows.size(); ++i) {
            const auto& row = rows[i];
            emit(i, 0, 0, row.frame);
            for (size_t j = 0; j < row.bind.size(); ++j) emit(i, 1, j, row.bind[j]);
            for (size_t j = 0; j < row.tex.size(); ++j) emit(i, 2, j, row.tex[j]);
        }
        for (size_t i = 0; i < Events; ++i) {
            const auto n = counts[i].load();
            std::fprintf(file, "[0,3,%zu,%llu", i, static_cast<unsigned long long>(n));
            for (size_t j = 0; j < n && j < witnesses[i].size(); ++j) {
                const auto& w = witnesses[i][j];
                std::fprintf(file, ",[%llu,%llu,%llu,%llu]", static_cast<unsigned long long>(w.present),
                             static_cast<unsigned long long>(w.arg), static_cast<unsigned long long>(w.size),
                             static_cast<unsigned long long>(w.detail));
            }
            std::fputs("]\n", file);
        }
        if (!std::ferror(file)) {
            std::fprintf(file, "[0,4,2,%llu,%llu,%llu,%llu,%llu]\n", static_cast<unsigned long long>(Present()),
                         static_cast<unsigned long long>(clock_ps), static_cast<unsigned long long>(Calibrate()),
                         static_cast<unsigned long long>(overflow.load()),
                         static_cast<unsigned long long>(Unmapped()));
        }
        std::fclose(file);
    }
};
inline Dump dump;
} // namespace VideoCommon::L5
#endif
